"""Fit using train, select using validation. Test is only read by evaluate.py."""
import argparse
from datetime import datetime, timezone
from pathlib import Path
import random
import joblib
import numpy as np
from .config import load_config, resolve_path, write_json, file_sha256
from .data.io import load_split, assert_disjoint_sessions
from .data.sharded import ShardedSplit, assert_disjoint_shards, read_manifest
from .data.features import tabular_features
from .metrics import regression_metrics, ordinal_metrics
from .models.baseline import build_baselines


def fit_baseline(train, validation, target, config, output):
    models = build_baselines(train, config.get("ridge_alpha", 10.))
    tx, vx = tabular_features(train), tabular_features(validation)
    results = {}
    for name, estimator in models.items():
        estimator.fit(tx, train[target].to_numpy(float))
        prediction = np.maximum(estimator.predict(vx), 0)
        results[name] = regression_metrics(validation[target], prediction, validation)
    selected = min(results, key=lambda name: results[name]["mae"])
    joblib.dump(models[selected], output / "model.joblib")
    return dict(selected_baseline=selected, validation_metrics=results,
                selection_metric="validation request MAE")


def neural_train_step(model, batch, optimizer, criterion, rank_optimizer=None):
    import torch
    from torch.nn import functional as F

    optimizer.zero_grad()
    pair_count = 0
    if rank_optimizer is None:
        logits = model(batch)
    else:
        logits, rank = model(batch, return_rank=True)
        rank_optimizer.zero_grad()
        target, sessions = batch["target"], batch["session_index"]
        left, right = torch.triu_indices(len(rank), len(rank), offset=1, device=rank.device)
        target_diff = target[left] - target[right]
        pairs = (sessions[left] == sessions[right]) & (sessions[left] >= 0) & (target_diff != 0.)
        left, right = left[pairs], right[pairs]
        pair_count = len(left)
        if pair_count:
            difference = rank[left] - rank[right]
            rank_loss = F.softplus(-target_diff[pairs].sign() * difference).mean()
            if not torch.isfinite(rank_loss):
                raise ValueError("Nonfinite ranking loss")
            rank_loss.backward()
            torch.nn.utils.clip_grad_norm_(model.rank_head.parameters(), 1.)
            rank_optimizer.step()
            rank_optimizer.zero_grad(set_to_none=True)

    loss = criterion(logits, model.ordinal.encode_classes(batch["ordinal_class"]))
    if not torch.isfinite(loss):
        raise ValueError("Nonfinite ordinal loss")
    loss.backward()
    # The detached rank head has no value gradient; its gradients were clipped separately.
    value_parameters = (parameter for group in optimizer.param_groups for parameter in group["params"])
    torch.nn.utils.clip_grad_norm_(value_parameters, 1.)
    optimizer.step()
    return loss.item(), len(logits), pair_count


def fit_neural(train, validation, target, model_type, config, seed, output, slate_size):
    import torch
    from torch.utils.data import DataLoader, default_convert
    from .data.dataset import FeatureTokenizer, RequestDataset, collate_requests, to_device
    from .data.ordinal_targets import fit_ordinal_spec
    from .models.future_value import FutureValueModel
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    ordinal_config = config.get("ordinal", {})
    if ordinal_config.get("method", "zero_plus_positive_quantiles") != "zero_plus_positive_quantiles":
        raise ValueError("Unsupported ordinal binning method")
    sharded = isinstance(train, ShardedSplit)
    targets = train.targets() if sharded else train[target].to_numpy(float)
    spec = fit_ordinal_spec(targets,
        max_positive_bins=ordinal_config.get("max_positive_bins", 5),
        min_positive_bin_samples=ordinal_config.get("min_positive_bin_samples", 20))
    del targets
    spec["target"] = target
    write_json(output / "ordinal_spec.json", spec)
    mask_item_ids = config.get("mask_item_ids", False)
    independent_rank_head = config.get("independent_rank_head", False)
    if sharded:
        from .data.sharded_batches import ShardedBatches, fit_tokenizer, frame_batches
        tokenizer = fit_tokenizer(train, config.get("include_user_ids", False), mask_item_ids)
    else:
        tokenizer = FeatureTokenizer.fit(train, config.get("include_user_ids", False), mask_item_ids)
    write_json(output / "tokenizer.json", tokenizer.state)
    architecture = dict(model_type=model_type, embedding_dim=config.get("embedding_dim", 16),
        hidden_dim=config.get("hidden_dim", 64), dropout=config.get("dropout", .2),
        slate_size=slate_size, ordinal_thresholds=spec["thresholds"],
        class_representatives=spec["representatives"],
        ordered_slate_mode=config.get("ordered_slate_mode", "relu"),
        mask_item_ids=mask_item_ids, user_lhuc=config.get("user_lhuc", False),
        independent_rank_head=independent_rank_head,
        candidate_encoder=config.get("candidate_encoder", "attention"),
        candidate_pooling=config.get("candidate_pooling", "attention"),
        attention_heads=config.get("attention_heads", 2),
        history_pooling=config.get("history_pooling", "sum"),
        mlp_dims=config.get("mlp_dims", [128, 64]))
    device = torch.device(config.get("device", "cpu"))
    model = FutureValueModel(tokenizer.state, **architecture).to(device)
    generator = torch.Generator().manual_seed(seed)
    batch_size = config.get("batch_size", 32)
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    if sharded:
        dataset = ShardedBatches(train, tokenizer, spec["thresholds"], batch_size, seed,
                                 track_sessions=independent_rank_head)
        loader = dataset.loader(generator=generator, num_workers=config.get("num_workers", 0))
    else:
        loader = DataLoader(RequestDataset(train, tokenizer, target, spec["thresholds"],
                                           track_sessions=independent_rank_head),
            batch_size=batch_size, shuffle=True, generator=generator, collate_fn=collate_requests)
        val_loader = DataLoader(RequestDataset(validation, tokenizer, target, spec["thresholds"]),
            batch_size=batch_size, shuffle=False, collate_fn=collate_requests)
    value_parameters = (parameter for name, parameter in model.named_parameters()
                        if not name.startswith("rank_head."))
    optimizer = torch.optim.AdamW(value_parameters, lr=config.get("learning_rate", .001),
                                  weight_decay=config.get("weight_decay", .0001))
    rank_optimizer = None
    if independent_rank_head:
        rank_optimizer = torch.optim.AdamW(model.rank_head.parameters(),
            lr=config.get("learning_rate", .001), weight_decay=config.get("weight_decay", .0001))
    criterion = torch.nn.BCEWithLogitsLoss()
    best, stale, history = float("inf"), 0, []
    epochs, patience = config.get("epochs", 30), config.get("patience", 5)
    if epochs < 1 or patience < 1:
        raise ValueError("epochs and patience must be positive")
    best_metrics, best_epoch = None, None
    for epoch in range(1, epochs + 1):
        if sharded:
            dataset.epoch = epoch
        model.train()
        loss_sum, count, rank_pairs = 0., 0, 0
        for batch in loader:
            batch = to_device(default_convert(batch) if sharded else batch, device)
            loss, n, pairs = neural_train_step(model, batch, optimizer, criterion, rank_optimizer)
            loss_sum += loss * n
            count += n
            rank_pairs += pairs
        if count != len(train):
            raise ValueError("Training epoch did not cover the full split")
        model.eval()
        predictions, logits_list = [], []
        with torch.no_grad():
            if sharded:
                import pandas as pd
                metadata = []
                for frame in validation.frames():
                    metadata.append(frame[[target, "session_id", "user_id"]].copy())
                    batches = frame_batches(frame, tokenizer, target, spec["thresholds"], batch_size)
                    for batch in batches:
                        logits = model(to_device(batch, device))
                        predictions.append(model.ordinal.expected_value(logits).cpu().numpy())
                        logits_list.append(logits.cpu().numpy())
                metrics_frame = pd.concat(metadata, ignore_index=True)
                if len(metrics_frame) != len(validation):
                    raise ValueError("Validation did not cover the full split")
            else:
                for batch in val_loader:
                    logits = model(to_device(batch, device))
                    predictions.append(model.ordinal.expected_value(logits).cpu().numpy())
                    logits_list.append(logits.cpu().numpy())
                metrics_frame = validation
        scores = regression_metrics(metrics_frame[target], np.concatenate(predictions), metrics_frame)
        scores.update(ordinal_metrics(metrics_frame[target], np.concatenate(logits_list), spec["thresholds"]))
        row = dict(epoch=epoch, train_threshold_bce=loss_sum / count, validation=scores)
        if independent_rank_head:
            row["rank_training_pairs"] = rank_pairs
        history.append(row)
        if scores["threshold_bce"] < best:
            best, stale, best_metrics, best_epoch = scores["threshold_bce"], 0, scores, epoch
            torch.save({name: value.detach().cpu() for name, value in model.state_dict().items()},
                       output / "model.pt")
        else:
            stale += 1
        if stale >= patience:
            break
    write_json(output / "learning_curve.json", history)
    return dict(architecture=architecture, best_epoch=best_epoch, ordinal_spec=spec,
                validation_metrics=best_metrics, selection_metric="validation threshold BCE")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/train.yaml")
    parser.add_argument("--model", choices=["baseline", "dnn", "mlp", "gru"])
    args = parser.parse_args()
    config, base = load_config(args.config)
    model_type = args.model or config.get("model", "dnn")
    if model_type not in ["baseline", "dnn", "mlp", "gru"]:
        raise ValueError("Unknown model")
    seed = int(config.get("seed", 42))
    random.seed(seed)
    np.random.seed(seed)
    data_dir = resolve_path(config["data_dir"], base)
    target = config["target"]
    manifest_path = data_dir / "manifest.json"
    manifest_digest = file_sha256(manifest_path)
    if config.get("data_manifest_sha256", manifest_digest) != manifest_digest:
        raise ValueError("Dataset manifest differs from training configuration")
    manifest = read_manifest(data_dir)
    if manifest.get("schema_version") == 3:
        if model_type == "baseline":
            raise ValueError("Schema 3 training supports neural models; baseline needs an in-memory split")
        chunk_rows = config.get("neural", {}).get("chunk_rows", 1024)
        train, validation = (ShardedSplit(data_dir, manifest, split, target, chunk_rows)
                             for split in ("train", "validation"))
        assert_disjoint_shards(train, validation)
        inputs = train.input_names() + validation.input_names()
    else:
        train = load_split(data_dir, "train", target)
        validation = load_split(data_dir, "validation", target)
        assert_disjoint_sessions(train, validation)
        inputs = [f"{split}_{kind}.parquet" for split in ("train", "validation")
                  for kind in ("features", "labels")]
    fingerprints = {name: file_sha256(data_dir / name) for name in inputs}
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ") + "_" + model_type
    output = resolve_path(config["runs_dir"], base) / run_id
    output.mkdir(parents=True, exist_ok=False)
    if model_type == "baseline":
        result = fit_baseline(train, validation, target, config.get("baseline", {}), output)
    else:
        result = fit_neural(train, validation, target, model_type, config.get("neural", {}),
            seed, output, int(manifest["config"].get("proxy_slate_size", 10)))
    run = dict(run_id=run_id, model_type=model_type, target=target, seed=seed, config=config,
        data_dir=str(data_dir), data_manifest_sha256=manifest_digest,
        train_rows=len(train), validation_rows=len(validation), prediction_postprocess=("clip_min_0" if model_type == "baseline" else "ordinal_train_bin_mean_decode"),
        training_inputs_sha256=fingerprints, **result)
    write_json(output / "run.json", run)
    print(f"Saved training run: {output}")


if __name__ == "__main__":
    main()
