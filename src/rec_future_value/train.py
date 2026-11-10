"""Fit using train, select using validation. Test is only read by evaluate.py."""
import argparse
from datetime import datetime, timezone
from pathlib import Path
import random
import joblib
import numpy as np
from .config import load_config, resolve_path, write_json, file_sha256
from .data.io import load_split, assert_disjoint_sessions
from .data.features import tabular_features
from .metrics import regression_metrics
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


def fit_neural(train, validation, target, model_type, config, seed, output, slate_size):
    import torch
    from torch.utils.data import DataLoader
    from .data.dataset import FeatureTokenizer, RequestDataset, collate_requests, to_device
    from .models.future_value import FutureValueModel
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    tokenizer = FeatureTokenizer.fit(train, config.get("include_user_ids", False))
    write_json(output / "tokenizer.json", tokenizer.state)
    architecture = dict(model_type=model_type, embedding_dim=config.get("embedding_dim", 16),
        hidden_dim=config.get("hidden_dim", 64), dropout=config.get("dropout", .2),
        slate_size=slate_size)
    device = torch.device(config.get("device", "cpu"))
    model = FutureValueModel(tokenizer.state, **architecture).to(device)
    generator = torch.Generator().manual_seed(seed)
    batch_size = config.get("batch_size", 32)
    loader = DataLoader(RequestDataset(train, tokenizer, target), batch_size=batch_size,
        shuffle=True, generator=generator, collate_fn=collate_requests)
    val_loader = DataLoader(RequestDataset(validation, tokenizer, target), batch_size=batch_size,
                            shuffle=False, collate_fn=collate_requests)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.get("learning_rate", .001),
                                  weight_decay=config.get("weight_decay", .0001))
    criterion = torch.nn.HuberLoss(delta=config.get("huber_delta", 5.))
    best, stale, history = float("inf"), 0, []
    epochs, patience = config.get("epochs", 30), config.get("patience", 5)
    if epochs < 1 or patience < 1:
        raise ValueError("epochs and patience must be positive")
    best_metrics, best_epoch = None, None
    for epoch in range(1, epochs + 1):
        model.train()
        loss_sum, count = 0., 0
        for batch in loader:
            batch = to_device(batch, device)
            optimizer.zero_grad()
            prediction = model(batch)
            loss = criterion(prediction, batch["target"])
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite training loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            optimizer.step()
            n = len(prediction)
            loss_sum += loss.item() * n
            count += n
        model.eval()
        predictions = []
        with torch.no_grad():
            for batch in val_loader:
                predictions.append(model(to_device(batch, device)).cpu().numpy())
        scores = regression_metrics(validation[target], np.concatenate(predictions), validation)
        history.append(dict(epoch=epoch, train_huber=loss_sum / count, validation=scores))
        if scores["mae"] < best:
            best, stale, best_metrics, best_epoch = scores["mae"], 0, scores, epoch
            torch.save({name: value.detach().cpu() for name, value in model.state_dict().items()},
                       output / "model.pt")
        else:
            stale += 1
        if stale >= patience:
            break
    write_json(output / "learning_curve.json", history)
    return dict(architecture=architecture, best_epoch=best_epoch,
                validation_metrics=best_metrics, selection_metric="validation request MAE")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/train.yaml")
    parser.add_argument("--model", choices=["baseline", "mlp", "gru"])
    args = parser.parse_args()
    config, base = load_config(args.config)
    model_type = args.model or config.get("model", "baseline")
    if model_type not in ["baseline", "mlp", "gru"]:
        raise ValueError("Unknown model")
    seed = int(config.get("seed", 42))
    random.seed(seed)
    np.random.seed(seed)
    data_dir = resolve_path(config["data_dir"], base)
    target = config["target"]
    train = load_split(data_dir, "train", target)
    validation = load_split(data_dir, "validation", target)
    assert_disjoint_sessions(train, validation)
    manifest_path = data_dir / "manifest.json"
    import json
    manifest = json.loads(manifest_path.read_text())
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ") + "_" + model_type
    output = resolve_path(config["runs_dir"], base) / run_id
    output.mkdir(parents=True, exist_ok=False)
    if model_type == "baseline":
        result = fit_baseline(train, validation, target, config.get("baseline", {}), output)
    else:
        result = fit_neural(train, validation, target, model_type, config.get("neural", {}),
            seed, output, int(manifest["config"].get("proxy_slate_size", 10)))
    run = dict(run_id=run_id, model_type=model_type, target=target, seed=seed, config=config,
        data_dir=str(data_dir), data_manifest_sha256=file_sha256(manifest_path),
        train_rows=len(train), validation_rows=len(validation), prediction_postprocess="clip_min_0",
        training_inputs_sha256={name: file_sha256(data_dir / name) for name in [
            "train_features.parquet", "train_labels.parquet", "validation_features.parquet",
            "validation_labels.parquet"]}, **result)
    write_json(output / "run.json", run)
    print(f"Saved training run: {output}")


if __name__ == "__main__":
    main()
