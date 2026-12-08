"""Evaluate a frozen model without refitting vocabularies, scalers or weights."""
import argparse
import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from .config import file_sha256, write_json
from .data.io import load_split, assert_disjoint_sessions
from .data.sharded import ShardedSplit, assert_disjoint_shards, read_manifest
from .data.features import tabular_features
from .metrics import regression_metrics, ordinal_metrics


def predict_neural(run_dir, run, frame):
    return predict_neural_frames(run_dir, run, [frame])[1:]


def predict_neural_frames(run_dir, run, frames):
    import torch
    from torch.utils.data import DataLoader
    from .data.dataset import FeatureTokenizer, RequestDataset, collate_requests, to_device
    from .models.future_value import FutureValueModel
    tokenizer = FeatureTokenizer(json.loads((run_dir / "tokenizer.json").read_text()))
    model = FutureValueModel(tokenizer.state, **run["architecture"])
    model.load_state_dict(torch.load(run_dir / "model.pt", map_location="cpu", weights_only=True))
    model.eval()
    predictions, all_logits, all_probabilities, metadata = [], [], [], []
    target = run["target"]
    with torch.no_grad():
        for frame in frames:
            metadata.append(frame[["request_id", "user_id", "session_id", target]].copy())
            dataset = RequestDataset(frame, tokenizer, target, run["ordinal_spec"]["thresholds"])
            loader = DataLoader(dataset, batch_size=128, shuffle=False, collate_fn=collate_requests)
            for batch in loader:
                logits = model(to_device(batch, "cpu"))
                predictions.append(model.ordinal.expected_value(logits).numpy())
                all_logits.append(logits.numpy())
                all_probabilities.append(model.ordinal.class_probabilities(logits).numpy())
    return (pd.concat(metadata, ignore_index=True), np.concatenate(predictions),
            np.concatenate(all_logits), np.concatenate(all_probabilities))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--data-dir", help="Optional relocated copy of the same prepared dataset")
    parser.add_argument("--split", choices=["validation", "test"], default="test")
    args = parser.parse_args()
    root = Path(args.run_dir).expanduser().resolve()
    run = json.loads((root / "run.json").read_text())
    data = Path(args.data_dir or run["data_dir"]).expanduser().resolve()
    if file_sha256(data / "manifest.json") != run["data_manifest_sha256"]:
        raise ValueError("Dataset manifest differs from training run")
    for name, digest in run["training_inputs_sha256"].items():
        if file_sha256(data / name) != digest:
            raise ValueError(f"Training/validation input changed: {name}")
    manifest = read_manifest(data)
    logits, probabilities = None, None
    if manifest.get("schema_version") == 3:
        if run["model_type"] == "baseline":
            raise ValueError("Schema 3 evaluation requires a neural run")
        split = ShardedSplit(data, manifest, args.split, run["target"])
        if args.split == "test":
            assert_disjoint_shards(ShardedSplit(data, manifest, "train", run["target"]),
                                   ShardedSplit(data, manifest, "validation", run["target"]), split)
        frame, prediction, logits, probabilities = predict_neural_frames(root, run, split.frames())
        if len(frame) != len(split):
            raise ValueError("Evaluation did not cover the full split")
    else:
        frame = load_split(data, args.split, run["target"])
        if args.split == "test":
            assert_disjoint_sessions(load_split(data, "train", run["target"]),
                                     load_split(data, "validation", run["target"]), frame)
        if run["model_type"] == "baseline":
            prediction = joblib.load(root / "model.joblib").predict(tabular_features(frame))
        else:
            prediction, logits, probabilities = predict_neural(root, run, frame)
    prediction = np.maximum(prediction, 0)
    scores = regression_metrics(frame[run["target"]], prediction, frame)
    if logits is not None:
        scores.update(ordinal_metrics(frame[run["target"]], logits, run["ordinal_spec"]["thresholds"]))
    write_json(root / f"{args.split}_metrics.json", dict(target=run["target"],
        split=args.split, metrics=scores, interpretation="Logging-policy return prediction only"))
    rows = frame[["request_id", "user_id", "session_id", run["target"]]].copy()
    rows["prediction"] = prediction
    if logits is not None:
        rows["ordinal_median_class"] = (logits > 0).sum(1)
        rows["ordinal_expected_class"] = probabilities @ np.arange(probabilities.shape[1])
        for k in range(probabilities.shape[1]):
            rows[f"class_probability_{k}"] = probabilities[:, k]
    rows.to_csv(root / f"{args.split}_predictions.csv", index=False, encoding="utf-8-sig")
    print(json.dumps(scores, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
