"""Frozen, label-free scoring of permutations with the existing ordinal model."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from ..config import file_sha256
from ..data.dataset import FeatureTokenizer
from ..models.future_value import FutureValueModel
from .data import SLATE, collate_features, to_device


def permute_features(frame, slates):
    if len(frame) != len(slates):
        raise ValueError("One proposed slate is required per request")
    rows = frame.to_dict("records")
    for row, proposed in zip(rows, slates, strict=True):
        original = list(row[SLATE + "_video_ids"])
        if (
            len(set(original)) != len(original)
            or len(proposed) != len(original)
            or set(proposed) != set(original)
        ):
            raise ValueError("Scorer only supports permutations of the fixed original slate")
        indices = [original.index(video) for video in proposed]
        for key in row:
            if key.startswith(SLATE + "_") and isinstance(row[key], (list, tuple, np.ndarray)):
                if len(row[key]) != len(original):
                    raise ValueError(f"Misaligned slate attribute: {key}")
                row[key] = [row[key][j] for j in indices]
    return pd.DataFrame(rows)


class FrozenFutureValueScorer:
    def __init__(self, model, tokenizer, run=None, device="cpu", fingerprint=None):
        self.device = torch.device(device)
        self.model = model.to(self.device).eval().requires_grad_(False)
        self.tokenizer = tokenizer
        self.run = run or {}
        self.fingerprint = fingerprint or {}

    @classmethod
    def load(cls, run_dir, device="cpu", data_dir=None, target=None):
        root = Path(run_dir).expanduser().resolve()
        run = json.loads((root / "run.json").read_text())
        if run.get("model_type") not in {"dnn", "mlp", "gru"}:
            raise ValueError("Policy rewards require a neural ordered-slate value model")
        if not run["target"].startswith("target_future_") or (
            target is not None and run["target"] != target
        ):
            raise ValueError("Scorer and policy future targets must agree")
        if data_dir is not None:
            if file_sha256(Path(data_dir) / "manifest.json") != run["data_manifest_sha256"]:
                raise ValueError("Scorer dataset manifest differs")
            for name, digest in run["training_inputs_sha256"].items():
                if file_sha256(Path(data_dir) / name) != digest:
                    raise ValueError(f"Scorer training input changed: {name}")
        tokenizer = FeatureTokenizer(json.loads((root / "tokenizer.json").read_text()))
        model = FutureValueModel(tokenizer.state, **run["architecture"])
        model.load_state_dict(torch.load(root / "model.pt", map_location="cpu", weights_only=True))
        names = ["run.json", "tokenizer.json", "ordinal_spec.json", "model.pt"]
        return cls(model, tokenizer, run, device, {n: file_sha256(root / n) for n in names})

    def score(self, features, slates, batch_size=128):
        if features.empty or batch_size < 1:
            raise ValueError("Scoring needs nonempty features and a positive batch size")
        records = self.tokenizer.encode_frame(permute_features(features, slates))
        values = []
        self.model.eval()
        with torch.no_grad():
            for start in range(0, len(records), batch_size):
                batch = to_device(
                    collate_features(records[start : start + batch_size]), self.device
                )
                values.append(self.model.ordinal.expected_value(self.model(batch)).cpu())
        result = torch.cat(values)
        if not torch.isfinite(result).all():
            raise ValueError("Nonfinite future-value reward")
        return result

    def metadata(self):
        return {
            "target": self.run.get("target"),
            "fingerprints": self.fingerprint,
            "reward_decode": "ordinal_train_bin_mean_decode",
            "highest_representative": float(self.model.ordinal.representatives[-1]),
            "interpretation": "Frozen logging-policy future-value proxy; not causal policy lift",
        }
