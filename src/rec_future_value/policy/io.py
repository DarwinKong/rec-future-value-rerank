"""Versioned policy artifacts; existing value checkpoints stay unchanged."""

import json
from pathlib import Path

import torch

from ..config import file_sha256, write_json
from ..data.dataset import FeatureTokenizer
from .models import SlatePolicy

INPUT_FILES = [
    "manifest.json",
    "train_features.parquet",
    "train_labels.parquet",
    "validation_features.parquet",
    "validation_labels.parquet",
]


def input_fingerprints(data_dir):
    return {name: file_sha256(Path(data_dir) / name) for name in INPUT_FILES}


def verify_inputs(data_dir, fingerprints):
    for name, digest in fingerprints.items():
        if file_sha256(Path(data_dir) / name) != digest:
            raise ValueError(f"Policy input changed: {name}")


def save_weights(model, output):
    torch.save(
        {name: value.detach().cpu() for name, value in model.state_dict().items()},
        Path(output) / "policy.pt",
    )


def load_policy(root, device="cpu"):
    root = Path(root).expanduser().resolve()
    run = json.loads((root / "run.json").read_text())
    for name, digest in run["artifact_sha256"].items():
        if file_sha256(root / name) != digest:
            raise ValueError(f"Policy artifact changed: {name}")
    tokenizer = FeatureTokenizer(json.loads((root / "tokenizer.json").read_text()))
    model = SlatePolicy(tokenizer.state, **run["architecture"])
    model.load_state_dict(torch.load(root / "policy.pt", map_location="cpu", weights_only=True))
    return model.to(device).eval(), tokenizer, run


def write_run(output, model, tokenizer, run):
    output = Path(output)
    save_weights(model, output)
    write_json(output / "tokenizer.json", tokenizer.state)
    write_json(output / "return_spec.json", run.get("return_spec", {}))
    run["artifact_sha256"] = {
        name: file_sha256(output / name)
        for name in ["policy.pt", "tokenizer.json", "return_spec.json"]
    }
    write_json(output / "run.json", run)
