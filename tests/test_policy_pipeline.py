"""Synthetic CLI integration: no production data and no long training."""

import json
import sys
from pathlib import Path

import pandas as pd
import pytest

pytest.importorskip("torch")
import torch
import yaml

from rec_future_value.config import file_sha256, write_json
from rec_future_value.policy.cli import evaluate_main, prepare_main, train_main
from rec_future_value.policy.data import PolicyDataset
from rec_future_value.policy.evaluate import generate_and_score
from rec_future_value.policy.io import load_policy
from rec_future_value.policy.supervised import fit_return_spec

TARGET = "target_future_effective_gamma_0p99"


def test_generation_ignores_true_future_labels(policy_setup):
    tokenizer, dataset, model = policy_setup
    spec = fit_return_spec(dataset.targets)
    rows, _ = generate_and_score(model, dataset, method="dt", return_spec=spec)
    changed = dataset.frame.copy()
    changed[TARGET] = 1000000.0
    other = PolicyDataset(changed, tokenizer, TARGET, context_requests=3, slate_size=3)
    altered, _ = generate_and_score(model, other, method="dt", return_spec=spec)
    assert rows.generated_video_ids.tolist() == altered.generated_video_ids.tolist()


def test_prepare_bc_dt_ppo_save_load_and_label_free_test_cli(
    tmp_path, monkeypatch, policy_frame_factory, value_scorer
):
    data, runs, value_run = tmp_path / "data", tmp_path / "runs", tmp_path / "value_run"
    data.mkdir()
    value_run.mkdir()
    for i, split in enumerate(["train", "validation", "test"]):
        frame = policy_frame_factory(split, i * 100)
        frame.drop(columns=TARGET).to_parquet(data / f"{split}_features.parquet", index=False)
        frame[["request_id", TARGET]].to_parquet(data / f"{split}_labels.parquet", index=False)
    write_json(data / "manifest.json", {"config": {"proxy_slate_size": 3}, "synthetic": True})
    arch = {
        "model_type": "dnn",
        "embedding_dim": 4,
        "hidden_dim": 8,
        "attention_heads": 2,
        "slate_size": 3,
        "dropout": 0.0,
        "mlp_dims": [12, 8],
        "ordinal_thresholds": [0.0, 1.0, 3.0],
        "class_representatives": [0.0, 0.5, 2.0, 5.0],
    }
    torch.save(value_scorer.model.state_dict(), value_run / "model.pt")
    write_json(value_run / "tokenizer.json", value_scorer.tokenizer.state)
    write_json(
        value_run / "ordinal_spec.json",
        {"thresholds": [0.0, 1.0, 3.0], "representatives": [0.0, 0.5, 2.0, 5.0]},
    )
    source_names = [
        f"{s}_{kind}.parquet" for s in ["train", "validation"] for kind in ["features", "labels"]
    ]
    write_json(
        value_run / "run.json",
        {
            "model_type": "dnn",
            "target": TARGET,
            "architecture": arch,
            "data_manifest_sha256": file_sha256(data / "manifest.json"),
            "training_inputs_sha256": {n: file_sha256(data / n) for n in source_names},
        },
    )
    config = {
        "data_dir": str(data),
        "runs_dir": str(runs),
        "policy_data_dir": str(tmp_path / "policy_data"),
        "scorer_run": str(value_run),
        "target": TARGET,
        "seed": 7,
        "device": "cpu",
        "embedding_dim": 4,
        "hidden_dim": 8,
        "heads": 2,
        "context_requests": 3,
        "slate_size": 3,
        "transformer_layers": 1,
        "bc": {"epochs": 1, "batch_size": 2, "patience": 1},
        "dt": {"epochs": 1, "batch_size": 2, "patience": 1},
        "ppo": {
            "updates": 1,
            "rollout_size": 2,
            "max_training_queries": 2,
            "optimization_epochs": 1,
            "validate_every": 1,
        },
    }
    config_path = tmp_path / "policy.yaml"
    config_path.write_text(yaml.safe_dump(config))
    real_read = pd.read_parquet

    def train_only_read(path, *args, **kwargs):
        assert not Path(path).name.startswith("test_"), "Training opened the test partition"
        return real_read(path, *args, **kwargs)

    with monkeypatch.context() as guard:
        guard.setattr(pd, "read_parquet", train_only_read)
        guard.setattr(sys, "argv", ["prepare", "--config", str(config_path)])
        prepare_main()
        guard.setattr(sys, "argv", ["train", "--config", str(config_path), "--method", "bc"])
        train_main()
        bc = next(runs.glob("*_bc_7"))
        for method in ["dt", "ppo"]:
            guard.setattr(
                sys,
                "argv",
                ["train", "--config", str(config_path), "--method", method, "--init-run", str(bc)],
            )
            train_main()
    # Test generation cannot depend on outcomes: remove the test label artifact.
    (data / "test_labels.parquet").unlink()
    for method in ["bc", "dt", "ppo"]:
        run_dir = next(runs.glob(f"*_{method}_7"))
        model, tokenizer, run = load_policy(run_dir)
        frame = real_read(data / "test_features.parquet")
        dataset = PolicyDataset(frame, tokenizer, context_requests=3, slate_size=3)
        a, _ = generate_and_score(model, dataset, method=method, return_spec=run["return_spec"])
        model2, _, _ = load_policy(run_dir)
        b, _ = generate_and_score(model2, dataset, method=method, return_spec=run["return_spec"])
        assert a.generated_video_ids.tolist() == b.generated_video_ids.tolist()
        monkeypatch.setattr(
            sys, "argv", ["evaluate", "--run-dir", str(run_dir), "--scorer-run", str(value_run)]
        )
        evaluate_main()
        metrics = json.loads((run_dir / "test_metrics.json").read_text())
        assert metrics["metrics"]["legal_slate_fraction"] == 1.0
        assert "not causal" in metrics["metrics"]["interpretation"]
        assert (run_dir / "test_slates.parquet").is_file()
