"""Policy preparation, train/validation-only fitting, and independent generation."""

import argparse
import json
import random
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from ..config import file_sha256, load_config, resolve_path, write_json
from ..data.dataset import FeatureTokenizer
from ..data.io import assert_disjoint_sessions
from .data import PolicyDataset, load_policy_frame
from .evaluate import generate_and_score
from .io import input_fingerprints, load_policy, verify_inputs, write_run
from .models import SlatePolicy
from .ppo import fit_ppo
from .scorer import FrozenFutureValueScorer
from .supervised import fit_supervised


def paths_and_config(path):
    config, base = load_config(path)
    if config.get("action_scope", "fixed_top10_permutation") != "fixed_top10_permutation":
        raise ValueError("Only fixed-content slate permutations are implemented")
    target = config.get("target", "")
    if not target.startswith("target_future_"):
        raise ValueError("This experiment requires a future-return target F")
    return config, base


def architecture(config):
    defaults = {
        "embedding_dim": 16,
        "hidden_dim": 64,
        "heads": 2,
        "context_requests": 4,
        "slate_size": 10,
        "transformer_layers": 1,
    }
    return {key: int(config.get(key, default)) for key, default in defaults.items()}


def make_dataset(frame, tokenizer, config, labeled=False):
    return PolicyDataset(
        frame,
        tokenizer,
        config["target"] if labeled else None,
        context_requests=int(config.get("context_requests", 4)),
        slate_size=int(config.get("slate_size", 10)),
    )


def prepare_main():
    parser = argparse.ArgumentParser(description="Prepare train/validation policy request indices")
    parser.add_argument("--config", default="configs/policy.yaml")
    args = parser.parse_args()
    config, base = paths_and_config(args.config)
    data = resolve_path(config["data_dir"], base)
    train = load_policy_frame(data, "train", config["target"])
    validation = load_policy_frame(data, "validation", config["target"])
    assert_disjoint_sessions(train, validation)
    tokenizer = FeatureTokenizer.fit(train)
    indices = []
    for split, frame in [("train", train), ("validation", validation)]:
        dataset = make_dataset(frame, tokenizer, config, labeled=True)
        for i in range(len(dataset)):
            sample = dataset[i]
            indices.append(
                dict(
                    sample["metadata"],
                    split=split,
                    canonical_video_ids=sample["candidate_video_ids"],
                    logged_action=sample["action"].tolist(),
                    past_request_ids=[int(frame.iloc[j].request_id) for j in dataset.past[i]],
                )
            )
    output = resolve_path(config.get("policy_data_dir", "../data/processed/policy_v1"), base)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError("Policy preparation requires a new/empty output directory")
    output.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(indices).to_parquet(output / "request_index.parquet", index=False)
    write_json(
        output / "manifest.json",
        {
            "schema_version": 1,
            "source_fingerprints": input_fingerprints(data),
            "action_scope": "fixed_top10_permutation",
            "context_requests": config.get("context_requests", 4),
            "split_rows": {"train": len(train), "validation": len(validation)},
            "rejected_rows": 0,
            "eligibility": "Strict validation; invalid slates abort instead of silent exclusion",
            "note": "Test is deliberately not opened; training reconstructs the same deterministic adapter",
        },
    )
    print(f"Saved policy indices: {output}")


def train_main():
    parser = argparse.ArgumentParser(description="Fit BC, DT-F or scorer-based single-request PPO")
    parser.add_argument("--config", default="configs/policy.yaml")
    parser.add_argument("--method", required=True, choices=["bc", "dt", "ppo"])
    parser.add_argument("--init-run", help="BC policy checkpoint for matched initialization")
    parser.add_argument("--seed", type=int)
    args = parser.parse_args()
    config, base = paths_and_config(args.config)
    seed = int(config.get("seed", 42) if args.seed is None else args.seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    device = config.get("device", "cpu")
    data = resolve_path(config["data_dir"], base)
    fingerprints = input_fingerprints(data)
    train_frame = load_policy_frame(data, "train", config["target"])
    validation_frame = load_policy_frame(data, "validation", config["target"])
    assert_disjoint_sessions(train_frame, validation_frame)
    arch = architecture(config)
    init_fingerprint = None
    if args.init_run:
        model, tokenizer, parent = load_policy(args.init_run, device)
        if (
            parent["method"] != "bc"
            or parent["architecture"] != arch
            or parent["target"] != config["target"]
        ):
            raise ValueError("Initialization must be matching BC architecture and target")
        if parent["training_inputs_sha256"] != fingerprints:
            raise ValueError("BC initialization was trained on different data")
        init_fingerprint = file_sha256(Path(args.init_run).expanduser().resolve() / "run.json")
    else:
        if args.method in {"dt", "ppo"}:
            raise ValueError(
                "DT/PPO comparisons require --init-run with the same BC initialization"
            )
        tokenizer = FeatureTokenizer.fit(train_frame)
        model = SlatePolicy(tokenizer.state, **arch).to(device)
    train = make_dataset(train_frame, tokenizer, config, labeled=True)
    validation = make_dataset(validation_frame, tokenizer, config, labeled=True)
    scorer_path = config.get("scorer_run")
    if args.method == "ppo" and not scorer_path:
        raise ValueError("PPO requires scorer_run pointing to a trained future-value model")
    scorer = (
        FrozenFutureValueScorer.load(
            resolve_path(scorer_path, base), device, data, config["target"]
        )
        if scorer_path
        else None
    )
    output_root = resolve_path(config.get("runs_dir", "../runs"), base)
    run_id = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ") + f"_{args.method}_{seed}"
    output = output_root / run_id
    output.mkdir(parents=True, exist_ok=False)
    method_config = config.get(args.method, {})
    if args.method == "ppo":
        result = fit_ppo(model, train, validation, scorer, method_config, device, seed)
    else:
        result = fit_supervised(model, train, validation, args.method, method_config, device, seed)
    # Select the DT target with validation generation, not true test returns.
    if args.method == "dt" and scorer is not None:
        candidates = []
        for target in result["return_spec"]["target_candidates"]:
            spec = dict(result["return_spec"], selected_target=target)
            _, metrics = generate_and_score(model, validation, scorer, "dt", spec, device=device)
            candidates.append(dict(target=target, **metrics))
        selected = max(candidates, key=lambda x: x["mean_generated_proxy_score"])
        result["return_spec"]["selected_target"] = selected["target"]
        result["target_selection"] = candidates
        result["validation_scorer_queries"] = 2 * len(validation) * len(candidates)
    rows, validation_metrics = generate_and_score(
        model, validation, scorer, args.method, result["return_spec"], device=device
    )
    result["validation_scorer_queries"] = result.get("validation_scorer_queries", 0) + (
        2 * len(validation) if scorer else 0
    )
    history = result.pop("history")
    write_json(output / "learning_curve.json", history)
    write_json(output / "validation_metrics.json", validation_metrics)
    rows.to_parquet(output / "validation_slates.parquet", index=False)
    run = dict(
        schema_version=1,
        run_id=run_id,
        method=args.method,
        method_description="DT-F current-return-conditioned imitation"
        if args.method == "dt"
        else args.method,
        architecture=arch,
        target=config["target"],
        data_dir=str(data),
        config=config,
        seed=seed,
        training_inputs_sha256=fingerprints,
        init_run=str(Path(args.init_run).expanduser().resolve()) if args.init_run else None,
        init_run_sha256=init_fingerprint,
        train_rows=len(train),
        validation_rows=len(validation),
        scorer=scorer.metadata() if scorer else None,
        additional_information="PPO queries the frozen scorer on generated actions; DT/BC imitate logs",
        evaluation_scope="Logged-prefix fixed-content reranking; proxy scores are not causal lift",
        **result,
    )
    write_run(output, model, tokenizer, run)
    print(f"Saved policy run: {output}")


def evaluate_main():
    parser = argparse.ArgumentParser(
        description="Generate from a frozen policy without true-return conditions"
    )
    parser.add_argument("--run-dir", required=True)
    parser.add_argument(
        "--scorer-run", help="Optional independent scorer; must have the same future target"
    )
    parser.add_argument("--data-dir", help="Relocated, fingerprint-identical prepared dataset")
    parser.add_argument("--split", choices=["validation", "test"], default="test")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--mode", choices=["greedy", "sample"], default="greedy")
    parser.add_argument(
        "--output-dir", help="New directory for alternate-scoring or decoding experiments"
    )
    args = parser.parse_args()
    root = Path(args.run_dir).expanduser().resolve()
    model, tokenizer, run = load_policy(root, args.device)
    data = Path(args.data_dir or run["data_dir"]).expanduser().resolve()
    verify_inputs(data, run["training_inputs_sha256"])
    frame = load_policy_frame(
        data, args.split
    )  # Feature-only: never load test targets for generation.
    train = load_policy_frame(data, "train")
    validation = load_policy_frame(data, "validation")
    assert_disjoint_sessions(
        train, validation, frame
    ) if args.split == "test" else assert_disjoint_sessions(train, frame)
    dataset = make_dataset(frame, tokenizer, run["config"])
    scorer_path = args.scorer_run
    if not scorer_path and run["config"].get("scorer_run"):
        raise ValueError("Supply --scorer-run explicitly to identify the evaluation scorer")
    scorer = (
        FrozenFutureValueScorer.load(scorer_path, args.device, data, run["target"])
        if scorer_path
        else None
    )
    rows, metrics = generate_and_score(
        model,
        dataset,
        scorer,
        run["method"],
        run["return_spec"],
        device=args.device,
        mode=args.mode,
        seed=run["seed"],
    )
    output = Path(args.output_dir).expanduser().resolve() if args.output_dir else root
    names = [output / f"{args.split}_metrics.json", output / f"{args.split}_slates.parquet"]
    if any(path.exists() for path in names):
        raise FileExistsError("Evaluation results exist; use a new --output-dir")
    output.mkdir(parents=True, exist_ok=True)
    rows.to_parquet(names[1], index=False)
    write_json(
        names[0],
        {
            "split": args.split,
            "metrics": metrics,
            "scorer": scorer.metadata() if scorer else None,
            "evaluation_feature_sha256": file_sha256(data / f"{args.split}_features.parquet"),
            "policy_run_sha256": file_sha256(root / "run.json"),
        },
    )
    print(json.dumps(metrics, ensure_ascii=False, indent=2))
