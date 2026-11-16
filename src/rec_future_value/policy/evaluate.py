"""Frozen policy generation; test observed returns are not used as conditions."""

from time import perf_counter

import pandas as pd
import torch
from torch.utils.data import DataLoader

from .data import SLATE, collate_policy, raw_slates, to_device
from .metrics import policy_metrics
from .supervised import return_condition


def generate_and_score(
    model,
    dataset,
    scorer=None,
    method="bc",
    return_spec=None,
    device="cpu",
    batch_size=32,
    mode="greedy",
    seed=42,
):
    if method not in {"bc", "dt", "ppo"} or batch_size < 1:
        raise ValueError("Invalid policy evaluation configuration")
    if method == "dt" and (not return_spec or "selected_target" not in return_spec):
        raise ValueError("DT inference needs a training/validation-selected target")
    generator = torch.Generator(device=device).manual_seed(seed)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, collate_fn=collate_policy)
    rows, generation_seconds = [], 0.0
    model.eval()
    for batch in loader:
        inputs = to_device(batch["inputs"], device)
        condition = None
        if method == "dt":
            # Never use batch['returns'] here, even if the dataset has labels.
            values = torch.full(
                (len(batch["actions"]),), float(return_spec["selected_target"]), device=device
            )
            condition = return_condition(values, return_spec)
        started = perf_counter()
        with torch.no_grad():
            result = model.generate(inputs, condition, mode=mode, generator=generator)
        generation_seconds += perf_counter() - started
        proposed = raw_slates(batch, result["actions"])
        features = dataset.frame.iloc[batch["row_indices"]]
        originals = [list(ids) for ids in features[SLATE + "_video_ids"]]
        logged_scores = generated_scores = None
        if scorer is not None:
            logged_scores = scorer.score(features, originals).tolist()
            generated_scores = scorer.score(features, proposed).tolist()
        for i, metadata in enumerate(batch["metadata"]):
            row = dict(
                metadata,
                logged_video_ids=originals[i],
                generated_video_ids=proposed[i],
                sequence_logp=float(result["sequence_logp"][i].cpu()),
            )
            if method == "dt":
                row["requested_future_return"] = float(return_spec["selected_target"])
            if scorer is not None:
                row.update(
                    logged_proxy_score=logged_scores[i],
                    generated_proxy_score=generated_scores[i],
                    proxy_score_delta=generated_scores[i] - logged_scores[i],
                )
            rows.append(row)
    frame = pd.DataFrame(rows)
    metrics = (
        policy_metrics(frame, seed=seed)
        if scorer is not None
        else {"n": len(frame), "interpretation": "Generation only; no future-value scorer supplied"}
    )
    metrics.update(
        decoding=mode,
        generation_host_wall_ms_per_request=1000 * generation_seconds / len(frame),
        logged_prefix_evaluation=True,
        actual_scorer_queries=2 * len(frame) if scorer else 0,
    )
    if scorer is not None:
        highest = scorer.metadata().get("highest_representative")
        if highest is not None:
            metrics["near_reward_ceiling_fraction"] = float(
                (frame.generated_proxy_score >= highest - max(1e-6, abs(highest) * 0.01)).mean()
            )
    return frame, metrics
