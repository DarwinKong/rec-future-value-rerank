"""BC and current-future-return-conditioned trajectory imitation (DT-F)."""

from copy import deepcopy

import numpy as np
import torch
from torch.utils.data import DataLoader

from .data import collate_policy, to_device


def fit_return_spec(values, quantiles=(0.5, 0.75, 0.9)):
    values = np.asarray(values, float)
    if not len(values) or not np.isfinite(values).all() or (values < 0).any():
        raise ValueError("Invalid training returns")
    quantiles = np.asarray(quantiles, float)
    if (
        not len(quantiles)
        or not np.isfinite(quantiles).all()
        or ((quantiles < 0) | (quantiles > 1)).any()
    ):
        raise ValueError("Target quantiles must lie in [0,1]")
    log_values = np.log1p(values)
    return {
        "source": "observed_training_future_return",
        "transform": "standardized_log1p",
        "mean": float(log_values.mean()),
        "std": max(float(log_values.std()), 1e-6),
        "target_candidates": sorted(set(np.quantile(values, quantiles).tolist())),
        "selected_target": float(np.quantile(values, quantiles.max())),
    }


def return_condition(values, spec):
    if not torch.isfinite(values).all() or (values < 0).any():
        raise ValueError("Return conditions must be nonnegative and finite")
    return (torch.log1p(values) - spec["mean"]) / spec["std"]


def action_nll(model, dataset, method, spec, device, batch_size=32):
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, collate_fn=collate_policy)
    total, count = 0.0, 0
    model.eval()
    with torch.no_grad():
        for batch in loader:
            condition = None
            if method == "dt":
                condition = return_condition(batch["returns"].to(device), spec)
            result = model.teacher_forced(
                to_device(batch["inputs"], device), batch["actions"].to(device), condition
            )
            total -= result["sequence_logp"].sum().item()
            count += len(batch["actions"]) * model.slate_size
    return total / count


def fit_supervised(
    model, train, validation, method, config, device="cpu", seed=42, return_spec=None
):
    if method not in {"bc", "dt"}:
        raise ValueError("Unknown supervised policy method")
    epochs, patience = int(config.get("epochs", 20)), int(config.get("patience", 5))
    size = int(config.get("batch_size", 32))
    if min(epochs, patience, size) < 1:
        raise ValueError("Training epochs, patience and batch size must be positive")
    spec = return_spec or (
        fit_return_spec(train.targets, config.get("target_quantiles", [0.5, 0.75, 0.9]))
        if method == "dt"
        else {}
    )
    generator = torch.Generator().manual_seed(seed)
    loader = DataLoader(
        train, batch_size=size, shuffle=True, generator=generator, collate_fn=collate_policy
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(config.get("learning_rate", 0.001)))
    best, stale, best_state, best_epoch = float("inf"), 0, None, None
    history = []
    for epoch in range(1, epochs + 1):
        model.train()
        loss_sum, count = 0.0, 0
        for batch in loader:
            inputs = to_device(batch["inputs"], device)
            condition = (
                return_condition(batch["returns"].to(device), spec) if method == "dt" else None
            )
            result = model.teacher_forced(inputs, batch["actions"].to(device), condition)
            loss = -result["sequence_logp"].mean() / model.slate_size
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite policy NLL")
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            n = len(batch["actions"])
            loss_sum += loss.item() * n
            count += n
        val = action_nll(model, validation, method, spec, device, size)
        history.append(
            {"epoch": epoch, "train_action_nll": loss_sum / count, "validation_action_nll": val}
        )
        if val < best:
            best, stale, best_epoch = val, 0, epoch
            best_state = deepcopy(model.state_dict())
        else:
            stale += 1
        if stale >= patience:
            break
    model.load_state_dict(best_state)
    model.eval()
    return {
        "return_spec": spec,
        "best_epoch": best_epoch,
        "validation_action_nll": best,
        "selection_metric": "validation teacher-forced action NLL",
        "history": history,
    }
