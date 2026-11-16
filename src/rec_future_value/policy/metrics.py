"""Policy diagnostics and frozen-model proxy scores, never online policy lift."""

import numpy as np


def policy_metrics(rows, bootstrap_samples=500, seed=42):
    if rows.empty:
        raise ValueError("No policy predictions")
    logged = rows.logged_proxy_score.to_numpy(float)
    generated = rows.generated_proxy_score.to_numpy(float)
    if not np.isfinite(logged).all() or not np.isfinite(generated).all():
        raise ValueError("Nonfinite proxy scores")
    delta = generated - logged
    work = rows.assign(proxy_score_delta=delta)
    legal, changed = [], []
    for original, proposed in zip(rows.logged_video_ids, rows.generated_video_ids, strict=True):
        legal.append(
            len(original) == len(proposed)
            and len(set(proposed)) == len(proposed)
            and set(original) == set(proposed)
        )
        changed.append(np.mean(np.asarray(original) != np.asarray(proposed)))
    counts = rows.session_id.value_counts()
    metrics = {
        "n": len(rows),
        "mean_logged_proxy_score": float(logged.mean()),
        "mean_generated_proxy_score": float(generated.mean()),
        "mean_proxy_delta": float(delta.mean()),
        "legal_slate_fraction": float(np.mean(legal)),
        "mean_changed_position_fraction": float(np.mean(changed)),
        "largest_session_fraction": float(counts.max() / len(rows)),
        "interpretation": "Frozen-model proxy objective under logged prefixes; not causal lift",
    }
    for group in ["session_id", "user_id"]:
        means = work.groupby(group).proxy_score_delta.mean()
        metrics[group + "_macro_proxy_delta"] = float(means.mean())
        metrics[group + "_groups"] = len(means)
    session_delta = work.groupby("session_id").proxy_score_delta.mean().to_numpy()
    metrics["session_macro_delta_ci95"] = None
    if len(session_delta) > 1 and bootstrap_samples > 0:
        rng = np.random.default_rng(seed)
        means = [
            rng.choice(session_delta, len(session_delta), replace=True).mean()
            for _ in range(bootstrap_samples)
        ]
        metrics["session_macro_delta_ci95"] = np.quantile(means, [0.025, 0.975]).tolist()
    return metrics
