import math
import numpy as np
from .sessions import assign_sessions


def gamma_suffix(gamma):
    return "gamma_" + format(float(gamma), ".12g").replace(".", "p")


def discounted_returns(rewards, gamma):
    """F[t]=r[t+1]+gamma*r[t+2]+...; G[t]=r[t]+gamma*F[t]."""
    if not math.isfinite(gamma) or not 0 <= gamma <= 1:
        raise ValueError("gamma must be finite and in [0, 1]")
    rewards = np.asarray(rewards, dtype=float)
    if not np.isfinite(rewards).all() or (rewards < 0).any():
        raise ValueError("Expected finite nonnegative rewards")
    future, total = np.zeros(len(rewards)), np.zeros(len(rewards))
    for i in range(len(rewards) - 1, -1, -1):
        future[i] = total[i + 1] if i + 1 < len(rewards) else 0.
        total[i] = rewards[i] + gamma * future[i]
    return future, total


def build_labels(requests, start_ms, end_ms, gap_minutes=30, fractions=(.7, .85),
                 gammas=(.95, .99)):
    q, sessions, cuts = assign_sessions(requests, start_ms, end_ms, gap_minutes, fractions)
    gammas = tuple(dict.fromkeys(float(g) for g in gammas))
    for gamma in gammas:
        discounted_returns([], gamma)
    for _, group in q.groupby("session_id", sort=False):
        group = group.sort_values("step")
        idx = group.index
        complete = bool(group.label_complete.iloc[0])
        q.loc[idx, "is_terminal_by_gap"] = False
        q.loc[idx[-1], "is_terminal_by_gap"] = complete
        for metric in ["effective", "watch_seconds"]:
            rewards = group[f"reward_{metric}"].to_numpy(float)
            for gamma in dict.fromkeys([1., *gammas]):
                f, g = discounted_returns(rewards, gamma)
                suffix = "" if gamma == 1 else "_" + gamma_suffix(gamma)
                q.loc[idx, f"target_future_{metric}{suffix}"] = f if complete else np.nan
                q.loc[idx, f"target_total_{metric}{suffix}"] = g if complete else np.nan
                if gamma == 1:
                    q.loc[idx, f"observed_tail_{metric}"] = f
        q.loc[idx, "target_future_effective_log1p"] = (
            np.log1p(q.loc[idx, "target_future_effective"]) if complete else np.nan)
    q["is_terminal_by_gap"] = q.is_terminal_by_gap.astype(bool)
    targets = [c for c in q if c.startswith("target_")]
    if not q.loc[~q.label_complete, targets].isna().all().all():
        raise AssertionError("Incomplete returns must remain missing")
    complete_rows = q[q.label_complete]
    for gamma in dict.fromkeys([1., *gammas]):
        suffix = "" if gamma == 1 else "_" + gamma_suffix(gamma)
        for metric in ["effective", "watch_seconds"]:
            f = complete_rows[f"target_future_{metric}{suffix}"]
            g = complete_rows[f"target_total_{metric}{suffix}"]
            if not np.allclose(g, complete_rows[f"reward_{metric}"] + gamma * f):
                raise AssertionError("Return identity failed")
    return q, sessions, cuts
