"""Historical feedback uses an assumed availability lag, not verified interaction timestamps."""
import numpy as np
import pandas as pd
from .preprocess import CONTENT, BEHAVIOR


def history_features(events, now_ms, request_id, lag_minutes=30, max_groups=20):
    if lag_minutes < 0 or not np.isfinite(lag_minutes) or max_groups < 1:
        raise ValueError("Invalid history lag/group limit")
    past = events[(events.request_timestamp < now_ms - lag_minutes * 60000) &
                  (events.request_id != request_id)]
    selections = {"exposed": past, "effective": past[past.effective_view == 1],
        "interaction": past[(past[["like", "follow", "forward", "comment"]] == 1).any(axis=1)]}
    out = {}
    for kind, group in selections.items():
        times = sorted(group.request_timestamp.unique())[-max_groups:]
        group = group[group.request_timestamp.isin(times)].sort_values(
            ["request_timestamp", "request_id", "video_id"])
        prefix = "hist_" + kind + "_"
        out[prefix + "length"] = len(group)
        out[prefix + "time_group_count"] = len(times)
        out[prefix + "video_ids"] = group.video_id.tolist()
        out[prefix + "request_ids"] = group.request_id.tolist()
        out[prefix + "request_timestamp_ms"] = group.request_timestamp.tolist()
        out[prefix + "age_seconds"] = ((now_ms - group.request_timestamp) / 1000).tolist()
        out[prefix + "time_group_indices"] = [times.index(t) for t in group.request_timestamp]
        for name in CONTENT + BEHAVIOR:
            out[prefix + name + ("_raw" if name == "duration" else "")] = group[name].tolist()
        out[prefix + "watch_seconds"] = (group.playing_time / 1000).tolist()
    return out


def enrich_context(context, labels, events, lag_minutes=30, max_groups=20, *, by_user=None):
    metadata = labels[["request_id", "session_id", "step", "split", "usable_for_model"]]
    context = context.merge(metadata, on="request_id", validate="one_to_one")
    if by_user is None:
        by_user = {uid: g for uid, g in events.groupby("user_id")}
    rows = []
    for record in context.to_dict("records"):
        row = dict(record)
        history = by_user.get(row["user_id"], events.iloc[:0])
        row.update(history_features(history, row["request_timestamp_ms"], row["request_id"],
                                    lag_minutes, max_groups))
        time = pd.to_datetime(row["request_timestamp_ms"], unit="ms", utc=True).tz_convert(
            "Asia/Shanghai")
        row.update(request_hour=time.hour, request_dayofweek=time.dayofweek,
                   hour_sin=float(np.sin(2 * np.pi * time.hour / 24)),
                   hour_cos=float(np.cos(2 * np.pi * time.hour / 24)))
        rows.append(row)
    result = pd.DataFrame(rows)
    if any(c.startswith(("target_", "reward_", "diagnostic_", "observed_")) for c in result):
        raise AssertionError("Outcome column leaked into features")
    return result


def tabular_features(frame):
    """Explicit allowlist shared by baseline and neural models; no raw IDs as continuous values."""
    rows = []
    for r in frame.to_dict("records"):
        row = {name: float(r[name]) for name in ["hour_sin", "hour_cos"]}
        row["weekday_scaled"] = float(r["request_dayofweek"]) / 6
        row["log_step"] = float(np.log1p(r["step"]))
        for prefix in ["stage_candidate", "proxy_rerank_top10"]:
            duration = np.maximum(np.asarray(r[prefix + "_duration_raw"], dtype=float), 0)
            row[prefix + "_mean_log_duration"] = float(np.log1p(duration).mean()) if len(duration) else 0.
            for name in ["video_ids", "author_id", "category_level_one", "category_level_two"]:
                row[prefix + "_distinct_" + name] = float(len(set(r[prefix + "_" + name])))
        for kind in ["exposed", "effective", "interaction"]:
            prefix = "hist_" + kind + "_"
            row[prefix + "log_length"] = float(np.log1p(r[prefix + "length"]))
            row[prefix + "log_group_count"] = float(np.log1p(r[prefix + "time_group_count"]))
            watch = np.asarray(r[prefix + "watch_seconds"], dtype=float)
            ages = np.asarray(r[prefix + "age_seconds"], dtype=float)
            row[prefix + "mean_log_watch"] = float(np.log1p(watch).mean()) if len(watch) else 0.
            row[prefix + "latest_log_age"] = float(np.log1p(ages.min())) if len(ages) else 0.
        for name in ["age_category", "gender_category", "province_category"]:
            row[name] = str(r[name])
        rows.append(row)
    return pd.DataFrame(rows)
