"""Input validation and per-request snapshots. Never treat unexposed candidates as negatives."""

from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa

from ..config import file_sha256

CONTENT = ["author_id", "duration", "category_level_one", "category_level_two", "upload_type"]
BEHAVIOR = ["effective_view", "long_view", "like", "follow", "forward", "comment"]


def load_candidates(paths, *, duplicate_policy="error"):
    if duplicate_policy not in {
        "error",
        "collapse_identical_unused",
        "collapse_identical_unexposed",
    }:
        raise ValueError("Unknown candidate duplicate policy")
    frames, metadata = [], []
    for path in paths:
        x = pd.read_feather(path)
        x.columns = x.columns.str.strip()
        x["source_date"] = Path(path).stem
        pd.Timestamp(x.source_date.iloc[0])  # Require YYYY-MM-DD source files.
        frames.append(x)
        metadata.append({"path": str(path), "rows": len(x), "sha256": file_sha256(path)})
    if not frames:
        raise ValueError("No candidate input files matched; configure candidates_glob")
    x = pd.concat(frames, ignore_index=True)
    repeated = x.duplicated(["request_id", "video_id"], keep=False)
    if repeated.any():
        if duplicate_policy == "error":
            raise ValueError("Duplicate request/video rows; refusing silent deduplication")
        duplicates = x.loc[repeated]
        unique = duplicates.drop_duplicates()
        # An identical unexposed stage copy has the same video and stage index;
        # collapsing it restores one candidate at that position. Feedback and
        # proxy-slate duplicates remain ambiguous, so they always fail.
        if (
            unique.duplicated(["request_id", "video_id"]).any()
            or not unique.realshow.eq(0).all()
            or not unique.rerank_pos.eq(0).all()
            or (
                duplicate_policy == "collapse_identical_unused"
                and unique.rerank_index.between(1, 120).any()
            )
        ):
            raise ValueError("Conflicting or model/feedback-relevant duplicate candidate rows")
        redundant = x.loc[x.duplicated(keep="first")]
        discarded = redundant.groupby("source_date").size()
        stage_discarded = (
            redundant[redundant.rerank_index.between(1, 120)].groupby("source_date").size()
        )
        x = x.drop_duplicates(keep="first").copy()
        for item in metadata:
            day = Path(item["path"]).stem
            total = int(discarded.get(day, 0))
            stage = int(stage_discarded.get(day, 0))
            item["duplicate_policy"] = duplicate_policy
            item["collapsed_duplicate_rows"] = total
            item["collapsed_identical_stage_rows"] = stage
            item["collapsed_identical_unused_rows"] = total - stage
    if not x.realshow.isin([0, 1]).all() or not x.effective_view.isin([0, 1]).all():
        raise ValueError("Exposure/effective_view flags must be binary")
    if not np.isfinite(x.playing_time).all() or (x.playing_time < 0).any():
        raise ValueError("Invalid playing_time")
    for date, g in x.groupby("source_date"):
        observed = (
            pd.to_datetime(g.request_timestamp, unit="ms", utc=True)
            .dt.tz_convert("Asia/Shanghai")
            .dt.strftime("%Y-%m-%d")
        )
        if not (observed == date).all():
            raise ValueError("Source date does not match request timestamps")
    return x, metadata


def request_snapshots(x, slate_size=10):
    requests, contexts = [], []
    for rid, g in x.groupby("request_id", sort=False):
        if (
            g[["user_id", "request_timestamp", "device_id", "age", "gender", "province"]]
            .nunique()
            .max()
            != 1
        ):
            raise ValueError(f"Inconsistent request attributes: {rid}")
        exposed = g[g.realshow == 1]
        stage = g[g.rerank_index.between(1, 120)].sort_values(["rerank_index", "video_id"])
        slate = g[g.rerank_pos == 1].sort_values(["rerank_index", "video_id"])
        if len(slate) != slate_size or not slate.rerank_index.between(1, 120).all():
            raise ValueError(f"Invalid proxy slate: {rid}")
        if stage.rerank_index.duplicated().any():
            raise ValueError(f"Ambiguous proxy stage positions: {rid}")
        requests.append(
            {
                "request_id": int(rid),
                "user_id": int(g.user_id.iloc[0]),
                "request_timestamp_ms": int(g.request_timestamp.iloc[0]),
                "reward_effective": int(exposed.effective_view.sum()),
                "reward_watch_seconds": float(exposed.playing_time.sum()) / 1000,
            }
        )
        context = {
            "request_id": int(rid),
            "user_id": int(g.user_id.iloc[0]),
            "request_timestamp_ms": int(g.request_timestamp.iloc[0]),
            "device_id": int(g.device_id.iloc[0]),
            "age_category": int(g.age.iloc[0]),
            "gender_category": int(g.gender.iloc[0]),
            "province_category": int(g.province.iloc[0]),
        }
        for prefix, items in [("stage_candidate", stage), ("proxy_rerank_top10", slate)]:
            context[prefix + "_video_ids"] = items.video_id.tolist()
            context[prefix + "_indices"] = items.rerank_index.tolist()
            for name in CONTENT:
                context[prefix + "_" + name + ("_raw" if name == "duration" else "")] = items[
                    name
                ].tolist()
        contexts.append(context)
    return pd.DataFrame(requests), pd.DataFrame(contexts)


def load_exposure_history(paths, users, end_ms, *, duplicate_policy="error", window_start_ms=None):
    """Batch filter avoids loading the full multi-GB release into a DataFrame."""
    if duplicate_policy not in {"error", "collapse_identical_before_window"}:
        raise ValueError("Unknown history duplicate policy")
    if duplicate_policy != "error" and (
        window_start_ms is None or not np.isfinite(window_start_ms) or window_start_ms >= end_ms
    ):
        raise ValueError("History duplicate policy requires a valid label window start")
    frames, metadata = [], []
    for path in paths:
        retained = 0
        with pa.memory_map(str(path), "r") as source:
            reader = pa.ipc.open_file(source)
            for i in range(reader.num_record_batches):
                batch = reader.get_batch(i)
                uids = batch.column(batch.schema.get_field_index("user_id")).to_numpy(
                    zero_copy_only=False
                )
                keep = np.isin(uids, list(users))
                if keep.any():
                    x = pa.Table.from_batches([batch]).filter(pa.array(keep)).to_pandas()
                    x.columns = x.columns.str.strip()
                    x = x[(x.request_timestamp < end_ms) & (x.realshow == 1)]
                    retained += len(x)
                    frames.append(x)
        metadata.append(
            {"path": str(path), "bytes": Path(path).stat().st_size, "retained_rows": retained}
        )
    if not frames:
        raise ValueError("No historical exposure files/rows found")
    events = pd.concat(frames, ignore_index=True)
    repeated = events.duplicated(["request_id", "video_id"], keep=False)
    if repeated.any():
        if duplicate_policy == "error":
            raise ValueError("Duplicate historical exposures")
        unique = events.loc[repeated].drop_duplicates()
        if (
            unique.duplicated(["request_id", "video_id"]).any()
            or not (unique.request_timestamp < window_start_ms).all()
        ):
            raise ValueError("Conflicting or label-window duplicate historical exposures")
        redundant = events.loc[events.duplicated(keep="first")]
        dates = (
            pd.to_datetime(redundant.request_timestamp, unit="ms", utc=True)
            .dt.tz_convert("Asia/Shanghai")
            .dt.strftime("%Y-%m-%d")
        )
        discarded = dates.value_counts()
        events = events.drop_duplicates(keep="first").copy()
        for item in metadata:
            item["duplicate_policy"] = duplicate_policy
            item["collapsed_identical_before_window_rows"] = int(
                discarded.get(Path(item["path"]).stem, 0)
            )
    return events, metadata


def reconcile_feedback(candidates, events, start_ms, end_ms):
    columns = ["request_id", "user_id", "video_id", "effective_view", "playing_time"]
    expected = candidates[candidates.realshow == 1][columns]
    actual = events[events.request_timestamp.between(start_ms, end_ms, inclusive="left")][columns]
    key = ["request_id", "video_id"]
    pd.testing.assert_frame_equal(
        expected.sort_values(key).reset_index(drop=True),
        actual.sort_values(key).reset_index(drop=True),
        check_dtype=False,
    )
    return len(actual)
