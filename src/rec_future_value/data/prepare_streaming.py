"""Prepare larger cohorts one source date and one feature chunk at a time.

The label/session/history definitions are the existing implementation's. Daily
snapshot caches are verified by source hashes; final splits preserve full sessions.
"""

import argparse
import glob
import json
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from ..config import file_sha256, load_config, resolve_path, write_json
from .features import enrich_context
from .labels import build_labels
from .preprocess import (
    load_candidates,
    load_exposure_history,
    reconcile_feedback,
    request_snapshots,
)
from .sessions import coverage_window


def feature_schema(frame):
    """Give empty history lists concrete element types before opening writers."""
    initial = pa.Table.from_pandas(frame, preserve_index=False).schema
    fields = []
    for field in initial:
        if pa.types.is_list(field.type):
            element = field.type.value_type
            if pa.types.is_null(element):
                element = (
                    pa.float64()
                    if field.name.endswith(("_watch_seconds", "_age_seconds"))
                    else pa.int64()
                )
            field = pa.field(field.name, pa.list_(element))
        fields.append(field)
    return pa.schema(fields)


def daily_snapshots(paths, cache_dir, slate_size, duplicate_policy="error"):
    cache_dir.mkdir(parents=True, exist_ok=True)
    requests, contexts, feedback, sources = [], [], [], []
    for path in paths:
        day = Path(path).stem
        marker = cache_dir / f"{day}.json"
        paths_out = {
            name: cache_dir / f"{day}_{name}.parquet"
            for name in ["requests", "context", "feedback"]
        }
        digest = file_sha256(Path(path))
        cached = json.loads(marker.read_text()) if marker.exists() else None
        if (
            cached
            and cached["source_sha256"] == digest
            and cached["slate_size"] == slate_size
            and cached.get("duplicate_policy", "error") == duplicate_policy
        ):
            if any(file_sha256(paths_out[k]) != cached["cache_sha256"][k] for k in paths_out):
                raise ValueError(f"Corrupt daily snapshot cache: {day}")
            source_meta = cached["source_meta"]
        else:
            candidates, metadata = load_candidates([path], duplicate_policy=duplicate_policy)
            day_requests, day_context = request_snapshots(candidates, slate_size)
            exposure = candidates.loc[
                candidates.realshow == 1,
                ["request_id", "user_id", "video_id", "effective_view", "playing_time"],
            ].copy()
            day_requests.to_parquet(paths_out["requests"], index=False)
            day_context.to_parquet(paths_out["context"], index=False)
            exposure.to_parquet(paths_out["feedback"], index=False)
            source_meta = metadata[0]
            write_json(
                marker,
                {
                    "source_sha256": digest,
                    "slate_size": slate_size,
                    "duplicate_policy": duplicate_policy,
                    "source_meta": source_meta,
                    "cache_sha256": {k: file_sha256(v) for k, v in paths_out.items()},
                },
            )
            del candidates, day_requests, day_context, exposure
        requests.append(pd.read_parquet(paths_out["requests"]))
        feedback.append(pd.read_parquet(paths_out["feedback"]))
        contexts.append(paths_out["context"])
        sources.append(source_meta)
        print(f"Snapshot complete {day}", flush=True)
    return (
        pd.concat(requests, ignore_index=True),
        contexts,
        pd.concat(feedback, ignore_index=True),
        sources,
    )


def prepare_streaming(config, config_dir):
    output = resolve_path(config["output_dir"], config_dir)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Output must be new/empty: {output}")
    candidates = sorted(glob.glob(str(resolve_path(config["candidates_glob"], config_dir))))
    if not candidates:
        raise ValueError("No candidate files")
    dates = [Path(path).stem for path in candidates]
    start, end = coverage_window(dates)
    cache = resolve_path(
        config.get("snapshot_cache_dir", str(output) + "_snapshot_cache"), config_dir
    )
    slate_size = int(config.get("proxy_slate_size", 10))
    requests, context_paths, expected_feedback, source_meta = daily_snapshots(
        candidates, cache, slate_size, config.get("candidate_duplicate_policy", "error")
    )
    if not requests.request_id.is_unique:
        raise ValueError("Request ID occurs across multiple source dates")
    labels, sessions, cuts = build_labels(
        requests,
        start,
        end,
        config.get("session_gap_minutes", 30),
        config.get("split_fractions", [0.7, 0.85]),
        config.get("gammas", [0.95, 0.99]),
    )
    exposure_paths = sorted(glob.glob(str(resolve_path(config["exposures_glob"], config_dir))))
    exposure_paths = [p for p in exposure_paths if Path(p).stem <= max(dates)]
    events, history_meta = load_exposure_history(
        exposure_paths,
        set(requests.user_id),
        end,
        duplicate_policy=config.get("history_duplicate_policy", "error"),
        window_start_ms=start,
    )
    reconciled = reconcile_feedback(expected_feedback.assign(realshow=1), events, start, end)
    by_user = {user: group for user, group in events.groupby("user_id")}
    output.mkdir(parents=True, exist_ok=True)
    labels.to_parquet(output / "labels_all.parquet", index=False)
    labels.to_csv(output / "labels_preview.csv", index=False, encoding="utf-8-sig")
    sessions.to_csv(output / "sessions.csv", index=False, encoding="utf-8-sig")
    splits = ["train", "validation", "test"]
    expected_keys = {}
    seen = {name: set() for name in ["all", *splits]}
    counts = {name: 0 for name in ["all", *splits]}
    for split in splits:
        selected = labels[labels.usable_for_model & (labels.split == split)]
        selected.to_parquet(output / f"{split}_labels.parquet", index=False)
        expected_keys[split] = set(selected.request_id)
    schema, writers = None, {}
    chunk_size = int(config.get("feature_chunk_size", 256))
    if chunk_size < 1:
        raise ValueError("Positive feature chunk size required")
    history = config.get("history", {})
    try:
        for context_path in context_paths:
            context = pd.read_parquet(context_path)
            for offset in range(0, len(context), chunk_size):
                features = enrich_context(
                    context.iloc[offset : offset + chunk_size],
                    labels,
                    events,
                    history.get("lag_minutes", 30),
                    history.get("max_time_groups", 20),
                    by_user=by_user,
                )
                if schema is None:
                    schema = feature_schema(features)
                    writers = {
                        name: pq.ParquetWriter(
                            output
                            / (
                                "features_all.parquet"
                                if name == "all"
                                else f"{name}_features.parquet"
                            ),
                            schema,
                        )
                        for name in ["all", *splits]
                    }
                for name in ["all", *splits]:
                    rows = (
                        features
                        if name == "all"
                        else features[features.usable_for_model & (features.split == name)]
                    )
                    keys = set(rows.request_id)
                    if len(keys) != len(rows) or seen[name] & keys:
                        raise ValueError("Duplicate feature keys")
                    seen[name].update(keys)
                    counts[name] += len(rows)
                    if len(rows):
                        writers[name].write_table(
                            pa.Table.from_pandas(rows, schema=schema, preserve_index=False)
                        )
            print(
                f"Features complete {context_path.name}, requests written {counts['all']}",
                flush=True,
            )
    finally:
        for writer in writers.values():
            writer.close()
    if seen["all"] != set(labels.request_id) or any(seen[s] != expected_keys[s] for s in splits):
        raise AssertionError("Streaming feature/label keys differ")
    manifest = {
        "schema_version": 1,
        "processing_mode": "daily_snapshots_chunked_features",
        "config": config,
        "candidate_sources": source_meta,
        "exposure_sources": history_meta,
        "window_start_ms": start,
        "window_end_exclusive_ms": end,
        "split_cuts_ms": cuts,
        "timezone": "Asia/Shanghai",
        "requests": len(labels),
        "users": int(labels.user_id.nunique()),
        "sessions": len(sessions),
        "complete_labels": int(labels.label_complete.sum()),
        "usable_rows": int(labels.usable_for_model.sum()),
        "reconciled_exposure_rows": reconciled,
        "split_rows": {s: counts[s] for s in splits},
        "feature_columns": schema.names,
        "caveats": [
            "Observed logging-policy returns, not counterfactual policy values.",
            "Source date/user completeness must be supported by the extraction receipt.",
            "History uses configured lag; within-request order and proxy display order remain approximate.",
            "Time holdout must remain unseen during model selection.",
        ],
    }
    write_json(output / "manifest.json", manifest)
    return manifest


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    config, base = load_config(args.config)
    result = prepare_streaming(config, base)
    print({key: result[key] for key in ["requests", "users", "sessions", "split_rows"]}, flush=True)


if __name__ == "__main__":
    main()
