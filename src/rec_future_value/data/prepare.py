import argparse
import glob
from pathlib import Path
from ..config import load_config, resolve_path, write_json
from .preprocess import load_candidates, request_snapshots, load_exposure_history, reconcile_feedback
from .sessions import coverage_window
from .labels import build_labels
from .features import enrich_context


def prepare(config, config_dir):
    output = resolve_path(config["output_dir"], config_dir)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Output must be new/empty to preserve experiment versions: {output}")
    candidate_paths = sorted(glob.glob(str(resolve_path(config["candidates_glob"], config_dir))))
    candidates, source_meta = load_candidates(candidate_paths)
    start, end = coverage_window(candidates.source_date.unique())
    slate_size = int(config.get("proxy_slate_size", 10))
    requests, context = request_snapshots(candidates, slate_size)
    labels, sessions, cuts = build_labels(requests, start, end,
        config.get("session_gap_minutes", 30), config.get("split_fractions", [.7, .85]),
        config.get("gammas", [.95, .99]))
    paths = sorted(glob.glob(str(resolve_path(config["exposures_glob"], config_dir))))
    # Daily file names are ISO dates. No files after the candidate window are needed.
    paths = [p for p in paths if Path(p).stem <= max(candidates.source_date)]
    events, history_meta = load_exposure_history(paths, set(requests.user_id), end)
    reconciled = reconcile_feedback(candidates, events, start, end)
    history = config.get("history", {})
    features = enrich_context(context, labels, events, history.get("lag_minutes", 30),
                              history.get("max_time_groups", 20))
    output.mkdir(parents=True, exist_ok=True)
    labels.to_parquet(output / "labels_all.parquet", index=False)
    features.to_parquet(output / "features_all.parquet", index=False)
    labels.to_csv(output / "labels_preview.csv", index=False, encoding="utf-8-sig")
    sessions.to_csv(output / "sessions.csv", index=False, encoding="utf-8-sig")
    for split in ["train", "validation", "test"]:
        selected = labels[labels.usable_for_model & (labels.split == split)]
        f = features[features.request_id.isin(selected.request_id)]
        if set(f.request_id) != set(selected.request_id):
            raise AssertionError("Feature/label keys do not align")
        selected.to_parquet(output / f"{split}_labels.parquet", index=False)
        f.to_parquet(output / f"{split}_features.parquet", index=False)
    manifest = dict(schema_version=1, config=config, candidate_sources=source_meta,
        exposure_sources=history_meta, window_start_ms=start, window_end_exclusive_ms=end,
        split_cuts_ms=cuts, timezone="Asia/Shanghai", requests=len(labels),
        users=int(labels.user_id.nunique()), sessions=len(sessions),
        complete_labels=int(labels.label_complete.sum()),
        usable_rows=int(labels.usable_for_model.sum()), reconciled_exposure_rows=reconciled,
        split_rows=labels[labels.usable_for_model].split.value_counts().to_dict(),
        feature_columns=list(features.columns),
        caveats=["Observed logging-policy returns; not counterfactual policy evaluation.",
                 "Complete source dates are an input assumption, not provable from file contents.",
                 "History feedback availability uses a configurable lag assumption.",
                 "Within-time-group event order is unknown; stage slate is only a proxy.",
                 "History evaluation rolls forward; vocab/scalers must fit train only.",
                 "duration_raw units are unconverted; playing_time is converted ms to seconds."])
    write_json(output / "manifest.json", manifest)
    return manifest


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/data.yaml")
    args = parser.parse_args()
    config, base = load_config(args.config)
    manifest = prepare(config, base)
    print({key: manifest[key] for key in ["requests", "users", "sessions", "split_rows"]})


if __name__ == "__main__":
    main()
