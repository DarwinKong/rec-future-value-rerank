from pathlib import Path
import numpy as np
import pandas as pd


def load_split(data_dir, split, target):
    root = Path(data_dir)
    x = pd.read_parquet(root / f"{split}_features.parquet")
    y = pd.read_parquet(root / f"{split}_labels.parquet")
    if not target.startswith("target_") or target not in y:
        raise ValueError(f"Invalid or unavailable target: {target}")
    if not x.request_id.is_unique or not y.request_id.is_unique or set(x.request_id) != set(y.request_id):
        raise ValueError("Feature/label keys must match one-to-one")
    if x.empty or not x.usable_for_model.all() or not (x.split == split).all():
        raise ValueError(f"Empty/ineligible {split} partition")
    frame = x.merge(y[["request_id", target]], on="request_id", validate="one_to_one")
    if not np.isfinite(frame[target].to_numpy(float)).all():
        raise ValueError("Training/evaluation targets must be finite")
    return frame


def assert_disjoint_sessions(*frames):
    seen = set()
    for frame in frames:
        current = set(frame.session_id)
        if current & seen:
            raise ValueError("Session overlap across partitions")
        seen |= current
