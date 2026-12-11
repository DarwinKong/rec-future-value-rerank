"""PyTorch adapter. Fit vocabularies and numeric statistics on training features only."""
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
from .features import tabular_features
from .preprocess import BEHAVIOR
from .ordinal_targets import ordinal_classes

ITEM_NAMES = ["video_ids", "author_id", "category_level_one", "category_level_two", "upload_type"]
HISTORY_KINDS = ["exposed", "effective", "interaction"]
ITEM_PREFIXES = ["stage_candidate", "proxy_rerank_top10"] + ["hist_" + k for k in HISTORY_KINDS]


class FeatureTokenizer:
    def __init__(self, state):
        self.state = state

    @classmethod
    def fit(cls, frame, include_user_ids=False, mask_item_ids=False):
        profiles = ["age_category", "gender_category", "province_category"]
        if include_user_ids:
            profiles += ["user_id", "device_id"]
        vocab = {}
        for name in ITEM_NAMES:
            if mask_item_ids and name in ITEM_NAMES[:2]:
                vocab[name] = {}
                continue
            values = set()
            for prefix in ITEM_PREFIXES:
                for array in frame[prefix + "_" + name]:
                    values.update(str(v) for v in array)
            vocab[name] = {value: i + 2 for i, value in enumerate(sorted(values))}
        for name in profiles:
            vocab[name] = {value: i + 2 for i, value in enumerate(sorted(set(frame[name].astype(str))))}
        table = tabular_features(frame).select_dtypes(include="number")
        return cls(dict(vocab=vocab, profiles=profiles, numeric=list(table.columns),
            mean=table.mean().tolist(), std=table.std(ddof=0).replace(0, 1).tolist()))

    def item_ids(self, record, prefix):
        n = len(record[prefix + "_video_ids"])
        columns = [[self.state["vocab"][name].get(str(v), 1)
                    for v in record[prefix + "_" + name]] for name in ITEM_NAMES]
        return np.array(columns, dtype=np.int64).T.reshape(n, len(ITEM_NAMES))

    def encode_frame(self, frame):
        numeric = tabular_features(frame)[self.state["numeric"]].to_numpy(float)
        numeric = (numeric - np.asarray(self.state["mean"])) / np.asarray(self.state["std"])
        if not np.isfinite(numeric).all():
            raise ValueError("Nonfinite numeric inputs")
        encoded = []
        for i, r in enumerate(frame.to_dict("records")):
            row = dict(numeric=numeric[i].astype(np.float32), profile=np.array([
                self.state["vocab"][name].get(str(r[name]), 1) for name in self.state["profiles"]],
                dtype=np.int64))
            for prefix in ITEM_PREFIXES:
                row[prefix + "_ids"] = self.item_ids(r, prefix)
                duration = np.asarray(r[prefix + "_duration_raw"], dtype=float)
                row[prefix + "_duration"] = (np.log1p(np.maximum(duration, 0)) / 10).astype(np.float32)
                if prefix.startswith("hist_"):
                    row[prefix + "_groups"] = np.asarray(r[prefix + "_time_group_indices"], dtype=np.int64)
                    extra = [np.asarray(r[prefix + "_" + name], float) for name in BEHAVIOR]
                    extra += [np.log1p(r[prefix + "_watch_seconds"]) / 10,
                              np.log1p(r[prefix + "_age_seconds"]) / 10]
                    row[prefix + "_behavior"] = np.asarray(extra, dtype=np.float32).T.reshape(-1, 8)
            encoded.append(row)
        return encoded


class RequestDataset(Dataset):
    def __init__(self, frame, tokenizer, target, ordinal_thresholds=None, track_sessions=False):
        self.records = tokenizer.encode_frame(frame)
        self.targets = frame[target].to_numpy(dtype=np.float32)
        self.sessions = pd.factorize(frame["session_id"])[0] if track_sessions else None
        # Bin assignment uses original float64 labels before batching/downcasting.
        self.classes = (ordinal_classes(frame[target].to_numpy(float), ordinal_thresholds)
                        if ordinal_thresholds is not None else np.full(len(frame), -1))

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        sample = (self.records[index], self.targets[index], self.classes[index])
        return sample if self.sessions is None else (*sample, self.sessions[index])


def collate_requests(samples):
    records, targets, classes, *sessions = zip(*samples, strict=True)
    batch = {name: torch.from_numpy(np.stack([r[name] for r in records]))
             for name in ["numeric", "profile"]}
    for prefix in ITEM_PREFIXES:
        lengths = [len(r[prefix + "_ids"]) for r in records]
        width = max(1, max(lengths))
        ids = np.zeros((len(records), width, len(ITEM_NAMES)), dtype=np.int64)
        duration = np.zeros((len(records), width), dtype=np.float32)
        mask = np.zeros((len(records), width), dtype=bool)
        groups = np.zeros((len(records), width), dtype=np.int64)
        behavior = np.zeros((len(records), width, 8), dtype=np.float32)
        for i, (r, n) in enumerate(zip(records, lengths)):
            ids[i, :n] = r[prefix + "_ids"]
            duration[i, :n] = r[prefix + "_duration"]
            mask[i, :n] = True
            if prefix.startswith("hist_"):
                groups[i, :n] = r[prefix + "_groups"]
                behavior[i, :n] = r[prefix + "_behavior"]
        batch[prefix] = dict(ids=torch.from_numpy(ids), duration=torch.from_numpy(duration),
                            mask=torch.from_numpy(mask))
        if prefix.startswith("hist_"):
            batch[prefix].update(groups=torch.from_numpy(groups), behavior=torch.from_numpy(behavior))
    batch["target"] = torch.tensor(np.asarray(targets), dtype=torch.float32)
    batch["ordinal_class"] = torch.tensor(np.asarray(classes), dtype=torch.long)
    if sessions:
        batch["session_index"] = torch.tensor(sessions[0], dtype=torch.long)
    return batch


def to_device(batch, device):
    return {name: to_device(value, device) if isinstance(value, dict) else value.to(device)
            for name, value in batch.items()}
