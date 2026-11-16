"""Policy inputs never contain the current ordered slate or outcome labels."""

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from ..data.dataset import HISTORY_KINDS, ITEM_PREFIXES
from ..data.io import load_split

SLATE = "proxy_rerank_top10"
STATE_PREFIXES = ["stage_candidate"] + ["hist_" + k for k in HISTORY_KINDS]


def load_features(data_dir, split):
    if split not in {"train", "validation", "test"}:
        raise ValueError("Unknown split")
    frame = pd.read_parquet(Path(data_dir) / f"{split}_features.parquet")
    if (
        frame.empty
        or not frame.request_id.is_unique
        or not frame.usable_for_model.all()
        or not (frame.split == split).all()
    ):
        raise ValueError(f"Invalid {split} feature partition")
    if any(name.startswith(("target_", "reward_", "observed_", "diagnostic_")) for name in frame):
        raise ValueError("Outcomes are not policy features")
    return frame


def load_policy_frame(data_dir, split, target=None):
    features = load_features(data_dir, split)
    if target is None:
        return features
    labeled = load_split(data_dir, split, target)
    return features.merge(labeled[["request_id", target]], on="request_id", validate="one_to_one")


def item_record(record, prefix, indices=None):
    out = {"ids": record[prefix + "_ids"], "duration": record[prefix + "_duration"]}
    if prefix.startswith("hist_"):
        out.update(behavior=record[prefix + "_behavior"], groups=record[prefix + "_groups"])
    if indices is not None:
        out = {k: value[indices] for k, value in out.items()}
    return out


def state_record(record):
    return {
        "profile": record["profile"],
        "numeric": record["numeric"],
        **{name: item_record(record, name) for name in STATE_PREFIXES},
    }


def collate_items(records):
    width = max(1, max(len(r["ids"]) for r in records))
    batch = {}
    for key in records[0]:
        example = records[0][key]
        value = np.zeros((len(records), width, *example.shape[1:]), dtype=example.dtype)
        for i, record in enumerate(records):
            value[i, : len(record[key])] = record[key]
        batch[key] = torch.from_numpy(value)
    batch["mask"] = torch.tensor([[j < len(r["ids"]) for j in range(width)] for r in records])
    return batch


def collate_states(records):
    return {
        "profile": torch.from_numpy(np.stack([r["profile"] for r in records])),
        "numeric": torch.from_numpy(np.stack([r["numeric"] for r in records])),
        **{name: collate_items([r[name] for r in records]) for name in STATE_PREFIXES},
    }


def collate_features(records):
    """Label-free equivalent of the value model's feature collation."""
    return {
        "profile": torch.from_numpy(np.stack([r["profile"] for r in records])),
        "numeric": torch.from_numpy(np.stack([r["numeric"] for r in records])),
        **{name: collate_items([item_record(r, name) for r in records]) for name in ITEM_PREFIXES},
    }


def to_device(inputs, device):
    return {
        k: to_device(v, device) if isinstance(v, dict) else v.to(device) for k, v in inputs.items()
    }


class PolicyDataset(Dataset):
    """One request plus a strictly preceding, same-session logged context.

    A target is optional: inference never needs true test returns. Action pointers
    index raw-ID-canonical candidates, not vocabulary IDs (which may all be OOV).
    """

    def __init__(self, frame, tokenizer, target=None, context_requests=4, slate_size=10):
        if context_requests < 1 or slate_size < 2 or frame.empty:
            raise ValueError("Need data, context_requests >= 1 and slate_size >= 2")
        if not frame.request_id.is_unique:
            raise ValueError("Duplicate policy request IDs")
        self.frame = frame.reset_index(drop=True).copy()
        self.records = tokenizer.encode_frame(self.frame)
        self.context_requests = context_requests
        self.slate_size = slate_size
        self.targets = None if target is None else self.frame[target].to_numpy(float)
        if self.targets is not None and (
            not np.isfinite(self.targets).all() or (self.targets < 0).any()
        ):
            raise ValueError("Invalid future-return labels")
        self.orders, self.actions, self.raw_ids = [], [], []
        for row in self.frame.to_dict("records"):
            ids = list(row[SLATE + "_video_ids"])
            if len(ids) != slate_size or len(set(ids)) != slate_size:
                raise ValueError(f"Invalid fixed slate for request {row['request_id']}")
            order = np.argsort(np.asarray(ids), kind="stable")
            self.orders.append(order)
            self.actions.append(np.argsort(order).astype(np.int64))
            self.raw_ids.append([int(ids[j]) for j in order])
        self.past = [[] for _ in range(len(frame))]
        for _, group in self.frame.groupby("session_id", sort=False):
            if group.user_id.nunique() != 1 or group.split.nunique() != 1:
                raise ValueError("Context crosses users or splits")
            group = group.sort_values("step")
            if (
                group.step.duplicated().any()
                or (np.diff(group.request_timestamp_ms.to_numpy()) <= 0).any()
            ):
                raise ValueError("Ambiguous policy request ordering")
            indices = group.index.tolist()
            for pos, idx in enumerate(indices):
                self.past[idx] = indices[max(0, pos - context_requests + 1) : pos]

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        row = self.frame.iloc[index]
        record = self.records[index]
        return {
            "state": state_record(record),
            "candidates": item_record(record, SLATE, self.orders[index]),
            "past": [
                (state_record(self.records[j]), item_record(self.records[j], SLATE))
                for j in self.past[index]
            ],
            "action": self.actions[index],
            "target": None if self.targets is None else float(self.targets[index]),
            "metadata": {
                k: row[k].item() if isinstance(row[k], np.generic) else row[k]
                for k in ["request_id", "user_id", "session_id", "request_timestamp_ms"]
            },
            "candidate_video_ids": self.raw_ids[index],
            "row_index": index,
        }


def collate_policy(samples):
    # One dummy slot keeps the temporal layout uniform even for empty prefixes.
    width = max(1, max(len(s["past"]) for s in samples))
    past_states, past_slates, masks = [], [], []
    for sample in samples:
        state = sample["state"]
        empty = {
            "profile": np.zeros_like(state["profile"]),
            "numeric": np.zeros_like(state["numeric"]),
        }
        for prefix in STATE_PREFIXES:
            empty[prefix] = {k: v[:0].copy() for k, v in state[prefix].items()}
        empty_slate = {k: v[:0].copy() for k, v in sample["candidates"].items()}
        padding = width - len(sample["past"])
        pairs = [(empty, empty_slate)] * padding + sample["past"]
        past_states.extend(pair[0] for pair in pairs)
        past_slates.extend(pair[1] for pair in pairs)
        masks.append([False] * padding + [True] * len(sample["past"]))
    targets = [sample["target"] for sample in samples]
    if any(t is None for t in targets) and not all(t is None for t in targets):
        raise ValueError("Mixed labeled/unlabeled policy batch")
    return {
        "inputs": {
            "state": collate_states([s["state"] for s in samples]),
            "candidates": collate_items([s["candidates"] for s in samples]),
            "past_states": collate_states(past_states),
            "past_slates": collate_items(past_slates),
            "context_mask": torch.tensor(masks, dtype=torch.bool),
        },
        "actions": torch.from_numpy(np.stack([s["action"] for s in samples])),
        "returns": None if targets[0] is None else torch.tensor(targets, dtype=torch.float32),
        "metadata": [s["metadata"] for s in samples],
        "candidate_video_ids": [s["candidate_video_ids"] for s in samples],
        "row_indices": [s["row_index"] for s in samples],
    }


def raw_slates(batch, actions):
    return [
        [ids[j] for j in order]
        for ids, order in zip(
            batch["candidate_video_ids"], actions.detach().cpu().tolist(), strict=True
        )
    ]
