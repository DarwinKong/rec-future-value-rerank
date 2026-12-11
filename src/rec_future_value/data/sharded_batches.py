"""Deterministic worker partitioning and train-only tokenizer fitting."""

import numpy as np
import pyarrow.parquet as pq
from torch.utils.data import DataLoader, IterableDataset, get_worker_info

from .dataset import FeatureTokenizer, ITEM_NAMES, ITEM_PREFIXES, RequestDataset, collate_requests
from .features import tabular_features


def fit_tokenizer(split, include_user_ids=False, mask_item_ids=False):
    profiles = ["age_category", "gender_category", "province_category"]
    if include_user_ids:
        profiles += ["user_id", "device_id"]
    vocab_values = {name: set() for name in ITEM_NAMES + profiles}
    item_vocab_names = ITEM_NAMES[2:] if mask_item_ids else ITEM_NAMES
    # Read only the columns that the existing tabular feature function and vocab need.
    names = pq.ParquetFile(split.pairs[0][0]).schema_arrow.names
    required = {"request_id", "split", "usable_for_model", "hour_sin", "hour_cos",
                "request_dayofweek", "step", *profiles}
    suffixes = (*ITEM_NAMES, "duration_raw", "length", "time_group_count", "watch_seconds", "age_seconds")
    required.update(f"{prefix}_{suffix}" for prefix in ITEM_PREFIXES for suffix in suffixes)
    columns = [name for name in names if name in required]
    count = 0
    for frame in split.frames(columns=columns):
        for prefix in ITEM_PREFIXES:
            for name in item_vocab_names:
                values = np.concatenate(frame[f"{prefix}_{name}"].to_numpy())
                vocab_values[name].update(map(str, np.unique(values)))
        for name in profiles:
            vocab_values[name].update(frame[name].astype(str).unique())
        table = tabular_features(frame).select_dtypes(include="number")
        values = table.to_numpy(float)
        if not np.isfinite(values).all():
            raise ValueError("Nonfinite numeric training features")
        n = len(values)
        chunk_mean = values.mean(axis=0)
        chunk_m2 = np.square(values - chunk_mean).sum(axis=0)
        if not count:
            mean, m2 = chunk_mean, chunk_m2
            minimum, maximum = values.min(axis=0), values.max(axis=0)
        else:
            minimum = np.minimum(minimum, values.min(axis=0))
            maximum = np.maximum(maximum, values.max(axis=0))
            delta = chunk_mean - mean
            m2 += chunk_m2 + np.square(delta) * (count * n / (count + n))
            mean += delta * (n / (count + n))
        count += n
    if count != len(split):
        raise ValueError("Tokenizer did not see the full training split")
    vocab = {name: {value: i + 2 for i, value in enumerate(sorted(items))}
             for name, items in vocab_values.items()}
    std = np.sqrt(m2 / count)
    constant = minimum == maximum
    mean[constant] = minimum[constant]
    std[constant | (std == 0)] = 1
    return FeatureTokenizer(dict(vocab=vocab, profiles=profiles, numeric=list(table.columns),
                                 mean=mean.tolist(), std=std.tolist()))


def frame_batches(frame, tokenizer, target, thresholds, batch_size, rng=None, track_sessions=False):
    order = np.arange(len(frame)) if rng is None else rng.permutation(len(frame))
    for start in range(0, len(order), batch_size):
        rows = frame.iloc[order[start:start + batch_size]]
        yield collate_requests(RequestDataset(rows, tokenizer, target, thresholds,
                                               track_sessions=track_sessions))


def numpy_batch(batch):
    return {key: numpy_batch(value) if isinstance(value, dict) else value.numpy()
            for key, value in batch.items()}


def keep_batch(batch):
    return batch


class ShardedBatches(IterableDataset):
    def __init__(self, split, tokenizer, thresholds, batch_size, seed, track_sessions=False):
        self.split = split
        self.tokenizer = tokenizer
        self.thresholds = thresholds
        self.batch_size = batch_size
        self.seed = seed
        self.epoch = 0
        self.track_sessions = track_sessions

    def loader(self, **kwargs):
        # Keep worker output as NumPy so local multiprocessing needs no Torch shared memory.
        return DataLoader(self, batch_size=None, collate_fn=keep_batch, **kwargs)

    def __iter__(self):
        worker = get_worker_info()
        worker_id, workers = (worker.id, worker.num_workers) if worker else (0, 1)
        rng = np.random.default_rng([self.seed, self.epoch])
        indices = rng.permutation(len(self.split.pairs))[worker_id::workers]
        rng = np.random.default_rng([self.seed, self.epoch, worker_id])
        for frame in self.split.frames(indices):
            for batch in frame_batches(frame, self.tokenizer, self.split.target, self.thresholds,
                                       self.batch_size, rng, self.track_sessions):
                yield numpy_batch(batch) if worker else batch
