"""Read paired schema 3 Parquet files without loading a full feature split."""

from pathlib import Path
import json

import numpy as np
import pandas as pd
import pyarrow.parquet as pq


class ShardedSplit:
    def __init__(self, root, manifest, split, target, chunk_rows=1024):
        self.root = Path(root).resolve()
        self.split = split
        self.target = target
        self.chunk_rows = int(chunk_rows)
        if self.chunk_rows < 1 or not target.startswith("target_"):
            raise ValueError("Expected positive chunk size and a target_ column")
        self.pairs = []
        groups = []
        for kind in ("features", "labels"):
            name = f"{split}_{kind}"
            paths = {}
            for relative in manifest["files"][name]:
                path = (self.root / relative).resolve()
                if (not path.is_relative_to(self.root) or path.name != f"{name}.parquet"
                        or path.parent in paths):
                    raise ValueError(f"Invalid shard path: {relative}")
                paths[path.parent] = path
            groups.append(paths)
        features, labels = groups
        if not features or features.keys() != labels.keys():
            raise ValueError(f"Missing feature/label shard pairs for {split}")
        self.pairs = [(features[key], labels[key]) for key in sorted(features)]
        self.rows = int(manifest["written_rows"][f"{split}_features"])
        if self.rows < 1 or self.rows != manifest["written_rows"][f"{split}_labels"]:
            raise ValueError(f"Invalid manifest row counts for {split}")

    def __len__(self):
        return self.rows

    def input_names(self):
        return [str(path.relative_to(self.root)) for pair in self.pairs for path in pair]

    def targets(self):
        values = np.concatenate([
            pq.ParquetFile(label).read(columns=[self.target])[self.target].to_numpy()
            for _, label in self.pairs
        ])
        if len(values) != len(self) or not np.isfinite(values).all():
            raise ValueError(f"Invalid targets for {self.split}")
        return values

    def session_ids(self):
        ids = set()
        rows = 0
        for _, label in self.pairs:
            column = pq.ParquetFile(label).read(columns=["session_id"])["session_id"]
            ids.update(column.unique().to_pylist())
            rows += len(column)
        if rows != len(self) or None in ids:
            raise ValueError(f"Invalid session metadata for {self.split}")
        return ids

    def frames(self, indices=None, columns=None):
        indices = range(len(self.pairs)) if indices is None else indices
        for index in indices:
            features, labels = self.pairs[index]
            metadata = pq.ParquetFile(labels).read(columns=["request_id", self.target]).to_pandas()
            if (metadata.empty or not metadata.request_id.is_unique
                    or not np.isfinite(metadata[self.target].to_numpy(float)).all()):
                raise ValueError(f"Invalid labels in {labels}")
            meta = metadata.set_index("request_id")
            parquet = pq.ParquetFile(features)
            seen = set()
            for batch in parquet.iter_batches(batch_size=self.chunk_rows, columns=columns):
                frame = batch.to_pandas()
                keys = set(frame.request_id)
                if (len(keys) != len(frame) or seen.intersection(keys)
                        or not frame.usable_for_model.all() or not frame.split.eq(self.split).all()):
                    raise ValueError(f"Duplicate or ineligible features in {features}")
                seen.update(keys)
                frame[self.target] = meta.loc[frame.request_id, self.target].to_numpy()
                yield frame
            if len(seen) != len(meta):
                raise ValueError(f"Feature/label coverage differs in {features}")


def read_manifest(root):
    return json.loads((root / "manifest.json").read_text())


def assert_disjoint_shards(*splits):
    seen = set()
    for split in splits:
        session_ids = split.session_ids()
        if seen.intersection(session_ids):
            raise ValueError("Session overlap across partitions")
        seen.update(session_ids)
