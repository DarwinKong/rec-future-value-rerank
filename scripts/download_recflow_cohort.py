"""Resume-safe fixed-user extraction from a pinned public Arrow/Feather release.

Every source record batch is scanned for user membership. Selected batches are
fetched and filtered locally; downloaded source byte ranges are validated, but
this does not claim a SHA256 verification of source files not fully downloaded.
"""

import argparse
import concurrent.futures as cf
import hashlib
import io
import json
import os
import threading
import time
import urllib.error
import urllib.request
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pyarrow as pa
from pyarrow import feather, ipc


def atomic_json(path, value):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2))
    temp.replace(path)


def sha256(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


class Source:
    def __init__(self, repository, revision, entry, cache, counters, counter_lock, stop_file=None):
        self.repository, self.revision, self.entry = repository, revision, entry
        self.size = entry["size"]
        self.url = (
            f"https://huggingface.co/datasets/{repository}/resolve/{revision}/{entry['path']}"
        )
        self.counters, self.counter_lock = counters, counter_lock
        self.stop_file = stop_file
        self.direct_url = None
        self.resolve_lock = threading.Lock()
        self.footer_start = max(0, self.size - 65536)
        footer_path = cache / "footer.bin"
        if footer_path.exists():
            self.footer = footer_path.read_bytes()
        else:
            self.footer = self.get(self.footer_start, self.size - 1)
            footer_path.write_bytes(self.footer)
        if len(self.footer) != self.size - self.footer_start or self.footer[-6:] != b"ARROW1":
            raise ValueError("Invalid cached Arrow footer")

    def get(self, start, end):
        if not 0 <= start <= end < self.size:
            raise ValueError("Invalid source byte interval")
        for attempt in range(6):
            if self.stop_file is not None and self.stop_file.exists():
                raise InterruptedError("Extraction stop requested")
            try:
                if self.direct_url is None:
                    with self.resolve_lock:
                        if self.direct_url is None:
                            return self._fetch(
                                self.url + f"?cohort_v2_range={start}-{end}", start, end
                            )
                return self._fetch(self.direct_url, start, end)
            except Exception as error:
                if isinstance(error, urllib.error.HTTPError) and error.code in (401, 403):
                    self.direct_url = None
                if attempt == 5:
                    raise RuntimeError(
                        f"Range failed {self.entry['path']} {start}:{end}"
                    ) from error
                time.sleep(min(2**attempt, 12))

    def _fetch(self, url, start, end):
        request = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end}"})
        with urllib.request.urlopen(request, timeout=90) as response:
            expected = f"bytes {start}-{end}/{self.size}"
            if response.status != 206 or response.headers.get("Content-Range") != expected:
                raise ValueError("Server did not honor the exact byte interval")
            data = response.read(end - start + 2)
            resolved = response.geturl()
        if len(data) != end - start + 1:
            raise ValueError("Short or oversized range payload")
        self.direct_url = resolved
        with self.counter_lock:
            self.counters["network_bytes"] += len(data)
            self.counters["http_requests"] += 1
        return data

    def reader(self, fields=None, cache=None):
        raw = Remote(self, cache)
        options = ipc.IpcReadOptions(included_fields=fields) if fields is not None else None
        return raw, ipc.open_file(pa.PythonFile(raw, mode="r"), options=options)


class Remote(io.RawIOBase):
    def __init__(self, source, cache=None):
        super().__init__()
        self.source = source
        self.position = 0
        self.cache = [] if cache is None else cache

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.position

    def seek(self, offset, whence=0):
        if whence not in (0, 1, 2):
            raise ValueError("Invalid seek mode")
        self.position = (
            offset
            if whence == 0
            else self.position + offset
            if whence == 1
            else self.source.size + offset
        )
        if self.position < 0:
            raise ValueError("Negative file position")
        return self.position

    def read(self, count=-1):
        start = self.position
        count = min(self.source.size - start, count if count >= 0 else self.source.size - start)
        if count <= 0:
            return b""
        end = start + count
        if start >= self.source.footer_start:
            value = self.source.footer[
                start - self.source.footer_start : end - self.source.footer_start
            ]
        else:
            value = None
            for a, b, data in self.cache:
                if a <= start and end <= b:
                    value = data[start - a : end - a]
                    break
            if value is None:
                stop = min(self.source.size, max(end, start + 32768))
                data = self.source.get(start, stop - 1)
                self.cache.append((start, stop, data))
                value = data[:count]
        self.position = end
        return value


def extract_day(args, entry, counters, counter_lock, receipt):
    day = Path(entry["path"]).stem
    cache = args.cache_dir / args.revision / f"mod{args.user_mod}" / day
    cache.mkdir(parents=True, exist_ok=True)
    source = Source(
        args.repository, args.revision, entry, cache, counters, counter_lock, args.stop_file
    )
    _, reader = source.reader()
    user_index = reader.schema.get_field_index("user_id")
    if user_index < 0:
        raise ValueError("No user_id field")
    total = reader.num_record_batches
    source_schema = reader.schema
    print(f"{day}: scan all {total} batches, user_id % {args.user_mod} == 0", flush=True)

    def work(i):
        if args.stop_file is not None and args.stop_file.exists():
            raise InterruptedError("Extraction stop requested")
        marker = cache / f"{i:05d}.json"
        shard = cache / f"{i:05d}.feather"
        if marker.exists():
            info = json.loads(marker.read_text())
            if info["batch"] != i or info["user_mod"] != args.user_mod:
                raise ValueError("Cached batch marker differs")
            if info["selected_rows"] and (not shard.exists() or sha256(shard) != info["sha256"]):
                raise ValueError("Cached subset shard corrupt; refusing silent reuse")
            return info
        raw, projected = source.reader([user_index])
        users = projected.get_batch(i).column(0).to_numpy(zero_copy_only=False)
        keep = users % args.user_mod == 0
        count = int(keep.sum())
        info = {
            "batch": i,
            "source_rows": len(users),
            "selected_rows": count,
            "user_mod": args.user_mod,
        }
        if count:
            _, full_reader = source.reader(cache=raw.cache)
            batch = full_reader.get_batch(i)
            if batch.num_rows != len(users):
                raise ValueError("Projected/full Arrow batches disagree")
            selected = pa.Table.from_batches([batch]).filter(pa.array(keep))
            if selected.num_rows != count:
                raise ValueError("Unexpected filtered row count")
            temp = shard.with_suffix(".assembling")
            feather.write_feather(selected, temp)
            temp.replace(shard)
            info["sha256"] = sha256(shard)
        atomic_json(marker, info)
        return info

    infos, last = [], time.monotonic()
    pool = cf.ThreadPoolExecutor(max_workers=args.workers)
    try:
        futures = [pool.submit(work, i) for i in range(total)]
        for future in cf.as_completed(futures):
            infos.append(future.result())
            now = time.monotonic()
            if now - last >= 15 or len(infos) == total:
                with counter_lock:
                    network = counters["network_bytes"]
                status = {
                    "date": day,
                    "status": "scanning",
                    "completed_batches": len(infos),
                    "total_batches": total,
                    "selected_rows": sum(x["selected_rows"] for x in infos),
                    "network_bytes_this_process": network,
                    "updated_unix": time.time(),
                }
                atomic_json(args.status_file, status)
                print(json.dumps(status), flush=True)
                last = now
    finally:
        pool.shutdown(wait=True, cancel_futures=True)
    infos.sort(key=lambda x: x["batch"])
    if [x["batch"] for x in infos] != list(range(total)):
        raise ValueError("Not all source batches were scanned")
    shards = [cache / f"{x['batch']:05d}.feather" for x in infos if x["selected_rows"]]
    tables = [feather.read_table(path) for path in shards]
    table = pa.concat_tables(tables) if tables else pa.Table.from_batches([], schema=source_schema)
    if table.num_rows != sum(x["selected_rows"] for x in infos):
        raise ValueError("Combined row count differs from audited source batches")
    if table.num_rows and not np.all(table["user_id"].to_numpy() % args.user_mod == 0):
        raise ValueError("User cohort violation")
    destination = args.output_dir / f"{day}.feather"
    if destination.exists():
        old = next((x for x in receipt["files"] if x["date"] == day), None)
        if old is None or old["local_sha256"] != sha256(destination):
            raise FileExistsError("Unreceipted or changed day file exists; refusing overwrite")
    else:
        temp = destination.with_suffix(".assembling")
        feather.write_feather(table, temp)
        temp.replace(destination)
    info = {
        "date": day,
        "source_path": entry["path"],
        "source_file_bytes": entry["size"],
        "source_published_sha256": entry["lfs"]["oid"],
        "source_full_file_hash_verified": False,
        "local_file": str(destination.resolve()),
        "local_rows": table.num_rows,
        "local_bytes": destination.stat().st_size,
        "local_sha256": sha256(destination),
        "source_batches": total,
        "source_rows": sum(x["source_rows"] for x in infos),
        "all_source_batches_scanned": True,
        "selection": f"user_id % {args.user_mod} == 0",
    }
    receipt["files"] = [x for x in receipt["files"] if x["date"] != day] + [info]
    receipt["files"].sort(key=lambda x: x["date"])
    atomic_json(args.receipt, receipt)
    print("Saved " + json.dumps(info), flush=True)
    return info


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-manifest", type=Path, required=True)
    parser.add_argument("--repository", default="qi6776/Recflow")
    parser.add_argument("--revision", default="e861dc5ef441f8949807e27995e178f37e7efc20")
    parser.add_argument("--start", default="2024-02-05")
    parser.add_argument("--end", default="2024-02-18")
    parser.add_argument("--user-mod", type=int, default=100)
    parser.add_argument("--workers", type=int, default=32)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--receipt", type=Path, required=True)
    parser.add_argument("--status-file", type=Path, required=True)
    parser.add_argument(
        "--stop-file", type=Path, help="Create this file to pause safely; remove before resuming"
    )
    args = parser.parse_args()
    if args.stop_file is not None and args.stop_file.exists():
        raise InterruptedError("Stop file exists; remove it explicitly to resume")
    if min(args.user_mod, args.workers) < 1:
        raise ValueError("Positive worker count and user modulus required")
    start, end = date.fromisoformat(args.start), date.fromisoformat(args.end)
    if end < start:
        raise ValueError("Invalid date interval")
    manifest = json.loads(args.source_manifest.read_text())
    days = [(start + timedelta(days=i)).isoformat() for i in range((end - start).days + 1)]
    entries = [
        next(x for x in manifest if x["path"] == f"recflow/all_stage/{day}.feather") for day in days
    ]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.cache_dir.mkdir(parents=True, exist_ok=True)
    args.receipt.parent.mkdir(parents=True, exist_ok=True)
    args.status_file.parent.mkdir(parents=True, exist_ok=True)
    descriptor = {
        "repository": args.repository,
        "revision": args.revision,
        "start": args.start,
        "end": args.end,
        "user_mod": args.user_mod,
    }
    receipt = (
        json.loads(args.receipt.read_text())
        if args.receipt.exists()
        else dict(**descriptor, files=[])
    )
    if any(receipt.get(k) != v for k, v in descriptor.items()):
        raise ValueError("Existing receipt belongs to another extraction")
    lock_path = args.receipt.with_suffix(".lock")
    with lock_path.open("x") as handle:
        json.dump(dict(pid=os.getpid(), started_unix=time.time(), **descriptor), handle)
    counters, counter_lock = {"network_bytes": 0, "http_requests": 0}, threading.Lock()
    try:
        for entry in entries:
            day = Path(entry["path"]).stem
            complete = next((x for x in receipt["files"] if x["date"] == day), None)
            destination = args.output_dir / f"{day}.feather"
            if (
                complete
                and destination.exists()
                and sha256(destination) == complete["local_sha256"]
            ):
                print("Already verified " + day, flush=True)
                continue
            extract_day(args, entry, counters, counter_lock, receipt)
        receipt.update(complete=True, completed_dates=days, process_network_stats=counters)
        atomic_json(args.receipt, receipt)
        atomic_json(args.status_file, dict(status="complete", days=len(days), **counters))
        print("Complete: " + json.dumps(counters), flush=True)
    finally:
        lock_path.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
