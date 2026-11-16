import importlib.util
import threading
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pyarrow as pa
import pytest

from rec_future_value.data.prepare_streaming import feature_schema
from rec_future_value.data.preprocess import load_candidates


def duplicate_input(tmp_path, changed=None):
    row = {
        "request_id": 1,
        "video_id": 7,
        "user_id": 100,
        "request_timestamp": 1707062400000,
        "realshow": 0,
        "effective_view": 0,
        "playing_time": 0,
        "rerank_pos": 0,
        "rerank_index": 0,
        "duration": 0,
    }
    other = dict(row)
    if changed:
        other.update(changed)
    path = tmp_path / "2024-02-05.feather"
    pd.DataFrame([row, other]).to_feather(path)
    return path


def test_identical_unused_duplicates_require_explicit_policy_and_are_audited(tmp_path):
    path = duplicate_input(tmp_path)
    with pytest.raises(ValueError, match="Duplicate request/video"):
        load_candidates([path])
    frame, metadata = load_candidates([path], duplicate_policy="collapse_identical_unused")
    assert len(frame) == 1
    assert metadata[0]["rows"] == 2
    assert metadata[0]["collapsed_identical_unused_rows"] == 1
    assert len(pd.read_feather(path)) == 2  # Source file is preserved.


@pytest.mark.parametrize(
    "changed", [{"duration": 1}, {"realshow": 1}, {"rerank_index": 1}, {"rerank_pos": 1}]
)
def test_duplicate_policy_rejects_conflicts_and_model_relevant_rows(tmp_path, changed):
    path = duplicate_input(tmp_path, changed)
    with pytest.raises(ValueError, match="Conflicting or model/feedback-relevant"):
        load_candidates([path], duplicate_policy="collapse_identical_unused")
    if any(name in changed for name in ["realshow", "rerank_index", "rerank_pos"]):
        frame = pd.read_feather(path)
        frame.iloc[0] = frame.iloc[1]
        frame.to_feather(path)
        with pytest.raises(ValueError, match="Conflicting or model/feedback-relevant"):
            load_candidates([path], duplicate_policy="collapse_identical_unused")


def extraction_module():
    path = Path(__file__).resolve().parents[1] / "scripts/download_recflow_cohort.py"
    spec = importlib.util.spec_from_file_location("cohort_extractor_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_streaming_schema_can_accept_nonempty_histories_after_empty_first_chunk():
    empty = pd.DataFrame(
        {
            "hist_exposed_video_ids": [[]],
            "hist_exposed_age_seconds": [[]],
            "hist_exposed_watch_seconds": [[]],
            "request_id": [1],
        }
    )
    schema = feature_schema(empty)
    populated = pd.DataFrame(
        {
            "hist_exposed_video_ids": [[12]],
            "hist_exposed_age_seconds": [[1.5]],
            "hist_exposed_watch_seconds": [[2.25]],
            "request_id": [2],
        }
    )
    table = pa.Table.from_pandas(populated, schema=schema, preserve_index=False)
    assert table["hist_exposed_age_seconds"].to_pylist() == [[1.5]]
    assert table["hist_exposed_video_ids"].to_pylist() == [[12]]


@pytest.mark.parametrize(
    ("status", "content_range", "payload"),
    [
        (200, "bytes 0-3/10", b"abcd"),
        (206, "bytes 1-4/10", b"abcd"),
        (206, "bytes 0-3/10", b"abc"),
        (206, "bytes 0-3/10", b"abcde"),
    ],
)
def test_extraction_rejects_unverified_http_ranges(monkeypatch, status, content_range, payload):
    module = extraction_module()
    source = module.Source.__new__(module.Source)
    source.size, source.direct_url = 10, None
    source.counter_lock = threading.Lock()
    source.counters = {"network_bytes": 0, "http_requests": 0}

    class Response:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self, count):
            return payload

        def geturl(self):
            return "https://cdn.example.invalid/file"

    response = Response()
    response.status, response.headers = status, {"Content-Range": content_range}
    monkeypatch.setattr(module.urllib.request, "urlopen", lambda *a, **k: response)
    with pytest.raises(ValueError):
        source._fetch("https://example.invalid/file", 0, 3)
    assert source.counters["network_bytes"] == 0


def test_extraction_stop_file_prevents_new_network_requests(tmp_path):
    module = extraction_module()
    source = module.Source.__new__(module.Source)
    source.size, source.stop_file = 10, tmp_path / "stop"
    source.stop_file.touch()
    with pytest.raises(InterruptedError):
        source.get(0, 3)


def test_remote_arrow_reader_seeks_and_reuses_cached_bytes():
    module = extraction_module()
    payload = bytes(range(100))
    requests = []

    def get(a, b):
        requests.append((a, b))
        return payload[a : b + 1]

    source = SimpleNamespace(size=100, footer_start=84, footer=payload[84:], get=get)
    reader = module.Remote(source)
    assert reader.read(4) == payload[:4]
    reader.seek(20)
    assert reader.read(4) == payload[20:24]
    assert len(requests) == 1
    reader.seek(-4, 2)
    assert reader.read(4) == payload[-4:]
    assert len(requests) == 1
