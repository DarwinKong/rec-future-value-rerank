import pandas as pd
from rec_future_value.data.features import history_features
from rec_future_value.data.preprocess import CONTENT, BEHAVIOR

M = 60000


def events():
    rows = []
    for rid, time, vid, effective, like in [
        (1, 10, 10, 1, 0), (1, 10, 11, 0, 1), (2, 20, 12, 0, 0),
        (3, 30, 13, 1, 1), (4, 60, 14, 1, 1),
    ]:
        row = {name: 0 for name in CONTENT + BEHAVIOR}
        row.update(request_id=rid, request_timestamp=time * M, video_id=vid,
                   effective_view=effective, like=like, playing_time=1000)
        rows.append(row)
    return pd.DataFrame(rows)


def test_history_cutoff_and_behavior_filters():
    r = history_features(events(), 60 * M, 4, lag_minutes=30)
    assert r["hist_exposed_video_ids"] == [10, 11, 12]
    assert r["hist_effective_video_ids"] == [10]
    assert r["hist_interaction_video_ids"] == [11]
    assert r["hist_exposed_watch_seconds"] == [1., 1., 1.]


def test_whole_group_retained_and_empty_history_supported():
    r = history_features(events(), 11 * M, 99, lag_minutes=0, max_groups=1)
    assert r["hist_exposed_video_ids"] == [10, 11]
    assert r["hist_exposed_time_group_indices"] == [0, 0]
    r = history_features(events(), 5 * M, 99, lag_minutes=0)
    assert r["hist_exposed_video_ids"] == []
    assert r["hist_exposed_length"] == 0


def test_current_request_excluded_even_if_source_time_looks_historical():
    r = history_features(events(), 100 * M, 1, lag_minutes=0)
    assert 1 not in r["hist_exposed_request_ids"]
