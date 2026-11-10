import numpy as np
import pandas as pd
import pytest
from rec_future_value.data.labels import discounted_returns, build_labels
from rec_future_value.data.sessions import coverage_window

M = 60000


def requests(times, rewards=None):
    rewards = rewards if rewards is not None else [1] * len(times)
    return pd.DataFrame(dict(request_id=range(len(times)), user_id=[1] * len(times),
        request_timestamp_ms=[t * M for t in times], reward_effective=rewards,
        reward_watch_seconds=[float(r * 10) for r in rewards]))


def test_discount_convention_and_endpoints():
    f, g = discounted_returns([1, 2, 3], .5)
    np.testing.assert_allclose(f, [3.5, 3, 0])
    np.testing.assert_allclose(g, [2.75, 3.5, 3])
    np.testing.assert_allclose(discounted_returns([1, 2, 3], 1)[0], [5, 3, 0])
    np.testing.assert_allclose(discounted_returns([1, 2, 3], 0)[0], [2, 3, 0])


@pytest.mark.parametrize("gamma", [-.1, 1.01, float("nan")])
def test_invalid_gamma(gamma):
    with pytest.raises(ValueError):
        discounted_returns([1], gamma)


def test_censored_last_row_is_unknown_in_all_targets():
    labels, _, _ = build_labels(requests([110, 115]), 0, 120 * M)
    assert labels.filter(regex="^target_").isna().all().all()
    assert not labels.is_terminal_by_gap.any()


def test_closed_terminal_is_zero_but_zero_current_can_have_future():
    labels, _, _ = build_labels(requests([30, 35], [0, 2]), 0, 120 * M)
    assert labels.target_future_effective.tolist() == [2, 0]
    assert labels.is_terminal_by_gap.tolist() == [False, True]


def test_window_exclusive_exact_quiet_gap_censored():
    labels, _, _ = build_labels(requests([90]), 0, 120 * M)
    assert not labels.label_complete.any()


def test_exact_gap_and_equal_timestamp_ambiguity():
    labels, _, _ = build_labels(requests([30, 60, 91]), 0, 200 * M)
    assert labels.session_id.nunique() == 2
    labels, _, _ = build_labels(requests([30, 30]), 0, 120 * M)
    assert labels.ambiguous_request_time_order.all()
    assert labels.target_future_effective.isna().all()


def test_left_context_and_split_confirmation_excluded():
    labels, _, _ = build_labels(requests([5, 10]), 0, 120 * M)
    assert labels.label_complete.all() and not labels.usable_for_model.any()
    labels, _, _ = build_labels(requests([30, 60]), 0, 120 * M)
    assert labels.label_complete.all() and (labels.split == "purged").all()


def test_noncontiguous_dates_rejected():
    with pytest.raises(ValueError):
        coverage_window(["2024-02-05", "2024-02-07"])
