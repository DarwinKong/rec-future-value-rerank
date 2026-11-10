import numpy as np
import pandas as pd
from rec_future_value.metrics import regression_metrics
from rec_future_value.data.io import assert_disjoint_sessions
import pytest


def test_macro_metrics_do_not_overweight_long_session():
    metadata = pd.DataFrame(dict(session_id=["a", "a", "a", "b"], user_id=[1, 1, 1, 2]))
    scores = regression_metrics([0, 0, 0, 0], [0, 0, 0, 4], metadata)
    assert scores["mae"] == 1
    assert scores["session_macro_mae"] == 2
    assert scores["user_macro_mae"] == 2
    assert scores["largest_session_fraction"] == .75


def test_nonfinite_predictions_and_session_overlap_rejected():
    with pytest.raises(ValueError):
        regression_metrics([1], [np.nan], pd.DataFrame(dict(session_id=[1], user_id=[1])))
    with pytest.raises(ValueError):
        assert_disjoint_sessions(pd.DataFrame(dict(session_id=[1])),
                                 pd.DataFrame(dict(session_id=[1])))


def test_ordinal_metrics_use_ordered_threshold_targets():
    from rec_future_value.metrics import ordinal_metrics
    scores = ordinal_metrics([0., 3., 9.], [[-8, -9, -10], [9, 8, -8], [10, 9, 8]], [0., 2., 5.])
    assert scores["ordinal_class_mae"] == 0
    assert scores["ordinal_class_accuracy"] == 1
    assert scores["threshold_bce"] < .001
