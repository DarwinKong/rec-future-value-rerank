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
