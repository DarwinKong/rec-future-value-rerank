import numpy as np
import pandas as pd
import pytest
pytest.importorskip("torch")
from rec_future_value.data.dataset import FeatureTokenizer, ITEM_PREFIXES


def minimal_frame(video_id):
    row = dict(age_category=1, gender_category=2, province_category=3,
               hour_sin=0., hour_cos=1., request_dayofweek=0, step=1)
    for prefix in ITEM_PREFIXES:
        row[prefix + "_video_ids"] = [video_id]
        row[prefix + "_author_id"] = [8]
        row[prefix + "_category_level_one"] = [1]
        row[prefix + "_category_level_two"] = [2]
        row[prefix + "_upload_type"] = [1]
        row[prefix + "_duration_raw"] = [100]
        if prefix.startswith("hist_"):
            row[prefix + "_length"] = 1
            row[prefix + "_time_group_count"] = 1
            row[prefix + "_watch_seconds"] = [2.]
            row[prefix + "_age_seconds"] = [2000.]
    return pd.DataFrame([row])


def test_training_vocabulary_does_not_absorb_validation_video():
    tokenizer = FeatureTokenizer.fit(minimal_frame(10))
    assert "999" not in tokenizer.state["vocab"]["video_ids"]
    record = minimal_frame(999).iloc[0].to_dict()
    encoded = tokenizer.item_ids(record, "stage_candidate")
    assert encoded[0, 0] == 1
    assert "999" not in tokenizer.state["vocab"]["video_ids"]
    assert np.isfinite(tokenizer.state["std"]).all()
