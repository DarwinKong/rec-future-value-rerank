"""Small synthetic request fixtures for policy interface tests (not research data)."""

import pandas as pd
import pytest

TARGET = "target_future_effective_gamma_0p99"


@pytest.fixture
def policy_frame_factory():
    def make(split="train", offset=0):
        from rec_future_value.data.dataset import ITEM_PREFIXES
        from rec_future_value.data.preprocess import BEHAVIOR

        rows = []
        for i in range(4):
            row = {
                "request_id": offset + i + 1,
                "user_id": offset + i // 2,
                "session_id": f"{split}_{i // 2}",
                "split": split,
                "usable_for_model": True,
                "request_timestamp_ms": 1700000000000 + offset * 100000 + i * 60000,
                "step": i % 2 + 1,
                "age_category": 1,
                "gender_category": 2,
                "province_category": 3,
                "hour_sin": 0.0,
                "hour_cos": 1.0,
                "request_dayofweek": 2,
            }
            for prefix in ITEM_PREFIXES:
                ids = (
                    []
                    if prefix.startswith("hist_")
                    else ([30, 10, 20] if prefix == "proxy_rerank_top10" else [20, 30, 10, 40])
                )
                row[prefix + "_video_ids"] = ids
                row[prefix + "_author_id"] = [v * 10 for v in ids]
                row[prefix + "_category_level_one"] = [v // 10 for v in ids]
                row[prefix + "_category_level_two"] = [v // 10 + 1 for v in ids]
                row[prefix + "_upload_type"] = [1 for v in ids]
                row[prefix + "_duration_raw"] = [v * 100 for v in ids]
                if prefix.startswith("hist_"):
                    for field in BEHAVIOR + ["watch_seconds", "age_seconds", "time_group_indices"]:
                        row[prefix + "_" + field] = []
                    row[prefix + "_length"] = 0
                    row[prefix + "_time_group_count"] = 0
            row[TARGET] = [2.0, 0.0, 4.0, 0.0][i]
            rows.append(row)
        return pd.DataFrame(rows)

    return make


@pytest.fixture
def policy_frame(policy_frame_factory):
    return policy_frame_factory()


@pytest.fixture
def policy_setup(policy_frame):
    torch = pytest.importorskip("torch")
    from rec_future_value.data.dataset import FeatureTokenizer
    from rec_future_value.policy.data import PolicyDataset
    from rec_future_value.policy.models import SlatePolicy

    torch.set_num_threads(1)
    torch.manual_seed(7)
    tokenizer = FeatureTokenizer.fit(policy_frame)
    dataset = PolicyDataset(policy_frame, tokenizer, TARGET, context_requests=3, slate_size=3)
    model = SlatePolicy(
        tokenizer.state, embedding_dim=4, hidden_dim=8, heads=2, context_requests=3, slate_size=3
    )
    return tokenizer, dataset, model


@pytest.fixture
def value_scorer(policy_setup):
    from rec_future_value.models.future_value import FutureValueModel
    from rec_future_value.policy.scorer import FrozenFutureValueScorer

    tokenizer, _, _ = policy_setup
    model = FutureValueModel(
        tokenizer.state,
        hidden_dim=8,
        embedding_dim=4,
        attention_heads=2,
        slate_size=3,
        dropout=0.0,
        mlp_dims=[12, 8],
        ordinal_thresholds=[0.0, 1.0, 3.0],
        class_representatives=[0.0, 0.5, 2.0, 5.0],
    )
    return FrozenFutureValueScorer(model, tokenizer, {"target": TARGET})
