import numpy as np
import pytest

pytest.importorskip("torch")
import torch

from rec_future_value.data.dataset import RequestDataset, collate_requests
from rec_future_value.policy.scorer import permute_features

TARGET = "target_future_effective_gamma_0p99"


def test_identity_score_matches_value_model_and_needs_no_labels(policy_frame, value_scorer):
    tokenizer = value_scorer.tokenizer
    dataset = RequestDataset(policy_frame, tokenizer, TARGET)
    batch = collate_requests([dataset[i] for i in range(len(dataset))])
    with torch.no_grad():
        expected = value_scorer.model.ordinal.expected_value(value_scorer.model(batch))
    slates = policy_frame.proxy_rerank_top10_video_ids.tolist()
    scored = value_scorer.score(policy_frame.drop(columns=TARGET), slates)
    assert torch.allclose(expected, scored, atol=1e-6)
    assert not scored.requires_grad
    assert all(not p.requires_grad for p in value_scorer.model.parameters())


def test_slate_attributes_move_together_and_original_frame_unchanged(policy_frame):
    changed = permute_features(policy_frame, [[20, 30, 10]] * len(policy_frame))
    assert changed.iloc[0].proxy_rerank_top10_author_id == [200, 300, 100]
    assert changed.iloc[0].proxy_rerank_top10_duration_raw == [2000, 3000, 1000]
    assert policy_frame.iloc[0].proxy_rerank_top10_video_ids == [30, 10, 20]
    np.testing.assert_array_equal(
        changed.iloc[0].stage_candidate_video_ids, policy_frame.iloc[0].stage_candidate_video_ids
    )
    with pytest.raises(ValueError, match="permutations"):
        permute_features(policy_frame, [[20, 30, 999]] * len(policy_frame))
