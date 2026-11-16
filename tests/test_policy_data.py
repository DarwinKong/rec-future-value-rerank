import copy

import numpy as np
import pytest

pytest.importorskip("torch")
import torch

from rec_future_value.policy.data import PolicyDataset, collate_policy, raw_slates

TARGET = "target_future_effective_gamma_0p99"


def test_policy_separates_current_action_and_return_from_inputs(policy_setup, policy_frame):
    tokenizer, dataset, _ = policy_setup
    sample = dataset[0]
    assert "proxy_rerank_top10" not in sample["state"]
    assert sample["candidate_video_ids"] == [10, 20, 30]
    assert sample["action"].tolist() == [2, 0, 1]
    altered = policy_frame.copy()
    altered[TARGET] = 10000.0
    other = PolicyDataset(altered, tokenizer, TARGET, slate_size=3, context_requests=3)
    for key in sample["state"]:
        if isinstance(sample["state"][key], dict):
            for field in sample["state"][key]:
                np.testing.assert_array_equal(
                    sample["state"][key][field], other[0]["state"][key][field]
                )
        else:
            np.testing.assert_array_equal(sample["state"][key], other[0]["state"][key])
    batch = collate_policy([dataset[0], dataset[1]])
    assert raw_slates(batch, batch["actions"]) == [[30, 10, 20]] * 2


def test_inference_needs_no_labels_and_oov_does_not_merge_candidates(policy_frame, policy_setup):
    tokenizer, _, _ = policy_setup
    altered = policy_frame.drop(columns=TARGET).copy()
    altered["proxy_rerank_top10_video_ids"] = [[999, 777, 888]] * len(altered)
    dataset = PolicyDataset(altered, tokenizer, slate_size=3)
    assert dataset[0]["candidate_video_ids"] == [777, 888, 999]
    assert (dataset[0]["candidates"]["ids"][:, 0] == 1).all()
    assert collate_policy([dataset[0]])["returns"] is None


def test_context_is_same_session_strictly_past_and_independent_of_row_order(
    policy_frame, policy_setup
):
    tokenizer, dataset, _ = policy_setup
    assert dataset.past == [[], [0], [], [2]]
    shuffled = policy_frame.iloc[[3, 1, 0, 2]].reset_index(drop=True)
    other = PolicyDataset(shuffled, tokenizer, TARGET, slate_size=3)
    for i in range(len(other)):
        for previous in other.past[i]:
            assert shuffled.iloc[previous].session_id == shuffled.iloc[i].session_id
            assert (
                shuffled.iloc[previous].request_timestamp_ms < shuffled.iloc[i].request_timestamp_ms
            )
    broken = policy_frame.copy()
    broken.loc[1, "split"] = "test"
    with pytest.raises(ValueError, match="crosses"):
        PolicyDataset(broken, tokenizer, TARGET, slate_size=3)


def test_reordering_current_log_slate_does_not_change_current_policy_state(
    policy_frame, policy_setup
):
    tokenizer, dataset, _ = policy_setup
    changed = copy.deepcopy(policy_frame.to_dict("records"))
    for key in changed[0]:
        if key.startswith("proxy_rerank_top10_"):
            changed[0][key] = list(reversed(changed[0][key]))
    import pandas as pd

    other = PolicyDataset(pd.DataFrame(changed), tokenizer, TARGET, slate_size=3)
    a, b = dataset[0], other[0]
    np.testing.assert_array_equal(a["state"]["numeric"], b["state"]["numeric"])
    np.testing.assert_array_equal(a["candidates"]["ids"], b["candidates"]["ids"])
    assert a["action"].tolist() != b["action"].tolist()


def test_empty_context_padding_does_not_change_predictions(policy_frame, policy_setup):
    tokenizer, _, model = policy_setup
    frame = policy_frame.copy()
    frame["session_id"] = "one"
    frame["user_id"] = 1
    frame["step"] = [1, 2, 3, 4]
    dataset = PolicyDataset(frame, tokenizer, TARGET, context_requests=3, slate_size=3)
    model.eval()
    with torch.no_grad():
        alone = model.context(collate_policy([dataset[0]])["inputs"])
        mixed = model.context(collate_policy([dataset[0], dataset[3]])["inputs"])
    assert torch.isfinite(mixed).all()
    assert torch.allclose(alone[0], mixed[0], atol=1e-6)
