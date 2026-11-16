from itertools import permutations

import pytest

pytest.importorskip("torch")
import torch

from rec_future_value.policy.data import collate_policy


def test_pointer_distribution_normalizes_over_complete_permutations(policy_setup):
    _, dataset, model = policy_setup
    actions = torch.tensor(list(permutations(range(3))))
    batch = collate_policy([dataset[0]] * len(actions))
    result = model.evaluate_actions(batch["inputs"], actions)
    assert torch.allclose(result["sequence_logp"].exp().sum(), torch.tensor(1.0), atol=1e-6)
    assert torch.isfinite(result["entropy"]).all()
    with pytest.raises(ValueError, match="permutations"):
        model.evaluate_actions(collate_policy([dataset[0]])["inputs"], torch.tensor([[0, 0, 1]]))


def test_sampling_and_recomputed_logprob_match_and_no_item_repeats(policy_setup):
    _, dataset, model = policy_setup
    model.eval()
    inputs = collate_policy([dataset[0], dataset[1]])["inputs"]
    generated = model.generate(inputs, generator=torch.Generator().manual_seed(1))
    evaluated = model.evaluate_actions(inputs, generated["actions"])
    assert torch.equal(generated["actions"].sort(1).values, torch.arange(3).expand(2, -1))
    assert torch.allclose(generated["sequence_logp"], evaluated["sequence_logp"], atol=1e-6)


def test_teacher_forcing_does_not_read_future_actions_and_dt_condition_has_gradient(policy_setup):
    _, dataset, model = policy_setup
    inputs = collate_policy([dataset[0], dataset[0]])["inputs"]
    actions = torch.tensor([[0, 1, 2], [0, 2, 1]])
    condition = torch.tensor([0.5, 0.5], requires_grad=True)
    result = model.teacher_forced(inputs, actions, condition)
    assert torch.allclose(result["step_logp"][0, :1], result["step_logp"][1, :1])
    (-result["sequence_logp"].mean()).backward()
    assert condition.grad is not None and condition.grad.abs().sum() > 0
    assert model.return_embedding[0].weight.grad.abs().sum() > 0


def test_candidate_permutation_with_remapped_actions_preserves_probability(policy_setup):
    _, dataset, model = policy_setup
    batch = collate_policy([dataset[0]])
    original = model.evaluate_actions(batch["inputs"], batch["actions"])
    perm = torch.tensor([2, 0, 1])
    candidates = batch["inputs"]["candidates"]
    batch["inputs"]["candidates"] = {k: v[:, perm] for k, v in candidates.items()}
    inverse = torch.argsort(perm)
    remapped = inverse[batch["actions"]]
    changed = model.evaluate_actions(batch["inputs"], remapped)
    assert torch.allclose(original["sequence_logp"], changed["sequence_logp"], atol=1e-6)
