import pytest

pytest.importorskip("torch")
import torch

from rec_future_value.policy.ppo import fit_ppo, ppo_loss


def test_ppo_ratio_one_gradient_direction_and_clipping():
    logp = torch.tensor([0.0], requires_grad=True)
    loss, metrics = ppo_loss(
        logp,
        torch.tensor([0.0]),
        torch.tensor([1.0]),
        torch.tensor([0.0]),
        torch.tensor([0.0]),
        torch.tensor([0.0]),
        value_coefficient=0,
        entropy_coefficient=0,
    )
    loss.backward()
    assert logp.grad.item() < 0
    assert metrics["approximate_kl"] == 0
    clipped = torch.tensor([0.7], requires_grad=True)
    loss, _ = ppo_loss(
        clipped,
        torch.tensor([0.0]),
        torch.tensor([1.0]),
        torch.tensor([0.0]),
        torch.tensor([0.0]),
        torch.tensor([0.0]),
        value_coefficient=0,
        entropy_coefficient=0,
    )
    loss.backward()
    assert clipped.grad.item() == 0


def test_ppo_counts_whole_slate_reward_once_and_preserves_scorer(policy_setup, value_scorer):
    _, dataset, model = policy_setup
    before = {k: v.clone() for k, v in value_scorer.model.state_dict().items()}
    result = fit_ppo(
        model,
        dataset,
        dataset,
        value_scorer,
        {
            "updates": 2,
            "rollout_size": 3,
            "max_training_queries": 5,
            "optimization_epochs": 1,
            "validate_every": 1,
        },
        seed=7,
    )
    assert result["training_scorer_queries"] == 5  # not 5 * slate_size
    assert all(torch.equal(before[k], v) for k, v in value_scorer.model.state_dict().items())
    assert all(p.grad is None for p in value_scorer.model.parameters())
    assert len(result["history"]) == 2
