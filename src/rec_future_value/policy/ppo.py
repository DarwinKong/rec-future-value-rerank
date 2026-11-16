"""Single-request PPO: a whole permutation is one action and earns F exactly once."""

from copy import deepcopy

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from .data import collate_policy, raw_slates, to_device


def ppo_loss(
    new_logp,
    old_logp,
    advantages,
    values,
    rewards,
    entropy,
    clip_epsilon=0.2,
    value_coefficient=0.5,
    entropy_coefficient=0.01,
):
    if not 0 < clip_epsilon < 1:
        raise ValueError("PPO clip epsilon must lie in (0,1)")
    log_ratio = new_logp - old_logp.detach()
    ratio = log_ratio.exp()
    advantage = advantages.detach()
    actor = -torch.minimum(
        ratio * advantage, ratio.clamp(1 - clip_epsilon, 1 + clip_epsilon) * advantage
    ).mean()
    critic = (values - rewards.detach()).square().mean()
    loss = actor + value_coefficient * critic - entropy_coefficient * entropy.mean()
    if not torch.isfinite(loss):
        raise ValueError("Nonfinite PPO loss")
    metrics = {
        "actor_loss": float(actor.detach()),
        "critic_loss": float(critic.detach()),
        "entropy": float(entropy.detach().mean()),
        "approximate_kl": float(((ratio - 1) - log_ratio).detach().mean()),
        "clip_fraction": float(((ratio - 1).abs() > clip_epsilon).float().mean().detach()),
    }
    return loss, metrics


def fit_ppo(model, train, validation, scorer, config, device="cpu", seed=42):
    from .evaluate import generate_and_score

    updates = int(config.get("updates", 50))
    rollout_size = int(config.get("rollout_size", 32))
    optimization_epochs = int(config.get("optimization_epochs", 4))
    max_queries = int(config.get("max_training_queries", updates * rollout_size))
    validate_every = int(config.get("validate_every", 5))
    target_kl = float(config.get("target_kl", 0.03))
    if (
        min(updates, rollout_size, optimization_epochs, max_queries, validate_every) < 1
        or target_kl <= 0
    ):
        raise ValueError("PPO budgets and target KL must be positive")
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(config.get("learning_rate", 0.0003)))
    rng = np.random.default_rng(seed)
    action_rng = torch.Generator(device=device).manual_seed(seed)
    history, training_queries, validation_queries = [], 0, 0
    # The unmodified BC initialization is a candidate checkpoint too.
    _, initial = generate_and_score(model, validation, scorer, device=device)
    validation_queries += 2 * len(validation)
    best, best_state, best_update = (
        initial["mean_generated_proxy_score"],
        deepcopy(model.state_dict()),
        0,
    )
    for update in range(1, updates + 1):
        n = min(rollout_size, max_queries - training_queries)
        if n < 1:
            break
        indices = rng.integers(len(train), size=n).tolist()
        batch = next(
            iter(DataLoader(Subset(train, indices), batch_size=n, collate_fn=collate_policy))
        )
        inputs = to_device(batch["inputs"], device)
        model.eval()
        with torch.no_grad():
            rollout = model.generate(inputs, generator=action_rng)
            old_logp = rollout["sequence_logp"].detach()
            old_value = model.value(inputs).detach()
        features = train.frame.iloc[batch["row_indices"]]
        rewards = scorer.score(features, raw_slates(batch, rollout["actions"])).to(device).detach()
        training_queries += n
        advantage = rewards - old_value
        if config.get("normalize_advantage", True) and n > 1:
            advantage = (advantage - advantage.mean()) / advantage.std(unbiased=False).clamp_min(
                1e-8
            )
        metrics = {}
        for _ in range(optimization_epochs):
            # eval() does not disable gradients; it preserves rollout probability semantics.
            result = model.evaluate_actions(inputs, rollout["actions"])
            loss, metrics = ppo_loss(
                result["sequence_logp"],
                old_logp,
                advantage,
                model.value(inputs),
                rewards,
                result["entropy"],
                clip_epsilon=float(config.get("clip_epsilon", 0.2)),
                value_coefficient=float(config.get("value_coefficient", 0.5)),
                entropy_coefficient=float(config.get("entropy_coefficient", 0.01)),
            )
            if metrics["approximate_kl"] > target_kl:
                break
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        entry = dict(
            update=update,
            training_queries=training_queries,
            mean_training_proxy_reward=float(rewards.mean()),
            **metrics,
        )
        if update % validate_every == 0 or update == updates or training_queries == max_queries:
            _, scores = generate_and_score(model, validation, scorer, device=device)
            validation_queries += 2 * len(validation)
            entry["validation"] = scores
            if scores["mean_generated_proxy_score"] > best:
                best, best_state, best_update = (
                    scores["mean_generated_proxy_score"],
                    deepcopy(model.state_dict()),
                    update,
                )
        history.append(entry)
    model.load_state_dict(best_state)
    return {
        "history": history,
        "best_update": best_update,
        "validation_proxy_score": best,
        "training_scorer_queries": training_queries,
        "validation_scorer_queries": validation_queries,
        "selection_metric": "validation frozen-scorer proxy value",
        "return_spec": {},
    }
