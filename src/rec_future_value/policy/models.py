"""Shared state/trajectory encoder and permutation pointer policy for BC, DT-F and PPO."""

import torch
from torch import nn
from torch.distributions import Categorical

from ..data.dataset import HISTORY_KINDS
from ..models.encoders import (
    CandidateSetEncoder,
    HistoryPoolingEncoder,
    ItemEncoder,
    OrderedSlateEncoder,
)


class PolicyStateEncoder(nn.Module):
    def __init__(self, tokenizer_state, embedding_dim, hidden_dim, heads):
        super().__init__()
        self.item = ItemEncoder(tokenizer_state["vocab"], embedding_dim, hidden_dim)
        self.candidates = CandidateSetEncoder(hidden_dim, heads, 0.0)
        self.histories = nn.ModuleDict(
            {k: HistoryPoolingEncoder(hidden_dim, "sum") for k in HISTORY_KINDS}
        )
        self.profiles = nn.ModuleList(
            [
                nn.Embedding(len(tokenizer_state["vocab"][k]) + 2, embedding_dim, padding_idx=0)
                for k in tokenizer_state["profiles"]
            ]
        )
        self.numeric = nn.Sequential(
            nn.Linear(len(tokenizer_state["numeric"]), hidden_dim), nn.ReLU()
        )
        width = (2 + len(HISTORY_KINDS)) * hidden_dim + len(self.profiles) * embedding_dim
        self.fusion = nn.Sequential(nn.Linear(width, hidden_dim), nn.ReLU())

    def forward(self, state):
        candidates = state["stage_candidate"]
        values = [self.candidates(self.item(candidates), candidates["mask"])]
        for kind in HISTORY_KINDS:
            history = state["hist_" + kind]
            values.append(self.histories[kind](self.item(history), history))
        values += [emb(state["profile"][:, i]) for i, emb in enumerate(self.profiles)]
        values.append(self.numeric(state["numeric"]))
        return self.fusion(torch.cat(values, -1))


class SlatePolicy(nn.Module):
    """DT-F is current-F-conditioned trajectory imitation, not vanilla G-conditioned DT.

    Past tokens contain past state/action only, never retrospective future returns.
    Dropout is zero so PPO old/new probabilities have identical semantics.
    """

    def __init__(
        self,
        tokenizer_state,
        embedding_dim=16,
        hidden_dim=64,
        heads=2,
        context_requests=4,
        slate_size=10,
        transformer_layers=1,
    ):
        super().__init__()
        if (
            heads < 1
            or hidden_dim < 1
            or hidden_dim % heads
            or context_requests < 1
            or slate_size < 2
            or transformer_layers < 1
        ):
            raise ValueError("Invalid policy architecture")
        self.slate_size, self.context_requests = slate_size, context_requests
        self.state = PolicyStateEncoder(tokenizer_state, embedding_dim, hidden_dim, heads)
        self.slate = OrderedSlateEncoder(hidden_dim, slate_size)
        self.past_fusion = nn.Linear(2 * hidden_dim, hidden_dim)
        self.position = nn.Embedding(context_requests + 1, hidden_dim)
        self.return_embedding = nn.Sequential(nn.Linear(1, hidden_dim), nn.Tanh())
        layer = nn.TransformerEncoderLayer(
            hidden_dim, heads, hidden_dim * 2, dropout=0.0, batch_first=True
        )
        self.temporal = nn.TransformerEncoder(layer, transformer_layers, enable_nested_tensor=False)
        self.bos = nn.Parameter(torch.zeros(hidden_dim))
        self.decoder = nn.GRUCell(hidden_dim, hidden_dim)
        self.key = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.query = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.pointer = nn.Linear(hidden_dim, 1, bias=False)
        self.value_head = nn.Linear(hidden_dim, 1)

    def context(self, inputs, return_condition=None):
        mask = inputs["context_mask"]
        batch, width = mask.shape
        if width > max(1, self.context_requests - 1):
            raise ValueError("Too much temporal context for checkpoint")
        past_state = self.state(inputs["past_states"])
        past_slate = inputs["past_slates"]
        past_action = self.slate(self.state.item(past_slate), past_slate["mask"])
        past = self.past_fusion(torch.cat([past_state, past_action], -1)).reshape(batch, width, -1)
        current = self.state(inputs["state"])
        if return_condition is not None:
            if return_condition.shape != (batch,) or not torch.isfinite(return_condition).all():
                raise ValueError("Return condition must be a finite [batch] tensor")
            current = current + self.return_embedding(return_condition[:, None])
        sequence = torch.cat([past, current[:, None]], 1)
        # Right-aligned positions make a request independent of the other batch lengths.
        positions = torch.arange(
            self.context_requests - width, self.context_requests + 1, device=sequence.device
        )
        sequence = sequence + self.position(positions)[None]
        padding = torch.cat([~mask, torch.zeros(batch, 1, device=mask.device, dtype=torch.bool)], 1)
        # All requests can see past tokens, but no token can attend into the future.
        causal = torch.ones(width + 1, width + 1, device=sequence.device, dtype=torch.bool).triu(1)
        # Padded rows are removed before attention to avoid all-masked query NaNs.
        sequence = sequence.masked_fill(padding[:, :, None], 0.0)
        # Encode each row's valid prefix separately to avoid all-masked query NaNs.
        contexts = []
        for i in range(batch):
            valid = ~padding[i]
            tokens = sequence[i : i + 1, valid]
            n = tokens.size(1)
            contexts.append(self.temporal(tokens, mask=causal[-n:, -n:])[:, -1])
        return torch.cat(contexts, 0)

    def value(self, inputs):
        return self.value_head(self.context(inputs)).squeeze(-1)

    def _decode(self, inputs, actions=None, return_condition=None, mode="sample", generator=None):
        candidates = inputs["candidates"]
        if candidates["mask"].shape[1] != self.slate_size or not candidates["mask"].all():
            raise ValueError("This policy requires complete fixed-size candidate slates")
        batch = candidates["mask"].shape[0]
        if actions is not None:
            if actions.shape != (batch, self.slate_size) or actions.dtype != torch.long:
                raise ValueError("Actions must be long [batch, slate_size]")
            expected = torch.arange(self.slate_size, device=actions.device).expand(batch, -1)
            if not torch.equal(actions.sort(1).values, expected):
                raise ValueError("Actions must be candidate permutations")
        if mode not in {"sample", "greedy"}:
            raise ValueError("Unknown decoding mode")
        keys = self.state.item(candidates)
        projected_keys = self.key(keys)
        hidden = self.context(inputs, return_condition)
        previous = self.bos.expand(batch, -1)
        used = torch.zeros_like(candidates["mask"])
        selected, logps, entropies = [], [], []
        for step in range(self.slate_size):
            hidden = self.decoder(previous, hidden)
            logits = self.pointer(torch.tanh(projected_keys + self.query(hidden)[:, None])).squeeze(
                -1
            )
            distribution = Categorical(logits=logits.masked_fill(used, -torch.inf))
            if actions is not None:
                action = actions[:, step]
            elif mode == "greedy":
                action = distribution.logits.argmax(-1)
            else:
                action = torch.multinomial(distribution.probs, 1, generator=generator).squeeze(1)
            selected.append(action)
            logps.append(distribution.log_prob(action))
            entropies.append(distribution.entropy())
            previous = keys[torch.arange(batch, device=keys.device), action]
            used = used.scatter(1, action[:, None], True)
        logps = torch.stack(logps, 1)
        return {
            "actions": torch.stack(selected, 1),
            "step_logp": logps,
            "sequence_logp": logps.sum(1),
            "entropy": torch.stack(entropies, 1).sum(1),
        }

    def generate(self, inputs, return_condition=None, mode="sample", generator=None):
        return self._decode(
            inputs, return_condition=return_condition, mode=mode, generator=generator
        )

    def evaluate_actions(self, inputs, actions, return_condition=None):
        return self._decode(inputs, actions=actions, return_condition=return_condition)

    def teacher_forced(self, inputs, actions, return_condition=None):
        return self.evaluate_actions(inputs, actions, return_condition)
