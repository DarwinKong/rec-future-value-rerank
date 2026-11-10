import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence
from ..data.dataset import ITEM_NAMES


def masked_mean(values, mask):
    weights = mask.unsqueeze(-1).to(values.dtype)
    return (values * weights).sum(1) / weights.sum(1).clamp_min(1)


class ItemEncoder(nn.Module):
    def __init__(self, vocab, embedding_dim, hidden_dim):
        super().__init__()
        self.embeddings = nn.ModuleList([
            nn.Embedding(len(vocab[name]) + 2, embedding_dim, padding_idx=0) for name in ITEM_NAMES])
        self.project = nn.Sequential(nn.Linear(len(ITEM_NAMES) * embedding_dim + 1, hidden_dim),
                                     nn.ReLU())

    def forward(self, items):
        parts = [emb(items["ids"][..., i]) for i, emb in enumerate(self.embeddings)]
        return self.project(torch.cat(parts + [items["duration"].unsqueeze(-1)], dim=-1))


class HistoryEncoder(nn.Module):
    def __init__(self, hidden_dim, sequential):
        super().__init__()
        self.sequential = sequential
        self.behavior = nn.Linear(8, hidden_dim)
        if sequential:
            self.gru = nn.GRU(hidden_dim, hidden_dim, batch_first=True)

    def forward(self, values, history):
        values = values + self.behavior(history["behavior"])
        mask = history["mask"]
        if not self.sequential:
            return masked_mean(values, mask)
        indices = history["groups"]
        n_groups = (indices.masked_fill(~mask, -1).max(1).values + 1).clamp_min(0)
        width = max(1, int(n_groups.max().item()))
        pooled = values.new_zeros(values.size(0), width, values.size(-1))
        counts = values.new_zeros(values.size(0), width, 1)
        expanded = indices.unsqueeze(-1).expand_as(values)
        pooled.scatter_add_(1, expanded, values * mask.unsqueeze(-1))
        counts.scatter_add_(1, indices.unsqueeze(-1), mask.unsqueeze(-1).to(values.dtype))
        pooled = pooled / counts.clamp_min(1)
        packed = pack_padded_sequence(pooled, n_groups.clamp_min(1).cpu(),
                                      batch_first=True, enforce_sorted=False)
        _, hidden = self.gru(packed)
        return hidden[-1] * (n_groups > 0).unsqueeze(-1)
