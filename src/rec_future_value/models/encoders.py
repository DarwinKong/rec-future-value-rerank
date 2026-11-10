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


class HistoryPoolingEncoder(nn.Module):
    """Independent per-event transform, then masked sum/mean. No within-group order assumed."""
    def __init__(self, hidden_dim, pooling="sum"):
        super().__init__()
        if pooling not in ["sum", "mean"]:
            raise ValueError("History pooling must be sum or mean")
        self.pooling = pooling
        self.event = nn.Sequential(nn.Linear(hidden_dim + 8, hidden_dim), nn.ReLU())

    def forward(self, values, history):
        values = self.event(torch.cat([values, history["behavior"]], dim=-1))
        if self.pooling == "mean":
            return masked_mean(values, history["mask"])
        return (values * history["mask"].unsqueeze(-1)).sum(1)


class CandidateSetEncoder(nn.Module):
    """No positional embeddings: set permutation invariant after masked pooling."""
    def __init__(self, hidden_dim, heads=2, dropout=.2, encoder="attention", pooling="attention"):
        super().__init__()
        if encoder not in ["attention", "mean"] or pooling not in ["attention", "mean"]:
            raise ValueError("Unsupported candidate encoder/pooling")
        self.encoder, self.pooling = encoder, pooling
        if encoder == "attention":
            if heads < 1 or hidden_dim % heads:
                raise ValueError("hidden_dim must be divisible by attention heads")
            self.self_attention = nn.MultiheadAttention(hidden_dim, heads, dropout=dropout,
                                                        batch_first=True)
            self.norm1, self.norm2 = nn.LayerNorm(hidden_dim), nn.LayerNorm(hidden_dim)
            self.dropout = nn.Dropout(dropout)
            self.ffn = nn.Sequential(nn.Linear(hidden_dim, hidden_dim * 2), nn.ReLU(),
                                     nn.Dropout(dropout), nn.Linear(hidden_dim * 2, hidden_dim))
            if pooling == "attention":
                self.query = nn.Parameter(torch.empty(1, 1, hidden_dim))
                nn.init.normal_(self.query, std=.02)
                self.pool_attention = nn.MultiheadAttention(hidden_dim, heads, dropout=dropout,
                                                            batch_first=True)

    def forward(self, values, mask):
        if self.encoder == "mean":
            return masked_mean(values, mask)
        # Avoid all-masked softmax: temporarily permit a zero dummy token for empty sets.
        valid = mask.any(1)
        safe_mask = mask.clone()
        safe_mask[~valid, 0] = True
        values = values.masked_fill(~mask.unsqueeze(-1), 0.)
        attention, _ = self.self_attention(values, values, values,
            key_padding_mask=~safe_mask, need_weights=False)
        values = self.norm1(values + self.dropout(attention))
        values = self.norm2(values + self.dropout(self.ffn(values)))
        if self.pooling == "mean":
            result = masked_mean(values, mask)
        else:
            query = self.query.expand(values.size(0), -1, -1)
            result, _ = self.pool_attention(query, values, values,
                key_padding_mask=~safe_mask, need_weights=False)
            result = result.squeeze(1)
        return result * valid.unsqueeze(-1)


class OrderedSlateEncoder(nn.Module):
    """Fixed slots retain item-position correspondence without assuming true display order."""
    def __init__(self, hidden_dim, slate_size):
        super().__init__()
        if slate_size < 1:
            raise ValueError("slate_size must be positive")
        self.slate_size = slate_size
        self.project = nn.Sequential(nn.Linear(slate_size * hidden_dim, hidden_dim), nn.ReLU())

    def forward(self, values, mask):
        if values.size(1) > self.slate_size:
            raise ValueError("Slate exceeds configured size")
        values = values * mask.unsqueeze(-1)
        values = torch.nn.functional.pad(values, (0, 0, 0, self.slate_size - values.size(1)))
        return self.project(values.flatten(1))
