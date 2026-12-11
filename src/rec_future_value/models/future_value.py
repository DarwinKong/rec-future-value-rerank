import torch
from torch import nn
from torch.nn import functional as F
from .encoders import (ItemEncoder, HistoryEncoder, HistoryPoolingEncoder,
                       CandidateSetEncoder, OrderedSlateEncoder)
from ..data.dataset import HISTORY_KINDS
from .ordinal import OrderedCumulativeHead


class FutureValueModel(nn.Module):
    """DNN: candidate set encoder + independent history pools + ordered slate + ordinal logits."""
    def __init__(self, tokenizer_state, model_type="dnn", embedding_dim=16, hidden_dim=64,
                 dropout=.2, slate_size=10, ordinal_thresholds=None, class_representatives=None,
                 candidate_encoder="attention", candidate_pooling="attention", attention_heads=2,
                 history_pooling="sum", mlp_dims=(128, 64), ordered_slate_mode="relu",
                 mask_item_ids=False, user_lhuc=False, independent_rank_head=False):
        super().__init__()
        if model_type not in ["dnn", "mlp", "gru"]:
            raise ValueError("Expected dnn, mlp or gru")
        if not mlp_dims or any(width < 1 for width in mlp_dims):
            raise ValueError("Fusion MLP needs positive layer widths")
        if ordinal_thresholds is None:
            raise ValueError("Fit ordinal thresholds on training targets before constructing model")
        self.item = ItemEncoder(tokenizer_state["vocab"], embedding_dim, hidden_dim,
                                mask_item_ids=mask_item_ids)
        # Legacy names are retained as explicit comparison architectures.
        if model_type in ["mlp", "gru"]:
            candidate_encoder = "mean"
        self.candidates = CandidateSetEncoder(hidden_dim, attention_heads, dropout,
                                               candidate_encoder, candidate_pooling)
        self.slate = OrderedSlateEncoder(hidden_dim, slate_size, mode=ordered_slate_mode,
                                         heads=attention_heads)
        self.histories = nn.ModuleDict({name:
            HistoryEncoder(hidden_dim, sequential=True) if model_type == "gru" else
            HistoryPoolingEncoder(hidden_dim, "mean" if model_type == "mlp" else history_pooling)
            for name in HISTORY_KINDS})
        self.profiles = nn.ModuleList([nn.Embedding(len(tokenizer_state["vocab"][name]) + 2,
            embedding_dim, padding_idx=0) for name in tokenizer_state["profiles"]])
        self.numeric = nn.Sequential(nn.Linear(len(tokenizer_state["numeric"]), hidden_dim), nn.ReLU())
        input_dim = (3 + len(HISTORY_KINDS)) * hidden_dim + len(self.profiles) * embedding_dim
        layers = []
        for width in mlp_dims:
            layers += [nn.Linear(input_dim, width), nn.ReLU(), nn.Dropout(dropout)]
            input_dim = width
        self.fusion = nn.Sequential(*layers)
        self.ordinal = OrderedCumulativeHead(input_dim, ordinal_thresholds, class_representatives)

        with torch.random.fork_rng(devices=[]):
            self.lhuc = nn.Linear(len(HISTORY_KINDS) * hidden_dim + len(self.profiles) * embedding_dim,
                                  input_dim) if user_lhuc else None
            if self.lhuc is not None:
                nn.init.zeros_(self.lhuc.weight)
                nn.init.zeros_(self.lhuc.bias)
            self.rank_head = nn.Linear(input_dim, 1) if independent_rank_head else None

    def feature_parts(self, batch):
        candidate, slate = batch["stage_candidate"], batch["proxy_rerank_top10"]
        parts = [self.candidates(self.item(candidate), candidate["mask"]),
                 self.slate(self.item(slate), slate["mask"])]
        for kind in HISTORY_KINDS:
            history = batch["hist_" + kind]
            parts.append(self.histories[kind](self.item(history), history))
        parts += [emb(batch["profile"][:, i]) for i, emb in enumerate(self.profiles)]
        parts.append(self.numeric(batch["numeric"]))
        return parts

    def fuse_parts(self, parts):
        representation = self.fusion(torch.cat(parts, dim=-1))
        if self.lhuc is not None:
            user = torch.cat(parts[2:-1], dim=-1)
            user = F.layer_norm(user, (user.shape[-1],))
            representation = representation * (2 * torch.sigmoid(self.lhuc(user)))
        return representation

    def forward(self, batch, return_rank=False):
        fused = self.fuse_parts(self.feature_parts(batch))
        logits = self.ordinal(fused)
        if return_rank:
            if self.rank_head is None:
                raise ValueError("Independent ranking head is disabled")
            return logits, self.rank_head(fused.detach()).squeeze(-1)
        return logits
