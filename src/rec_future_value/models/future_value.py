import torch
from torch import nn
from .encoders import (ItemEncoder, HistoryEncoder, HistoryPoolingEncoder,
                       CandidateSetEncoder, OrderedSlateEncoder)
from ..data.dataset import HISTORY_KINDS
from .ordinal import OrderedCumulativeHead


class FutureValueModel(nn.Module):
    """DNN: candidate set encoder + independent history pools + ordered slate + ordinal logits."""
    def __init__(self, tokenizer_state, model_type="dnn", embedding_dim=16, hidden_dim=64,
                 dropout=.2, slate_size=10, ordinal_thresholds=None, class_representatives=None,
                 candidate_encoder="attention", candidate_pooling="attention", attention_heads=2,
                 history_pooling="sum", mlp_dims=(128, 64)):
        super().__init__()
        if model_type not in ["dnn", "mlp", "gru"]:
            raise ValueError("Expected dnn, mlp or gru")
        if not mlp_dims or any(width < 1 for width in mlp_dims):
            raise ValueError("Fusion MLP needs positive layer widths")
        if ordinal_thresholds is None:
            raise ValueError("Fit ordinal thresholds on training targets before constructing model")
        self.item = ItemEncoder(tokenizer_state["vocab"], embedding_dim, hidden_dim)
        # Legacy names are retained as explicit comparison architectures.
        if model_type in ["mlp", "gru"]:
            candidate_encoder = "mean"
        self.candidates = CandidateSetEncoder(hidden_dim, attention_heads, dropout,
                                               candidate_encoder, candidate_pooling)
        self.slate = OrderedSlateEncoder(hidden_dim, slate_size)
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

    def forward(self, batch):
        candidate, slate = batch["stage_candidate"], batch["proxy_rerank_top10"]
        parts = [self.candidates(self.item(candidate), candidate["mask"]),
                 self.slate(self.item(slate), slate["mask"])]
        for kind in HISTORY_KINDS:
            history = batch["hist_" + kind]
            parts.append(self.histories[kind](self.item(history), history))
        parts += [emb(batch["profile"][:, i]) for i, emb in enumerate(self.profiles)]
        parts.append(self.numeric(batch["numeric"]))
        # Shape [batch, number_of_outcome_thresholds], not a scalar regression output.
        return self.ordinal(self.fusion(torch.cat(parts, dim=-1)))
