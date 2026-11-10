import torch
from torch import nn
from .encoders import ItemEncoder, HistoryEncoder, masked_mean
from ..data.dataset import HISTORY_KINDS
from .ordinal import OrderedCumulativeHead


class FutureValueModel(nn.Module):
    """History pooled or group-GRU; fixed-slot slate encoding preserves item-position pairing."""
    def __init__(self, tokenizer_state, model_type="gru", embedding_dim=16, hidden_dim=64,
                 dropout=.2, slate_size=10, ordinal_thresholds=None, class_representatives=None):
        super().__init__()
        if model_type not in ["mlp", "gru"]:
            raise ValueError("Expected mlp or gru")
        self.slate_size = slate_size
        self.item = ItemEncoder(tokenizer_state["vocab"], embedding_dim, hidden_dim)
        self.histories = nn.ModuleDict({name: HistoryEncoder(hidden_dim, model_type == "gru")
                                       for name in HISTORY_KINDS})
        self.profiles = nn.ModuleList([nn.Embedding(len(tokenizer_state["vocab"][name]) + 2,
                                                   embedding_dim, padding_idx=0)
                                       for name in tokenizer_state["profiles"]])
        self.numeric = nn.Sequential(nn.Linear(len(tokenizer_state["numeric"]), hidden_dim), nn.ReLU())
        input_dim = (slate_size + 1 + len(HISTORY_KINDS) + 1) * hidden_dim + len(self.profiles) * embedding_dim
        self.fusion = nn.Sequential(nn.Linear(input_dim, hidden_dim), nn.ReLU(), nn.Dropout(dropout))
        self.ordinal = OrderedCumulativeHead(hidden_dim, ordinal_thresholds, class_representatives)

    def forward(self, batch):
        candidate = batch["stage_candidate"]
        parts = [masked_mean(self.item(candidate), candidate["mask"])]
        slate = batch["proxy_rerank_top10"]
        values = self.item(slate) * slate["mask"].unsqueeze(-1)
        if values.size(1) > self.slate_size:
            raise ValueError("Slate exceeds configured size")
        values = torch.nn.functional.pad(values, (0, 0, 0, self.slate_size - values.size(1)))
        parts.append(values.flatten(1))
        for kind in HISTORY_KINDS:
            history = batch["hist_" + kind]
            parts.append(self.histories[kind](self.item(history), history))
        parts += [emb(batch["profile"][:, i]) for i, emb in enumerate(self.profiles)]
        parts.append(self.numeric(batch["numeric"]))
        return self.ordinal(self.fusion(torch.cat(parts, dim=-1)))
