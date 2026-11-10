"""Ordered cumulative-logit head. Outcome thresholds and latent cutpoints are distinct."""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from ..data.ordinal_targets import validate_thresholds, fit_representatives


class OrderedCumulativeHead(nn.Module):
    """P(Y > t_k | x)=sigmoid(score(x)-cutpoint_k), with increasing learned cutpoints."""
    def __init__(self, input_dim, thresholds, representatives=None):
        super().__init__()
        thresholds = validate_thresholds(thresholds)
        if representatives is None:
            # Constructor convenience only. Actual training passes training-fitted bin means.
            representatives, _ = fit_representatives([0.], thresholds)
        representatives = np.asarray(representatives, dtype=float)
        if (len(representatives) != len(thresholds) + 1 or
                not np.isfinite(representatives).all() or (np.diff(representatives) < 0).any()):
            raise ValueError("Invalid ordinal class representatives")
        for k, value in enumerate(representatives):
            lower = 0. if k == 0 else thresholds[k - 1]
            upper = thresholds[k] if k < len(thresholds) else float("inf")
            if value < lower or value > upper:
                raise ValueError("Representative must lie within its outcome interval")
        self.register_buffer("thresholds", torch.tensor(thresholds, dtype=torch.float32))
        self.register_buffer("representatives", torch.tensor(representatives, dtype=torch.float32))
        self.score = nn.Linear(input_dim, 1, bias=False)
        self.first_cutpoint = nn.Parameter(torch.tensor(-2.))
        gap = 4. / max(1, len(thresholds) - 1)
        self.raw_gaps = nn.Parameter(torch.full((len(thresholds) - 1,), float(np.log(np.expm1(gap)))))

    def cutpoints(self):
        increments = F.softplus(self.raw_gaps) + 1e-4
        return torch.cat([self.first_cutpoint.reshape(1),
                          self.first_cutpoint + torch.cumsum(increments, dim=0)])

    def forward(self, representation):
        return self.score(representation) - self.cutpoints().unsqueeze(0)

    def encode_classes(self, classes):
        if ((classes < 0) | (classes > len(self.thresholds))).any():
            raise ValueError("Ordinal classes must be assigned using training-fitted thresholds")
        levels = torch.arange(len(self.thresholds), device=classes.device)
        return (classes.unsqueeze(1) > levels.unsqueeze(0)).to(torch.float32)

    def class_probabilities(self, logits):
        survival = torch.sigmoid(logits)
        return torch.cat([1 - survival[:, :1], survival[:, :-1] - survival[:, 1:],
                          survival[:, -1:]], dim=1)

    def expected_value(self, logits):
        # Approximate original-unit value, not an exact continuous conditional expectation.
        return self.class_probabilities(logits) @ self.representatives
