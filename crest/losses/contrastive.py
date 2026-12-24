"""The InfoNCE contrastive loss for the (z, z_lfc) co-embedding."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class InfoNCELoss(nn.Module):
    """Symmetric softmax cross-entropy: (z -> z_lfc) and (z_lfc -> z), averaged.

    Positives are the diagonal (row i of z pairs with row i of z_lfc); the learnable temperature
    is ``exp(log_t)``.
    """

    def __init__(self, init_log_t: float = 2.3):
        super().__init__()
        self.log_t = nn.Parameter(torch.tensor(float(init_log_t)))

    def forward(self, z: torch.Tensor, z_lfc: torch.Tensor) -> torch.Tensor:
        z, z_lfc = F.normalize(z, dim=-1), F.normalize(z_lfc, dim=-1)
        B = z.size(0)
        sim = self.log_t.exp() * (z @ z_lfc.t())  # [B, B]
        targets = torch.arange(B, device=z.device)
        l1 = F.cross_entropy(sim, targets)
        l2 = F.cross_entropy(sim.t(), targets)
        return 0.5 * (l1 + l2)


def build_contrastive_loss(cfg) -> InfoNCELoss:
    """Build the contrastive loss from ``cfg.train.contrastive`` (``loss``, if given, must be infonce)."""
    c = cfg.train.contrastive
    name = c.get("loss", "infonce")
    if name != "infonce":
        raise ValueError(f"Unknown contrastive loss: {name!r}. Only 'infonce' ships in crest.")
    return InfoNCELoss(init_log_t=c.init_log_t)
