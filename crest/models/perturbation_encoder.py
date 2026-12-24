"""
Perturbation input encoders: a gene perturbation, or a compound, to one vector.

``LearnedTokenEncoder`` is the gene branch every CREST run uses and every pinned
checkpoint records; ``CompoundEncoder`` is the parallel small-molecule branch.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class LearnedTokenEncoder(nn.Module):
    """Vanilla learnable per-gene token embedding — the gene branch CREST ships.

    A plain lookup table: no external knowledge sources, fast startup. It cannot
    generalize to perturbations not seen during training, so use it only with
    splits where every test perturbation also appears in the train set
    (e.g. cell_line_holdout, the default, and the split behind every paper number).

    Multi-gene perturbations are handled by a weighted average of the component
    genes' embeddings.
    """

    def __init__(self, n_pert_genes: int, out_dim: int = 512):
        super().__init__()
        self.embedding = nn.Embedding(n_pert_genes, out_dim)
        nn.init.xavier_uniform_(self.embedding.weight)
        self.out_dim = out_dim

    def forward(self, pert_indicator: torch.Tensor) -> torch.Tensor:
        """
        Args:
            pert_indicator: [batch, n_pert_genes] binary float -- 1 at knocked-out gene(s).
                Cell-line context enters downstream, in the conditioner.
        Returns:
            pert_emb: [batch, out_dim]
        """
        # Weighted average over knocked-out genes (uniform within a row).
        weights = pert_indicator / pert_indicator.sum(dim=1, keepdim=True).clamp(min=1)
        return weights @ self.embedding.weight


class CompoundEncoder(nn.Module):
    """Encode a small-molecule compound from its Morgan fingerprint into a pert embedding.

    Parallel to the gene perturbation encoder: maps a fixed-length count Morgan fingerprint
    (e.g. 2048-d, radius 3) to the same
    ``out_dim`` perturbation-embedding space, so compound and genetic perturbations share the
    downstream cell-line fusion + logFC readout. Unlike a learned-token table, a fingerprint MLP
    generalizes to compounds unseen during training.

    A plain BatchNorm + LeakyReLU MLP.
    """

    def __init__(self, feature_dim: int, out_dim: int = 512,
                 hidden_dims: tuple[int, ...] = (1024, 512), dropout: float = 0.1):
        super().__init__()
        dims = [feature_dim] + list(hidden_dims) + [out_dim]
        layers: list[nn.Module] = []
        for i in range(len(dims) - 1):
            layers.append(nn.Linear(dims[i], dims[i + 1]))
            if i < len(dims) - 2:
                layers += [nn.BatchNorm1d(dims[i + 1]), nn.LeakyReLU()]
                if dropout > 0:
                    layers.append(nn.Dropout(dropout))
        self.net = nn.Sequential(*layers)
        self.out_dim = out_dim

    def forward(self, compound_features: torch.Tensor) -> torch.Tensor:
        """
        Args:
            compound_features: [batch, feature_dim] Morgan fingerprint (count) per compound.
        Returns:
            pert_emb: [batch, out_dim]
        """
        return self.net(compound_features)
