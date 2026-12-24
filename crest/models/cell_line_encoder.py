"""MLP encoder that maps CCLE baseline expression to a cell line context vector."""

from __future__ import annotations

import torch
import torch.nn as nn


class CellLineEncoder(nn.Module):
    """
    MLP: CCLE_dim -> hidden_dims -> output_dim

    The output is the cell-line context the joint model's cross-attention
    conditioner attends over.

    Args:
        input_dim: Dimensionality of CCLE features (after PCA if used).
        hidden_dims: List of intermediate layer sizes.
        output_dim: Size of the context embedding.
        dropout: Dropout applied after each hidden layer.
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dims: list[int] = (512, 256),
        output_dim: int = 128,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.output_dim = output_dim

        # Linear -> LayerNorm -> GELU -> Dropout per hidden layer, then a final Linear.
        layers: list[nn.Module] = []
        in_dim = input_dim
        for h in hidden_dims:
            layers += [nn.Linear(in_dim, h), nn.LayerNorm(h), nn.GELU(), nn.Dropout(dropout)]
            in_dim = h
        layers.append(nn.Linear(in_dim, output_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: [batch, ccle_input_dim]
        Returns:
            context: [batch, output_dim]
        """
        return self.net(x)
