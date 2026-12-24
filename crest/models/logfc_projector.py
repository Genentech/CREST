"""Orthogonal-row linear map between logFC space and code space."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.parametrizations import orthogonal


class OrthogonalLogFCProjector(nn.Module):
    """Orthogonal-row linear map between logFC space (G) and code space (r=d).

    W: [r, G] with WW^T = I_r enforced by torch.nn.utils.parametrizations.orthogonal
    using the Householder factorization (every run; lowest per-forward overhead for the
    wide-matrix shapes used here, r=128, G=10,174).

    Used in two directions in the contrastive forward (parameters tied):
      - encode(l) -> Wl  in R^r          (contrastive target z_lfc)
      - decode(z) -> W^T z in R^G        (predicted logFC at eval time;
                                          also used by the optional lambda_pred
                                          regression term)
    """

    def __init__(
        self,
        n_genes: int,
        code_dim: int = 512,
        init_basis: torch.Tensor | None = None,
    ):
        super().__init__()
        lin = nn.Linear(n_genes, code_dim, bias=False)
        # `orthogonal` re-parametrizes lin.weight so that on every forward,
        # lin.weight = f(A) where A is the unconstrained tensor the optimizer
        # actually trains and f produces orthonormal rows. WW^T = I_r exactly.
        self.W = orthogonal(lin, orthogonal_map="householder")

        if init_basis is not None:
            # init_basis: [code_dim, n_genes], rows orthonormal (e.g. PCA components).
            # Assigning through the orthogonal parametrization invokes its
            # right_inverse to recover the unconstrained tensor whose Householder
            # image equals init_basis. Exact for already-orthonormal rows.
            if tuple(init_basis.shape) != (code_dim, n_genes):
                raise ValueError(
                    f"init_basis must be [code_dim, n_genes] = [{code_dim}, {n_genes}], "
                    f"got {tuple(init_basis.shape)}."
                )
            with torch.no_grad():
                self.W.weight = init_basis.to(lin.weight.dtype)

    def encode(self, logfc: torch.Tensor) -> torch.Tensor:
        """logfc -> W @ logfc. logfc: [B, G] (NaNs zero-filled by caller). Returns [B, r]."""
        return self.W(logfc)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        """z -> W^T @ z. z: [B, r]. Returns [B, G]."""
        return F.linear(z, self.W.weight.t())
