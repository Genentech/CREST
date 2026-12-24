"""Compound dataset: yields (compound_features, cell_line_context, logfc) triples.

Parallel to GeneKODataset, but the perturbation is a small-molecule compound represented by
its Morgan fingerprint (looked up by compound name) instead of a one-hot gene indicator. The
expression target (``logfc``; here LINCS MODZ z-scores) and the downstream model trunk are shared
with the genetic datasets.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset


class CompoundDataset(Dataset):
    """Compound perturbation dataset (fingerprint-based).

    Each item is one (compound, cell_line) row and yields:
      - compound_features : float32 [feature_dim] — Morgan fingerprint for the compound
      - cell_line_context : float32 [ccle_dim]    — CCLE embedding for the cell line
      - logfc             : float32 [n_output_genes] — expression effect (z-score), aligned to
                            ``output_gene_names``
      - perturbation, cell_line : str

    Args:
        adata: AnnData (obs = compounds, var = readout genes). One row per compound × cell line.
        fp_lookup: dict mapping compound name -> np.ndarray [feature_dim] (Morgan fingerprint).
        ccle_embeddings: dict mapping cell_line_id -> np.ndarray [ccle_dim].
        output_gene_names: target gene order to align ``logfc`` to (missing genes -> NaN, which
            the logfc loss masks). If None, uses adata.var_names as-is.
        perturb_field, cell_line_field: obs columns.
    """

    def __init__(
        self,
        adata,
        fp_lookup: dict[str, np.ndarray],
        ccle_embeddings: dict[str, np.ndarray],
        output_gene_names: list[str] | None = None,
        perturb_field: str = "perturbation",
        cell_line_field: str = "cell_line",
    ):
        self.fp_lookup = fp_lookup
        self.feature_dim = next(iter(fp_lookup.values())).shape[0]
        self.ccle_embeddings = ccle_embeddings
        self.ccle_dim = next(iter(ccle_embeddings.values())).shape[0]

        self.perturbations = np.asarray(adata.obs[perturb_field].values).astype(str)
        self.cell_lines = np.asarray(adata.obs[cell_line_field].values).astype(str)

        X = adata.X
        if hasattr(X, "toarray"):
            X = X.toarray()
        X = X.astype(np.float32)

        # Align readout columns to the shared output gene order (NaN for missing).
        if output_gene_names is not None and list(adata.var_names) != list(output_gene_names):
            df = pd.DataFrame(X, columns=list(adata.var_names)).reindex(columns=output_gene_names)
            X = df.values.astype(np.float32)
            self.output_gene_names = list(output_gene_names)
        else:
            self.output_gene_names = list(output_gene_names) if output_gene_names is not None \
                else list(adata.var_names)
        self.logfc = X
        self.n_output_genes = self.logfc.shape[1]

        self._zero_fp = np.zeros(self.feature_dim, dtype=np.float32)

    def __len__(self) -> int:
        return len(self.perturbations)

    def __getitem__(self, idx: int) -> dict:
        pert = self.perturbations[idx]
        cl = self.cell_lines[idx]
        fp = self.fp_lookup.get(pert, self._zero_fp)
        context = self.ccle_embeddings.get(cl, np.zeros(self.ccle_dim, dtype=np.float32))
        return {
            "compound_features": torch.from_numpy(np.asarray(fp, dtype=np.float32)),
            "cell_line_context": torch.from_numpy(np.asarray(context, dtype=np.float32)),
            "logfc": torch.from_numpy(self.logfc[idx]),
            "perturbation": pert,
            "cell_line": cl,
        }
