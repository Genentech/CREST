"""Gene-KO dataset: yields (pert_indicator, cell_line_context, logfc) triples."""

from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import Dataset


class GeneKODataset(Dataset):
    """
    Gene-KO dataset: one LINCS CRISPR-KO consensus profile per (knockout, cell line).

    Each item corresponds to one (perturbation, cell_line) combination and yields:
      - pert_indicator : float32 tensor [n_pert_genes] — binary, 1 at knocked-out gene(s)
      - cell_line_context : float32 tensor [ccle_dim] — CCLE embedding for this cell line
      - logfc : float32 tensor [n_output_genes] — log fold change vs control

    The perturbation indicator indexes into `pert_gene_names` (the perturbation vocabulary),
    while logfc comes from adata.X whose columns are `adata.var_names` (the readout genes).
    These are independent dimensions.

    Args:
        adata: AnnData (obs = perturbations, var = output genes). Should already be
               pseudobulked (one row per perturbation × cell line).
        pert_gene_names: Ordered list of perturbation target gene names (for pert_indicator).
        ccle_embeddings: Dict mapping cell_line_id -> np.ndarray [ccle_dim].
        perturb_field: obs column with perturbation names (e.g. "BRCA1" or "BRCA1+TP53").
        cell_line_field: obs column identifying the cell line.
        control_key: obs value representing unperturbed control.
    """

    def __init__(
        self,
        adata,
        pert_gene_names: list[str],
        ccle_embeddings: dict[str, np.ndarray],
        perturb_field: str = "perturbation",
        cell_line_field: str = "cell_line",
        control_key: str = "control",
    ):
        self.pert_gene_names = pert_gene_names
        self.gene_to_idx = {g: i for i, g in enumerate(pert_gene_names)}
        self.n_pert_genes = len(pert_gene_names)
        self.ccle_embeddings = ccle_embeddings
        self.ccle_dim = next(iter(ccle_embeddings.values())).shape[0]

        # Filter out controls
        mask = adata.obs[perturb_field] != control_key
        adata = adata[mask].copy()

        self.perturbations = adata.obs[perturb_field].values
        self.cell_lines = adata.obs[cell_line_field].values

        # logfc matrix: (n_samples, n_output_genes) — from adata.X (expression readout)
        self.output_gene_names = list(adata.var_names)
        X = adata.X
        if hasattr(X, "toarray"):
            X = X.toarray()
        self.logfc = X.astype(np.float32)
        self.n_output_genes = self.logfc.shape[1]

    def _pert_indicator(self, pert_name: str) -> np.ndarray:
        """Convert 'BRCA1+TP53' -> binary float32 vector of length n_pert_genes."""
        genes = pert_name.split("+")
        vec = np.zeros(self.n_pert_genes, dtype=np.float32)
        for g in genes:
            if g in self.gene_to_idx:
                vec[self.gene_to_idx[g]] = 1.0
        return vec

    def __len__(self) -> int:
        return len(self.perturbations)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        pert = self.perturbations[idx]
        cl = self.cell_lines[idx]

        pert_ind = torch.from_numpy(self._pert_indicator(pert))
        context = torch.from_numpy(
            self.ccle_embeddings.get(cl, np.zeros(self.ccle_dim, dtype=np.float32))
        )
        logfc = torch.from_numpy(self.logfc[idx])

        return {
            "pert_indicator": pert_ind,    # [n_pert_genes]
            "cell_line_context": context,  # [ccle_dim]
            "logfc": logfc,                # [n_output_genes]
            "perturbation": pert,
            "cell_line": cl,
        }
