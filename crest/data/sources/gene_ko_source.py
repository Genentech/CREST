"""Gene-KO data source: loads the LINCS CRISPR-KO h5ads, reports genes, creates datasets."""

from __future__ import annotations

import logging
from typing import Optional

import anndata as ad
import numpy as np
from omegaconf import DictConfig

from ..cell_line_embeddings import CellLineEmbeddings
from ..cell_line_mapper import CellLineMapper
from ..gene_ko_dataset import GeneKODataset
from .base import DataSource

log = logging.getLogger(__name__)


class GeneKOSource(DataSource):
    """
    Gene-KO data source (LINCS L1000 CRISPR-KO bulk consensus profiles; not Perturb-seq).

    The config keys keep their historical ``perturbseq_*`` names (``perturbseq_paths``,
    ``perturbseq_val_cell_lines``, ...) because the archived run configs and checkpoints record them.

    Loads ``cfg.perturbseq_paths`` (one h5ad per cell line), concatenates with outer
    join on genes, maps cell line names to ACH IDs, and provides the
    output gene universe (var_names union).
    """

    def __init__(self, cfg: DictConfig, cell_line_mapper: Optional[CellLineMapper] = None):
        self.cfg = cfg
        self._perturb_field = cfg.get("perturb_field", "perturbation")
        self._cell_line_field = cfg.get("cell_line_field", "cell_line")
        self._control_key = cfg.get("control_key", "control")

        # Load and concatenate h5ads
        self._adata = self._load(cfg)
        if self._adata is None:
            log.warning("GeneKOSource: no data loaded")
            return

        # Map cell line names → ACH IDs
        if cell_line_mapper:
            cl_col = self._cell_line_field
            self._adata.obs[cl_col] = self._adata.obs[cl_col].astype(str)
            for name in self._adata.obs[cl_col].unique():
                ach_id = cell_line_mapper.map(name)
                if ach_id:
                    self._adata.obs.loc[self._adata.obs[cl_col] == name, cl_col] = ach_id
                else:
                    log.warning(f"Cell line '{name}' not found in DepMap")

    def _load(self, cfg: DictConfig) -> ad.AnnData | None:
        paths = cfg.get("perturbseq_paths", None)
        if not paths:
            return None

        adatas = []
        for path in paths:
            adata = ad.read_h5ad(path)
            log.info(f"Loaded {path}: {adata.n_obs} obs, {adata.n_vars} genes")
            adatas.append(adata)

        if len(adatas) == 1:
            return adatas[0]

        combined = ad.concat(adatas, join="outer", merge="same")
        log.info(f"Combined {len(adatas)} PerturbSeq datasets: {combined.n_obs} obs, {combined.n_vars} genes")
        return combined

    def perturbation_genes(self) -> set[str]:
        if self._adata is None:
            return set()
        perts = set(self._adata.obs[self._perturb_field].unique())
        perts.discard(self._control_key)
        all_genes = set()
        for p in perts:
            all_genes.update(p.split("+"))
        return all_genes

    @property
    def cell_lines(self) -> list[str]:
        if self._adata is None:
            return []
        return list(self._adata.obs[self._cell_line_field].unique())

    def create_datasets(
        self,
        pert_gene_names: list[str],
        cl_embeddings: CellLineEmbeddings,
        split: dict[str, list[str]],
        row_masks: dict[str, np.ndarray] | None = None,
    ) -> dict[str, GeneKODataset | None]:
        """One dataset per split; ``row_masks[split]`` (bool over this source's obs, optional) further restricts
        that split's rows (fixed-N training subsets of the context-diversity study). Without masks the datasets are as before."""
        if self._adata is None:
            return {"train": None, "val": None, "test": None}

        # All readout genes are kept (10,174 on the paper's data).
        cl_col = self._cell_line_field
        adata = self._adata

        datasets = {}
        for split_name, cls in split.items():
            sel = adata.obs[cl_col].isin(cls).to_numpy()
            if row_masks and split_name in row_masks:
                sel = sel & np.asarray(row_masks[split_name], bool)
            subset = adata[sel]
            if subset.n_obs == 0:
                datasets[split_name] = None
                continue
            datasets[split_name] = GeneKODataset(
                subset,
                pert_gene_names=pert_gene_names,
                ccle_embeddings=cl_embeddings.as_dict,
                perturb_field=self._perturb_field,
                cell_line_field=cl_col,
                control_key=self._control_key,
            )
        return datasets
