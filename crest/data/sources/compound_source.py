"""Compound data source: loads compound h5ads + Morgan fingerprint cache, creates datasets."""

from __future__ import annotations

import logging
from typing import Optional

import anndata as ad
import numpy as np
import pandas as pd
from omegaconf import DictConfig

from ..cell_line_embeddings import CellLineEmbeddings
from ..cell_line_mapper import CellLineMapper
from ..compound_dataset import CompoundDataset
from .base import DataSource

log = logging.getLogger(__name__)


class CompoundSource(DataSource):
    """Small-molecule compound data source for the compound (fingerprint) encoder.

    Loads compound h5ads (one per cell line; obs.perturbation = compound name, X = z-scores),
    maps cell line names to ACH IDs, and loads a precomputed Morgan fingerprint cache
    (cfg.compound_fp_path: parquet indexed by compound name). Compounds contribute no genes to the
    perturbation gene vocabulary, so ``perturbation_genes()`` returns an empty set.
    """

    def __init__(self, cfg: DictConfig, cell_line_mapper: Optional[CellLineMapper] = None):
        self.cfg = cfg
        self._perturb_field = cfg.get("perturb_field", "perturbation")
        self._cell_line_field = cfg.get("cell_line_field", "cell_line")

        self._adata = self._load(cfg)
        self._fp_lookup = self._load_fps(cfg)
        self.feature_dim = next(iter(self._fp_lookup.values())).shape[0] if self._fp_lookup else 0

        if self._adata is not None and cell_line_mapper:
            cl_col = self._cell_line_field
            self._adata.obs[cl_col] = self._adata.obs[cl_col].astype(str)
            for name in self._adata.obs[cl_col].unique():
                ach_id = cell_line_mapper.map(name)
                if ach_id:
                    self._adata.obs.loc[self._adata.obs[cl_col] == name, cl_col] = ach_id
                else:
                    log.warning(f"Compound cell line '{name}' not found in DepMap")

    def _load(self, cfg: DictConfig) -> ad.AnnData | None:
        paths = cfg.get("compound_paths", None)
        if not paths:
            return None
        adatas = []
        for path in paths:
            a = ad.read_h5ad(path)
            log.info(f"Loaded compound {path}: {a.n_obs} obs, {a.n_vars} genes")
            adatas.append(a)
        if len(adatas) == 1:
            return adatas[0]
        combined = ad.concat(adatas, join="outer", merge="same")
        log.info(f"Combined {len(adatas)} compound datasets: {combined.n_obs} obs, {combined.n_vars} genes")
        return combined

    def _load_fps(self, cfg: DictConfig) -> dict[str, np.ndarray]:
        path = cfg.get("compound_fp_path", None)
        if not path:
            return {}
        df = pd.read_parquet(path)
        log.info(f"Loaded compound fingerprints: {df.shape[0]} compounds x {df.shape[1]} bits")
        vals = df.values.astype(np.float32)
        return {str(name): vals[i] for i, name in enumerate(df.index)}

    def perturbation_genes(self) -> set[str]:
        # Compounds add no genes to the perturbation vocabulary (encoded via fingerprints).
        return set()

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
        output_gene_names: list[str] | None = None,
    ) -> dict[str, CompoundDataset | None]:
        if self._adata is None:
            return {"train": None, "val": None, "test": None}
        cl_col = self._cell_line_field
        datasets = {}
        for split_name, cls in split.items():
            subset = self._adata[self._adata.obs[cl_col].isin(cls)]
            if subset.n_obs == 0:
                datasets[split_name] = None
                continue
            datasets[split_name] = CompoundDataset(
                subset,
                fp_lookup=self._fp_lookup,
                ccle_embeddings=cl_embeddings.as_dict,
                output_gene_names=output_gene_names,
                perturb_field=self._perturb_field,
                cell_line_field=cl_col,
            )
        return datasets
