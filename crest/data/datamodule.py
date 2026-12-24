"""Multi-task DataModule: coordinates data sources, resolves gene universes, builds DataLoaders."""

from __future__ import annotations

import logging
from typing import Optional

import numpy as np
import pytorch_lightning as pl
from omegaconf import DictConfig
from torch.utils.data import DataLoader

from .cell_line_embeddings import CellLineEmbeddings
from .cell_line_mapper import CellLineMapper
from .sources.base import DataSource

log = logging.getLogger(__name__)


def resolve_subsample_k(n_available: int, n_target, frac: float):
    """How many train cell lines to KEEP, or None for no-op.

    Explicit count (n_target) wins over frac. A count that already equals what's available is a
    no-op (None). A count that overshoots what's available is clamped down and the clamped value
    is returned explicitly (not None), since it differs from what was requested and callers may
    want to log the shortfall. With no count, fall back to frac (frac>=1 is a no-op).
    """
    if n_target is not None:
        n_target = int(n_target)
        if n_target >= n_available:
            return None if n_target == n_available else n_available
        return n_target
    if frac < 1.0 and n_available > 1:
        k = max(1, round(frac * n_available))
        return None if k >= n_available else k
    return None


def nested_subsample(lines, k: int, seed: int) -> list:
    """The first ``k`` of one seeded permutation of the sorted ``lines``, returned sorted.

    For a fixed ``seed`` and pool the subset for ``k`` is contained in the subset for every larger
    ``k`` (a nested scaling grid). Sorting the pool first makes the result independent of input order.
    """
    pool = sorted(lines)
    k = int(k)
    if not 1 <= k <= len(pool):
        raise ValueError(f"k={k} must be in [1, {len(pool)}]")
    order = np.random.default_rng(int(seed)).permutation(len(pool))
    return sorted(pool[i] for i in order[:k])


class CRESTDataModule(pl.LightningDataModule):
    """
    Coordinator for multi-task training data.

    Accepts a list of DataSource objects, aggregates their perturbation gene
    universes, resolves splits, and creates DataLoaders.

    Args:
        cfg: Data config (batch_size, num_workers, split params, etc.)
        sources: List of DataSource objects (GeneKOSource and/or CompoundSource).
        cl_embeddings: Shared cell line embedding lookup.
        pert_vocab: Perturbation vocabulary (data/perturbation_vocab.tsv) — only knockout targets in this set are included.
    """

    def __init__(
        self,
        cfg: DictConfig,
        sources: list[DataSource],
        cl_embeddings: CellLineEmbeddings,
        pert_vocab: set[str] | None = None,
    ):
        super().__init__()
        self.cfg = cfg
        self.sources = sources
        self.cl_embeddings = cl_embeddings
        self._pert_vocab = pert_vocab or set()

        self.pert_gene_names: list[str] = []
        self.output_gene_names: list[str] = []

        # Datasets (populated in setup)
        self.train_perturbseq = None
        self.val_perturbseq = None
        self.test_perturbseq = None
        self.train_compound = None
        self.val_compound = None
        self.test_compound = None

        self.split_manifest: dict = {}
        self.fixed_n_report: dict | None = None     # context-diversity fixed-N subset (train_gene_fixed_n), written by train.py

    def setup(self, stage: Optional[str] = None) -> None:
        cfg = self.cfg

        # --- 1. Aggregate perturbation gene universe ---
        pert_targets = set()
        for src in self.sources:
            pert_targets |= src.perturbation_genes()
        if self._pert_vocab:
            self.pert_gene_names = sorted(pert_targets & self._pert_vocab)
            log.info(f"Perturbation gene universe: {len(self.pert_gene_names)} genes "
                     f"({len(pert_targets)} knockout targets ∩ {len(self._pert_vocab)}-gene vocab)")
        else:
            self.pert_gene_names = sorted(pert_targets)
            log.info(f"Perturbation gene universe: {len(self.pert_gene_names)} genes (no vocab filter)")

        # --- 2. Create datasets from each source ---
        # Process CompoundSource last so output_gene_names (set by PerturbSeq) is available to
        # align the compound readout columns.
        from .sources.compound_source import CompoundSource
        ordered = sorted(self.sources, key=lambda s: isinstance(s, CompoundSource))
        for src in ordered:
            self._setup_source(src, cfg)

    def _setup_source(self, src: DataSource, cfg: DictConfig) -> None:
        """Resolve splits and create datasets for a single source."""
        from .sources.gene_ko_source import GeneKOSource
        from .sources.compound_source import CompoundSource

        if isinstance(src, CompoundSource):
            # Same cell-line holdout as perturbseq: a held-out line is unseen in BOTH modalities.
            split = self._resolve_perturbseq_split(src, cfg)
            datasets = src.create_datasets(
                self.pert_gene_names, self.cl_embeddings, split,
                output_gene_names=self.output_gene_names or None,
            )
            self.train_compound = datasets.get("train")
            self.val_compound = datasets.get("val")
            self.test_compound = datasets.get("test")
            # Compound-only run: no perturbseq set the readout space, so adopt the compound's.
            if not self.output_gene_names and self.train_compound is not None:
                self.output_gene_names = self.train_compound.output_gene_names
            self.split_manifest.update({
                "compound_train_cell_lines": split["train"],
                "compound_val_cell_lines": split["val"],
                "compound_test_cell_lines": split["test"],
            })
            return

        if isinstance(src, GeneKOSource):
            split = self._resolve_perturbseq_split(src, cfg)
            row_masks = None
            if cfg.get("train_gene_fixed_n", None) is not None:
                # Context-diversity study: fixed-N training subset (same N perturbations, each once, over the first L rich lines).
                from .fixed_n import fixed_n_assignment
                if cfg.get("train_cell_line_n_gene", None) is not None or float(cfg.get("train_cell_line_frac", 1.0)) < 1.0:
                    raise ValueError("train_gene_fixed_n cannot be combined with train_cell_line_n_gene/_frac")
                obs = src._adata.obs
                mask, rep = fixed_n_assignment(
                    obs[src._cell_line_field].astype(str).to_numpy(), obs[src._perturb_field].astype(str).to_numpy(),
                    split["train"], n=cfg.train_gene_fixed_n, n_lines=cfg.train_gene_fixed_lines,
                    seed=int(cfg.get("train_cell_line_seed", None) or cfg.split_seed),
                    min_rows=int(cfg.get("train_gene_fixed_min_rows", 4000)), vocab=self.pert_gene_names,
                    control_key=src._control_key, repeats=int(cfg.get("train_gene_fixed_repeats", 1) or 1))
                split = {**split, "train": list(rep["train_lines"])}
                row_masks = {"train": mask}
                self.fixed_n_report = rep
                log.info(f"  fixed-N (context diversity): {rep['n']} perturbations x r={rep['repeats']} = {rep['n_rows']} rows "
                         f"over L={rep['n_lines']} lines {rep['train_lines']} "
                         f"(per line {rep['n_per_line']}; {rep['n_shared']} shared; P sha {rep['perturbation_set_sha256'][:12]})")
            datasets = src.create_datasets(self.pert_gene_names, self.cl_embeddings, split, row_masks=row_masks)
            self.train_perturbseq = datasets.get("train")
            self.val_perturbseq = datasets.get("val")
            self.test_perturbseq = datasets.get("test")

            # Gene names come from the materialized dataset (its var_names), which
            # always match the logfc column count.
            _ds = self.train_perturbseq or self.val_perturbseq or self.test_perturbseq
            if _ds is not None:
                self.output_gene_names = list(_ds.output_gene_names)

            self.split_manifest.update({
                "perturbseq_train_cell_lines": split["train"],
                "perturbseq_val_cell_lines": split["val"],
                "perturbseq_test_cell_lines": split["test"],
            })

    def _resolve_perturbseq_split(self, src, cfg) -> dict[str, list[str]]:
        """Resolve PerturbSeq cell line split from config."""
        all_cls = [cl for cl in self.cl_embeddings.cell_lines if cl in set(src.cell_lines)]

        _pv = cfg.get("perturbseq_val_cell_lines", None)
        _pt = cfg.get("perturbseq_test_cell_lines", None)

        # Map names to ACH IDs if a mapper is available
        mapper = None
        model_csv = cfg.get("depmap_model_csv_path", None)
        if model_csv:
            mapper = CellLineMapper(model_csv)
        if mapper:
            if _pv is not None:
                _pv = [mapper.map(cl) or cl for cl in _pv]
            if _pt is not None:
                _pt = [mapper.map(cl) or cl for cl in _pt]

        val_cls, test_cls = _resolve_split(
            all_cls, _pv, _pt, cfg.split_seed,
            cfg.get("val_cell_line_frac", 0.1), cfg.get("test_cell_line_frac", 0.1),
        )
        train_cls = [cl for cl in all_cls if cl not in set(val_cls) | set(test_cls)]
        # SCALING STUDY: subsample TRAIN cell lines only (val/test untouched). Explicit per-arm
        # counts (train_cell_line_n_gene / _n_compound) give a ratio-locked grid; else legacy frac.
        from .sources.compound_source import CompoundSource
        is_compound = isinstance(src, CompoundSource)
        n_target = cfg.get("train_cell_line_n_compound", None) if is_compound \
            else cfg.get("train_cell_line_n_gene", None)
        frac = float(cfg.get("train_cell_line_frac", 1.0))
        k = resolve_subsample_k(len(train_cls), n_target, frac)
        if k is not None:
            _seed = int(cfg.get("train_cell_line_seed", cfg.split_seed))
            nested = bool(cfg.get("train_cell_line_nested", False))
            if nested:
                train_cls = nested_subsample(train_cls, k, _seed)
            else:
                keep = np.random.default_rng(_seed).choice(len(train_cls), size=k, replace=False)
                train_cls = sorted(train_cls[i] for i in keep)
            arm = "compound" if is_compound else "gene"
            log.info(f"  scaling: subsampled TRAIN {arm} cell lines -> {k} "
                     f"(seed={_seed}, n_target={n_target}, frac={frac}, nested={nested})")
        log.info(f"PerturbSeq split — train: {len(train_cls)}, val: {len(val_cls)}, test: {len(test_cls)}")
        return {"train": train_cls, "val": val_cls, "test": test_cls}

    @property
    def ccle_dim(self) -> int:
        return self.cl_embeddings.dim

    # --- DataLoaders ---

    def _build_loader(self, dataset, shuffle: bool) -> DataLoader:
        return DataLoader(
            dataset,
            batch_size=self.cfg.batch_size,
            shuffle=shuffle,
            num_workers=self.cfg.num_workers,
            pin_memory=True,
            collate_fn=_collate_mixed,
        )

    def _combined_loader(self, perturbseq, compound, shuffle, mode="min_size"):
        from pytorch_lightning.utilities.combined_loader import CombinedLoader

        loaders = {}
        if perturbseq is not None and len(perturbseq) > 0:
            loaders["perturbseq"] = self._build_loader(perturbseq, shuffle)
        if compound is not None and len(compound) > 0:
            loaders["compound"] = self._build_loader(compound, shuffle)

        if not loaders:
            raise ValueError("No datasets available for this split.")
        if len(loaders) == 1:
            return next(iter(loaders.values()))
        return CombinedLoader(loaders, mode=mode)

    def train_dataloader(self):
        # min_size: an epoch ends when the shorter arm runs out (data.combined_loader_mode).
        mode = self.cfg.get("combined_loader_mode", "min_size")
        return self._combined_loader(
            self.train_perturbseq, self.train_compound, shuffle=True, mode=mode,
        )

    def val_dataloader(self):
        # max_size_cycle scores the full val set of both arms (the shorter one is cycled) while keeping
        # the combined per-step batch validation_step expects; min_size would drop part of the
        # longer arm from the checkpoint-selection monitor.
        return self._combined_loader(
            self.val_perturbseq, self.val_compound, shuffle=False, mode="max_size_cycle",
        )

    def test_dataloader(self):
        return self._combined_loader(
            self.test_perturbseq, self.test_compound, shuffle=False, mode="sequential",
        )


# --- Free functions ---

def _resolve_split(
    all_cls: list[str],
    val_cls: list[str] | None,
    test_cls: list[str] | None,
    seed: int,
    val_frac: float = 0.1,
    test_frac: float = 0.1,
) -> tuple[list[str], list[str]]:
    rng = np.random.default_rng(seed)
    shuffled = list(rng.permutation(all_cls))
    if val_cls is None:
        n_val = max(1, int(len(shuffled) * val_frac))
        val_cls = shuffled[:n_val]
    if test_cls is None:
        remaining = [cl for cl in shuffled if cl not in val_cls]
        n_test = max(1, int(len(shuffled) * test_frac))
        test_cls = remaining[:n_test]
    return list(val_cls), list(test_cls)


def _collate_mixed(batch: list[dict]) -> dict:
    import torch

    out: dict = {}
    keys = set(batch[0].keys())

    out["cell_line_context"] = torch.stack([b["cell_line_context"] for b in batch])

    # pert_indicator (gene batches) and compound_features (compound batches) are mutually exclusive.
    for key in ["pert_indicator", "compound_features", "logfc"]:
        if key in keys:
            out[key] = torch.stack([b[key] for b in batch])
        else:
            out[key] = None

    out["perturbation"] = [b["perturbation"] for b in batch]
    out["cell_line"] = [b["cell_line"] for b in batch]

    return out
