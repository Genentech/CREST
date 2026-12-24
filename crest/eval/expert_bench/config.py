"""Pipeline configuration for the ExPert Fig. 2a benchmark (single-cell inverse perturbation retrieval).

One YAML (``crest/configs/expert_bench/expert_fig2a.yaml``) describes the datasets, benchmark constants, fold build and
training recipe. Roots are resolved from environment variables (``EXPERT_BENCH_{RAW,WORK,TABLES,FIG2}``) or overrides,
so the config stores no machine paths. Every pipeline stage takes ``--config`` and derives all its paths from
:class:`Bench`, which fixes the on-disk layout under ``roots.work``::

    classes_1157.txt            the 1,157 benchmark classes (stage ``classes``)
    units_fig2a.csv             released query groups (stage ``units``)
    aggregates/<dataset>/       QC'd per-class sums (stage ``aggregate``)
    testset/<dataset>/          query cells of every released group (stage ``testset``)
    folds/<fold>_d<draw>/       fold build: training profiles, validation cells, contexts (stage ``fold``)
    runs/<fold>_s<seed>/        trained model + per-group ranks (stage ``train``)
    scored/                     Fig. 2a tables over matched views (stage ``fig2a``)
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

from omegaconf import DictConfig, OmegaConf

DEFAULT_CONFIG = Path(__file__).resolve().parents[2] / "configs" / "expert_bench" / "expert_fig2a.yaml"


@dataclass(frozen=True)
class Bench:
    """Resolved configuration plus the canonical paths of every pipeline artifact."""

    cfg: DictConfig
    config_path: Path

    # ---- roots ----
    @property
    def raw(self) -> Path:
        return Path(self.cfg.roots.raw)

    @property
    def work(self) -> Path:
        return Path(self.cfg.roots.work)

    @property
    def tables(self) -> Path:
        """Unpacked ExPert benchmark tables (Zenodo 10.5281/zenodo.23742338, ``benchmark_tables.zip``)."""
        return Path(self.cfg.roots.expert_tables)

    @property
    def fig2(self) -> Path:
        """ExPert Fig. 2 plotting data (Zenodo 10.5281/zenodo.23740198, ``figures/fig2/data/pbulk``)."""
        return Path(self.cfg.roots.expert_fig2)

    # ---- datasets ----
    def datasets(self) -> list[str]:
        return list(self.cfg.datasets.keys())

    def dataset(self, name: str) -> DictConfig:
        if name not in self.cfg.datasets:
            raise KeyError(f"unknown dataset {name!r}; known: {', '.join(self.datasets())}")
        return self.cfg.datasets[name]

    def raw_file(self, name: str) -> Path:
        return self.raw / self.dataset(name).file

    # ---- shipped resources (relative to the config file unless absolute) ----
    def resource(self, rel: str) -> Path:
        p = Path(rel)
        return p if p.is_absolute() else self.config_path.parent / p

    @property
    def panel_path(self) -> Path:
        return self.resource(self.cfg.benchmark.panel)

    @property
    def store_genes_path(self) -> Path:
        return self.resource(self.cfg.benchmark.store_genes)

    # ---- ExPert release files ----
    @property
    def pbulk_groups_dir(self) -> Path:
        return self.tables / self.cfg.benchmark.pbulk_groups

    @property
    def train_stats_path(self) -> Path:
        return self.tables / self.cfg.benchmark.train_stats

    @property
    def classes_csv_path(self) -> Path:
        return self.tables / self.cfg.benchmark.classes_csv

    @property
    def fig2a_reference_path(self) -> Path:
        return self.fig2 / self.cfg.benchmark.fig2a_reference

    # ---- work layout ----
    @property
    def classes_path(self) -> Path:
        return self.work / "classes_1157.txt"

    @property
    def units_path(self) -> Path:
        return self.work / "units_fig2a.csv"

    def aggregate_dir(self, name: str) -> Path:
        return self.work / "aggregates" / name

    def testset_dir(self, name: str) -> Path:
        return self.work / "testset" / name

    def fold_dir(self, fold: str, draw: int | None = None) -> Path:
        d = self.cfg.benchmark.draw if draw is None else draw
        return self.work / "folds" / f"{fold}_d{d}"

    def run_dir(self, fold: str, seed: int | None = None) -> Path:
        s = self.cfg.train.seed if seed is None else seed
        return self.work / "runs" / f"{fold}_s{s}"

    @property
    def scored_dir(self) -> Path:
        return self.work / "scored"


def load(path: str | Path | None = None, overrides: list[str] | None = None) -> Bench:
    """Load and resolve the pipeline config. ``overrides`` use OmegaConf dotlist syntax, e.g. ``roots.work=/tmp/x``."""
    p = Path(path) if path else DEFAULT_CONFIG
    cfg = OmegaConf.load(p)
    if overrides:
        cfg = OmegaConf.merge(cfg, OmegaConf.from_dotlist(list(overrides)))
    OmegaConf.resolve(cfg)
    return Bench(cfg=cfg, config_path=p.resolve())


def add_config_args(ap: argparse.ArgumentParser) -> None:
    """Standard ``--config`` / ``--set`` arguments shared by every stage CLI."""
    ap.add_argument("--config", default=str(DEFAULT_CONFIG), help="pipeline YAML (default: shipped expert_fig2a.yaml)")
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="OmegaConf dotlist overrides")


def from_args(a: argparse.Namespace) -> Bench:
    return load(a.config, a.set)
