"""Train CREST on Perturb-seq signatures with arbitrary per-dataset contexts (ExPert Fig. 2a corpus).

Same model, loss, projector and trainer as :mod:`crest.train`; only the data module's cell-line context is replaced by
a strict dictionary (``data.pseq_context_path``: npz with ``keys`` / ``contexts``) so datasets without a DepMap profile
(primary T cells, hESC, ...) can be used. Unknown keys raise instead of silently getting a zero context. After
training, if ``pseq.fold`` is set, the best checkpoint scores the fold's ExPert Fig. 2a groups with
:mod:`crest.eval.expert_bench.score` (paths from the pipeline config ``pseq.bench_config``).

Normally launched by the pipeline stage ``python -m crest.eval.expert_bench.train --fold fold_N``, which composes::

    python -m crest.train_pseq +recipes=expert_fig2a train.seed=85 train.checkpoint_dir=<run> \
        data.perturbseq_paths=[<fold>/train.h5ad] data.pseq_context_path=<fold>/contexts.npz \
        model.perturbation_vocab_file=<fold>/vocab.tsv data.perturbseq_val_cell_lines=[...] \
        data.perturbseq_test_cell_lines=[...] pseq.bench_config=<yaml> pseq.fold=fold_N
"""
from __future__ import annotations

import logging
import os

import hydra
import numpy as np
import pytorch_lightning as pl
from omegaconf import DictConfig

import crest.train as T

log = logging.getLogger(__name__)


class DictContext:
    """Strict cell-line context lookup from an explicit {key: vector} table (CellLineEmbeddings interface)."""

    def __init__(self, path: str):
        z = np.load(path, allow_pickle=False)
        self._emb = {str(k): v.astype(np.float32) for k, v in zip(z["keys"], z["contexts"])}
        self._dim = int(z["contexts"].shape[1])

    def get(self, cell_line_id: str) -> np.ndarray:
        if cell_line_id not in self._emb:
            raise KeyError(f"no context for {cell_line_id!r}")
        return self._emb[cell_line_id]

    @property
    def dim(self) -> int:
        return self._dim

    @property
    def cell_lines(self) -> list[str]:
        return list(self._emb)

    @property
    def as_dict(self) -> dict[str, np.ndarray]:
        return dict(self._emb)


def _build_datamodule_pseq(cfg: DictConfig):
    from crest.data.sources import GeneKOSource

    if cfg.data.get("depmap_model_csv_path"):
        raise ValueError("train_pseq: set data.depmap_model_csv_path=null (contexts are keyed by dataset name)")
    ctx = DictContext(cfg.data.pseq_context_path)
    src = GeneKOSource(cfg.data, cell_line_mapper=None)
    missing = sorted(set(src.cell_lines) - set(ctx.cell_lines))
    if missing:
        raise KeyError(f"cell_line keys without a context: {missing[:10]}")
    dm = T.CRESTDataModule(cfg.data, [src], ctx, T._load_perturbation_vocab(cfg))
    dm.setup()
    log.info(f"[pseq] contexts {len(ctx.cell_lines)}, pert vocab {len(dm.pert_gene_names)}, genes {len(dm.output_gene_names)}")
    return dm, [], None


def score_after_training(cfg: DictConfig) -> None:
    """Score the fold's Fig. 2a groups with the run's best checkpoint (no-op unless ``pseq.fold`` is set)."""
    p = cfg.get("pseq")
    if not p or not p.get("fold"):
        return
    from crest.eval.expert_bench import config as bench_config
    from crest.eval.expert_bench.score import score_run

    bench = bench_config.load(p.get("bench_config"), list(p.get("bench_set") or []))
    score_run(cfg, bench, p.fold, os.path.join(cfg.train.checkpoint_dir, "best.ckpt"), cfg.train.checkpoint_dir,
              p.get("draw"), p.get("label", "crest"))


@hydra.main(config_path="configs", config_name="config", version_base="1.3")
def main(cfg: DictConfig) -> None:
    pl.seed_everything(cfg.train.seed, workers=True)
    T._build_datamodule = _build_datamodule_pseq          # everything else exactly as crest.train
    T.train_contrastive(cfg)
    score_after_training(cfg)


if __name__ == "__main__":
    main()
