#!/usr/bin/env python
"""Stage ``score``: rank the 1,157 benchmark classes for every ExPert Fig. 2a query group of a fold (late fusion).

    python -m crest.eval.expert_bench.score --config CFG --fold fold_4 [--run DIR] [--out DIR] [--set k=v ...]

Query cell c of dataset D: ``s_c = log1p(CP10k(c)) - m_D`` on the run's output genes (the panel; genes D did not
measure are dropped), where ``m_D`` = mean of log1p(CP10k) over D's QC-pass control cells (``ctrl_sum_u / n_ctrl`` of
``Bench.aggregate_dir(D)``, the same reference as the training signatures). ``q_c = W s_c`` (W = the run's orthogonal
projector), unit-normalised. Candidates: ``z(g, ctx_D)`` for every class g, unit-normalised, with ``ctx_D`` from the
fold's ``contexts.npz`` (held-out datasets are projected onto the training PCA); classes outside the run's
perturbation vocabulary score -inf. Group score = mean over the group's cells of ``cos(q_c, z_g)`` (the protocol's
per-cell scores averaged per group); ranks and top-1 via :mod:`crest.eval.expert_bench.collector`.

The model inputs (train.h5ad, vocab, contexts) are read from the run's own Hydra config; the query cells, control
references and classes from :class:`~crest.eval.expert_bench.config.Bench`. Writes ``fig2a_<fold>_d<draw>.parquet``
(released ``pbulk_groups`` schema) and ``..._meta.json``. Runs on CPU.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch

from crest.eval.expert_bench.collector import tie_order, write_pbulk
from crest.eval.expert_bench.config import Bench, add_config_args, from_args


def unit(x: np.ndarray) -> np.ndarray:
    """Row-wise L2 normalisation (zero rows stay zero)."""
    n = np.linalg.norm(x, axis=-1, keepdims=True)
    return x / np.where(n > 0, n, 1.0)


def late_fusion_scores(U: sp.csr_matrix, mu: np.ndarray, Wsub: np.ndarray, group_cells: list, Zh: np.ndarray
                       ) -> np.ndarray:
    """Group x class scores: mean over the group's cells of cos(W (u_c - mu), z_g).

    ``U`` [cells, genes] log1p(CP10k) of the stored cells, ``mu`` [genes] control reference, ``Wsub`` [genes, r]
    projector columns, ``group_cells`` list of cell-index arrays, ``Zh`` [classes, r] unit class embeddings.
    Only the cells used by the groups are embedded (rows are independent, so this equals embedding all cells).
    """
    idx, inv = np.unique(np.concatenate([np.asarray(v) for v in group_cells]), return_inverse=True)
    Qh = unit(np.asarray(U[idx] @ Wsub - (mu @ Wsub)[None, :]))
    off = np.cumsum([0] + [len(v) for v in group_cells])
    M = np.stack([Qh[inv[off[i]:off[i + 1]]].mean(0) for i in range(len(group_cells))])
    return M @ Zh.T


def load_run(cfg, ckpt: str | Path):
    """Model (eval mode), projector matrix W [r, G] (float64), output genes and perturbation vocab of a run."""
    import crest.train as T
    from crest.models.logfc_projector import OrthogonalLogFCProjector
    from crest.train_pseq import _build_datamodule_pseq

    dm, _, _ = _build_datamodule_pseq(cfg)
    model = T._build_model(cfg, dm, None)
    sd = torch.load(str(ckpt), map_location="cpu", weights_only=False)["state_dict"]
    model.load_state_dict({k[len("model."):]: v for k, v in sd.items() if k.startswith("model.")}, strict=True)
    model.eval()
    proj = OrthogonalLogFCProjector(len(dm.output_gene_names), int(cfg.train.code_dim))  # householder W
    proj.load_state_dict({k[len("projector."):]: v for k, v in sd.items() if k.startswith("projector.")}, strict=True)
    with torch.no_grad():
        W = proj.W.weight.detach().cpu().numpy().astype(np.float64)
    return model, W, list(dm.output_gene_names), list(dm.pert_gene_names)


def class_embeddings(model, vocab: list[str], classes: list[str], ctx: np.ndarray, r: int) -> tuple[np.ndarray, np.ndarray]:
    """Unit class embeddings [C, r] under one context, and the mask of classes in the run's vocabulary."""
    vidx = {g: i for i, g in enumerate(vocab)}
    covered = np.array([g in vidx for g in classes])
    vi = np.flatnonzero(covered)
    pi = torch.zeros(len(vi), len(vocab))
    for j, k in enumerate(vi):
        pi[j, vidx[classes[k]]] = 1.0
    c = torch.from_numpy(np.asarray(ctx, np.float32)[None, :])
    Z = np.zeros((len(classes), r))
    with torch.no_grad():
        Z[vi] = model(pi, c.repeat(len(vi), 1))["embedding"].cpu().numpy()
    return unit(Z), covered


def control_reference(agg_dir: Path, names: list[str]) -> np.ndarray:
    """QC-pass control mean of per-cell log1p(CP10k) on ``names`` (0 for genes absent from the aggregate)."""
    z = np.load(Path(agg_dir) / "aggregate.npz", allow_pickle=False)
    agi = {g: i for i, g in enumerate(z["genes"])}
    cref = z["ctrl_sum_u"] / int(z["n_ctrl"])
    return np.array([cref[agi[g]] if g in agi else 0.0 for g in names])


def score_run(cfg, bench: Bench, fold: str, ckpt: str | Path, out: str | Path, draw: int | None = None,
              label: str = "crest") -> pd.DataFrame:
    """Score a trained run (its Hydra ``cfg`` and checkpoint) on the fold/draw's groups of every dataset."""
    draw = int(bench.cfg.benchmark.draw if draw is None else draw)
    out = Path(out)
    model, W, genes, vocab = load_run(cfg, ckpt)
    classes = sorted(g.strip() for g in open(bench.classes_path) if g.strip())
    zc = np.load(cfg.data.pseq_context_path, allow_pickle=False)
    fold_ctx = {str(k): v.astype(np.float32) for k, v in zip(zc["keys"], zc["contexts"])}
    gi = {g: i for i, g in enumerate(genes)}
    parts, info, covered = [], {}, None
    for ds in bench.datasets():
        tdir = bench.testset_dir(ds)
        if not (tdir / "groups.parquet").exists():
            continue
        g = pd.read_parquet(tdir / "groups.parquet")
        g = g[(g.fold == fold) & (g.draw == draw)]
        if g.empty:
            continue
        Zh, covered = class_embeddings(model, vocab, classes, fold_ctx[ds], W.shape[0])
        cells = ad.read_h5ad(tdir / "cells.h5ad")
        names = list(cells.var_names)
        keep = [j for j, gg in enumerate(names) if gg in gi]
        Wsub = W[:, [gi[names[j]] for j in keep]].T
        U = (sp.diags(1e4 / cells.obs.n_counts_all.to_numpy(float)) @ cells.X.tocsr()[:, keep]).tocsr()
        U.data = np.log1p(U.data)
        mu = control_reference(bench.aggregate_dir(ds), [names[j] for j in keep])
        S = late_fusion_scores(U, mu, Wsub, list(g.cells), Zh)
        S[:, ~covered] = -np.inf
        parts.append((g[["fold", "split", "dataset", "label", "n_cells"]].reset_index(drop=True), S))
        info[ds] = {"groups": int(len(g)), "genes": len(keep), "split": sorted(g.split.unique())}
    if not parts:
        raise ValueError(f"no groups for {fold} draw {draw} in any test set")
    meta = pd.concat([m for m, _ in parts], ignore_index=True)
    S = np.concatenate([s for _, s in parts])
    df = write_pbulk(meta, S, classes, f"{label}_{fold}_d{draw}", out / f"fig2a_{fold}_d{draw}.parquet",
                     tie_order(classes))
    (out / f"fig2a_{fold}_d{draw}_meta.json").write_text(json.dumps(
        {"classes_covered": int(covered.sum()), "datasets": info}, indent=2))
    return df


def main(argv: list[str] | None = None) -> None:
    from omegaconf import OmegaConf

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_config_args(ap)
    ap.add_argument("--fold", required=True)
    ap.add_argument("--draw", type=int, default=None, help="default: benchmark.draw")
    ap.add_argument("--seed", type=int, default=None, help="run seed (default: train.seed); picks Bench.run_dir")
    ap.add_argument("--run", help="run directory (default: Bench.run_dir(fold, seed))")
    ap.add_argument("--out", help="output directory (default: the run directory)")
    ap.add_argument("--label", default="crest", help="method label (written as <label>_<fold>_d<draw>)")
    ap.add_argument("--overwrite", action="store_true", help="replace an existing fig2a parquet in --out")
    a = ap.parse_args(argv)
    bench = from_args(a)
    run = Path(a.run) if a.run else bench.run_dir(a.fold, a.seed)
    out = Path(a.out) if a.out else run
    draw = int(bench.cfg.benchmark.draw if a.draw is None else a.draw)
    target = out / f"fig2a_{a.fold}_d{draw}.parquet"
    if target.exists() and not a.overwrite:
        raise SystemExit(f"{target} exists; pass --overwrite or a different --out")
    out.mkdir(parents=True, exist_ok=True)
    cfg = OmegaConf.load(run / ".hydra" / "config.yaml")
    score_run(cfg, bench, a.fold, run / "best.ckpt", out, draw, a.label)
    print("wrote", target, flush=True)


if __name__ == "__main__":
    main()
