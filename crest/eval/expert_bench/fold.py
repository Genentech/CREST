#!/usr/bin/env python
"""Stage ``fold``: CREST training data for one ExPert fold and draw, from the single-cell aggregates and test sets.

    python -m crest.eval.expert_bench.fold --config CFG --fold fold_4 [--draw 0] [--set k=v ...]

One row per (dataset, perturbation) on ExPert's 3,096-gene panel (genes a dataset did not measure = 0). Signature =
mean over the label's QC-pass cells of log1p(CP10k) minus the same mean over the dataset's QC-pass control cells
(``meanlog``). Exclusions are exact, by subtracting per-cell values from the per-class sums:

* the fold's held-out (OOD) datasets are dropped entirely;
* in every remaining dataset, the fold/draw's QC-pass ID query cells are subtracted;
* validation: up to ``fold.n_val`` other QC-pass, non-query cells per (dataset, label) are held back (removed from
  training) as one mean-of-logs profile, only when at least 5 are available and the training profile keeps at least
  ``fold.min_train_cells`` cells. Training profiles need ``fold.min_train_cells`` cells.

Context per dataset (``pca_ctrl``): PCA of the control pseudobulks, fitted on the fold's training datasets only;
held-out datasets are projected onto it (used at scoring time only).

Writes to ``Bench.fold_dir(fold, draw)``: ``train.h5ad`` (obs perturbation, cell_line = dataset; validation rows are
stored twice, as cell lines ``<ds>__val`` and ``<ds>__test``), ``contexts.npz`` (``keys`` / ``contexts``: every
cell_line key plus the held-out datasets), ``context_pca.npz`` (the projection behind them), ``vocab.tsv`` (the benchmark classes) and ``manifest.json``.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp

from crest.eval.expert_bench.config import Bench, add_config_args, from_args

#: The only fold build this module implements (documented in the pipeline YAML's ``fold`` block).
SUPPORTED = {"context_source": "pca_ctrl", "transform": "meanlog", "val_mode": "cells"}
#: Validation hold-back needs at least this many cells per (dataset, label).
MIN_VAL_CELLS = 5
#: Seed of the validation-cell draw (one generator, consumed in dataset order then label order).
VAL_SEED = 42


def _load_lines(path: Path) -> list[str]:
    return [g.strip() for g in open(path) if g.strip()]


def held_out_datasets(units: pd.DataFrame, fold: str) -> set[str]:
    """Datasets whose groups are the fold's OOD test split."""
    return set(units[(units.fold == fold) & (units.split == "ood_test")].dataset)


def pca_control_contexts(aggregate_dirs: dict[str, Path], datasets: list[str], held: set[str]) -> dict:
    """Context = PCA of control pseudobulks, fitted on the fold's TRAINING datasets only.

    Per dataset: log2(CPM + 1) of the summed raw counts of its QC-pass control cells (``ctrl_sum_counts_all``), on the
    genes with control counts > 0 in every dataset (gene identity only). PCA (centred, unscaled) on the training
    datasets, all n_train - 1 components; held-out datasets are projected onto them.
    Returns {dataset: float32 vector} plus ``__meta__`` and ``__projection__`` (the fitted
    :class:`crest.data.context_projection.ContextProjection`, which reproduces every vector from the dataset's summed
    control counts and embeds an unseen dataset the same way).
    """
    from crest.data.context_projection import CONTROL_SUM_COUNTS, ContextProjection

    vecs, gene_sets = {}, []
    for ds in datasets:
        z = np.load(Path(aggregate_dirs[ds]) / "aggregate.npz", allow_pickle=False)
        s = pd.Series(z["ctrl_sum_counts_all"], index=pd.Index(z["genes_all"].astype(str))).groupby(level=0).sum()
        vecs[ds] = np.log2(s / s.sum() * 1e6 + 1.0)
        gene_sets.append(set(s.index[s > 0]))
    common = sorted(set.intersection(*gene_sets))
    M = pd.DataFrame({ds: v.reindex(common) for ds, v in vecs.items()}).T          # datasets x genes
    train = [d for d in datasets if d not in held]
    mu = M.loc[train].mean(0).to_numpy()
    _, S, Vt = np.linalg.svd(M.loc[train].to_numpy() - mu, full_matrices=False)
    k = len(train) - 1
    comps = Vt[:k]
    out = {ds: ((M.loc[ds].to_numpy() - mu) @ comps.T).astype(np.float32) for ds in datasets}
    ev = (S[:k] ** 2) / (S ** 2).sum()
    # "scale"/"scale_divisor" kept so manifests stay comparable with earlier builds (contexts are never rescaled)
    out["__meta__"] = {"n_genes": len(common), "n_train": len(train), "n_components": k,
                       "explained_var": [round(float(x), 4) for x in ev], "scale": "none", "scale_divisor": 1.0}
    out["__projection__"] = ContextProjection(
        features=list(common), mean=np.asarray(mu, np.float64), components=np.asarray(comps, np.float64),
        input=CONTROL_SUM_COUNTS,
        info={"train_datasets": train, "held_out_datasets": sorted(held), "explained_variance_ratio": ev})
    return out


def _dataset_profiles(agg, cells: ad.AnnData, groups: pd.DataFrame, fold: str, draw: int, rng: np.random.Generator,
                      n_val_max: int, min_train_cells: int, ds: str):
    """Training and validation meanlog signatures of one (non-held-out) dataset, in the aggregate's gene space.

    Returns ``(labels, keep, S_train, val_rows, stats)``: ``S_train`` [keep.sum(), genes], ``val_rows`` list of
    (label, signature).
    """
    genes = list(agg["genes"])
    labels = list(agg["labels"])
    li = {l: k for k, l in enumerate(labels)}
    n = agg["n"].astype(np.float64)
    tot = agg["sum_u"].astype(np.float64)                         # per-class sum over cells of log1p(CP10k)
    lib = n.copy()
    cref = agg["ctrl_sum_u"] / int(agg["n_ctrl"])                 # QC-pass control mean of log1p(CP10k)

    def sig(t, l):
        return t / l[..., None] - cref

    if list(cells.var_names) != genes:
        raise ValueError(f"{ds}: gene order differs between test set and aggregate")
    qc = set(agg["qc_pass_pos"].tolist())
    Xc = cells.X.tocsr().astype(np.float64)
    libc = cells.obs.n_counts_all.to_numpy(float)
    Cc = (sp.diags(1e4 / libc) @ Xc).tocsr()
    Cc.data = np.log1p(Cc.data)
    wc = np.ones(len(libc))
    pos = cells.obs.position.to_numpy()
    qcm = np.array([p in qc for p in pos]) & (cells.obs.role.to_numpy() == "query")
    lab_c = cells.obs.label.astype(str).to_numpy()
    q = groups[(groups.fold == fold) & (groups.draw == draw)]
    qcells = np.unique(np.concatenate([np.asarray(v) for v in q.cells])) if len(q) else np.empty(0, int)
    qmask = np.zeros(len(pos), bool)
    qmask[qcells] = True
    n_ex_q = 0
    for k_cell in np.flatnonzero(qmask & qcm):                    # subtract the fold/draw's QC-pass query cells
        k = li.get(lab_c[k_cell])
        if k is not None:
            tot[k] -= Cc[k_cell].toarray().ravel()
            lib[k] -= wc[k_cell]
            n[k] -= 1
            n_ex_q += 1
    val_rows, n_val = [], 0
    cand = np.flatnonzero(qcm & ~qmask)
    by_lab = pd.Series(cand).groupby(lab_c[cand]).apply(list).to_dict() if len(cand) else {}
    for lab, ks in by_lab.items():                                # validation cells (sorted label order)
        k = li.get(lab)
        if k is None:
            continue
        take = rng.permutation(ks)[:n_val_max]
        if len(take) < MIN_VAL_CELLS or n[k] - len(take) < min_train_cells:
            continue
        vt = np.asarray(Cc[take].sum(0)).ravel()
        vl = float(wc[take].sum())
        tot[k] -= vt
        lib[k] -= vl
        n[k] -= len(take)
        n_val += len(take)
        val_rows.append((lab, sig(vt[None, :], np.array([vl]))[0]))
    keep = n >= min_train_cells
    S = sig(tot[keep], lib[keep])
    return labels, keep, S, val_rows, {"query_cells_excluded": int(n_ex_q), "val_cells": int(n_val)}


def build_fold(bench: Bench, fold: str, draw: int | None = None, out: Path | None = None) -> dict:
    """Build the fold directory; returns the manifest."""
    fc = bench.cfg.fold
    for key, want in SUPPORTED.items():
        if fc.get(key, want) != want:
            raise ValueError(f"fold.{key}={fc.get(key)!r} is not supported (only {want!r})")
    draw = int(bench.cfg.benchmark.draw if draw is None else draw)
    out = Path(out) if out is not None else bench.fold_dir(fold, draw)
    out.mkdir(parents=True, exist_ok=True)
    n_val_max, min_train = int(fc.n_val), int(fc.min_train_cells)
    datasets = bench.datasets()
    rng = np.random.default_rng(VAL_SEED)
    held = held_out_datasets(pd.read_csv(bench.units_path), fold)
    panel = _load_lines(bench.panel_path)
    classes = sorted(_load_lines(bench.classes_path))
    ctx = pca_control_contexts({ds: bench.aggregate_dir(ds) for ds in datasets}, datasets, held)
    rows, obs, ctx_map = [], [], {}
    man = {"fold": fold, "draw": draw, "held_out": sorted(held), "datasets": {}}

    def on_panel(vals: np.ndarray, pcols) -> np.ndarray:
        X = np.zeros((len(vals), len(panel)), np.float32)
        X[:, [k for k, _ in pcols]] = vals[:, [j for _, j in pcols]]
        return X

    for ds in datasets:
        if ds in held:
            continue
        agg = np.load(bench.aggregate_dir(ds) / "aggregate.npz", allow_pickle=False)
        tdir = bench.testset_dir(ds)
        if not (tdir / "cells.h5ad").exists() or "qc_pass_pos" not in agg.files or "sum_u" not in agg.files:
            raise ValueError(f"{ds}: needs single-cell data (testset cells.h5ad, aggregate sum_u / qc_pass_pos)")
        gi = {g: i for i, g in enumerate(agg["genes"])}
        pcols = [(k, gi[g]) for k, g in enumerate(panel) if g in gi]
        labels, keep, S, val_rows, st = _dataset_profiles(
            agg, ad.read_h5ad(tdir / "cells.h5ad"), pd.read_parquet(tdir / "groups.parquet"), fold, draw, rng,
            n_val_max, min_train, ds)
        rows.append(on_panel(S, pcols))
        obs += [(l, ds, "train") for l, kk in zip(labels, keep) if kk]
        for split in ("val", "test"):
            if val_rows:
                rows.append(on_panel(np.stack([v for _, v in val_rows]), pcols))
                obs += [(l, f"{ds}__{split}", split) for l, _ in val_rows]
        for key in (ds, f"{ds}__val", f"{ds}__test"):
            ctx_map[key] = ctx[ds]
        man["datasets"][ds] = {"train_rows": int(keep.sum()), "val_rows": len(val_rows), "panel_genes": len(pcols),
                               "query_cells_excluded": st["query_cells_excluded"], "val_cells": st["val_cells"],
                               "aug_rows": 0, "transform": "meanlog", "context": "pca_ctrl"}
        print(ds, man["datasets"][ds], flush=True)
    for ds in datasets:                                           # held-out datasets too (for scoring only)
        if ds in held:
            ctx_map[ds] = ctx[ds]
    man["pca_ctrl"] = ctx["__meta__"]
    ctx["__projection__"].save(out / "context_pca.npz")
    o = pd.DataFrame(obs, columns=["perturbation", "cell_line", "split"])
    o.index = [f"r{i}" for i in range(len(o))]
    A = ad.AnnData(X=np.concatenate(rows), obs=o, var=pd.DataFrame(index=pd.Index(panel, name="gene")))
    A.write_h5ad(out / "train.h5ad")
    np.savez(out / "contexts.npz", keys=np.array(list(ctx_map)), contexts=np.stack(list(ctx_map.values())))
    pd.DataFrame({"index": range(len(classes)), "gene": classes}).to_csv(out / "vocab.tsv", sep="\t", index=False)
    man.update({"n_rows": int(len(o)), "n_train": int((o.split == "train").sum()), "n_val": int((o.split == "val").sum()),
                "val_cell_lines": sorted(o[o.split == "val"].cell_line.unique()),
                "test_cell_lines": sorted(o[o.split == "test"].cell_line.unique()), "context_source": "pca_ctrl"})
    (out / "manifest.json").write_text(json.dumps(man, indent=2))
    print(json.dumps({k: v for k, v in man.items() if k != "datasets"}), flush=True)
    return man


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_config_args(ap)
    ap.add_argument("--fold", required=True)
    ap.add_argument("--draw", type=int, default=None, help="default: benchmark.draw")
    a = ap.parse_args(argv)
    build_fold(from_args(a), a.fold, a.draw)


if __name__ == "__main__":
    main()
