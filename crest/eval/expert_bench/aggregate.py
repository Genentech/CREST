#!/usr/bin/env python
"""Stage ``aggregate``: ExPert-style per-dataset QC + per-perturbation sums of one Perturb-seq dataset.

Selects the cells ExPert trained on (ExPert-data's per-dataset canonicalisation, :mod:`crest.eval.expert_bench.qc`):
cleaned labels, controls, valid single perturbations, 10,000 sampled controls, MAD-based QC over that candidate set.
Then, for every QC-pass perturbed label in the 1,157 benchmark classes with >= 50 QC-pass cells (ExPert's per-dataset
``min_cells_per_perturbation``), sums ``u = log1p(counts / total_all_genes * 1e4)`` over the stored genes
(``benchmark.store_genes`` present in the file). Not mirrored (cross-dataset / downstream in ExPert): pool voting,
efficiency, panel selection.

Training signature of label g: ``sum_u[g] / n[g] - ctrl_sum_u / n_ctrl``; query cells are excluded downstream by
subtracting their ``u`` (``qc_pass_pos`` says which raw rows passed QC).

Output ``<work>/aggregates/<dataset>/``:

* ``aggregate.npz``: ``labels``, ``n``, ``sum_u``, ``genes`` (stored genes); controls ``ctrl_sum_u``, ``n_ctrl``,
  ``ctrl_sum_counts_all`` + ``genes_all`` (raw counts over all genes, for the control context); ``qc_pass_pos``
  (raw row positions of all QC-pass cells, perturbed and control).
* ``meta.json``: counts, label column, QC thresholds, and the gate against ExPert's released ``train_stats.csv``.

Usage::

    python -m crest.eval.expert_bench.aggregate --config CFG --dataset ReplogleWeissman2022_rpe1 [--set k=v ...]
"""
from __future__ import annotations

import argparse
import json
import time

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp

from crest.eval.expert_bench import config as C
from crest.eval.expert_bench.qc import MIN_CELLS, Reader, mito_mask, qc_metrics, qc_pass, select_cells


def gene_columns(symbols: np.ndarray, want: list[str]) -> tuple[np.ndarray, list[str]]:
    """Column of the first occurrence of each wanted symbol present in the file (wanted order, duplicates dropped)."""
    first: dict[str, int] = {}
    for k, s in enumerate(symbols):
        first.setdefault(s, k)
    gsel = [(s, first[s]) for s in dict.fromkeys(want) if s in first]
    return np.array([k for _, k in gsel], dtype=np.int64), [s for s, _ in gsel]


def read_symbols(path, symbol_col: str | None) -> tuple[pd.DataFrame, np.ndarray]:
    A = ad.read_h5ad(path, backed="r")
    obs, var = A.obs, A.var
    sym = (var[symbol_col] if symbol_col else pd.Series(var.index, index=var.index)).astype(str).to_numpy()
    A.file.close()
    return obs, sym


def run(b: C.Bench, dataset: str) -> dict:
    t0 = time.time()
    cfg = b.dataset(dataset)
    path = b.raw_file(dataset)
    out = b.aggregate_dir(dataset)
    out.mkdir(parents=True, exist_ok=True)
    cancer = bool(cfg.get("cancer", False))

    obs, sym = read_symbols(path, cfg.get("symbol_col"))
    S = select_cells(obs, cfg.get("p_col"))
    lab, ctrl, cand = S["labels"], S["ctrl"], S["candidate"]
    print(f"[{dataset}] {len(obs):,} cells; label col {S['p_col']}; valid single perturbed "
          f"{int((S['valid'] & S['single'] & ~ctrl).sum()):,}; controls {S['n_ctrl_valid']:,} -> kept "
          f"{len(S['ctrl_keep']):,}", flush=True)

    mito = mito_mask(sym)
    R = Reader(str(path))
    n = R.shape[0]
    metrics = qc_metrics(R, mito)                                  # pass 1: QC metrics
    total = metrics["total_counts"]
    qc, thr = qc_pass(metrics, cand, cancer)
    print(f"[{dataset}] QC pass {int(qc.sum()):,}/{int(cand.sum()):,} candidates (mito genes {int(mito.sum())}) "
          f"{time.time() - t0:.0f}s", flush=True)

    classes = {g.strip() for g in open(b.classes_path) if g.strip()}
    pert_ok = qc & ~ctrl
    cnt = pd.Series(lab[pert_ok]).astype(str).value_counts()
    keep_labels = sorted(l for l in cnt.index if l in classes and cnt[l] >= MIN_CELLS)
    lidx = {l: k for k, l in enumerate(keep_labels)}
    row_label = np.full(n, -1, np.int64)
    pos = np.flatnonzero(pert_ok)
    row_label[pos] = pd.Series(lab[pos]).astype(str).map(lidx).fillna(-1).astype(np.int64).to_numpy()
    is_c = qc & ctrl

    want = [g.strip() for g in open(b.store_genes_path) if g.strip()]
    gcols, gnames = gene_columns(sym, want)
    L, G = len(keep_labels), len(gcols)
    sum_u = np.zeros((L, G)); nlab = np.zeros(L, np.int64)
    csum = np.zeros(G); ccounts = np.zeros(R.shape[1])
    for i, j, B in R.blocks():                                     # pass 2: aggregate
        B = B.tocsr()
        rl, rc = row_label[i:j], is_c[i:j]
        sel = (rl >= 0) | rc
        if not sel.any():
            continue
        Bs = B[sel]
        lib = total[i:j][sel]
        U = sp.diags(1e4 / np.maximum(lib, 1)) @ Bs[:, gcols]
        U = U.tocsr(); U.data = np.log1p(U.data)
        rls, rcs = rl[sel], rc[sel]
        m = rls >= 0
        if m.any():
            Ind = sp.csr_matrix((np.ones(m.sum()), (rls[m], np.arange(m.sum()))), shape=(L, m.sum()))
            sum_u += np.asarray((Ind @ U[m]).todense())
            nlab += np.bincount(rls[m], minlength=L)
        if rcs.any():
            csum += np.asarray(U[rcs].sum(0)).ravel()
            ccounts += np.asarray(Bs[rcs].sum(0)).ravel()
    R.close()
    n_ctrl = int(is_c.sum())
    np.savez_compressed(out / "aggregate.npz", labels=np.array(keep_labels), n=nlab, sum_u=sum_u.astype(np.float32),
                        genes=np.array(gnames), ctrl_sum_u=csum, n_ctrl=n_ctrl,
                        ctrl_sum_counts_all=ccounts, genes_all=sym.astype(str), qc_pass_pos=np.flatnonzero(qc))
    gate = {}
    if b.train_stats_path.exists():
        ts = pd.read_csv(b.train_stats_path).set_index("dataset")
        if dataset in ts.index:
            gate = {"released_n_perturbations": int(ts.loc[dataset, "n_perturbations"]), "ours_n_labels": L,
                    "released_train_cells": int(ts.loc[dataset, "n_cells"]), "ours_label_cells": int(nlab.sum())}
    meta = {"dataset": dataset, "source": str(cfg.file), "label_col": S["p_col"], "n_cells_file": int(n),
            "n_controls_valid": S["n_ctrl_valid"], "n_controls_kept": int(len(S["ctrl_keep"])),
            "n_qc_pass": int(qc.sum()), "n_candidates": int(cand.sum()), "n_ctrl_qc_pass": n_ctrl, "cancer": cancer,
            "mito_genes": int(mito.sum()), "qc": thr, "n_labels_ctx7_ge50": L, "genes_stored": G, "gate": gate,
            "elapsed_s": round(time.time() - t0, 1)}
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps({k: v for k, v in meta.items() if k != "qc"}), flush=True)
    return meta


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    C.add_config_args(ap)
    ap.add_argument("--dataset", required=True, help="dataset name from the config's `datasets`")
    a = ap.parse_args(argv)
    run(C.from_args(a), a.dataset)


if __name__ == "__main__":
    main()
