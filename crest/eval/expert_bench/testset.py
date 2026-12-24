#!/usr/bin/env python
"""Stage ``testset``: draw the ExPert Fig. 2a query cells of one Perturb-seq dataset.

The Fig. 2a test set is a list of groups ``(fold, split, dataset, label, n_cells)`` (stage ``units``). The cells
themselves are not released, so for each group ``n_cells`` eligible cells of ``label`` are drawn from the public
single-cell file, independently per fold and per draw (``benchmark.draws``; draw 0 = query, draws 1.. supply validation
cells to the fold build). Eligibility (single perturbation, controls, QC flags) and the label/symbol columns come from
the dataset's config entry (``pert`` / ``ctrl`` rules, ``label_col``, ``symbol_col``).

Output ``<work>/testset/<dataset>/``:

* ``cells.h5ad``: raw counts (float32 CSR) of every drawn query cell, stored once, plus ``benchmark.n_ctrl_sample``
  random control cells (``obs.role == 'control'``), on the stored genes (``benchmark.store_genes`` present in the
  file); rows sorted by position in the raw file; ``obs``: barcode, position, label, role, n_counts_all (library size
  over all genes of the file);
* ``groups.parquet``: one row per fold x split x label x draw with ``cells`` = row indices into ``cells.h5ad``;
* ``meta.json``: counts and provenance.

Usage::

    python -m crest.eval.expert_bench.testset --config CFG --dataset ReplogleWeissman2022_rpe1 [--set k=v ...]
"""
from __future__ import annotations

import argparse
import json
import time
import zlib

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp
from omegaconf import OmegaConf

from crest.eval.expert_bench import config as C
from crest.eval.expert_bench.aggregate import gene_columns, read_symbols
from crest.eval.expert_bench.qc import Reader

OPS = {
    "eq": lambda s, v: s == str(v),
    "ne": lambda s, v: s != str(v),
    "in": lambda s, v: s.isin([str(x) for x in v]),
    "notin": lambda s, v: ~s.isin([str(x) for x in v]),
}


def mask(obs: pd.DataFrame, rules) -> np.ndarray:
    """AND of simple column rules ``{col, op, value}``; values compared as strings."""
    m = np.ones(len(obs), dtype=bool)
    for r in rules:
        m &= OPS[r["op"]](obs[r["col"]].astype(str), r["value"]).to_numpy()
    return m


def fold_num(fold: str) -> int:
    return int(str(fold).split("_")[-1])


def draw_groups(units: pd.DataFrame, labels: pd.Series, eligible: np.ndarray, dataset: str,
                n_draws: int, seed: int) -> pd.DataFrame:
    """For each (fold, split, label, draw), sample ``n_cells`` eligible positions of that label.

    RNG per (draw, fold): ``default_rng([seed, draw, fold number, crc32(dataset)])``, consumed over the fold's groups in
    (split, units row) order; fewer cells than requested -> all of them (``n_drawn < n_cells``).
    """
    elig = np.flatnonzero(eligible)
    pos_by_label = {k: np.sort(elig[np.asarray(v)]) for k, v in
                    pd.Series(labels.to_numpy()[elig]).groupby(labels.to_numpy()[elig]).indices.items()}
    ds_key = zlib.crc32(dataset.encode())
    rows = []
    for d in range(n_draws):
        for (fold, split), g in units.groupby(["fold", "split"], sort=True):
            rng = np.random.default_rng([seed, d, fold_num(fold), ds_key])
            for lab, n in zip(g["label"].to_numpy(), g["n_cells"].to_numpy()):
                pool = pos_by_label.get(lab)
                if pool is None or len(pool) == 0:
                    rows.append((fold, split, lab, d, int(n), 0, np.empty(0, np.int64)))
                    continue
                take = min(int(n), len(pool))
                pick = np.sort(rng.choice(pool, size=take, replace=False))
                rows.append((fold, split, lab, d, int(n), take, pick))
    return pd.DataFrame(rows, columns=["fold", "split", "label", "draw", "n_cells", "n_drawn", "positions"])


def plan(obs: pd.DataFrame, cfg, units: pd.DataFrame, dataset: str, n_draws: int, seed: int,
         n_ctrl_sample: int) -> dict:
    """Everything decided from ``obs`` alone: groups (with ``cells`` row indices), stored rows and their ``obs``."""
    labels = obs[cfg["label_col"]].astype(str)
    pert = mask(obs, cfg["pert"])
    ctrl = mask(obs, cfg["ctrl"])
    units = units[units.dataset == dataset].copy()
    if units.empty:
        raise SystemExit(f"no units for {dataset}")
    groups = draw_groups(units, labels, pert, dataset, n_draws, seed)
    rng = np.random.default_rng([seed, zlib.crc32(dataset.encode()), 7])
    ctrl_pos = np.flatnonzero(ctrl)
    ctrl_sample = np.sort(rng.choice(ctrl_pos, size=min(n_ctrl_sample, len(ctrl_pos)), replace=False))
    q_pos = np.unique(np.concatenate([p for p in groups.positions if len(p)]))
    keep_pos = np.union1d(q_pos, ctrl_sample)
    row_of = pd.Series(np.arange(len(keep_pos)), index=keep_pos)
    groups["cells"] = [row_of.loc[p].to_numpy() if len(p) else np.empty(0, np.int64) for p in groups.positions]
    cobs = pd.DataFrame({
        "barcode": obs.index.to_numpy()[keep_pos].astype(str),
        "position": keep_pos,
        "label": labels.to_numpy()[keep_pos],
        "role": np.where(np.isin(keep_pos, ctrl_sample) & ctrl[keep_pos], "control", "query"),
    })
    cobs.index = cobs.barcode + "_" + cobs.position.astype(str)
    g = groups.drop(columns=["positions"]).assign(dataset=dataset)
    g["cells"] = g["cells"].map(lambda v: v.astype(np.int64).tolist())
    return {"groups": g, "obs": cobs, "keep_pos": keep_pos, "q_pos": q_pos, "ctrl_sample": ctrl_sample,
            "n_pert": int(pert.sum()), "n_ctrl": int(ctrl.sum()), "units": units, "labels_pert": set(labels[pert]),
            "n_short": int((groups.n_drawn < groups.n_cells).sum())}


def run(b: C.Bench, dataset: str) -> dict:
    t0 = time.time()
    cfg = b.dataset(dataset)
    bench = b.cfg.benchmark
    path = b.raw_file(dataset)
    out = b.testset_dir(dataset)
    out.mkdir(parents=True, exist_ok=True)

    obs, symbols = read_symbols(path, cfg.get("symbol_col"))
    P = plan(obs, cfg, pd.read_csv(b.units_path), dataset, int(bench.draws), int(bench.draw_seed),
             int(bench.n_ctrl_sample))
    keep_pos = P["keep_pos"]
    print(f"[{dataset}] {len(obs):,} cells, {len(symbols):,} genes; eligible perturbed {P['n_pert']:,}, controls "
          f"{P['n_ctrl']:,}; {len(P['groups']):,} group-draws over {P['units'].label.nunique():,} labels; short "
          f"{P['n_short']:,}", flush=True)

    want = [g.strip() for g in open(b.store_genes_path) if g.strip()]
    gcols, gnames = gene_columns(symbols, want)
    print(f"[{dataset}] storing {len(keep_pos):,} cells ({len(P['q_pos']):,} query, {len(P['ctrl_sample']):,} "
          f"control) x {len(gcols):,}/{len(want):,} genes", flush=True)

    R = Reader(str(path))
    parts, totals = [], []
    for i, j, B in R.blocks():
        sel = keep_pos[(keep_pos >= i) & (keep_pos < j)]
        if len(sel):
            Bs = B[sel - i]
            totals.append(np.asarray(Bs.sum(axis=1)).ravel())
            parts.append(Bs[:, gcols].astype(np.float32))
        if (i // R.block) % 10 == 0:
            print(f"  rows {j:,}/{R.shape[0]:,}  {time.time() - t0:.0f}s", flush=True)
    R.close()
    X = sp.vstack(parts).tocsr() if parts else sp.csr_matrix((0, len(gcols)), dtype=np.float32)
    assert X.shape[0] == len(keep_pos)

    cobs = P["obs"]
    cobs["n_counts_all"] = np.concatenate(totals) if totals else np.empty(0)
    cells = ad.AnnData(X=X, obs=cobs, var=pd.DataFrame(index=pd.Index(gnames, name="symbol")))
    cells.uns["dataset"] = dataset
    cells.write_h5ad(out / "cells.h5ad", compression="gzip")
    P["groups"].to_parquet(out / "groups.parquet", index=False)
    meta = {
        "dataset": dataset, "source": str(cfg.file), "n_cells_file": int(len(obs)), "n_genes_file": int(len(symbols)),
        "n_eligible_perturbed": P["n_pert"], "n_controls": P["n_ctrl"], "n_ctrl_sample": int(len(P["ctrl_sample"])),
        "n_query_cells_unique": int(len(P["q_pos"])), "n_group_draws": int(len(P["groups"])), "n_short": P["n_short"],
        "labels_missing": sorted(set(P["units"].label) - P["labels_pert"]), "draws": int(bench.draws),
        "seed": int(bench.draw_seed), "genes_stored": int(len(gnames)), "genes_requested": int(len(want)),
        "config": OmegaConf.to_container(cfg, resolve=True), "elapsed_s": round(time.time() - t0, 1),
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=2, default=str))
    print(json.dumps({k: v for k, v in meta.items() if k != "config"}, default=str), flush=True)
    return meta


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    C.add_config_args(ap)
    ap.add_argument("--dataset", required=True, help="dataset name from the config's `datasets`")
    a = ap.parse_args(argv)
    run(C.from_args(a), a.dataset)


if __name__ == "__main__":
    main()
