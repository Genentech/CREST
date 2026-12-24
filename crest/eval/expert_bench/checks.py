"""Stage ``check``: artifact checks of the ExPert Fig. 2a pipeline. Prints PASS / FAIL / WARN / SKIP lines per check,
then ``OVERALL``; exits non-zero if any check FAILs.

``--what`` (comma-separated; default all):

leakage
    Per fold (``benchmark.folds``, draw ``benchmark.draw``, run seed ``train.seed``), from the fold build
    (``Bench.fold_dir``: ``train.h5ad``, ``manifest.json``), test set, aggregates and the run's rank file:
    A held-out datasets absent from the training rows; B every validation (perturbation, dataset) pair keeps a
    training profile; C the PCA control context was fitted on the training datasets only; D every QC-pass query cell
    of the fold/draw (label in the aggregate) was subtracted from training, in every training dataset; E every released
    group of the configured datasets for the fold is scored, ranks in [0, C - 1].
qcgate
    Store gate: per-class QC-pass cell counts and QC-pass control counts of our single-cell aggregates
    (``Bench.aggregate_dir``) must equal those of ExPert's store pseudobulks (``pseudobulk/<dataset>.h5ad``, variant
    ``rep``, built by ExPert-data with the QC our aggregates port). Inputs: ``--store-dir`` (dir of store
    ``<dataset>.h5ad``) or ``--store-aggregates`` (dir of ``<dataset>/aggregate.npz`` already converted with
    :func:`store_aggregate`). The store is not redistributed with this pipeline; without an input the check is SKIPPED.
trainstats
    Gate against ExPert's released ``train_stats.csv`` for every configured dataset listed there: our number of
    labels (ctx7 classes with >= 50 QC-pass cells) vs ``n_perturbations`` (PASS if equal, WARN if within
    ``--label-tol`` relative difference, FAIL beyond); our QC-pass label cells vs ExPert's training cells are reported
    (ExPert's count excludes its held-out cells, so the two differ). The gate recorded in each aggregate's
    ``meta.json["gate"]`` must agree with the recomputed one.
parity
    Our Fig. 2a scorer (:mod:`crest.eval.expert_bench.fig2a`) on the released per-group ranks reproduces the released
    ``fig2a_radar_ext.csv`` exactly (same methods x regimes; max |diff| = 0 over all metrics), and the number of
    matched views equals the release's ``fig2_meta.json["matched_cells_ctx7"]`` when that file is present.

Usage::

    python -m crest.eval.expert_bench.checks --config CFG [--what leakage,qcgate,parity,trainstats]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from crest.eval.expert_bench import config as C

WHAT = ("leakage", "qcgate", "trainstats", "parity")


class Report:
    """Collects PASS / FAIL / WARN / SKIP lines; only FAIL makes the run fail."""

    def __init__(self) -> None:
        self.failed = False

    def line(self, status: str, name: str, detail: str = "") -> None:
        self.failed |= status == "FAIL"
        print(f"  [{status}] {name} {detail}".rstrip(), flush=True)

    def check(self, name: str, ok: bool, detail: str = "") -> None:
        self.line("PASS" if ok else "FAIL", name, detail)


def _classes(bench: C.Bench) -> list[str] | None:
    p = bench.classes_path
    return [c for c in p.read_text().split() if c] if p.exists() else None


# ---------------------------------------------------------------- leakage (fold builds, test sets, rank files)
def check_leakage(bench: C.Bench, rep: Report, folds: list[str] | None = None, seed: int | None = None,
                  draw: int | None = None) -> None:
    import anndata as ad

    draw = int(bench.cfg.benchmark.draw if draw is None else draw)
    ds_all = bench.datasets()
    units = pd.read_csv(bench.units_path)
    groups = {d: pd.read_parquet(bench.testset_dir(d) / "groups.parquet") for d in ds_all}
    obs = {d: ad.read_h5ad(bench.testset_dir(d) / "cells.h5ad", backed="r").obs.reset_index(drop=True) for d in ds_all}
    agg = {}
    for d in ds_all:
        z = np.load(bench.aggregate_dir(d) / "aggregate.npz", allow_pickle=False)
        agg[d] = (set(z["qc_pass_pos"].tolist()), set(map(str, z["labels"])))
    cls = _classes(bench)
    for fold in folds or list(bench.cfg.benchmark.folds):
        fd, rd = bench.fold_dir(fold, draw), bench.run_dir(fold, seed)
        if not (fd / "manifest.json").exists():
            rep.line("FAIL", f"{fold}: fold build missing", str(fd.name))
            continue
        man = json.loads((fd / "manifest.json").read_text())
        held = set(man["held_out"])
        print(f"{fold}: held out {sorted(held)}")
        o = ad.read_h5ad(fd / "train.h5ad", backed="r").obs
        base = o.cell_line.astype(str).str.split("__").str[0]
        is_tr, is_va = (o.split == "train").to_numpy(), (o.split == "val").to_numpy()
        train_ds = set(base[is_tr])
        rep.check("A held-out absent", not (set(base) & held), f"({len(o):,} rows, {len(train_ds)} training datasets)")
        tr = set(zip(o.perturbation[is_tr].astype(str), base[is_tr]))
        va = set(zip(o.perturbation[is_va].astype(str), base[is_va]))
        rep.check("B validation pairs keep a training profile", va <= tr,
                  f"(train pairs {len(tr):,}, val pairs {len(va):,})")
        pca = man.get("pca_ctrl", {})
        rep.check("C PCA on training datasets only", pca.get("n_train") == len(train_ds),
                  f"(n_train {pca.get('n_train')}, {pca.get('n_components')} PCs)")
        bad, tot = [], 0
        for d, info in man["datasets"].items():
            g = groups[d]
            g = g[(g.fold == fold) & (g.draw == draw)]
            q = np.unique(np.concatenate([np.asarray(v) for v in g.cells])) if len(g) else np.empty(0, int)
            qc, labs = agg[d]
            ob = obs[d]
            must = sum(1 for k in q if ob.position.iat[k] in qc and ob.label.iat[k] in labs and ob.role.iat[k] == "query")
            tot += must
            if info["query_cells_excluded"] != must:
                bad.append(f"{d}: {info['query_cells_excluded']} vs {must}")
        rep.check("D QC-pass query cells subtracted (all training datasets)", not bad,
                  "; ".join(bad) or f"({tot:,} cells)")
        rf = rd / f"fig2a_{fold}_d{draw}.parquet"
        if not rf.exists():
            rep.line("FAIL", "E all released groups scored", f"(rank file {rf.name} missing)")
            continue
        s = pd.read_parquet(rf)
        n_cls = len(cls) if cls else int(s["C"].max())
        u = units[(units.fold == fold) & units.dataset.isin(ds_all)]
        key = ["fold", "split", "dataset", "label"]
        m = u[key].astype(str).merge(s[key].astype(str).drop_duplicates(), how="left", indicator=True)
        rep.check("E all released groups scored",
                  (m._merge == "both").all() and len(s) == len(u) and s["rank"].between(0, n_cls - 1).all(),
                  f"({len(s):,} groups vs {len(u):,}; ranks in [0, {n_cls - 1}])")


# ---------------------------------------------------------------- store QC gate
def store_counts(store: Path, classes: set[str]) -> dict:
    """Per-label QC-pass cell counts of an ExPert store pseudobulk (variant ``rep``): labels = ctx7 classes with
    >= 50 QC-pass cells (sorted), ``n`` their cell counts, ``n_ctrl`` the QC-pass control cells."""
    import anndata as ad

    A = ad.read_h5ad(store, backed="r")
    o = A.obs[A.obs.variant.astype(str) == "rep"]
    n = o.n_cells.astype(float).to_numpy()
    ctrl = (o.is_ctrl.astype(str) == "True").to_numpy()
    lab = o.label.astype(str).to_numpy()
    tot = pd.Series(n[~ctrl]).groupby(lab[~ctrl]).sum()
    labels = sorted(lbl for lbl in tot.index if lbl in classes and tot[lbl] >= 50)
    return {"labels": np.array(labels), "n": tot.loc[labels].to_numpy().astype(np.int64), "n_ctrl": int(n[ctrl].sum())}


def store_aggregate(store: Path, classes: set[str], genes: list[str], vocab: Path) -> tuple[dict, dict]:
    """Convert an ExPert store pseudobulk into the aggregate format (log-of-aggregate keys) for reproducibility.

    The store holds, per (dataset, label), 1-2 random replicates of the MEAN raw counts per QC-pass cell over ExPert's
    Ensembl genes (``n_cells``, ``mean_depth`` per replicate) plus control rows. Sums are recovered as mean x n_cells.
    Keys: ``labels``, ``n``, ``sum_c``, ``lib_sum``, ``ctrl_sum_c``, ``ctrl_lib_sum``, ``n_ctrl``, ``ctrl_sum_counts_all``,
    ``genes``, ``genes_all``, and a validation split from the replicates (``val_sum_c``, ``val_lib_sum``, ``val_n`` =
    replicate 1 of labels with two replicates). ``vocab``: ExPert-data ``resources/vocab/genes_v1.tsv``.
    Returns (arrays for ``np.savez_compressed``, meta).
    """
    import anndata as ad

    v = pd.read_csv(vocab, sep="\t")
    ens2sym = dict(zip(v.ensembl_id.astype(str), v.symbol.astype(str)))
    A = ad.read_h5ad(store)
    A = A[A.obs.variant.astype(str) == "rep"]
    sym_all = np.array([ens2sym.get(e, e) for e in A.var_names.astype(str)])
    first: dict[str, int] = {}
    for k, s in enumerate(sym_all):
        first.setdefault(s, k)
    gsel = [(s, first[s]) for s in dict.fromkeys(genes) if s in first]
    gcols = np.array([k for _, k in gsel])
    X = np.asarray(A.X.toarray() if hasattr(A.X, "toarray") else A.X, dtype=np.float64)
    o = A.obs
    n = o.n_cells.astype(float).to_numpy()
    S = X * n[:, None]                                               # sums of raw counts per replicate
    lib = o.mean_depth.astype(float).to_numpy() * n
    ctrl = (o.is_ctrl.astype(str) == "True").to_numpy()
    lab = o.label.astype(str).to_numpy()
    grp = o.group.astype(str).to_numpy()
    tot = pd.Series(n[~ctrl]).groupby(lab[~ctrl]).sum()
    labels = sorted(lbl for lbl in tot.index if lbl in classes and tot[lbl] >= 50)
    L, G = len(labels), len(gcols)
    sum_c, lib_sum, nn = np.zeros((L, G)), np.zeros(L), np.zeros(L)
    vs, vl, vn = np.zeros((L, G)), np.zeros(L), np.zeros(L)
    li = {lbl: i for i, lbl in enumerate(labels)}
    k2 = pd.Series(grp[~ctrl]).groupby(lab[~ctrl]).nunique()
    for r in np.flatnonzero(~ctrl):
        i = li.get(lab[r])
        if i is None:
            continue
        sum_c[i] += S[r, gcols]; lib_sum[i] += lib[r]; nn[i] += n[r]
        if k2[lab[r]] >= 2 and grp[r] == "1":
            vs[i] += S[r, gcols]; vl[i] += lib[r]; vn[i] += n[r]
    arrays = dict(labels=np.array(labels), n=nn.astype(np.int64), genes=np.array([s for s, _ in gsel]),
                  sum_c=sum_c.astype(np.float32), lib_sum=lib_sum, val_sum_c=vs.astype(np.float32), val_lib_sum=vl,
                  val_n=vn.astype(np.int64), ctrl_sum_c=S[ctrl][:, gcols].sum(0), ctrl_lib_sum=float(lib[ctrl].sum()),
                  n_ctrl=int(n[ctrl].sum()), ctrl_sum_counts_all=S[ctrl].sum(0), genes_all=sym_all)
    meta = {"source": Path(store).name, "n_labels_ctx7_ge50": L, "n_cells_labels": int(nn.sum()),
            "n_ctrl": int(n[ctrl].sum()), "genes_stored": G, "labels_with_val_rep": int((vn > 0).sum()), "from_store": True}
    return arrays, meta


def check_qcgate(bench: C.Bench, rep: Report, store_dir: Path | None = None,
                 store_aggregates: Path | None = None) -> None:
    if store_dir is None and store_aggregates is None:
        rep.line("SKIP", "qcgate", "(no ExPert store input: pass --store-dir <dir of store pseudobulk <dataset>.h5ad> "
                 "or --store-aggregates <dir of converted <dataset>/aggregate.npz>; the store is not redistributed)")
        return
    src = Path(store_dir or store_aggregates)
    if not src.exists():
        rep.line("SKIP", "qcgate", f"(store input {src} absent)")
        return
    classes = set(_classes(bench) or [])
    if store_dir is not None and not classes:
        rep.line("FAIL", "qcgate", f"(class list {bench.classes_path.name} missing; run stage classes first)")
        return
    n_done = 0
    for ds in bench.datasets():
        if store_dir is not None:
            f = src / f"{ds}.h5ad"
            if not f.exists():
                continue
            st = store_counts(f, classes)
        else:
            f = src / ds / "aggregate.npz"
            mf = src / ds / "meta.json"
            if not f.exists() or (mf.exists() and not json.loads(mf.read_text()).get("from_store")):
                continue                                            # only store-converted aggregates
            z = np.load(f, allow_pickle=False)
            st = {"labels": z["labels"], "n": z["n"], "n_ctrl": int(z["n_ctrl"])}
        a = np.load(bench.aggregate_dir(ds) / "aggregate.npz", allow_pickle=False)
        la, ls = dict(zip(map(str, a["labels"]), a["n"])), dict(zip(map(str, st["labels"]), st["n"]))
        com = sorted(set(la) & set(ls))
        d = np.array([la[k] - ls[k] for k in com])
        ident = int((d == 0).sum())
        ok = len(la) == len(ls) == ident and int(a["n_ctrl"]) == st["n_ctrl"]
        rep.check(f"store gate {ds}", ok,
                  f"(classes ours {len(la)} / store {len(ls)}, identical counts {ident}, "
                  f"max |diff| {int(np.abs(d).max()) if len(d) else 0}, cells {int(sum(la[k] for k in com)):,} / "
                  f"{int(sum(ls[k] for k in com)):,}, controls {int(a['n_ctrl']):,} / {st['n_ctrl']:,})")
        n_done += 1
    if not n_done:
        rep.line("SKIP", "qcgate", f"(no configured dataset found in {src})")


# ---------------------------------------------------------------- train_stats gate
def check_trainstats(bench: C.Bench, rep: Report, label_tol: float = 0.01) -> None:
    ts = pd.read_csv(bench.train_stats_path).set_index("dataset")
    for ds in bench.datasets():
        ad_ = bench.aggregate_dir(ds)
        if not (ad_ / "aggregate.npz").exists():
            rep.line("FAIL", f"train_stats {ds}", "(aggregate missing)")
            continue
        z = np.load(ad_ / "aggregate.npz", allow_pickle=False)
        ours_l, ours_c = int(len(z["labels"])), int(np.asarray(z["n"]).sum())
        meta = json.loads((ad_ / "meta.json").read_text()) if (ad_ / "meta.json").exists() else {}
        recorded = meta.get("gate") or {}
        if ds not in ts.index:
            rep.line("SKIP", f"train_stats {ds}", f"(not listed in {bench.train_stats_path.name}; ours {ours_l} labels, "
                     f"{ours_c:,} cells)")
            continue
        rel_l, rel_c = int(ts.loc[ds, "n_perturbations"]), int(ts.loc[ds, "n_cells"])
        gate = {"released_n_perturbations": rel_l, "ours_n_labels": ours_l, "released_train_cells": rel_c,
                "ours_label_cells": ours_c}
        if recorded and recorded != gate:
            rep.line("FAIL", f"train_stats {ds}", f"(meta.json gate {recorded} != recomputed {gate})")
            continue
        detail = (f"(labels ours {ours_l} / released {rel_l}; QC-pass label cells ours {ours_c:,} / "
                  f"released training cells {rel_c:,}, ratio {ours_c / rel_c:.3f})")
        diff = abs(ours_l - rel_l) / rel_l
        rep.line("PASS" if diff == 0 else ("WARN" if diff <= label_tol else "FAIL"), f"train_stats {ds}", detail)


# ---------------------------------------------------------------- scorer parity with the released Fig. 2a table
def check_parity(bench: C.Bench, rep: Report) -> None:
    from crest.eval.expert_bench import fig2a

    ref_path = bench.fig2a_reference_path
    if not ref_path.exists() or not bench.pbulk_groups_dir.exists():
        rep.line("FAIL", "parity", f"(release files missing: {ref_path.name} / {bench.pbulk_groups_dir.name})")
        return
    t = fig2a.score(fig2a.load_groups([bench.pbulk_groups_dir], agg="mean"))
    ours = fig2a.fig2a_table(t).set_index(["method", "regime"]).sort_index()
    ref = pd.read_csv(ref_path, float_precision="round_trip").set_index(["method", "regime"]).sort_index()
    same = ours.index.equals(ref.index) and list(ours.columns) == list(ref.columns)
    md = float((ours[ref.columns] - ref).abs().to_numpy().max()) if same else float("nan")
    rep.check("parity fig2a_radar_ext.csv", same and md == 0.0,
              f"(rows released {len(ref)} ours {len(ours)}, same methods x regimes {same}; "
              f"max |diff| over all methods x regimes x metrics = {md})")
    meta = ref_path.parent / "fig2_meta.json"
    if meta.exists():
        want = json.loads(meta.read_text()).get("matched_cells_ctx7")
        nv = int(t.groupby("method").size().iloc[0]) if len(t) else 0
        if want is not None:
            rep.check("parity matched views", nv == int(want), f"(ours {nv}, release {want})")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    C.add_config_args(ap)
    ap.add_argument("--what", default=",".join(WHAT), help=f"comma-separated subset of {', '.join(WHAT)}")
    ap.add_argument("--folds", nargs="*", help="leakage: folds to check (default: benchmark.folds)")
    ap.add_argument("--seed", type=int, help="leakage: run seed (default: train.seed)")
    ap.add_argument("--draw", type=int, help="leakage: query draw (default: benchmark.draw)")
    ap.add_argument("--store-dir", type=Path, help="qcgate: dir of ExPert store pseudobulk <dataset>.h5ad")
    ap.add_argument("--store-aggregates", type=Path, help="qcgate: dir of converted store <dataset>/aggregate.npz")
    ap.add_argument("--label-tol", type=float, default=0.01,
                    help="trainstats: relative label-count difference reported as WARN instead of FAIL")
    a = ap.parse_args(argv)
    bench = C.from_args(a)
    what = [w.strip() for w in a.what.split(",") if w.strip()]
    unknown = set(what) - set(WHAT)
    if unknown:
        ap.error(f"unknown check(s): {', '.join(sorted(unknown))}")
    rep = Report()
    for w in what:
        print(f"== {w}", flush=True)
        if w == "leakage":
            check_leakage(bench, rep, a.folds, a.seed, a.draw)
        elif w == "qcgate":
            check_qcgate(bench, rep, a.store_dir, a.store_aggregates)
        elif w == "trainstats":
            check_trainstats(bench, rep, a.label_tol)
        elif w == "parity":
            check_parity(bench, rep)
    print("OVERALL", "FAIL" if rep.failed else "PASS")
    sys.exit(1 if rep.failed else 0)


if __name__ == "__main__":
    main()
