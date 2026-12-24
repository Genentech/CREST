"""Stage ``fig2a``: score CREST against the released methods on ExPert's Fig. 2a (pseudobulk, "radar_ext") protocol.

Gathers CREST's per-group ranks from every fold's run directory (``Bench.run_dir(fold)/fig2a_<fold>_d<draw>.parquet``,
released ``pbulk_groups`` schema) into ``<out>/groups/CREST.parquet``, adds ExPert's released per-group ranks
(``Bench.pbulk_groups_dir``) and scores all methods with the ExPert paper's own code (vendored verbatim in
``_vendor/expert_paper``: ``load_pbulk``, ``pbulk_views``, ``matched``, ``regime``, ``HIDE``, ``ALIAS``):

  * rows with ``agg == 'mean'`` and ``thr`` = NaN (all groups) -- the pooling recorded in the release's
    ``fig2_meta.json`` (``pbulk_agg = 'mean'``), selected explicitly here as ``pbulk_pick(agg='mean')`` does;
  * a view = (method, fold, split, dataset); each query group has one vote. F1: top-1 ``pred``, per label present in
    the view tp = #groups of that label predicted correctly, precision = tp / #groups predicted as that class,
    recall = tp, F1 = 2PR/(P+R) (0 if undefined), mean over labels; MRR = mean 1/(rank+1); AUROC = mean
    1 - rank/(C-1); Rk = mean(rank < k), k in 1, 5, 10, 20, 50, 100;
  * matched views = (fold, split:dataset) views present for EVERY scored method (or for ``--match-methods``);
    table = mean over matched views per method x regime (id / ood), folds and datasets pooled with equal weight.

Restrictions (``--folds/--exclude-folds/--datasets/--splits/--units/--classes``) are applied to the query rows before
scoring. ``--classes`` filters queries by label only: released ranks were computed against the full gallery of C
classes and are not re-ranked, so rank metrics stay full-gallery metrics.

Outputs (``--out``, default ``Bench.scored_dir``; ``--subdir`` appends a name): ``fig2a_table.csv``, ``per_view.csv``,
``per_fold.csv``, ``per_dataset.csv``, ``units.csv`` (reference method's scored groups) and ``wilcoxon.csv``
(:func:`crest.eval.expert_bench.stats.wilcoxon_tables`, when >= 5 folds).

Usage::

    python -m crest.eval.expert_bench.fig2a --config CFG                                   # all folds -> scored/
    python -m crest.eval.expert_bench.fig2a --config CFG --exclude-folds fold_4 fold_8 --subdir nondev
    python -m crest.eval.expert_bench.fig2a --config CFG --no-crest --subdir released     # released methods only
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from crest.eval.expert_bench import config as C
from crest.eval.expert_bench import stats
from crest.eval.expert_bench._vendor.expert_paper import fig2_common as F
from crest.eval.expert_bench._vendor.expert_paper import fig2_data as D

KS = D.PB_KS
METS = ["F1", "MRR", "AUROC"] + [f"R{k}" for k in KS]
VIEW_COLS = ["method", "fold", "split", "dataset", "regime", "n"] + METS
GROUP_KEY = ["fold", "split", "dataset", "label"]


def _fold_num(f: str) -> int:
    return int(str(f).rsplit("_", 1)[-1])


def crest_rank_path(bench: C.Bench, fold: str, seed: int | None = None, draw: int | None = None) -> Path:
    d = bench.cfg.benchmark.draw if draw is None else draw
    return bench.run_dir(fold, seed) / f"fig2a_{fold}_d{d}.parquet"


def gather_crest(bench: C.Bench, out_dir: Path, folds: list[str] | None = None, seed: int | None = None,
                 draw: int | None = None, method: str = "CREST") -> tuple[Path, list[str]]:
    """Concatenate CREST's per-fold rank files into ``out_dir/<method>.parquet`` (method renamed to ``method``).

    Returns the written path and the folds found (configured folds without a rank file are skipped with a note).
    """
    folds = list(folds or bench.cfg.benchmark.folds)
    found, parts = [], []
    for f in folds:
        p = crest_rank_path(bench, f, seed, draw)
        if p.exists():
            parts.append(pd.read_parquet(p))
            found.append(f)
        else:
            print(f"[fig2a] no CREST ranks for {f} ({p.name} missing); fold skipped")
    if not parts:
        raise FileNotFoundError(f"no CREST rank files under {bench.work / 'runs'}")
    d = pd.concat(parts, ignore_index=True)
    d["method"] = method
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{method}.parquet"
    d.to_parquet(path)
    return path, sorted(found, key=_fold_num)


def load_groups(dirs: list[Path], agg: str = "mean", thr: float | None = None) -> pd.DataFrame:
    """Per-group rows of every parquet in ``dirs`` (ExPert ``load_pbulk``: names aliased, HIDE dropped, ``split`` =
    'split:dataset' view key), at one pooling ``agg`` and efficiency floor ``thr`` (None = NaN = all groups)."""
    s = pd.concat([D.load_pbulk(Path(d)) for d in dirs], ignore_index=True)
    s = s[s["agg"] == agg]
    s = s[s["thr"].isna()] if thr is None else s[s["thr"] == thr]
    return s.drop(columns=["thr"]).reset_index(drop=True)


def raw_split(s: pd.DataFrame) -> pd.Series:
    """'id_test:Mali2026' -> 'id_test'."""
    return s["split"].str.split(":", n=1).str[0]


def restrict(s: pd.DataFrame, folds=None, exclude_folds=None, datasets=None, splits=None, units: Path | None = None,
             classes: set[str] | None = None) -> pd.DataFrame:
    """Subset query rows before scoring. ``classes`` filters by label only (ranks are not recomputed)."""
    if folds:
        s = s[s["fold"].isin(folds)]
    if exclude_folds:
        s = s[~s["fold"].isin(exclude_folds)]
    if datasets:
        s = s[s["dataset"].isin(datasets)]
    if splits:
        s = s[raw_split(s).isin(splits)]
    if units is not None:
        u = pd.read_csv(units, dtype=str)[GROUP_KEY].drop_duplicates()
        u["split"] = u["split"] + ":" + u["dataset"]
        s = s.merge(u, on=GROUP_KEY, how="inner")
    if classes is not None:
        s = s[s["label"].isin(classes)]
    return s.reset_index(drop=True)


def score(s: pd.DataFrame, match_methods: list[str] | None = None) -> pd.DataFrame:
    """Matched per-view metrics (ExPert ``pbulk_views`` + ``matched``) in the scored-CSV layout ``VIEW_COLS``.

    ``match_methods``: define matched views over these methods only (default: every method in ``s``)."""
    v = D.pbulk_views(s)
    if match_methods:
        key = ["fold", "split"]
        cells = set(map(tuple, F.matched(v[v["method"].isin(match_methods)])[key].astype(str).to_numpy()))
        v = v[[tuple(r) in cells for r in v[key].astype(str).to_numpy()]]
    else:
        v = F.matched(v)
    v = v.copy()
    v["dataset"] = v["split"].str.split(":", n=1).str[1]
    v["split"] = raw_split(v)
    return v.sort_values(["method", "fold", "split", "dataset"])[VIEW_COLS].reset_index(drop=True)


def fig2a_table(t: pd.DataFrame) -> pd.DataFrame:
    """Mean over matched views per method x regime (the Fig. 2a ``radar_ext`` table)."""
    return t.groupby(["method", "regime"])[METS].mean().reset_index()


def per_fold(t: pd.DataFrame) -> pd.DataFrame:
    return t.groupby(["method", "regime", "fold"])[METS].mean().reset_index()


def per_dataset(t: pd.DataFrame) -> pd.DataFrame:
    return t.groupby(["method", "regime", "dataset"])[METS].mean().reset_index()


def ref_units(s: pd.DataFrame, t: pd.DataFrame, ref: str) -> pd.DataFrame:
    """The reference method's query groups (fold, split, dataset, label, n_cells) on its matched views."""
    u = s[s["method"] == ref][["fold", "split", "dataset", "label", "n_cells"]].copy()
    u["split"] = raw_split(u)
    u = u.sort_values(GROUP_KEY).reset_index(drop=True)
    mk = t[t["method"] == ref][["fold", "split", "dataset"]].drop_duplicates()
    return u.merge(mk, on=["fold", "split", "dataset"])


def write_outputs(s: pd.DataFrame, t: pd.DataFrame, out: Path, ref: str = "ExPert", tag: str = "") -> None:
    out.mkdir(parents=True, exist_ok=True)
    fig2a_table(t).to_csv(out / f"fig2a_table{tag}.csv", index=False)
    t.to_csv(out / f"per_view{tag}.csv", index=False)
    per_fold(t).to_csv(out / f"per_fold{tag}.csv", index=False)
    per_dataset(t).to_csv(out / f"per_dataset{tag}.csv", index=False)
    if ref in set(t["method"]):
        ref_units(s, t, ref).to_csv(out / f"units{tag}.csv", index=False)
        if t["fold"].nunique() >= 5:
            stats.wilcoxon_tables(t, ref).to_csv(out / f"wilcoxon{tag}.csv", index=False)


def run(bench: C.Bench, out: Path | None = None, crest: bool = True, method: str = "CREST", folds=None,
        exclude_folds=None, datasets=None, splits=None, units: Path | None = None, classes: Path | None = None,
        methods: list[str] | None = None, match_methods: list[str] | None = None, ref: str | None = None,
        seed: int | None = None, draw: int | None = None, agg: str = "mean", thr: float | None = None,
        tag: str = "") -> tuple[pd.DataFrame, pd.DataFrame]:
    """Score and write the tables; returns (restricted group rows, matched per-view table)."""
    out = Path(out) if out is not None else bench.scored_dir
    ref = ref or bench.cfg.benchmark.ref_method
    dirs = [bench.pbulk_groups_dir]
    if crest:
        _, found = gather_crest(bench, out / "groups", folds, seed, draw, method)
        dirs.append(out / "groups")
        folds = found                       # score only folds where CREST has ranks
    s = load_groups(dirs, agg=agg, thr=thr)
    if methods:
        s = s[s["method"].isin(list(methods) + ([ref] if ref not in methods else []))]
    cls = set(Path(classes).read_text().split()) if classes else None
    s = restrict(s, folds, exclude_folds, datasets, splits, units, cls)
    t = score(s, match_methods)
    write_outputs(s, t, out, ref, tag)
    nm = t["method"].nunique()
    print(f"[fig2a] wrote {out}: {nm} methods, {len(t) // max(1, nm)} matched views, "
          f"{t['fold'].nunique()} folds")
    return s, t


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    C.add_config_args(ap)
    ap.add_argument("--out", type=Path, help="output dir (default: Bench.scored_dir)")
    ap.add_argument("--subdir", default="", help="write to <out>/<subdir> (e.g. nondev)")
    ap.add_argument("--no-crest", action="store_true", help="score the released methods only")
    ap.add_argument("--method", default="CREST", help="method name for the gathered CREST ranks")
    ap.add_argument("--seed", type=int, help="run seed (default: train.seed)")
    ap.add_argument("--draw", type=int, help="query draw (default: benchmark.draw)")
    ap.add_argument("--folds", nargs="*", help="folds to score (default: benchmark.folds with CREST ranks)")
    ap.add_argument("--exclude-folds", nargs="*", help="drop these folds (e.g. the configuration-selection folds)")
    ap.add_argument("--datasets", nargs="*")
    ap.add_argument("--splits", nargs="*", help="id_test and/or ood_test")
    ap.add_argument("--units", type=Path, help="CSV with fold,split,dataset,label to keep")
    ap.add_argument("--classes", type=Path, help="one class per line: keep queries with these labels (no re-ranking)")
    ap.add_argument("--methods", nargs="*", help="only score these methods (affects matching); ref always kept")
    ap.add_argument("--match-methods", nargs="*", help="define matched views over these methods only")
    ap.add_argument("--ref", help="reference method for units / Wilcoxon (default: benchmark.ref_method)")
    ap.add_argument("--agg", default="mean", choices=["mean", "effw"], help="group pooling (paper: mean)")
    ap.add_argument("--thr", type=float, help="efficiency-floor variant (default: NaN = all groups)")
    ap.add_argument("--tag", default="", help="suffix for output file names")
    a = ap.parse_args(argv)
    bench = C.from_args(a)
    out = (a.out or bench.scored_dir) / a.subdir if a.subdir else (a.out or bench.scored_dir)
    run(bench, out, crest=not a.no_crest, method=a.method, folds=a.folds, exclude_folds=a.exclude_folds,
        datasets=a.datasets, splits=a.splits, units=a.units, classes=a.classes, methods=a.methods,
        match_methods=a.match_methods, ref=a.ref, seed=a.seed, draw=a.draw, agg=a.agg, thr=a.thr, tag=a.tag)


if __name__ == "__main__":
    main()
