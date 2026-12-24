#!/usr/bin/env python
"""Stages ``classes`` and ``units``: the benchmark's class list and released query groups, from ExPert's tables.

* ``classes`` -> ``<work>/classes_1157.txt``: the 1,157 Fig. 2a classes = the ``perturbation`` column of ExPert's
  ``ctx7/train_class_support.csv``, sorted, one per line.
* ``units`` -> ``<work>/units_fig2a.csv`` (fold, split, dataset, label, n_cells): the query groups of the reference
  method (``benchmark.ref_method``, ExPert) in the released ``ctx7/pbulk_groups`` tables, restricted to the views
  (fold, split, dataset) present for every displayed method -- the groups behind the released Fig. 2a. Same recipe
  as stage ``fig2a`` (rows with ``agg == 'mean'`` and ``thr`` NaN; ``xgboost`` -> ``xgboost_capped``; hidden
  methods dropped), whose ``load`` / ``units_table`` are copied here.

Usage::

    python -m crest.eval.expert_bench.units --config CFG [--set k=v ...] [--only classes|units]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from crest.eval.expert_bench import config as C

HIDE = {'baseline_centroid', 'baseline_neg_target', 'scgpt_masked', 'scgpt_zf'}  # scored, never drawn in Fig. 2a
ALIAS = {'xgboost': 'xgboost_capped'}
STR_COLS = ['method', 'fold', 'split', 'dataset', 'label', 'pred', 'agg']
VIEW = ['fold', 'split', 'dataset']


def load(paths: list[Path], agg: str = 'mean', thr: float | None = None) -> pd.DataFrame:
    """Read parquets, keep one (agg, thr) variant, normalise dtypes and names (same selection as ``fig2a.load_groups``)."""
    s = pd.concat([pd.read_parquet(p) for p in paths], ignore_index=True)
    for c in STR_COLS:
        s[c] = s[c].astype(str)
    s['method'] = s['method'].replace(ALIAS)
    s = s[~s['method'].isin(HIDE)]
    s = s[s['agg'] == agg]
    s = s[s['thr'].isna()] if thr is None else s[s['thr'] == thr]
    s['view'] = s['split'] + ':' + s['dataset']
    s['regime'] = s['split'].str.replace('_test', '', regex=False)
    return s.drop(columns=['agg', 'thr']).reset_index(drop=True)


def units_table(s: pd.DataFrame, method: str) -> pd.DataFrame:
    """Released query groups of the reference method (formerly ``score_fig2a.units_table``)."""
    u = s[s['method'] == method][['fold', 'split', 'dataset', 'label', 'n_cells']]
    return u.sort_values(['fold', 'split', 'dataset', 'label']).reset_index(drop=True)


def matched_views(s: pd.DataFrame) -> set[tuple]:
    """(fold, split, dataset) views present for every method (the matched views of ``fig2a``, over all scored methods)."""
    cells = None
    for m in sorted(s['method'].unique()):
        c = set(map(tuple, s.loc[s['method'] == m, VIEW].to_numpy()))
        cells = c if cells is None else cells & c
    return cells or set()


def released_units(pbulk_dir: Path, ref: str) -> pd.DataFrame:
    s = load(sorted(Path(pbulk_dir).glob('*.parquet')))
    keep = matched_views(s)
    u = units_table(s, ref)
    mk = s[s['method'] == ref][VIEW].drop_duplicates()
    mk = mk[[tuple(r) in keep for r in mk.to_numpy()]]
    return u.merge(mk, on=VIEW)


def write_classes(b: C.Bench) -> Path:
    g = sorted(pd.read_csv(b.classes_csv_path).perturbation.astype(str))
    b.classes_path.parent.mkdir(parents=True, exist_ok=True)
    b.classes_path.write_text('\n'.join(g) + '\n')
    print(f'{len(g)} classes -> {b.classes_path}')
    return b.classes_path


def write_units(b: C.Bench) -> Path:
    u = released_units(b.pbulk_groups_dir, str(b.cfg.benchmark.ref_method))
    b.units_path.parent.mkdir(parents=True, exist_ok=True)
    u.to_csv(b.units_path, index=False)
    print(f'{len(u):,} query groups over {len(u[VIEW].drop_duplicates())} views -> {b.units_path}')
    return b.units_path


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    C.add_config_args(ap)
    ap.add_argument('--only', choices=['classes', 'units'], help='run one stage (default: both)')
    a = ap.parse_args(argv)
    b = C.from_args(a)
    if a.only in (None, 'classes'):
        write_classes(b)
    if a.only in (None, 'units'):
        write_units(b)


if __name__ == '__main__':
    main()
