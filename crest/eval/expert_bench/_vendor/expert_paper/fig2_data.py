# SPDX-License-Identifier: MIT
#
# ExPert: a contrastive perturbation-prediction model for single-cell data.
#
# Copyright (c) 2024-2026 Leon Schwartz
# Northwestern University, Goyal Lab
#
# This file is part of the ExPert package and is released under the MIT
# License. See the LICENSE file in the project root for the full text.

"""Verbatim excerpt of ExPert ``paper/scripts/fig2/fig2_data.py`` (see README.md for the pinned commit):
PB_KS, load_pbulk, pbulk_views. Definitions are unmodified; the only change is the import of the sibling module
(``from . import fig2_common as F`` instead of the original ``sys.path`` extension + ``import fig2_common as F``).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from . import fig2_common as F

# ---- pseudobulk (group-level) versions of A-D (from score_pbulk_groups.py) ----------------------
PB_KS = (1, 5, 10, 20, 50, 100)


def load_pbulk(d: Path) -> pd.DataFrame:
    s = pd.concat([pd.read_parquet(f) for f in sorted(d.glob('*.parquet'))], ignore_index=True)
    for c in ('method', 'fold', 'split', 'dataset', 'label', 'pred', 'agg'):
        s[c] = s[c].astype(str)
    s['method'] = s['method'].replace(F.ALIAS)
    s = s[~s['method'].isin(F.HIDE)]
    s['split'] = s['split'] + ':' + s['dataset']                  # the per-dataset view key of the cell tables
    return s


def pbulk_views(s: pd.DataFrame) -> pd.DataFrame:
    """One row per (method, fold, view[, thr]): one vote per perturbation (= per group); F1 over the
    perturbations PRESENT in the view (precision counts every group predicted as that class)."""
    rows = []
    keys = ['method', 'fold', 'split'] + (['thr'] if 'thr' in s else [])
    for k, v in s.groupby(keys, dropna=False):
        hit = v['label'].to_numpy() == v['pred'].to_numpy()
        tp = pd.Series(hit.astype(float), index=v['label']).groupby(level=0).sum()
        npred = v['pred'].value_counts().reindex(tp.index).fillna(0.0)
        prec = (tp / npred.replace(0, np.nan)).fillna(0.0)
        f1 = (2 * prec * tp / (prec + tp).replace(0, np.nan)).fillna(0.0)   # recall = tp (one group each)
        r, C = v['rank'].to_numpy(float), float(v['C'].iloc[0])
        row = dict(zip(keys, k), n=len(v), F1=f1.mean(), MRR=np.mean(1 / (r + 1)), AUROC=np.mean(1 - r / (C - 1)),
                   median_rank=float(np.median(r) + 1))
        row.update({f'R{kk}': np.mean(r < kk) for kk in PB_KS})
        rows.append(row)
    t = pd.DataFrame(rows)
    t['regime'] = F.regime(t['split'])
    return t[t['regime'].isin(['id', 'ood'])]
