# SPDX-License-Identifier: MIT
#
# ExPert: a contrastive perturbation-prediction model for single-cell data.
#
# Copyright (c) 2024-2026 Leon Schwartz
# Northwestern University, Goyal Lab
#
# This file is part of the ExPert package and is released under the MIT
# License. See the LICENSE file in the project root for the full text.

"""Verbatim excerpt of ExPert ``paper/scripts/fig2/fig2_common.py`` (see README.md for the pinned commit):
HIDE, ALIAS, regime, matched. Nothing else of the module is vendored; definitions are unmodified.
"""
from __future__ import annotations

import pandas as pd

# Scored, never drawn: the unmasked centroid reads the knocked-down target itself (replaced by
# the target-masked one), and the scGPT side arms exist only on a few folds of the small run.
HIDE = {'baseline_centroid', 'baseline_neg_target', 'scgpt_masked', 'scgpt_zf'}   # neg_target: only in the S2 target-mask panels

# the capped twin IS the same method at small (500k cap > small's 491k train cells)
ALIAS = {'xgboost': 'xgboost_capped'}


def regime(split: pd.Series) -> pd.Series:
    return split.astype(str).str.split(':').str[0].str.replace('_test', '', regex=False)


def matched(df: pd.DataFrame, key=('fold', 'split')) -> pd.DataFrame:
    """Rows of the (fold, split) cells EVERY method in df has."""
    key = list(key)
    cells = None
    for _, g in df.groupby('method'):
        c = set(map(tuple, g[key].astype(str).to_numpy()))
        cells = c if cells is None else cells & c
    return df[[tuple(r) in cells for r in df[key].astype(str).to_numpy()]]
