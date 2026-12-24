"""Group-level ranking with the ExPert benchmark's conventions (port of ExPert-benchmarks ``collect_results``).

* ``true_rank``: 0-based rank of the true class, ``#{scores > truth} + 0.5 * #{scores == truth, other classes}``
  (collect_results ``_true_rank``); non-finite scores are floored at -1e30 first (score_pbulk_groups).
* ``top1``: argmax over the class columns in a fixed order, ``default_rng(0).permutation`` of the sorted classes
  (collect_results ``apply_consistency``, ``TIE_BREAK_SEED = 0``), selected with
  ``np.argpartition`` exactly like score_pbulk_groups (ties among equal maxima as numpy introselect resolves them).
* ``write_pbulk``: the released ``pbulk_groups`` schema (method, fold, split, dataset, label, thr, agg, n_cells, rank,
  pred, C), so stage ``fig2a`` scores it like any released method.

Log-softmax per cell is a per-row constant shift, so a group's ranking equals that of the mean raw score over its cells;
callers may pass mean raw scores (late fusion) or the score of a pooled profile (early fusion).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

FLOOR = -1e30
TIE_BREAK_SEED = 0


def tie_order(classes_sorted: list[str], seed: int = TIE_BREAK_SEED) -> np.ndarray:
    """Column permutation used to break top-1 ties (indices into ``classes_sorted``)."""
    if seed < 0:
        return np.arange(len(classes_sorted))
    return np.random.default_rng(seed).permutation(len(classes_sorted))


def _floor(scores: np.ndarray) -> np.ndarray:
    return np.where(np.isfinite(scores), scores, FLOOR).astype(np.float64)


def true_rank(scores: np.ndarray, true_idx: np.ndarray) -> np.ndarray:
    """0-based rank of the truth per row, ties averaged."""
    s = _floor(scores)
    t = np.take_along_axis(s, true_idx[:, None], axis=1)
    return (s > t).sum(1) + 0.5 * ((s == t).sum(1) - 1)


def top1(scores: np.ndarray, order: np.ndarray) -> np.ndarray:
    """Index (into the sorted classes) of the top-scoring class, selected on the ``order``-permuted columns.

    Mirrors ExPert-benchmarks ``score_pbulk_groups`` (``pred = _argtopk_chunked(V, 1)[:, 0]``, i.e.
    ``np.argpartition(-V, kth=0)`` over the seed-0-permuted class columns). Which of several EXACTLY tied maxima is
    returned depends on numpy's introselect (not necessarily the earliest column), exactly as in ExPert.
    """
    s = _floor(scores)[:, order]
    return order[np.argpartition(-s, 0, axis=1)[:, 0]]


def write_pbulk(meta: pd.DataFrame, scores: np.ndarray, classes_sorted: list[str], method: str,
                out: Path, order: np.ndarray | None = None) -> pd.DataFrame:
    """Rank ``scores`` [n_groups, C] and write the released pbulk_groups schema to ``out``.

    ``meta`` needs columns fold, split, dataset, label, n_cells (one row per group, aligned with ``scores``).
    """
    ci = {c: i for i, c in enumerate(classes_sorted)}
    t = meta["label"].map(ci).to_numpy()
    if np.isnan(t.astype(float)).any():
        raise ValueError("labels outside the class list")
    t = t.astype(np.int64)
    order = tie_order(classes_sorted) if order is None else order
    df = pd.DataFrame({
        "method": method,
        "fold": meta["fold"].astype(str).to_numpy(),
        "split": meta["split"].astype(str).to_numpy(),
        "dataset": meta["dataset"].astype(str).to_numpy(),
        "label": meta["label"].astype(str).to_numpy(),
        "thr": np.nan,
        "agg": "mean",
        "n_cells": meta["n_cells"].astype(np.int64).to_numpy(),
        "rank": true_rank(scores, t).astype(np.float32),
        "pred": np.asarray(classes_sorted, dtype=object)[top1(scores, order)],
        "C": np.int64(len(classes_sorted)),
    })
    for c in ("method", "fold", "split", "dataset", "label", "agg", "pred"):
        df[c] = df[c].astype("category")
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out, index=False)
    return df
