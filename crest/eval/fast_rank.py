"""Fast discrimination rank: the same numbers as the vendored PerturBench port, computed with BLAS.

The reference definition is :func:`perturbench_eval.compute_retrieval_rank`
(``evaluation/perturbench_eval/retrieval_rank.py``, ported from PerturBench, Altos Labs,
BSD-3-Clause). That file is **not modified**; this module is a separate implementation that must
reproduce it exactly (the development test suite checks that it does).

Why it is faster. The reference builds the full ``pred x gt`` cosine-distance matrix with
``scipy.spatial.distance.cdist``, a single-threaded C loop over all genes (10,174 here): ~20-30 min
per readout per run on LINCS. Cosine distance is ``1 - <p, g> / (|p| |g|)``, i.e. one matrix product
of row-normalised matrices, which multithreaded BLAS computes in seconds.

Why it is exact. The rank is a strict count, ``#{j : D[i, j] < D[i, i]}``, so only comparisons whose
two sides are within rounding error can change. The BLAS distances differ from ``cdist``'s by a few
ulps (~1e-15). So:

1. the self-match distances ``D[i, i]`` are computed with ``cdist`` itself, pair by pair (n pairs);
2. the full matrix is computed with BLAS;
3. every entry within ``tol`` (default 1e-9, orders of magnitude above the BLAS error) of the self
   distance it is compared against is recomputed with ``cdist``, so every comparison that could be
   affected by rounding is made on exactly the reference's numbers.

Zero-norm rows get NaN distances, as ``cdist`` gives them (and NaN never compares ``<``).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist

#: Comparisons closer than this are re-done with ``cdist``. BLAS-vs-cdist cosine differences are
#: ~1e-15 for unit-scale data, so 1e-9 leaves a margin of ~6 orders of magnitude.
DEFAULT_TOL = 1e-9


def _cdist_pairs(P: np.ndarray, G: np.ndarray, rows: np.ndarray, cols: np.ndarray) -> np.ndarray:
    """``cdist(P[r], G[c], 'cosine')`` for each listed (r, c) pair, grouped by row to amortise calls."""
    out = np.empty(len(rows), dtype=np.float64)
    if len(rows) == 0:
        return out
    order = np.argsort(rows, kind="stable")
    r_sorted = rows[order]
    bounds = np.flatnonzero(np.r_[True, r_sorted[1:] != r_sorted[:-1], True])
    for lo, hi in zip(bounds[:-1], bounds[1:]):
        idx = order[lo:hi]
        r = rows[idx[0]]
        out[idx] = cdist(P[r:r + 1], G[cols[idx]], metric="cosine")[0]
    return out


def cosine_distance_matrix(P: np.ndarray, G: np.ndarray) -> np.ndarray:
    """``1 - cos(P_i, G_j)`` via one BLAS product; NaN where either row has zero norm (as cdist)."""
    pn = np.linalg.norm(P, axis=1)
    gn = np.linalg.norm(G, axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        D = 1.0 - (P / pn[:, None]) @ (G / gn[:, None]).T
    D[pn == 0, :] = np.nan
    D[:, gn == 0] = np.nan
    return D


def compute_retrieval_rank_fast(
    pred: pd.DataFrame,
    gt_centroids: pd.DataFrame,
    *,
    metric: str = "cosine",
    tol: float = DEFAULT_TOL,
) -> pd.DataFrame:
    """Drop-in for :func:`perturbench_eval.compute_retrieval_rank` (same inputs, checks and output).

    Only ``metric="cosine"`` (the only metric CREST uses) has a fast path; any other metric is
    delegated to the reference implementation unchanged.
    """
    if metric != "cosine":
        from perturbench_eval import compute_retrieval_rank
        return compute_retrieval_rank(pred, gt_centroids, metric=metric)

    shared_cols = gt_centroids.columns.intersection(pred.columns)
    if len(shared_cols) == 0:
        raise ValueError("pred and gt_centroids share no columns")
    missing = [p for p in pred.index if p not in gt_centroids.index]
    if missing:
        raise ValueError(
            f"{len(missing)} perturbation(s) in pred have no GT centroid: "
            f"{missing[:5]}{'...' if len(missing) > 5 else ''}"
        )
    perts = list(pred.index)
    n = len(perts)
    if n < 2:
        return pd.DataFrame(
            {"rank_pred_anchored": np.nan, "rank_gt_anchored": np.nan},
            index=pd.Index(perts, name=pred.index.name),
        )
    # cdist converts its inputs to float64; do the same so step 1/3 see identical arrays.
    P = np.ascontiguousarray(pred.loc[perts, shared_cols].to_numpy(dtype=np.float64))
    G = np.ascontiguousarray(gt_centroids.loc[perts, shared_cols].to_numpy(dtype=np.float64))

    D = cosine_distance_matrix(P, G)
    diag = np.arange(n)
    self_dist = _cdist_pairs(P, G, diag, diag)           # exact reference self-match distances
    D[diag, diag] = self_dist

    # Entries close to the self distance they are compared against, in either direction.
    near_row = np.abs(D - self_dist[:, None]) <= tol      # pred-anchored comparisons (row i)
    near_col = np.abs(D - self_dist[None, :]) <= tol      # gt-anchored comparisons (column j)
    near = (near_row | near_col)
    near[diag, diag] = False
    r, c = np.nonzero(near)
    if len(r):
        D[r, c] = _cdist_pairs(P, G, r, c)

    rank_pred_anchored = (D < self_dist[:, None]).sum(axis=1) / (n - 1)
    rank_gt_anchored = (D < self_dist[None, :]).sum(axis=0) / (n - 1)
    return pd.DataFrame(
        {"rank_pred_anchored": rank_pred_anchored, "rank_gt_anchored": rank_gt_anchored},
        index=pd.Index(perts, name=pred.index.name),
    )
