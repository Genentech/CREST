"""Encoder-agnostic neighbour search for the atlas-retrieval readouts (any query/key embedding).

The readout itself (eq:knn) is :func:`crest.eval.systema.knn_cache.knn_predict` (re-exported here as
:func:`predict` / :func:`weights`), so the CREST row and every baseline row go through the same neighbour
search and weighting. The neighbour cosines are rounded through float32 before they are returned, because
``knn_cache`` stores them as float32: for the same neighbour indices, :func:`predict` is then bit-identical
to ``knn_cache.predict_from_cache``.
"""
from __future__ import annotations

import numpy as np

from crest.eval.systema.knn_cache import knn_predict as predict  # noqa: F401  (re-export)
from crest.eval.systema.knn_cache import knn_weights as weights  # noqa: F401  (re-export)
from crest.eval.systema.knn_cache import topk_neighbors as topk

#: The manuscript's (k, T) selection grid (app:impl_atlas_readout); None = uniform mean.
K_GRID: tuple[int, ...] = (1, 5, 10, 20, 50, 100)
TAU_GRID: tuple[float | None, ...] = (0.03, 0.1, 0.3, None)
FIXED: tuple[int, float] = (50, 0.1)                                      # CREST's headline
K_MAX: int = max(K_GRID)


def _as_cache_cos(cos: np.ndarray) -> np.ndarray:
    """Round cosines through float32 (the cache's storage dtype); reject non-finite values."""
    if not np.isfinite(cos).all():
        raise ValueError(f"{int((~np.isfinite(cos)).any(axis=1).sum())} query rows have non-finite "
                         "cosines (NaN/inf in the query or key embeddings)")
    return cos.astype(np.float32).astype(np.float64)


def neighbors(Q: np.ndarray, K: np.ndarray, k_max: int = K_MAX) -> tuple[np.ndarray, np.ndarray]:
    """Top-``k_max`` cosine neighbours of each query row among the key rows (clamped to len(K))."""
    K = np.asarray(K, np.float64)
    if K.shape[0] == 0:
        raise ValueError("the atlas is empty: no key rows to retrieve from")
    k_max = min(int(k_max), int(K.shape[0]))
    idx, cos = topk(np.asarray(Q, np.float64), K, k_max)
    return idx, _as_cache_cos(cos)


def neighbors_by_group(Q: np.ndarray, q_groups, K: np.ndarray, k_groups,
                       k_max: int = K_MAX) -> tuple[np.ndarray, np.ndarray]:
    """Top-``k_max`` restricted to key rows in the query's own group; indices point into the full ``K``.

    Every query group must have at least ``k_max`` atlas rows in its own group; a smaller group
    raises instead of silently narrowing every group's neighbour list.
    """
    Q, K = np.asarray(Q, np.float64), np.asarray(K, np.float64)
    q_groups, k_groups = np.asarray(q_groups), np.asarray(k_groups)
    if len(Q) == 0:
        raise ValueError("no query rows (empty Q)")
    if K.shape[0] == 0:
        raise ValueError("the atlas is empty: no key rows to retrieve from")
    if len(q_groups) != len(Q):
        raise ValueError(f"len(q_groups)={len(q_groups)} != len(Q)={len(Q)}")
    if len(k_groups) != len(K):
        raise ValueError(f"len(k_groups)={len(k_groups)} != len(K)={len(K)}")
    k_max = int(k_max)
    groups = np.unique(q_groups)
    widths = {g: int((k_groups == g).sum()) for g in groups}
    empty = [g for g, w in widths.items() if w == 0]
    if empty:
        raise ValueError(f"query group(s) {empty} have no atlas rows in their own group")
    narrow = {str(g): w for g, w in widths.items() if w < k_max}
    if narrow:
        raise ValueError(f"atlas group(s) narrower than k_max={k_max}: {narrow} (group: width)")
    idx = np.empty((len(Q), k_max), np.int64)
    cos = np.empty((len(Q), k_max), np.float64)
    for g in groups:
        qi, ki = np.where(q_groups == g)[0], np.where(k_groups == g)[0]
        i, c = topk(Q[qi], K[ki], k_max)
        idx[qi], cos[qi] = ki[i], c
    return idx, _as_cache_cos(cos)
