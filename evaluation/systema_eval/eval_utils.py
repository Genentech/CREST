"""Helpers for the PearsonΔ metric: top-k DE selection and top-k set overlap.

Trimmed for the crest release to the two helpers ``metrics/pearson_delta.py`` uses. The upstream
module also carried AnnData centroid builders and shift/cosine summaries; crest passes
ground-truth centroids as DataFrames and never called them (see ``evaluation/README.md``).
"""
from __future__ import annotations

import numpy as np


def jaccard_similarity(list1, list2) -> float:
    """Jaccard similarity between two iterables (treated as sets)."""
    set1, set2 = set(list1), set(list2)
    if not set1 and not set2:
        return 0.0
    return len(set1 & set2) / len(set1 | set2)


def topk_de_indices(true_shift: np.ndarray, k: int) -> np.ndarray:
    """Indices of the top-k genes by absolute shift magnitude."""
    k = min(k, len(true_shift))
    return np.argsort(np.abs(true_shift))[-k:]
