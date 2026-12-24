"""PearsonΔ / PearsonΔk metrics on shift profiles.

The shift is computed as profile - reference, where reference is the mean of perturbation
centroids (perturbed-centroid average). PearsonΔ correlates true vs predicted shift across
all genes; PearsonΔk restricts to the top-k differentially expressed genes (by |true shift|).

Bug fix vs source: original referenced an undefined ``top20_de_idxs`` — here the indices are
an explicit argument computed once per perturbation by the caller from GT shifts.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import pearsonr

from systema_eval.eval_utils import jaccard_similarity, topk_de_indices


def _safe_pearson(x: np.ndarray, y: np.ndarray) -> float:
    """Pearson r tolerant of zero-variance vectors (returns NaN rather than warning)."""
    if x.size < 2 or np.std(x) == 0 or np.std(y) == 0:
        return float("nan")
    return float(pearsonr(x, y)[0])


def compute_pearson_delta(
    gt_centroids: pd.DataFrame,
    pred: pd.DataFrame,
    reference: np.ndarray,
    top_k: int = 20,
) -> pd.DataFrame:
    """Compute PearsonΔ / Δk and MSE / MSEk per perturbation.

    Args:
        gt_centroids: DataFrame [perturbations × genes], ground-truth post-perturbation centroids.
        pred: DataFrame [perturbations × genes], predicted post-perturbation profiles. Must share
            columns with gt_centroids; index entries not in gt_centroids are ignored.
        reference: 1D array (n_genes,), the reference profile (typically the mean of GT centroids).
        top_k: k for the top-k DE variants. The top-k indices are picked per-perturbation from
            the magnitude of the true shift.

    Returns:
        DataFrame indexed by perturbation with columns
        ``corr_all``, ``corr_top_k_de``, ``mse_all``, ``mse_top_k_de``, ``jaccard_top_k``.
        ``jaccard_top_k`` compares the top-k DE gene sets between true and predicted shifts.
    """
    if reference.shape[0] != gt_centroids.shape[1]:
        raise ValueError(
            f"reference width {reference.shape[0]} does not match gt_centroids "
            f"width {gt_centroids.shape[1]}"
        )
    shared_cols = gt_centroids.columns.intersection(pred.columns)
    if len(shared_cols) == 0:
        raise ValueError("gt_centroids and pred share no columns")
    if not shared_cols.equals(gt_centroids.columns):
        keep_idx = gt_centroids.columns.get_indexer(shared_cols)
        reference = reference[keep_idx]
        gt_centroids = gt_centroids[shared_cols]
    pred = pred.loc[pred.index.intersection(gt_centroids.index), shared_cols]

    rows = []
    for pert in pred.index:
        true_profile = gt_centroids.loc[pert].values
        pred_profile = pred.loc[pert].values

        delta_true = true_profile - reference
        delta_pred = pred_profile - reference

        top_idxs_true = topk_de_indices(delta_true, top_k)
        top_idxs_pred = topk_de_indices(delta_pred, top_k)

        corr_all = _safe_pearson(delta_true, delta_pred)
        corr_topk = _safe_pearson(delta_true[top_idxs_true], delta_pred[top_idxs_true])
        mse_all = float(np.mean((delta_true - delta_pred) ** 2))
        mse_topk = float(
            np.mean((delta_true[top_idxs_true] - delta_pred[top_idxs_true]) ** 2)
        )
        jacc = jaccard_similarity(top_idxs_true.tolist(), top_idxs_pred.tolist())

        rows.append({
            "perturbation": pert,
            "corr_all": corr_all,
            "corr_top_k_de": corr_topk,
            "mse_all": mse_all,
            "mse_top_k_de": mse_topk,
            "jaccard_top_k": jacc,
        })

    return pd.DataFrame(rows).set_index("perturbation")
