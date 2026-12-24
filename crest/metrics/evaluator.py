"""Evaluation metrics for logFC predictions."""

from __future__ import annotations

import numpy as np
from scipy.stats import pearsonr
from sklearn.metrics import mean_squared_error


def evaluate_logfc(
    predictions: dict[str, np.ndarray],
    targets: dict[str, np.ndarray],
    top_k: int = 20,
) -> dict[str, float]:
    """
    Evaluate logFC predictions across perturbations.

    Args:
        predictions: {pert_name: predicted_logfc [n_genes]}
        targets:     {pert_name: true_logfc [n_genes]}
        top_k: Number of top DE genes to use for focused metrics.

    Returns:
        Dict of metric_name -> value.
    """
    shared = [p for p in predictions if p in targets]
    if not shared:
        return {}

    preds = np.stack([predictions[p] for p in shared])   # [n_perts, n_genes]
    trues = np.stack([targets[p] for p in shared])

    # Gene-level NaN mask: for each perturbation, evaluate only on non-NaN genes
    valid_genes = ~(np.isnan(preds) | np.isnan(trues))  # [n_perts, n_genes]

    # Per-perturbation Pearson (mean across perts)
    pearsons = []
    for i in range(len(shared)):
        mask = valid_genes[i]
        if mask.sum() >= 2:
            pearsons.append(pearsonr(preds[i][mask], trues[i][mask])[0])
    mean_pearson = float(np.nanmean(pearsons)) if pearsons else float("nan")

    # MSE (over all valid gene-perturbation pairs)
    flat_pred = preds[valid_genes]
    flat_true = trues[valid_genes]
    mse = float(mean_squared_error(flat_true, flat_pred)) if len(flat_pred) > 0 else float("nan")

    # Top-k Pearson (focus on strongly DE genes per perturbation)
    topk_pearsons = []
    for i in range(len(shared)):
        mask = valid_genes[i]
        p_i, t_i = preds[i][mask], trues[i][mask]
        top_idx = np.argsort(np.abs(t_i))[-top_k:]
        if len(top_idx) < 2:
            continue
        r, _ = pearsonr(p_i[top_idx], t_i[top_idx])
        topk_pearsons.append(r)
    mean_topk_pearson = float(np.nanmean(topk_pearsons)) if topk_pearsons else float("nan")

    # Cross-perturbation Pearson (flattened gene axis, measures gene-level consistency)
    r_cross = float(pearsonr(flat_pred, flat_true)[0]) if len(flat_pred) >= 2 else float("nan")

    return {
        "logfc_pearson_mean": mean_pearson,
        "logfc_pearson_top_k": mean_topk_pearson,
        "logfc_pearson_cross_pert": float(r_cross),
        "logfc_mse": mse,
    }
