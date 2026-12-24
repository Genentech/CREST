"""Main evaluation entry point for systema-eval."""
from __future__ import annotations

import pandas as pd

from systema_eval.config import SystemaEvalConfig
from systema_eval.metrics import compute_pearson_delta
from systema_eval.results import SystemaEvalResult


def run_systema_evaluation(
    predictions: pd.DataFrame,
    ground_truth: pd.DataFrame,
    config: SystemaEvalConfig | None = None,
) -> SystemaEvalResult:
    """Evaluate predictions with systema's PearsonΔ / PearsonΔk metric.

    Predictions and ground truth must be in the same numeric space (e.g., both raw
    expression OR both delta-from-control). The metric is translation-invariant under
    a shift shared by both inputs, so the choice does not affect numbers — only that
    they're consistent with each other.

    Args:
        predictions: DataFrame [perturbations × genes].
        ground_truth: DataFrame [perturbations × genes] of ground-truth centroids. The PearsonΔ
            reference is the mean over *all* of its rows, not only those shared with
            ``predictions``.
        config: SystemaEvalConfig. Uses defaults if None.

    Returns:
        SystemaEvalResult with the PearsonΔ DataFrame and an aggregate summary.
    """
    if config is None:
        config = SystemaEvalConfig()

    if not isinstance(ground_truth, pd.DataFrame):
        raise TypeError(
            f"ground_truth must be a DataFrame of centroids, got {type(ground_truth).__name__} "
            "(the upstream AnnData path was not vendored; see evaluation/README.md)"
        )
    gt_centroids = ground_truth

    shared_cols = gt_centroids.columns.intersection(predictions.columns)
    if len(shared_cols) == 0:
        raise ValueError(
            "predictions.columns share no entries with ground-truth gene names"
        )
    shared_perts = predictions.index.intersection(gt_centroids.index)
    if len(shared_perts) == 0:
        raise ValueError(
            "predictions.index shares no entries with ground-truth perturbations"
        )
    pred = predictions.loc[shared_perts, shared_cols]
    gt_centroids_full = gt_centroids[shared_cols]
    gt_centroids_aligned = gt_centroids_full.loc[shared_perts]

    result = SystemaEvalResult()
    summary: dict[str, float] = {"n_perturbations_scored": len(pred)}

    reference = gt_centroids_full.values.mean(axis=0)
    result.pearson_delta = compute_pearson_delta(
        gt_centroids=gt_centroids_aligned,
        pred=pred,
        reference=reference,
        top_k=config.top_k_de,
    )
    for col in ("corr_all", "corr_top_k_de"):
        vals = result.pearson_delta[col].dropna()
        if len(vals):
            summary[f"mean_{col}"] = float(vals.mean())

    result.summary = summary
    return result
