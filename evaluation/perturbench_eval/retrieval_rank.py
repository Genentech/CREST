"""Retrieval rank: per-perturbation identifiability score, in both directions.

Given predicted and ground-truth perturbation profiles over a shared pool of perturbations, build
the perturbation x perturbation distance matrix ``D[i, j] = dist(pred_i, gt_j)`` and, for each
perturbation, report where its *correct* match falls in the sorted candidate list — normalized to
``[0, 1]`` (**0 = perfect, 0.5 = random, lower is better**). Two directions are reported:

- ``rank_pred_anchored``: fix a **prediction** as the query and rank all ground-truth candidates.
  "Does the model's prediction for perturbation p look most like p's own true profile, versus every
  other perturbation's true profile?"
- ``rank_gt_anchored``: fix a **ground-truth** profile as the query and rank all prediction
  candidates (the *transposed* matrix). "Given the true outcome of perturbation p, does the model's
  own prediction for p score better against it than its predictions for every other perturbation?"

Ranks are computed *within the perturbation pool passed in* — the candidate/background set is exactly
``pred.index``/``gt_centroids.index``, so slicing by modality/group/gene-set upstream changes (and
correctly scopes) the difficulty. The theoretical null for a random model is 0.5 in both directions.

Ported from perturbench (``pairwise_metric_helper`` / ``rank_helper`` in
``perturbench.analysis.benchmarks.metrics``; Altos Labs, BSD-3-Clause). Here the rank is computed as
a deterministic strict-less-than count (no tie-shuffle RNG), which matches the source's expected
value while staying reproducible.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist


def compute_retrieval_rank(
    pred: pd.DataFrame,
    gt_centroids: pd.DataFrame,
    *,
    metric: str = "cosine",
) -> pd.DataFrame:
    """Normalized retrieval rank per perturbation, prediction- and ground-truth-anchored.

    Args:
        pred: DataFrame [perturbations × genes], predicted post-perturbation profiles.
        gt_centroids: DataFrame [perturbations × genes], ground-truth centroids.
            All perturbations in ``pred.index`` must also appear in ``gt_centroids.index``.
        metric: any distance accepted by :func:`scipy.spatial.distance.cdist`
            (e.g. ``"cosine"``, ``"euclidean"``, ``"correlation"``). Ranking is always by
            *ascending* distance, so similarities are expressed as their distance complement
            (``"cosine"`` = cosine distance).

    Returns:
        pd.DataFrame indexed by perturbation with columns ``rank_pred_anchored`` and
        ``rank_gt_anchored``, values in ``[0, 1]`` (0 = perfect, 0.5 = random, lower = better).
        If fewer than two perturbations are shared, both columns are NaN (rank is undefined
        without other candidates).
    """
    shared_cols = gt_centroids.columns.intersection(pred.columns)
    if len(shared_cols) == 0:
        raise ValueError("pred and gt_centroids share no columns")

    missing = [p for p in pred.index if p not in gt_centroids.index]
    if missing:
        raise ValueError(
            f"{len(missing)} perturbation(s) in pred have no GT centroid: "
            f"{missing[:5]}{'...' if len(missing) > 5 else ''}"
        )

    # Align both frames to the same perturbation order so the diagonal is the self-match.
    perts = list(pred.index)
    pred_aligned = pred.loc[perts, shared_cols]
    gt_aligned = gt_centroids.loc[perts, shared_cols]

    n = len(perts)
    if n < 2:
        return pd.DataFrame(
            {"rank_pred_anchored": np.nan, "rank_gt_anchored": np.nan},
            index=pd.Index(perts, name=pred.index.name),
        )

    # D[i, j] = distance(pred_i, gt_j); diagonal = self-match distance.
    distances = cdist(pred_aligned.values, gt_aligned.values, metric=metric)
    self_dist = np.diag(distances)

    # Prediction-anchored: fix row i (a prediction), rank GT candidates (columns).
    rank_pred_anchored = (distances < self_dist[:, None]).sum(axis=1) / (n - 1)
    # Ground-truth-anchored (transposed): fix column j (a GT profile), rank prediction candidates.
    rank_gt_anchored = (distances < self_dist[None, :]).sum(axis=0) / (n - 1)

    return pd.DataFrame(
        {
            "rank_pred_anchored": rank_pred_anchored,
            "rank_gt_anchored": rank_gt_anchored,
        },
        index=pd.Index(perts, name=pred.index.name),
    )
