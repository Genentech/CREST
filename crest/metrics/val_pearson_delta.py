"""Validation-time PearsonΔ for checkpoint selection.

Mirrors the evaluation metric (``systema_eval.metrics.compute_pearson_delta``, reported as
``corr_all``): within a reference group, the reference profile is the mean of the ground-truth
centroids of every perturbation in the group, and PearsonΔ for one perturbation is the Pearson
correlation of ``target - reference`` with ``prediction - reference`` across genes.

Groups are (cell line, modality), matching the per-modality, per-cell-line reporting of the
paper tables. The scalar is a macro mean: perturbations within a group, then groups.
"""
from __future__ import annotations

from collections.abc import Hashable, Mapping

import numpy as np


def _pearson(x: np.ndarray, y: np.ndarray) -> float:
    """Pearson r; NaN for fewer than two values or a zero-variance vector."""
    if x.size < 2:
        return float("nan")
    xc, yc = x - x.mean(), y - y.mean()
    den = np.sqrt((xc @ xc) * (yc @ yc))
    return float(xc @ yc / den) if den > 0 else float("nan")


def macro_pearson_delta(
    preds: Mapping[Hashable, np.ndarray],
    targets: Mapping[Hashable, np.ndarray],
    groups: Mapping[Hashable, Hashable],
) -> float:
    """Macro-averaged PearsonΔ over reference groups.

    Args:
        preds: key -> predicted profile, shape (G,). Keys are typically (perturbation, cell_line).
        targets: key -> ground-truth centroid, shape (G,); may contain NaN for unmeasured genes.
        groups: key -> reference-group id, typically (cell_line, modality).

    Returns:
        Mean over groups of the mean per-key PearsonΔ within the group. Within a group, genes
        that are non-finite in any target are dropped (as ``align_cell_line`` does at eval time).
        Keys missing from ``preds`` or ``targets``, NaN correlations, and groups with no finite
        correlation are skipped. NaN when nothing can be scored.
    """
    by_group: dict[Hashable, list[Hashable]] = {}
    for key, g in groups.items():
        if key in preds and key in targets:
            by_group.setdefault(g, []).append(key)

    group_means = []
    for keys in by_group.values():
        T = np.stack([np.asarray(targets[k], dtype=np.float64) for k in keys])
        P = np.stack([np.asarray(preds[k], dtype=np.float64) for k in keys])
        cols = np.isfinite(T).all(axis=0) & np.isfinite(P).all(axis=0)
        if cols.sum() < 2:
            continue
        T, P = T[:, cols], P[:, cols]
        ref = T.mean(axis=0)
        r = np.array([_pearson(T[i] - ref, P[i] - ref) for i in range(len(keys))])
        r = r[np.isfinite(r)]
        if r.size:
            group_means.append(float(r.mean()))
    return float(np.mean(group_means)) if group_means else float("nan")
