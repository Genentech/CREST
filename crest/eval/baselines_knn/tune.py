"""(k, T) selection for the softmax-kNN readout on the validation line (app:impl_atlas_readout).

One rule, :func:`select_rule`; :func:`tune` evaluates the two validation metrics (``corr_all`` = validation
Pearson Δ, ``rank`` = validation discrimination rank) on a grid of (k, tau) points and applies the rule per
perturbation group (modality): grid points are ranked by validation Pearson Δ (descending) and by validation
discrimination rank (ascending), the smallest rank sum wins, ties go to the better discrimination rank, then
smaller k, then larger tau (uniform = largest).

Two grids, both over ``readout.K_GRID`` x ``readout.TAU_GRID`` (:func:`grid_points`):

* the PRODUCT grid (``distinct=False``, 24 points: k = 1 entered once per tau, all identical). ``run_baseline``
  selects over it: the Table 2 (``tab:systema_main``) and ``tab:knn_readouts`` cells.
* the DISTINCT grid (``distinct=True``, 21 points: k = 1 entered once, as uniform). ``reselect`` selects over
  it: the ``tuned_both`` cells of the scaling figure (``fig:scaling``).

The rank sum is taken against the whole grid, so the two grids can pick different points (6 of 130 arm
selections of the stored Table 2 cells); they are not interchangeable.
"""
from __future__ import annotations

import math
from typing import Callable

import numpy as np
import pandas as pd

from crest.eval.baselines_knn.readout import K_GRID, TAU_GRID, predict

ScoreFn = Callable[[np.ndarray, int, "float | None"], dict]

#: select_rule's metric name -> validation-metric name (``val_metrics.VAL_METRICS``)
METRIC_OF = {"pearson": "corr_all", "rank": "rank"}


def _tau_key(tau: float | None) -> float:
    return math.inf if tau is None else float(tau)


def select_rule(rows: list[dict]) -> dict | None:
    """Pick one grid point from ``rows = [{k, tau, pearson, rank}]`` (one group) by the manuscript's rule.

    Minimises (rank of Pearson Δ, descending) + (rank of the rank metric, ascending) + 1e-6 x the latter
    (average ranks over ``rows``), i.e. ties go to the better discrimination rank. Remaining ties: smaller k,
    then larger tau (uniform = largest). Rows with a NaN/None in either metric are dropped. Returns
    ``{k, tau, score, pearson, rank}`` (``score`` = the minimised key) or None when no row is usable.
    """
    def ok(v):
        return v is not None and not math.isnan(v)

    rows = [r for r in rows if ok(r.get("pearson")) and ok(r.get("rank"))]
    if not rows:
        return None
    p = np.array([r["pearson"] for r in rows], float)
    q = np.array([r["rank"] for r in rows], float)
    rq = pd.Series(q).rank(ascending=True).to_numpy()
    key = pd.Series(p).rank(ascending=False).to_numpy() + rq + 1e-6 * rq
    i = min(range(len(rows)), key=lambda j: (key[j], rows[j]["k"], -_tau_key(rows[j]["tau"])))
    r = rows[i]
    return {"k": r["k"], "tau": r["tau"], "score": float(key[i]), "pearson": r.get("pearson"),
            "rank": r.get("rank")}


def grid_points(k_grid=K_GRID, tau_grid=TAU_GRID, *, distinct: bool = False):
    """``(k, tau)`` over k x tau; ``distinct``: k = 1 once (as uniform; every weighting of one neighbour is
    identical) instead of once per tau."""
    for k in k_grid:
        for tau in ((None,) if distinct and int(k) == 1 else tau_grid):
            yield int(k), tau


def select_groups(grid: list[dict]) -> dict:
    """``{group: select_rule(...)}`` over grid rows ``{k, tau, scores: {metric: {group: value}}}``."""
    groups = sorted({g for r in grid for s in r["scores"].values() for g in s})
    best = {}
    for g in groups:
        b = select_rule([{"k": r["k"], "tau": r["tau"],
                          **{m: r["scores"].get(METRIC_OF[m], {}).get(g) for m in METRIC_OF}} for r in grid])
        if b is not None:
            best[g] = b
    return best


def tune(idx: np.ndarray, cos: np.ndarray, S_atlas: np.ndarray, score_fns: dict, *,
         k_grid=K_GRID, tau_grid=TAU_GRID, distinct: bool = False) -> dict:
    """Score every grid point with ``k <= idx.shape[1]`` and select per group by :func:`select_rule`.

    ``score_fns = {metric: fn(pred, k, tau) -> {group: value}}`` must hold ``corr_all`` and ``rank``
    (``val_metrics.build_metrics``). Returns ``{"grid": [{k, tau, scores: {metric: {group: value}}}], "best":
    {group: {k, tau, score, pearson, rank}}, "skipped_k"}``; ``skipped_k`` are grid values wider than the stored
    neighbour lists.
    """
    missing = sorted(set(METRIC_OF.values()) - set(score_fns))
    if missing:
        raise ValueError(f"selection needs validation metric(s) {missing}")
    grid, skipped = [], []
    for k, tau in grid_points(k_grid, tau_grid, distinct=distinct):
        if k > idx.shape[1]:
            if k not in skipped:
                skipped.append(k)
            continue
        pred = predict(idx, cos, S_atlas, k, tau)
        grid.append({"k": k, "tau": tau, "scores": {m: fn(pred, k, tau) for m, fn in score_fns.items()}})
    if not grid:
        raise ValueError(f"empty (k, tau) grid: k_grid={tuple(k_grid)}, tau_grid={tuple(tau_grid)}, "
                         f"{idx.shape[1]} stored neighbours")
    return {"grid": grid, "best": select_groups(grid), "skipped_k": skipped}


def choice_for(best: dict, group: str, *, fallback: str = "gene") -> dict:
    """The tuned (k, tau) for ``group``; otherwise borrowed (``borrowed_from``) from ``fallback`` if
    tuned, else from the first tuned group in sorted order. Raises only if nothing was tuned."""
    if group in best:
        return dict(best[group])
    if not best:
        raise ValueError(f"no tuned choice for {group!r}: nothing was tuned on validation")
    src = fallback if fallback in best else sorted(best)[0]
    return {**best[src], "borrowed_from": src}


def edge_flags(best: dict, k_grid, tau_grid) -> dict:
    """Per group: is the tuned k / tau on the edge of the searched grid?

    ``k_edge``: best k is the grid's smallest or largest k. ``tau_edge``: best tau is the smallest
    tau or the largest one (``None`` = uniform counts as the largest). A one-value axis is all edge.
    """
    ks = [int(k) for k in k_grid]
    ts = [_tau_key(t) for t in tau_grid]
    k_edges, t_edges = {min(ks), max(ks)}, {min(ts), max(ts)}
    return {g: {"k_edge": int(b["k"]) in k_edges, "tau_edge": _tau_key(b["tau"]) in t_edges}
            for g, b in best.items()}


def tau_label(tau: float | None) -> str:
    """Table label of a tau: ``"uniform"`` for ``None``, else ``repr(float)`` (round-trips exactly)."""
    return "uniform" if tau is None else repr(float(tau))


GRID_COLUMNS = ["k", "tau", "arm", "metric", "value"]


def grid_table(grid: list[dict]) -> pd.DataFrame:
    """Long table (``k, tau, arm, metric, value``) of a :func:`tune` grid (``tuning_grid.parquet``)."""
    rows = [{"k": int(r["k"]), "tau": tau_label(r["tau"]), "arm": str(arm), "metric": str(m),
             "value": float("nan") if v is None else float(v)}
            for r in grid for m, per_arm in r["scores"].items() for arm, v in per_arm.items()]
    return pd.DataFrame(rows, columns=GRID_COLUMNS)
