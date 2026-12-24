"""General, task-agnostic systema PearsonΔ headline scoring.

Wraps :func:`systema_eval.run_systema_evaluation` to score ANY perturbation-response prediction
across a configurable set of gene-set **families** and **groups** (modality slices), macro-averaged
over held-out cell lines, and to emit a per-``(group, cell_line, perturbation, gene_set)``
long-format table for downstream stratification. Also computes the standard reference baselines
(global-mean, pert-mean, oracle) per gene-set family.

Model- and dataset-agnostic. The LINCS and perturb-seq "headlines" are just different arguments:

- **LINCS L1000:** ``gene_set_families={"lm": <978 landmark>, "ag": None}``
  (None = all genes), ``groups={"gene": <KO perts>, "compound": <compound perts>, "combined": None}``.
- **Perturb-seq:** ``gene_set_families={"all": None, "hvg": <hvg panel>}``, ``groups=None`` (single
  group). Nothing LINCS-specific is hardcoded here — families/groups are supplied by the caller.

Inputs are pandas DataFrames indexed by a ``(perturbation, cell_line)`` MultiIndex with gene columns
(predictions, ground-truth centroids, and — for baselines — the training responses). The metric core
(control-referenced PearsonΔ, top-k-DE by ``|true shift|``) is unchanged; this module only does the
families × groups × cell-line orchestration and the per-sample bookkeeping.
"""
from __future__ import annotations

from typing import Iterable, Mapping, Sequence

import numpy as np
import pandas as pd

from systema_eval.config import SystemaEvalConfig
from systema_eval.evaluate import run_systema_evaluation

_PERT = "perturbation"
_CELL = "cell_line"
_METRICS = ("corr_all", "corr_top_k_de", "mse_all", "mse_top_k_de", "jaccard_top_k")


# --------------------------------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------------------------------
def _check_index(df: pd.DataFrame, name: str) -> None:
    if not isinstance(df.index, pd.MultiIndex) or list(df.index.names) != [_PERT, _CELL]:
        raise ValueError(
            f"{name} must have a MultiIndex named ({_PERT!r}, {_CELL!r}); "
            f"got names={list(df.index.names)}"
        )


def _resolve_families(
    families: Mapping[str, Sequence[str] | None] | None, all_genes: pd.Index
) -> dict[str, list[str]]:
    """Map each family to the list of gene columns it covers (None/empty -> all genes)."""
    if not families:
        return {"all": list(all_genes)}
    out: dict[str, list[str]] = {}
    for name, genes in families.items():
        if genes is None:
            out[name] = list(all_genes)
        else:
            cols = [g for g in genes if g in all_genes]
            if not cols:
                raise ValueError(f"gene-set family {name!r} shares no genes with the data columns")
            out[name] = cols
    return out


def _resolve_groups(
    groups: Mapping[str, Iterable[str] | None] | None, all_perts: Iterable[str]
) -> dict[str, set | None]:
    """Map each group to a set of perturbation names (None = all perts, no filtering)."""
    if not groups:
        return {"all": None}
    return {name: (None if perts is None else set(perts)) for name, perts in groups.items()}


def _cfg(top_k_de: int) -> SystemaEvalConfig:
    return SystemaEvalConfig(top_k_de=top_k_de)


def _nanmean(values) -> float:
    """np.nanmean that returns NaN (no warning) when everything is NaN."""
    arr = np.asarray(values, dtype=float)
    return float(np.nanmean(arr)) if np.isfinite(arr).any() else float("nan")


def _macro_aggregate(per_sample: pd.DataFrame) -> dict[str, dict[str, float]]:
    """Macro over cell lines of the per-cell-line mean, per (group, gene_set)."""
    agg: dict[str, dict[str, float]] = {}
    if per_sample.empty:
        return agg
    for (grp, fam), sub in per_sample.groupby(["group", "gene_set"], sort=True):
        per_cell = sub.groupby(_CELL)[list(_METRICS)].mean()  # mean over perts within each cell line
        entry = {f"{m}_macro": _nanmean(per_cell[m]) for m in _METRICS}
        entry["n_cell_lines"] = int(per_cell.shape[0])
        entry["n_perturbations"] = int(sub[_PERT].nunique())
        agg[f"{grp}::{fam}"] = entry
    return agg


def _score_one(pred_cl: pd.DataFrame, gt_cl: pd.DataFrame, cols: list[str], top_k_de: int):
    """PearsonΔ per perturbation for one (cell line, group) slice restricted to `cols`."""
    res = run_systema_evaluation(pred_cl[cols], gt_cl[cols], _cfg(top_k_de))
    return res.pearson_delta  # index=perturbation, cols=_METRICS


# --------------------------------------------------------------------------------------------------
# core scoring
# --------------------------------------------------------------------------------------------------
def score_headline(
    pred: pd.DataFrame,
    gt: pd.DataFrame,
    *,
    gene_set_families: Mapping[str, Sequence[str] | None] | None = None,
    groups: Mapping[str, Iterable[str] | None] | None = None,
    test_cell_lines: Sequence[str] | None = None,
    top_k_de: int = 20,
) -> dict:
    """Score a prediction across gene-set families × groups × cell lines.

    Args:
        pred: predicted profiles, MultiIndex ``(perturbation, cell_line)`` × genes.
        gt: ground-truth centroids, same index/columns convention as ``pred``.
        gene_set_families: ``{name: gene-name list or None}`` (None = all genes). Default: one
            "all" family over every column.
        groups: ``{name: perturbation-name iterable or None}`` (None = all perts). Default: one
            "all" group. Use e.g. ``{"gene": ..., "compound": ..., "combined": None}``.
        test_cell_lines: which cell lines to score (default: all in ``gt``).
        top_k_de: k for the top-k-DE variant.

    Returns:
        ``{"per_sample": DataFrame, "aggregate": {"<group>::<family>": {...macros...}}}``.
        ``per_sample`` is long: one row per ``(group, cell_line, perturbation, gene_set)`` with
        ``corr_all, corr_top_k_de, mse_all, mse_top_k_de, jaccard_top_k, n_genes`` — a NaN in
        ``corr_*`` marks a (near-)constant shift vector (kept, not dropped, so callers can audit).
    """
    _check_index(pred, "pred")
    _check_index(gt, "gt")
    families = _resolve_families(gene_set_families, pred.columns)
    grp_map = _resolve_groups(groups, pred.index.get_level_values(_PERT))
    cells = list(test_cell_lines) if test_cell_lines is not None else sorted(
        gt.index.get_level_values(_CELL).unique()
    )

    rows: list[dict] = []
    for grp, gperts in grp_map.items():
        for cl in cells:
            if cl not in gt.index.get_level_values(_CELL) or cl not in pred.index.get_level_values(_CELL):
                continue
            pred_cl = pred.xs(cl, level=_CELL)
            gt_cl = gt.xs(cl, level=_CELL)
            perts = [p for p in pred_cl.index if p in gt_cl.index and (gperts is None or p in gperts)]
            if not perts:
                continue
            pred_clg, gt_clg = pred_cl.loc[perts], gt_cl.loc[perts]
            for fam, cols in families.items():
                pdlt = _score_one(pred_clg, gt_clg, cols, top_k_de)
                for pert, r in pdlt.iterrows():
                    rows.append({
                        "group": grp, _CELL: cl, _PERT: pert, "gene_set": fam,
                        "n_genes": len(cols),
                        **{m: float(r[m]) for m in _METRICS},
                    })
    per_sample = pd.DataFrame(rows, columns=["group", _CELL, _PERT, "gene_set", "n_genes", *_METRICS])
    return {"per_sample": per_sample, "aggregate": _macro_aggregate(per_sample)}


# --------------------------------------------------------------------------------------------------
# reference baselines (per gene-set family)
# --------------------------------------------------------------------------------------------------
def _broadcast_pred(index: pd.MultiIndex, columns: pd.Index, vec_for_pert) -> pd.DataFrame:
    """Build a prediction whose row for (pert, cell) is vec_for_pert(pert)."""
    data = np.vstack([vec_for_pert(p) for (p, _c) in index])
    return pd.DataFrame(data, index=index, columns=columns)


def _knn_topk(query: np.ndarray, keys: np.ndarray, k: int) -> np.ndarray:
    """Row-centered cosine top-k: indices into `keys` for each row of `query` ([Q, k])."""
    def _unit(m):
        m = m - m.mean(axis=1, keepdims=True)
        n = np.linalg.norm(m, axis=1, keepdims=True)
        return m / np.clip(n, 1e-12, None)
    sims = _unit(query) @ _unit(keys).T           # [Q, K]
    k = min(k, keys.shape[0])
    return np.argsort(-sims, axis=1)[:, :k]


def reference_baselines(
    train: pd.DataFrame,
    gt: pd.DataFrame,
    *,
    gene_set_families: Mapping[str, Sequence[str] | None] | None = None,
    groups: Mapping[str, Iterable[str] | None] | None = None,
    test_cell_lines: Sequence[str] | None = None,
    top_k_de: int = 20,
    which: Sequence[str] = ("global_mean", "pert_mean", "oracle"),
    oracle_k: Sequence[int] = (1, 10),
) -> dict:
    """Compute reference baselines per gene-set family (the 'bar to beat').

    - ``global_mean``: single mean over all training rows, broadcast to every test sample.
    - ``pert_mean``:   per-perturbation mean over training rows (fallback: global mean).
    - ``oracle``:      retrieval ceiling — for each test sample, mean of the top-k training raw
      responses ranked by row-centered correlation of true shifts **restricted to that family's
      genes** (peeks at ground truth; upper bound, per family and per k).

    Args:
        train: training responses, MultiIndex ``(perturbation, cell_line)`` × genes.
        gt: test ground-truth centroids, same convention.
        (others as in :func:`score_headline`.)

    Returns:
        ``{"per_sample": DataFrame (with a 'baseline' column), "aggregate": {baseline: {..}}}``.
    """
    _check_index(train, "train")
    _check_index(gt, "gt")
    families = _resolve_families(gene_set_families, gt.columns)
    cells = list(test_cell_lines) if test_cell_lines is not None else sorted(
        gt.index.get_level_values(_CELL).unique()
    )
    genes = list(gt.columns)
    test_index = gt.loc[gt.index.get_level_values(_CELL).isin(cells)].index

    per_sample_frames: list[pd.DataFrame] = []
    aggregate: dict[str, dict] = {}

    # --- constant-vector baselines: build a prediction, reuse score_headline ---
    gm = np.nanmean(train.values.astype(np.float64), axis=0)
    gm = np.nan_to_num(gm, nan=0.0)
    if "global_mean" in which:
        pred = _broadcast_pred(test_index, gt.columns, lambda p: gm)
        r = score_headline(pred, gt, gene_set_families=gene_set_families, groups=groups,
                           test_cell_lines=cells, top_k_de=top_k_de)
        r["per_sample"]["baseline"] = "global_mean"
        per_sample_frames.append(r["per_sample"]); aggregate["global_mean"] = r["aggregate"]

    if "pert_mean" in which:
        pmv = {p: sub.values.mean(0) for p, sub in train.groupby(level=_PERT)}
        pred = _broadcast_pred(test_index, gt.columns, lambda p: pmv.get(p, gm))
        r = score_headline(pred, gt, gene_set_families=gene_set_families, groups=groups,
                           test_cell_lines=cells, top_k_de=top_k_de)
        r["per_sample"]["baseline"] = "pert_mean"
        per_sample_frames.append(r["per_sample"]); aggregate["pert_mean"] = r["aggregate"]

    # --- oracle: family-specific ranking, so scored per (family, cell) directly ---
    if "oracle" in which:
        grp_map = _resolve_groups(groups, gt.index.get_level_values(_PERT))
        rows: list[dict] = []
        for fam, cols in families.items():
            col_idx = [genes.index(c) for c in cols]
            keys_raw = train[cols].values.astype(np.float64)           # [K, |fam|]
            for cl in cells:
                if cl not in gt.index.get_level_values(_CELL):
                    continue
                gt_cl = gt.xs(cl, level=_CELL)
                for grp, gperts in grp_map.items():
                    perts = [p for p in gt_cl.index if gperts is None or p in gperts]
                    if not perts:
                        continue
                    gt_clg = gt_cl.loc[perts]
                    ref = gt_clg[cols].values.astype(np.float64).mean(0)
                    dte = gt_clg[cols].values.astype(np.float64) - ref  # test true shifts [P, |fam|]
                    keys_delta = keys_raw - ref                          # train shifts vs this cell's ref
                    nbr = _knn_topk(dte, keys_delta, max(oracle_k))      # [P, maxk]
                    for k in oracle_k:
                        pred_vals = np.vstack([keys_raw[nbr[i, :k]].mean(0) for i in range(len(perts))])
                        pred_df = pd.DataFrame(pred_vals, index=perts, columns=cols)
                        pdlt = run_systema_evaluation(pred_df, gt_clg[cols], _cfg(top_k_de)).pearson_delta
                        for pert, rr in pdlt.iterrows():
                            rows.append({
                                "baseline": f"oracle_k{k}", "group": grp, _CELL: cl,
                                _PERT: pert, "gene_set": fam, "n_genes": len(cols),
                                **{m: float(rr[m]) for m in _METRICS},
                            })
        if rows:
            ops = pd.DataFrame(rows)
            per_sample_frames.append(ops)
            for bl, sub in ops.groupby("baseline"):
                aggregate[bl] = _macro_aggregate(sub)

    per_sample = (
        pd.concat(per_sample_frames, ignore_index=True) if per_sample_frames else pd.DataFrame()
    )
    return {"per_sample": per_sample, "aggregate": aggregate}
