"""Validation metrics for choosing (k, tau): per-arm scorers on the validation conditions.

Both metrics use the same validation ground truth (the per-(perturbation, cell line) mean of the measured
validation responses, optionally restricted to the covered rows with ``keep``) and return
``score(pred [n_kept, G], k=None, tau=None) -> {arm: float}`` with arm in ``gene`` / ``compound`` (an arm
with nothing scorable is absent).

* ``corr_all``: macro over cell lines of the mean per-condition all-gene PearsonDelta (higher is better),
  by the vectorised scorer :func:`crest.eval.baselines_knn.data.fast_val_scorer` (the manuscript's; it agrees
  with the full systema scorer to ~1e-12, checked by the development test suite).
* ``rank``: discrimination rank (``mean_rank_pred_anchored_macro``, 0 = perfect, 0.5 = random; LOWER is
  better), computed with the test scorer's ranking core (:mod:`crest.eval.fast_rank`) on the validation
  predictions against the validation ground truth, per validation cell line, with each arm ranked among its
  own arm.
"""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from crest.eval.baselines_knn import data as D

ARMS = ("gene", "compound")

_log = logging.getLogger("crest.val_rank")
_log.setLevel(logging.CRITICAL)  # the shared scorer's per-call skip/failure messages would repeat for every (k, tau)


def _check_shape(pred, gt) -> np.ndarray:
    pred = np.asarray(pred)
    if pred.shape != gt.shape:
        raise ValueError(f"prediction has shape {pred.shape}; expected {gt.shape} "
                         "(rows = scored validation conditions, columns = genes)")
    return pred


def _build_corr_all(val, genes, keep, *, compound_names=None):
    """Validation Pearson Δ (:func:`crest.eval.baselines_knn.data.fast_val_scorer`)."""
    inner = D.fast_val_scorer(val, genes, keep=keep)

    def score(pred, _k=None, _tau=None) -> dict:
        return inner(pred, _k, _tau)

    score.index = getattr(inner, "index", None)
    return score


def _build_rank(val, genes, keep, *, compound_names=None):
    """Discrimination rank on the validation conditions (lower is better), numerically identical to
    :func:`score_retrieval_rank` on the same inputs but with the ground-truth side done once.

    ``build`` runs the shared ``align_cell_line`` once per validation cell line (on a finite placeholder
    prediction) to fix the shared perturbations, their order and the ground-truth gene filter, and
    slices the per-arm ground-truth frames. A call then only builds the prediction frames in that
    order and runs the same ranking core and aggregation. A prediction with non-finite values changes
    the gene filter, so that call goes through :func:`score_retrieval_rank` directly (which skips a
    failing stratum). In the cached path an exception raised by the ranking core propagates; only
    structurally unscorable pieces (a cell line without two shared perturbations, an arm with fewer than
    two perturbations in a cell line) are skipped, and these are reported once at build time.

    Arms are told apart by name, as in the test scorer: a perturbation is in the compound stratum when its
    name is a validation compound or in ``compound_names`` (the test scorer passes the run's compound names,
    ``retrieval_rank._compound_names``; a gene KO whose symbol is also a LINCS compound name, e.g. NPPB, is
    then ranked with the compounds). ``compound_names=None``: validation compounds only.

    Cell-line keys are ACH ids on both sides (no mapper). A gene-only validation set passes a sentinel
    compound-name set so the gene stratum is still reported as ``gene``."""
    from crest.eval.systema.evaluate import align_cell_line
    from crest.eval.systema.score_predictions import score_retrieval_rank

    idx, gt, mods = D.kept_condition_means(val, keep)
    perts = idx.get_level_values(0).to_numpy().astype(str)
    cell_of = idx.get_level_values(1).to_numpy()
    cells = sorted(set(cell_of))
    compound = set(perts[mods == "compound"])
    clash = compound & set(perts[mods == "gene"])
    if clash:
        raise ValueError(f"perturbation names used by both arms in validation (rank pools are keyed by "
                         f"name): {sorted(clash)[:5]}")
    names = (compound | set(map(str, compound_names or ()))) or {"\0no-compound"}
    gt64 = gt.astype(np.float64)
    gt_dict = {(str(p), str(c)): gt64[i] for i, (p, c) in enumerate(idx)}
    cols = [str(g) for g in genes]

    def direct(pred):
        pdf = pd.DataFrame(pred, index=idx, columns=cols)
        res, _ = score_retrieval_rank(pdf, gt_dict, cells, compound_names=names, metric="cosine",
                                      include_combined=False, mapper=None, log=_log)
        return res["_aggregate"]

    # per cell line: rows of idx, shared perts (in align order), kept columns, per-arm (mperts, gt frame)
    plan = []
    probe = pd.DataFrame(np.zeros(gt.shape, np.float32), index=idx, columns=cols)
    for cl in cells:
        aligned = align_cell_line(probe, gt_dict, cl, None, tag="retrieval_rank", logger=_log)
        if aligned is None:
            print(f"WARNING: validation rank: cell line {cl} is not scorable (skipped)", flush=True)
            continue
        pred_sub, gt_sub = aligned
        rows = np.where(cell_of == cl)[0]
        pos = rows[pd.Index(perts[rows]).get_indexer(pred_sub.index)]
        col_pos = np.asarray(pd.Index(cols).get_indexer(pred_sub.columns))
        pool = list(pred_sub.index)
        strata = {"gene": [q for q in pool if q not in names], "compound": [q for q in pool if q in names]}
        arms = [(m, mp, gt_sub.loc[mp]) for m, mp in strata.items() if len(mp) >= 2]
        for m, mp in strata.items():
            if 0 < len(mp) < 2:
                print(f"WARNING: validation rank: {m} arm of {cl} has {len(mp)} perturbation (skipped)", flush=True)
        plan.append((pos, col_pos, pred_sub.index, pred_sub.columns, arms))
    full_cols = len(cols)
    from crest.eval.fast_rank import compute_retrieval_rank_fast as rank_core

    def score(pred, _k=None, _tau=None) -> dict:
        pred = _check_shape(pred, gt)
        if not np.isfinite(pred).all():
            agg = direct(pred)
            return {a: float(agg[a]["mean_rank_pred_anchored_macro"]) for a in ARMS if a in agg}
        per_cl = []
        for pos, col_pos, pidx, pcols, arms in plan:
            block = pred[pos]
            if len(col_pos) < full_cols:
                block = block[:, col_pos]
            pred_sub = pd.DataFrame(block, index=pidx, columns=pcols)
            summ = {}
            for mod, mperts, gt_m in arms:
                ranks = rank_core(pred_sub.loc[mperts], gt_m, metric="cosine")
                summ[mod] = float(np.nanmean(ranks["rank_pred_anchored"].values))
            if summ:
                per_cl.append(summ)
        return {m: float(np.nanmean([s[m] for s in per_cl if m in s]))
                for m in ARMS if any(m in s for s in per_cl)}

    score.index = idx
    return score


#: validation metric name -> builder ``build(val, genes, keep, *, compound_names) -> score_fn``
VAL_METRICS = {"corr_all": _build_corr_all, "rank": _build_rank}


def build_metrics(val: D.Split, genes, keep, *, compound_names=None) -> dict:
    """``{name: score_fn}`` for both validation metrics (``corr_all``, ``rank``).

    ``compound_names`` extends the rank's compound stratum (see :func:`_build_rank`)."""
    return {n: b(val, genes, keep, compound_names=compound_names) for n, b in VAL_METRICS.items()}
