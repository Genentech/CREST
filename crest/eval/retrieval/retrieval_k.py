"""Response-anchored retrieval@k for every family, from saved predictions.

One scorer for every row of the retrieval tables (``collate_retrieval_main``): every family is
aligned to the shared GT index (``ctx["gt"]``) and scored with
:func:`crest.metrics.contrastive_metrics.fixed_set_retrieval_at_k` under one anchoring direction and
one fixed 1000-candidate pool (self + 999 sampled negatives, seed 42). Each artifact
(``results.json``) carries three axes, pooled at the top level and per modality under
``by_modality``:

* condition retrieval (negatives from every other row),
* perturbation retrieval within the query's cell line (``perturbation_within_cl``),
* cell-line retrieval (:func:`cellline_retrieval`),

plus the prediction-anchored direction as a diagnostic (``prediction_anchored``), ``n_scored``
and the alignment shortfalls.

**Direction.** Response-anchored: the query is the *measured* response and the candidates are
predictions. ``fixed_set_retrieval_at_k`` is role-symmetric (first argument = query), so the whole
choice is the argument order in :func:`score_retrieval_k`, and it is stamped into every artifact as
``direction: response_anchored``.

**Spaces.** CREST is scored in its learned 128-d code space (``--kind contrastive`` ->
``eval/retrieval_k_code/``: query ``z_lfc``, candidates ``z``); every other family in 10,174-gene
expression space. ``--kind deep`` on a CREST run gives its expression-space number, which
equals the code-space one (the decode is the transpose of an isometry).

The reference lines (``pert_mean`` / ``global_mean``) are not scored: their predictions are
identical across every row sharing a perturbation, so there is no identity to retrieve.

Usage (CPU)::

    $PY -m crest.eval.retrieval.retrieval_k --kind deep      --run $CREST_EXP_ROOT/cv5_s1_mse_s85
    $PY -m crest.eval.retrieval.retrieval_k --kind contrastive --run $CREST_EXP_ROOT/cv5_s1_final_s85
    $PY -m crest.eval.retrieval.retrieval_k --kind classical --model rf --seed 0 --pert_repr lincs_pca
    $PY -m crest.eval.retrieval.retrieval_k --kind tabicl    --seed 42       --pert_repr lincs_pca

``--out-dir D`` writes ``D/results.json`` instead of the family's default directory (used for runs whose own
``eval/`` must not be rewritten, e.g. the PertOmni-style encoder rows of ``tab:retrieval`` / ``tab:robustness``).
"""
from __future__ import annotations

import argparse
import json
import logging
import os

import numpy as np
import pandas as pd

from crest.metrics.contrastive_metrics import (
    macro_over_line_and_stratum,
    fixed_set_retrieval_at_k,
    perturbation_retrieval_within_cl,
)
from crest.eval.retrieval.retrieval_rank import _classical_pred, _deep_pred, _tabicl_pred
from crest.eval._paths import exp_root as _exp_root
from crest.eval.systema.score_predictions import load_run_context
from crest.baselines.featurization import PERT_REPR, REPR_TAG, add_pert_repr_arg

log = logging.getLogger("retrieval_k")

KS = (1, 10)
NEG_SIZE = 999          # 1000-candidate pool (self + 999), matching the contrastive convention
RNG_SEED = 42

#: The two arms, in reporting order. Both must be present in anything scored here — see
#: :func:`_score_by_modality` for why a missing arm is an error rather than an omission.
MODALITIES = ("gene", "compound")


def modality_series(ctx: dict) -> pd.Series:
    """Label every GT row ``gene`` or ``compound``, indexed by ``(perturbation, cell_line)``.

    ``load_run_context`` exposes the arms two ways: ``ctx["groups"]`` as *sets of perturbation
    names*, and ``ctx["gt_gene"]`` / ``ctx["gt_compound"]`` as already-split frames. The frames are
    the right source here — they are the same objects the accuracy scorer splits on, so the
    retrieval table's notion of "the gene arm" cannot drift from the prediction table's.
    """
    parts = [pd.Series(label, index=frame.index, dtype=object)
             for label, frame in (("gene", ctx.get("gt_gene")), ("compound", ctx.get("gt_compound")))
             if frame is not None and len(frame)]
    if not parts:
        raise SystemExit("context carries neither a gene nor a compound GT frame — cannot label "
                         "modalities. Wrong split dir?")
    return pd.concat(parts).reindex(ctx["gt"].index).rename("modality")


def _l2(a: np.ndarray) -> np.ndarray:
    return a / np.clip(np.linalg.norm(a, axis=1, keepdims=True), 1e-12, None)


def cellline_retrieval(q: pd.DataFrame, c: pd.DataFrame, strata: pd.Series | None = None) -> dict:
    """Third axis — given the perturbation, is the right cell line retrieved?

    For each measured row ``(p, cell)``, the candidates are the *predictions* for that same
    perturbation in every cell line it was measured in, and a hit means the prediction for ``cell``
    outranks the others. Accuracy is macro-averaged over cell lines, matching the ``macro_top1``
    convention the per-family artifacts already use.

    **Only perturbations measured in every held-out line are scored**, so the pool is a constant and
    the gene and compound cells of the table have the same chance level. Letting the pool vary with
    whatever each perturbation happened to be measured in is the tempting alternative — it keeps
    100% coverage — but it makes the two arms incomparable in the direction that flatters the
    smaller pool: on the contrastive run, compound reads 0.585 at a mean pool of 2.65 against gene's
    0.532 at 2.88, and essentially all of that gap is the pool. ``coverage_frac`` records what the
    restriction costs (roughly 88% of gene rows and 62% of compound rows survive), and it belongs
    next to the number wherever the number is quoted.

    Only fully crossed perturbations are scored, so no counterfactual ``(pert x cell')``
    prediction is needed.

    ``strata`` (a per-row label indexed like ``q``, e.g. modality) adds the same hits broken down per
    (cell line, label) and their ``macro_line_modality`` aggregate (mean over labels within a line,
    then over lines); no hit changes.
    """
    cells = q.index.get_level_values("cell_line").to_numpy()
    perts = q.index.get_level_values("perturbation").to_numpy()
    n_cells = len(np.unique(cells))
    Qn, Cn = _l2(q.to_numpy(dtype=np.float64)), _l2(c.to_numpy(dtype=np.float64))

    hits: list[np.ndarray] = []
    hit_cells: list[np.ndarray] = []
    hit_rows: list[np.ndarray] = []
    order = np.argsort(perts, kind="stable")
    bounds = np.flatnonzero(np.r_[True, perts[order][1:] != perts[order][:-1], True])
    n_perts = len(bounds) - 1
    for lo, hi in zip(bounds[:-1], bounds[1:]):
        idx = order[lo:hi]
        if len(idx) != n_cells or n_cells < 2:
            continue                        # not fully crossed: would rank against a smaller pool
        sim = Qn[idx] @ Cn[idx].T           # query = measured, candidates = predicted, same pert
        hits.append(np.argmax(sim, axis=1) == np.arange(len(idx)))
        hit_cells.append(cells[idx])
        hit_rows.append(idx)
    if not hits:
        return {"n_rows": 0, "n_perturbations": int(n_perts),
                "note": f"no perturbation is measured in all {n_cells} held-out cell line(s)"}

    hit = np.concatenate(hits)
    hit_cell = np.concatenate(hit_cells)
    per_cell = {str(cl): float(hit[hit_cell == cl].mean()) for cl in np.unique(hit_cell)}
    extra = {}
    if strata is not None:
        lab = strata.reindex(q.index).astype(str).to_numpy()[np.concatenate(hit_rows)]
        per = {}
        for cl in np.unique(hit_cell):
            for st in np.unique(lab[hit_cell == cl]):
                m = (hit_cell == cl) & (lab == st)
                per.setdefault(str(cl), {})[st] = {"top1": float(hit[m].mean()), "n": int(m.sum())}
        extra = {"per_cell_line_stratum": per,
                 "macro_line_modality": {"top1": macro_over_line_and_stratum(per, "top1")}}
    return {**extra, "n_rows": int(len(hit)), "n_cell_lines": n_cells,
            "macro_top1": float(np.mean(list(per_cell.values()))),
            "micro_top1": float(hit.mean()),
            "mean_pool": float(n_cells),
            "random_top1": 1.0 / n_cells,
            "n_perturbations_scored": len(hits),
            "n_perturbations": int(n_perts),
            "coverage_frac": float(len(hit) / len(q)),
            "per_cell_line": per_cell}


def _score_one(q: pd.DataFrame, c: pd.DataFrame, *, ks, neg_size: int, rng_seed: int) -> dict:
    """All three reported axes for one aligned (measured, predicted) pair.

    Every axis takes ``(query=measured, candidates=predicted)``, and the first two share one fixed
    1000-candidate pool. **The fixed pool is what makes the table's cells comparable to each other.**
    The gene and compound arms have different numbers of test rows (14,529 vs 18,452), and within a
    cell line so do their perturbation counts, so an unnormalized Hits@1 would put two numbers with
    different chance levels next to each other in the same column.

    That is also why the perturbation axis is ``fixed_set_retrieval_at_k(..., within_cell_line=True)``
    rather than ``perturbation_retrieval_within_cl``: the latter ranks against the *entire* within-
    cell-line set, so its pool is whatever that arm happens to be, and its numbers are not
    cross-modality comparable. It stays available as a diagnostic under ``perturbation_full_pool``.
    """
    pool = min(neg_size, len(q) - 1)
    out = fixed_set_retrieval_at_k(q, c, ks=tuple(ks), neg_size=pool, seed=rng_seed)
    out["perturbation_within_cl"] = fixed_set_retrieval_at_k(
        q, c, ks=tuple(ks), neg_size=pool, seed=rng_seed, within_cell_line=True)
    out["perturbation_full_pool"] = perturbation_retrieval_within_cl(c, q, ks=tuple(ks))
    out["cellline_retrieval"] = cellline_retrieval(q, c)
    return out


def _score_by_modality(q: pd.DataFrame, c: pd.DataFrame, aligned_groups: pd.Series, *,
                       ks, neg_size: int, rng_seed: int, modalities=MODALITIES) -> dict:
    """Score each arm on its own rows, with its own candidate pool.

    A modality with no aligned rows raises rather than being skipped. A quietly absent table cell
    reads as "not applicable" when what it actually means is "never scored", and that distinction is
    invisible once the number reaches LaTeX. ``modalities`` = the arms the GT actually has (a
    single-modality run, e.g. a gene-only model, has no compound GT); the caller records the rest.
    """
    result = {}
    for modality in modalities:
        mask = (aligned_groups == modality).to_numpy()
        n = int(mask.sum())
        if n < 2:
            raise SystemExit(f"only {n} aligned row(s) for modality={modality} — retrieval needs at "
                             f"least a self and one negative. Wrong prediction frame, or an arm "
                             f"that this run never predicted?")
        scored = _score_one(q.loc[mask], c.loc[mask], ks=ks, neg_size=neg_size, rng_seed=rng_seed)
        # The per-arm pool is smaller than the pooled one, so chance level differs between them.
        # Stamped, not inferred: a bare 0.31 next to a bare 0.28 looks like a comparison.
        scored["alignment"] = {"n_scored": n, "neg_size": min(neg_size, n - 1)}
        result[modality] = scored
    return result


def score_retrieval_k(pred_df: pd.DataFrame, ctx: dict, *, ks=KS, neg_size: int = NEG_SIZE,
                      rng_seed: int = RNG_SEED, groups: pd.Series | None = None) -> dict:
    """Response-anchored retrieval@k for one prediction frame against the shared GT.

    **The direction lives here and nowhere else.** ``fixed_set_retrieval_at_k`` is role-symmetric —
    its first argument is the query — so ``(gt, pred)`` means: take the *measured* response, and ask
    whether its own predicted profile outranks 999 other predictions. Swapping these two arguments
    silently produces the prediction-anchored metric instead. If you are editing this line, you are
    changing the definition of the published number.

    Rows are aligned on the shared ``(perturbation, cell_line)`` index so every family is scored
    against the same candidate population.

    Pass ``groups`` (see :func:`modality_series`) to additionally score each arm separately into
    ``out["by_modality"]``. The pooled numbers are unaffected by doing so — the split is computed
    alongside them, not instead of them. ``retrieval_main_table.csv`` reports the pooled numbers and
    ``retrieval_appendix_table.csv`` the split.
    """
    gt = ctx["gt"]
    idx = gt.index.intersection(pred_df.index)
    if len(idx) == 0:
        raise SystemExit("no (perturbation, cell_line) keys shared between the prediction frame "
                         "and the GT — wrong split dir, or a stale prediction artifact?")
    dropped_pred = len(pred_df.index.difference(gt.index))
    dropped_gt = len(gt.index.difference(pred_df.index))
    genes = ctx["genes"]

    # nan_to_num, not dropna: a NaN anywhere poisons the cosine and would turn a partially-covered
    # row into a silent NaN similarity rather than a scored one. The pca-target frames are dense;
    # this is a guard, and `n_rows` below is what tells you if coverage actually slipped.
    q = pd.DataFrame(np.nan_to_num(gt.loc[idx].reindex(columns=genes).to_numpy(dtype=np.float32)),
                     index=idx, columns=genes)
    c = pd.DataFrame(np.nan_to_num(pred_df.loc[idx].reindex(columns=genes).to_numpy(dtype=np.float32)),
                     index=idx, columns=genes)

    aligned = None
    if groups is not None:
        aligned = groups.reindex(idx)
        missing = int(aligned.isna().sum())
        if missing:
            raise SystemExit(f"{missing} of {len(idx)} scored rows carry no modality label. "
                             f"Every scored row must be attributable to the gene or compound arm, "
                             f"or the per-arm numbers silently describe a subset.")
    labels = None if aligned is None else aligned.to_numpy()
    # `strata` only adds the per-(cell line, modality) breakdown of the SAME ranks and the reported
    # `macro_line_modality` aggregate (mean over modalities within a line, then over lines).
    out = fixed_set_retrieval_at_k(q, c, ks=tuple(ks), neg_size=neg_size, seed=rng_seed, strata=labels)
    # The reverse direction, same rows and same negatives, so the two are directly comparable and the
    # gap is a measured quantity rather than an assumption. Cheap (one more N x N cosine).
    rev = fixed_set_retrieval_at_k(c, q, ks=tuple(ks), neg_size=neg_size, seed=rng_seed)
    out["direction"] = "response_anchored"
    out["prediction_anchored"] = {f"retrieval_top{k}_sampled": rev.get(f"retrieval_top{k}_sampled")
                                  for k in ks}
    out["prediction_anchored"]["mrr_sampled"] = rev.get("mrr_sampled")
    out["alignment"] = {"n_scored": int(len(idx)),
                        "neg_size": min(neg_size, len(idx) - 1),
                        "n_pred_rows_not_in_gt": int(dropped_pred),
                        "n_gt_rows_not_predicted": int(dropped_gt)}
    # The other two reported axes, same anchoring (query = measured response) so all three are
    # comparable: given the cell line, is the right perturbation retrieved, and vice versa.
    pooled = min(neg_size, len(idx) - 1)
    out["perturbation_within_cl"] = fixed_set_retrieval_at_k(
        q, c, ks=tuple(ks), neg_size=pooled, seed=rng_seed, within_cell_line=True, strata=labels)
    out["perturbation_full_pool"] = perturbation_retrieval_within_cl(c, q, ks=tuple(ks))
    out["cellline_retrieval"] = cellline_retrieval(q, c, strata=aligned)

    if aligned is not None:
        # Arms present in the GT must be scored (a GT arm without aligned predictions still raises);
        # an arm the GT does not have at all (single-modality run) is listed, never silently dropped.
        in_gt = tuple(m for m in MODALITIES if bool((groups == m).any()))
        absent = [m for m in MODALITIES if m not in in_gt]
        out["by_modality"] = _score_by_modality(q, c, aligned, ks=ks, neg_size=neg_size,
                                                rng_seed=rng_seed, modalities=in_gt)
        if absent:
            out["modalities_absent_from_gt"] = absent
    return out


def contrastive_code_space(run: str, ctx: dict) -> tuple[pd.DataFrame, dict]:
    """Load a contrastive run's 128-d code space and present it as a (predictions, context) pair.

    The contrastive model does not retrieve in expression space, it retrieves in the space it was
    trained to align: ``z_lfc`` embeds the *measured* response and ``z`` embeds the ``(perturbation,
    cell-line)`` input, and a hit means the two land nearest each other. Reporting its expression-
    space number instead would understate it, and reporting the other families in code space is not
    possible — they have no such space. **The asymmetry is real and must be carried into the table**,
    which is why the returned provenance stamps ``space``.

    The protocol is not asymmetric: the same anchoring, 1000-pool, three axes and modality split as
    every other family, because this feeds the same :func:`score_retrieval_k`.
    """
    eval_dir = os.path.join(run, "eval")
    q = pd.read_parquet(os.path.join(eval_dir, "z_lfc_embeddings.pq"))
    c = pd.read_parquet(os.path.join(eval_dir, "z_embeddings.pq"))
    if len(q.columns) != len(c.columns):
        raise SystemExit(f"code-space dimension mismatch: z_lfc={q.shape[1]} vs z={c.shape[1]}")
    # `z_0...` vs `z_lfc_0...`: same axes, different prefixes. Align by position, once, here — the
    # scorer reindexes candidates onto the query's columns and would otherwise produce all-NaN.
    c.columns = list(q.columns)

    idx = ctx["gt"].index.intersection(q.index).intersection(c.index)
    if len(idx) == 0:
        raise SystemExit(f"no shared rows between {run}'s code space and the GT")
    code_ctx = {
        "gt": q.loc[idx], "genes": list(q.columns),
        "gt_gene": q.loc[idx.intersection(ctx["gt_gene"].index)],
        "gt_compound": q.loc[idx.intersection(ctx["gt_compound"].index)],
    }
    return c.loc[idx], code_ctx


def _write(results: dict, out_dir: str, provenance: dict) -> None:
    results["_provenance"] = provenance
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "results.json"), "w") as f:
        json.dump(results, f, indent=2)
    a = results["alignment"]
    print(f"[retrieval_k] wrote {out_dir}  n={a['n_scored']}  "
          f"top1={results.get('retrieval_top1_sampled'):.4f} "
          f"top10={results.get('retrieval_top10_sampled'):.4f}  "
          f"(prediction-anchored for contrast: "
          f"top1={results['prediction_anchored']['retrieval_top1_sampled']:.4f})", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--kind", required=True,
                    choices=["deep", "classical", "tabicl", "contrastive"])
    ap.add_argument("--run", default=None, help="deep: the run dir to score")
    ap.add_argument("--split-run", default=None,
                    help="dir carrying the split (config.yaml + splits.json) for GT; "
                         "default: <exp-root>/_baselines/cv5_s1")
    ap.add_argument("--exp-root", default=None, help="default: $CREST_EXP_ROOT")
    ap.add_argument("--model", default="rf", choices=["rf", "ridge", "xgb"], help="classical only")
    ap.add_argument("--seed", default=None, help="classical/tabicl seed")
    ap.add_argument("--out-dir", default=None,
                    help="write <out-dir>/results.json (default: the family's eval/retrieval_k[_code] directory)")
    add_pert_repr_arg(ap)
    x = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    exp_root = str(_exp_root(x.exp_root))
    split_run = x.split_run or os.path.join(exp_root, "_baselines", "cv5_s1")
    tag = REPR_TAG

    if x.kind == "deep":
        if not x.run:
            raise SystemExit("--kind deep needs --run")
        ctx = load_run_context(x.run)
        pred = _deep_pred(x.run, ctx)
        # `headline` is family-dependent and the collator decides it, but stamp what we know: this is
        # an expression-space number, which for a contrastive run is NOT its promoted readout.
        _write(score_retrieval_k(pred, ctx, groups=modality_series(ctx)),
               x.out_dir or os.path.join(x.run, "eval", "retrieval_k"),
               {"family": "deep", "space": "expression", "run": os.path.basename(x.run.rstrip("/"))})

    elif x.kind == "contrastive":
        if not x.run:
            raise SystemExit("--kind contrastive needs --run")
        ctx = load_run_context(x.run)
        pred, code_ctx = contrastive_code_space(x.run, ctx)
        _write(score_retrieval_k(pred, code_ctx, groups=modality_series(code_ctx)),
               x.out_dir or os.path.join(x.run, "eval", "retrieval_k_code"),
               {"family": "contrastive", "space": "code",
                "code_dim": int(pred.shape[1]), "headline": True,
                "run": os.path.basename(x.run.rstrip("/"))})

    elif x.kind == "classical":
        if x.seed is None:
            raise SystemExit("--kind classical needs --seed")
        ctx = load_run_context(split_run)
        npz = os.path.join(split_run, "eval", "classical", "pred", f"{x.model}_s{x.seed}{tag}.npz")
        if not os.path.exists(npz):
            raise SystemExit(f"no classical npz at {npz}")
        pred = _classical_pred(npz, ctx)
        out_dir = x.out_dir or os.path.join(split_run, "eval", "retrieval_k", f"classical_{x.model}_s{x.seed}{tag}")
        _write(score_retrieval_k(pred, ctx, groups=modality_series(ctx)), out_dir,
               {"family": "classical", "model": x.model, "seed": str(x.seed),
                "pert_repr": PERT_REPR, "target": "pca", "space": "expression",
                "headline": True})

    elif x.kind == "tabicl":
        if x.seed is None:
            raise SystemExit("--kind tabicl needs --seed")
        ctx = load_run_context(split_run)
        pred = _tabicl_pred(exp_root, "direct", x.seed, ctx)
        run_dir = os.path.join(exp_root, f"tabicl_gradedv2_direct_s{x.seed}{tag}")
        _write(score_retrieval_k(pred, ctx, groups=modality_series(ctx)),
               x.out_dir or os.path.join(run_dir, "eval", "retrieval_k"),
               {"family": "tabicl", "mode": "direct", "seed": str(x.seed),
                "pert_repr": PERT_REPR, "space": "expression",
                "headline": True})


if __name__ == "__main__":
    main()
