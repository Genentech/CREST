"""Post-hoc transposed retrieval-rank (perturbench) for any graded-v2 family, from saved predictions.

Every family is scored here **without retraining**: this module loads a family's already-saved
prediction frame and the shared GT (``load_run_context`` — the *same* GT the systema corr scores
use), and scores both with the one shared core
:func:`crest.eval.systema.score_predictions.score_retrieval_rank`, so all families share one code path.
Output: ``<out>/eval/retrieval_rank/{results.json, <cl>/retrieval_rank.pq}``.

Both directions are reported (``rank_pred_anchored`` / ``rank_gt_anchored`` — the transpose), in [0, 1],
0 = perfect, 0.5 = random, lower = better; stratified by modality (gene vs compound, same-type pools).

Prediction source per family (all read from disk):
  deep       contrastive / mse / wmse — ``eval/logfc_predictions.pq`` (via ``load_predictions``),
             i.e. the W^T z decode. For CREST (contrastive) also ``--readout softmax``: its headline
             softmax-kNN readout, rebuilt from the run's kNN cache exactly as ``score_contrastive_knn``
             builds it, written to ``eval/retrieval_rank/softmax_k50_t0.1/``. CREST reports both.
  classical  ``load_pred_frame`` on the all-gene (pca-target) npz — rf/ridge/xgb × seed
  tabicl     ``combined_frame`` — direct mode (the headline and only mode)
  references pert_mean / global_mean prediction frames rebuilt from the train frame

Classical and TabICL artifacts are the ``lincs_pca`` (``_lincspca``) fits; their ``results.json``
carries a ``_provenance`` block stamping ``pert_repr`` and ``headline``. ``--pert_repr lincs_pca`` is accepted and changes nothing.

Oracle is intentionally **not** scored here: its prediction is per-gene-set and is itself the mean of
the nearest *true* GT neighbours, so its retrieval-rank is ~0 by construction — a degenerate ceiling.
The metric's intrinsic anchors (0 = perfect, 0.5 = random) and the pert_mean floor frame it instead.

Usage (CPU)::

    $PY -m crest.eval.retrieval.retrieval_rank --kind deep      --run $CREST_EXP_ROOT/cv5_s1_mse_s85
    $PY -m crest.eval.retrieval.retrieval_rank --kind deep      --run $CREST_EXP_ROOT/cv5_s1_final_s85 \
        --readout softmax --include-combined
    $PY -m crest.eval.retrieval.retrieval_rank --kind classical --model rf --seed 0 --pert_repr lincs_pca
    $PY -m crest.eval.retrieval.retrieval_rank --kind tabicl    --seed 42        --pert_repr lincs_pca
    $PY -m crest.eval.retrieval.retrieval_rank --kind references
    # per-perturbation mean incl. the combined pool, outside the split dir (fig:scaling references):
    $PY -m crest.eval.retrieval.retrieval_rank --kind references --reference pert_mean --include-combined \
        --split-run SPLIT_RUN --out-dir OUT     # -> OUT/pert_mean/results.json
    # your own prediction parquet, scored on the split of --split-run; --out-dir must lie
    # outside $CREST_EXP_ROOT. Writes <out-dir>/<name>/{results.json, <cl>/retrieval_rank.pq}.
    $PY -m crest.eval.retrieval.retrieval_rank --pred my_predictions.pq --name my_model --out-dir my_scores
"""
from __future__ import annotations

import argparse
import json
import logging
import os

import numpy as np
import pandas as pd

from crest.eval.systema.score_predictions import (
    _CELL, _PERT, load_run_context, published_gene_axis, read_prediction_frame,
    refuse_out_inside_exp_root, score_retrieval_rank,
)
from crest.baselines.featurization import PERT_REPR, REPR_TAG, add_pert_repr_arg
from crest.eval._paths import exp_root as _exp_root

log = logging.getLogger("retrieval_rank")


def _gt_dict(ctx: dict) -> dict[tuple, np.ndarray]:
    """ctx['gt'] ((perturbation, cell_line) × genes, ACH cells) → {(pert, cell): vector}."""
    gt = ctx["gt"]
    vals = gt.to_numpy(dtype=np.float64)
    return {(str(p), str(c)): vals[i] for i, (p, c) in enumerate(gt.index)}


def _compound_names(experiment_dir: str) -> set[str] | None:
    from crest.eval.systema.evaluate import _load_compound_names
    return _load_compound_names(experiment_dir)


def _score_and_write(pred_df: pd.DataFrame, ctx: dict, rr_dir: str, *,
                     compound_names, metric: str, include_combined: bool,
                     provenance: dict | None = None) -> dict:
    """Run the shared core on one prediction frame and persist it (results.json + per-CL parquet).

    ``rr_dir`` is the final ``.../eval/retrieval_rank[/<variant>]`` directory to write into.

    ``provenance`` is stamped into ``results.json`` under ``_provenance`` (the collator filters
    classical/TabICL rows on its ``headline``). It is nested under a leading-underscore key, like
    ``_aggregate``, because the top level of this file is a per-cell-line map.
    """
    results, cl_frames = score_retrieval_rank(
        pred_df, _gt_dict(ctx), ctx["test_cell_lines"],
        compound_names=compound_names, metric=metric,
        include_combined=include_combined, mapper=ctx["mapper"], log=log,
    )
    if provenance is not None:
        results["_provenance"] = provenance
    os.makedirs(rr_dir, exist_ok=True)
    for cl, frame in cl_frames.items():
        cl_dir = os.path.join(rr_dir, cl)
        os.makedirs(cl_dir, exist_ok=True)
        frame.to_parquet(os.path.join(cl_dir, "retrieval_rank.pq"))
    with open(os.path.join(rr_dir, "results.json"), "w") as f:
        json.dump(results, f, indent=2)
    print(f"[retrieval_rank] wrote {rr_dir}", flush=True)
    return results


# ----------------------------------------------------------------------------------------------
# per-family prediction frames (all from saved artifacts; genes = ctx['genes'])
# ----------------------------------------------------------------------------------------------
def _deep_pred(run: str, ctx: dict) -> pd.DataFrame:
    from crest.eval.systema.evaluate import load_predictions
    df = load_predictions(run)["logfc"]
    df.columns = [str(g) for g in df.columns]
    return df.reindex(columns=ctx["genes"])


def softmax_readout_label() -> str:
    """Directory/readout name of CREST's softmax-kNN readout (``softmax_k50_t0.1``)."""
    from crest.eval.systema.score_contrastive_knn import CREST_SOFTMAX_READOUT
    return CREST_SOFTMAX_READOUT


def _softmax_knn_pred(run: str, ctx: dict) -> pd.DataFrame:
    """CREST's softmax-kNN readout as a prediction frame -- the predictor behind its Pearson-delta
    rows (``score_contrastive_knn``), so the rank is scored on the same readout."""
    from crest.eval.systema.knn_cache import build_or_load_neighbors, gather_train_responses, predict_from_cache
    from crest.eval.systema.score_contrastive_knn import HEADLINE_K, HEADLINE_TAU
    cache = build_or_load_neighbors(run, k_max=HEADLINE_K)
    strain = gather_train_responses(run, cache)
    df = predict_from_cache(run, k=HEADLINE_K, tau=HEADLINE_TAU, cache=cache, strain=strain)
    df.columns = [str(g) for g in df.columns]
    return df.reindex(columns=ctx["genes"])


def _classical_pred(npz: str, ctx: dict) -> pd.DataFrame:
    from crest.baselines.classical.classical_baselines import load_pred_frame
    frame, _target = load_pred_frame(npz)
    frame.columns = [str(g) for g in frame.columns]
    return frame.reindex(columns=ctx["genes"])


def _tabicl_pred(exp_root: str, mode: str, seed, ctx: dict) -> pd.DataFrame:
    from crest.baselines.tabicl.score_tabicl import combined_frame
    frame = combined_frame(exp_root, mode, seed)
    frame.columns = [str(g) for g in frame.columns]
    return frame.reindex(columns=ctx["genes"])


def _reference_preds(ctx: dict) -> dict[str, pd.DataFrame]:
    """pert_mean / global_mean full-gene prediction frames over the GT test index.

    Reuses the exact construction in ``systema_eval.headline.reference_baselines``: global mean over
    all training rows, and per-perturbation mean (fallback: global mean).
    """
    from crest.eval.systema.reference_lines import load_train_frame
    train = load_train_frame(ctx)                       # (pert, cell=ACH) × genes
    genes = ctx["genes"]
    gm = np.nan_to_num(np.nanmean(train.values.astype(np.float64), axis=0), nan=0.0)
    pmv = {str(p): sub.values.astype(np.float64).mean(0) for p, sub in train.groupby(level=_PERT)}
    test_index = ctx["gt"].index                        # (pert, cell) over the test set
    gm_rows = np.tile(gm, (len(test_index), 1))
    pm_rows = np.vstack([pmv.get(str(p), gm) for (p, _c) in test_index])
    return {
        "global_mean": pd.DataFrame(gm_rows, index=test_index, columns=genes),
        "pert_mean": pd.DataFrame(pm_rows, index=test_index, columns=genes),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--kind", default=None, choices=["deep", "classical", "tabicl", "references"],
                    help="which shipped family to score (or pass --pred instead)")
    ap.add_argument("--pred", default=None,
                    help="score YOUR OWN prediction parquet ((perturbation, cell_line) x genes) on "
                         "the split of --split-run, instead of a --kind; needs --out-dir")
    ap.add_argument("--name", default=None,
                    help="--pred only: output subdir / label (default: the parquet's file stem)")
    ap.add_argument("--out-dir", default=None,
                    help="--pred (required): where <name>/results.json goes; must lie outside $CREST_EXP_ROOT. "
                         "--kind references: where <reference>/results.json goes (default "
                         "<split-run>/eval/retrieval_rank)")
    ap.add_argument("--reference", nargs="+", default=["pert_mean", "global_mean"],
                    choices=["pert_mean", "global_mean"], help="--kind references: which reference lines")
    ap.add_argument("--run", default=None, help="deep: the run dir to score")
    ap.add_argument("--split-run", default=None,
                    help="dir carrying the split (config.yaml + splits.json) for GT; "
                         "default: <exp-root>/_baselines/cv5_s1")
    ap.add_argument("--exp-root", default=None, help="default: $CREST_EXP_ROOT")
    ap.add_argument("--model", default="rf", choices=["rf", "ridge", "xgb"], help="classical only")
    ap.add_argument("--seed", default=None, help="classical/tabicl seed")
    add_pert_repr_arg(ap)
    ap.add_argument("--readout", choices=["decode", "softmax"], default="decode",
                    help="deep only. decode: the run's eval/logfc_predictions.pq (W^T z) -> "
                         "eval/retrieval_rank/. softmax: CREST's headline softmax-kNN readout (the "
                         "predictor behind its Pearson-delta rows; contrastive runs only) -> "
                         "eval/retrieval_rank/softmax_k50_t0.1/. CREST reports both.")
    ap.add_argument("--include-combined", action="store_true",
                    help="also score the mixed-modality pool (expensive; off by default)")
    x = ap.parse_args()
    if (x.kind is None) == (x.pred is None):
        ap.error("pass exactly one of --kind or --pred")
    if x.pred is not None and not x.out_dir:
        ap.error("--pred needs --out-dir (a directory outside $CREST_EXP_ROOT)")
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    exp_root = str(_exp_root(x.exp_root))
    split_run = x.split_run or os.path.join(exp_root, "_baselines", "cv5_s1")
    common = dict(metric="cosine", include_combined=x.include_combined)
    tag = REPR_TAG

    if x.pred is not None:
        refuse_out_inside_exp_root(x.out_dir, flag="--out-dir")
        name = x.name or os.path.splitext(os.path.basename(x.pred))[0]
        pred = read_prediction_frame(x.pred)
        has_own = os.path.exists(os.path.join(split_run, "eval", "logfc_predictions.pq"))
        if not has_own and set(pred.columns) != set(published_gene_axis()):
            print(f"WARNING: {x.pred} has {pred.shape[1]} gene columns, not the published 10,174; "
                  f"its rank is not comparable to the published ones.", flush=True)
        same_axis = set(pred.columns) == set(published_gene_axis())
        ctx = (load_run_context(split_run) if has_own or same_axis
               else load_run_context(split_run, genes=list(pred.columns)))
        pred = pred.reindex(columns=ctx["genes"])
        _score_and_write(pred, ctx, os.path.join(x.out_dir, name),
                         compound_names=_compound_names(split_run),
                         provenance={"family": "user", "name": name, "pred": x.pred,
                                     "headline": False},
                         **common)

    elif x.kind == "deep":
        if not x.run:
            raise SystemExit("--kind deep needs --run")
        ctx = load_run_context(x.run)
        if x.readout == "decode":
            pred = _deep_pred(x.run, ctx)
            rr_dir = os.path.join(x.run, "eval", "retrieval_rank")
            _score_and_write(pred, ctx, rr_dir, compound_names=_compound_names(x.run), **common)
        else:
            label = softmax_readout_label()
            pred = _softmax_knn_pred(x.run, ctx)
            rr_dir = os.path.join(x.run, "eval", "retrieval_rank", label)
            _score_and_write(pred, ctx, rr_dir, compound_names=_compound_names(x.run),
                             provenance={"readout": label}, **common)

    elif x.kind == "classical":
        if x.seed is None:
            raise SystemExit("--kind classical needs --seed")
        ctx = load_run_context(split_run)
        npz = os.path.join(split_run, "eval", "classical", "pred",
                           f"{x.model}_s{x.seed}{tag}.npz")
        if not os.path.exists(npz):
            raise SystemExit(f"no classical npz at {npz}")
        pred = _classical_pred(npz, ctx)
        # classical variants share one split dir, so namespace each under eval/retrieval_rank/<variant>
        rr_dir = os.path.join(split_run, "eval", "retrieval_rank",
                              f"classical_{x.model}_s{x.seed}{tag}")
        _score_and_write(pred, ctx, rr_dir, compound_names=_compound_names(split_run),
                         provenance={"family": "classical", "model": x.model,
                                     "pert_repr": PERT_REPR, "target": "pca",
                                     "headline": True},
                         **common)

    elif x.kind == "tabicl":
        if x.seed is None:
            raise SystemExit("--kind tabicl needs --seed")
        ctx = load_run_context(split_run)
        pred = _tabicl_pred(exp_root, "direct", x.seed, ctx)
        run_dir = os.path.join(exp_root, f"tabicl_gradedv2_direct_s{x.seed}{tag}")
        rr_dir = os.path.join(run_dir, "eval", "retrieval_rank")
        _score_and_write(pred, ctx, rr_dir, compound_names=_compound_names(split_run),
                         provenance={"family": "tabicl", "mode": "direct",
                                     "pert_repr": PERT_REPR,
                                     "headline": True},
                         **common)

    elif x.kind == "references":
        ctx = load_run_context(split_run)
        cnames = _compound_names(split_run)
        for name, pred in _reference_preds(ctx).items():
            if name not in x.reference:
                continue
            rr_dir = os.path.join(x.out_dir or os.path.join(split_run, "eval", "retrieval_rank"), name)
            print(f"[retrieval_rank] reference: {name}", flush=True)
            _score_and_write(pred, ctx, rr_dir, compound_names=cnames, **common)


if __name__ == "__main__":
    main()
