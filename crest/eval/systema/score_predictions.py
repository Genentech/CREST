"""Shared systema scorer — ONE code path for every model family.

Every producer (contrastive kNN, MSE/WMSE decode, classical, TabICL, reference lines) emits a
prediction frame; this module scores it with the canonical ``systema_eval.headline.score_headline``
and **persists the per-sample records** instead of skimming two macro scalars out of a scratch dir.

This module is the executable form of the benchmark protocol (REPRODUCE.md): split identity,
gene-set families (``GENESET_ORDER``), perturbation groups (``GROUP_ORDER``), metrics and the
readout of each model family.

Output, per scored readout::

    <run>/eval/systema/<method>/
        per_sample.parquet   group, cell_line, perturbation, gene_set, n_genes,
                             corr_all, corr_top_k_de, mse_all, mse_top_k_de, jaccard_top_k
        summary.json         method / readout / headline / split identity / aggregate / per_cell

``per_cell`` is derived from ``per_sample``, so every gene-set family gets per-cell resolution.

Cell-line keys: three forms are live (ACH in the prediction parquet, h5ad raw name in the GT dicts,
DepMap friendly name in the run metadata). ``score_headline`` matches keys **exactly**, so everything
here is canonicalized to **ACH IDs** up front — see :func:`canon_cell`.

Usage (CPU)::

    $PY -m crest.eval.systema.score_predictions --run <run_dir> [--seed 85]   # writes eval/systema/decode/
    #   e.g. --run $CREST_EXP_ROOT/cv5_s1_mse_s85

    # your own prediction parquet, scored on the split of <split_run>; --method and --out-root
    # are required with --pred, and --out-root must lie outside $CREST_EXP_ROOT so no collator
    # glob can pick the result up
    $PY -m crest.eval.systema.score_predictions --run $CREST_EXP_ROOT/_baselines/cv5_s1 \\
        --pred my_predictions.pq --method my_model --out-root my_scores
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
from pathlib import Path
from typing import Iterable, Mapping, Sequence

import numpy as np
import pandas as pd

_PERT, _CELL = "perturbation", "cell_line"
_METRICS = ("corr_all", "corr_top_k_de", "mse_all", "mse_top_k_de", "jaccard_top_k")

# Resolved centrally so $CREST_DATA reaches this module too; see crest/eval/_paths.py.
from crest.eval._paths import GENE_ORDER_FILE, LANDMARK_FILE

GROUP_ORDER = ("combined", "gene", "compound")
GENESET_ORDER = ("lm", "ag")


# ----------------------------------------------------------------------------------------------
# cell-line key canonicalization
# ----------------------------------------------------------------------------------------------
def canon_cell(key: str, mapper) -> str:
    """Canonicalize any cell-line key form to its ACH ID (identity if already ACH / unmappable)."""
    s = str(key)
    if s.startswith("ACH-"):
        return s
    if mapper is not None:
        ach = mapper.map(s)
        if ach:
            return ach
    return s


def _canon_index(df: pd.DataFrame, mapper) -> pd.DataFrame:
    """Rewrite a (perturbation, cell_line) MultiIndex so cell_line is an ACH ID."""
    perts = [str(p) for p, _ in df.index]
    cells = [canon_cell(c, mapper) for _, c in df.index]
    out = df.copy()
    out.index = pd.MultiIndex.from_arrays([perts, cells], names=[_PERT, _CELL])
    return out


def _gt_frame(gt: Mapping, genes: Sequence[str], mapper) -> pd.DataFrame:
    """{(pert, cell): vector} -> DataFrame with a canonical (perturbation, cell_line=ACH) index."""
    if not gt:
        return pd.DataFrame(columns=list(genes))
    keys = list(gt.keys())
    idx = pd.MultiIndex.from_arrays(
        [[str(p) for p, _ in keys], [canon_cell(c, mapper) for _, c in keys]],
        names=[_PERT, _CELL],
    )
    return pd.DataFrame(np.vstack([np.asarray(gt[k], dtype=np.float64) for k in keys]),
                        index=idx, columns=list(genes))


# ----------------------------------------------------------------------------------------------
# run context (split, ground truth, families, groups)
# ----------------------------------------------------------------------------------------------
def _read_names(path: Path) -> set[str]:
    return {ln.strip() for ln in open(path) if ln.strip()}


def gene_set_families(genes: Sequence[str]) -> dict[str, list[str] | None]:
    """`lm` (978 landmark genes) / `ag` (all genes) as gene-NAME lists, intersected against the prediction
    columns."""
    present = set(map(str, genes))
    lm = _read_names(LANDMARK_FILE) & present
    order = {g: i for i, g in enumerate(map(str, genes))}
    return {
        "lm": sorted(lm, key=order.__getitem__),
        "ag": None,  # None = all columns
    }


def groups_from_gt(gt_gene: pd.DataFrame, gt_cmp: pd.DataFrame) -> dict[str, set[str] | None]:
    """`combined` (all rows) / `gene` / `compound` as perturbation-name sets (the scored groups, ``GROUP_ORDER``).

    An empty arm (single-modality run, e.g. a gene-only model) gives an empty set: its GT frame has no rows and
    an unnamed index, so its levels cannot be looked up by name."""
    def names(frame: pd.DataFrame) -> set:
        return set(frame.index.get_level_values(_PERT)) if len(frame) else set()

    return {"combined": None, "gene": names(gt_gene), "compound": names(gt_cmp)}


def split_identity(run: str) -> dict:
    """Split fingerprint for the "Split identity" assertion: the test list plus a sha256 of `splits.json`."""
    p = os.path.join(run, "splits.json")
    raw = open(p, "rb").read()
    splits = json.loads(raw)
    test = sorted(set(splits.get("perturbseq_test_cell_lines", []))
                  | set(splits.get("compound_test_cell_lines", [])))
    return {"splits_sha256": hashlib.sha256(raw).hexdigest(), "test_cell_lines": test,
            "val_cell_lines": sorted(set(splits.get("perturbseq_val_cell_lines", [])))}


def published_gene_axis() -> list[str]:
    """The published 10,174-gene output axis (``data/lincs_gene_order_10174.txt``), in order."""
    return [ln.strip() for ln in open(GENE_ORDER_FILE) if ln.strip()]


def load_run_context(run: str, genes: Sequence[str] | None = None) -> dict:
    """Everything a scorer needs from a run dir: config, GT frames, families, groups, split id.

    Args:
        run: run directory (must contain `config.yaml` + `splits.json` + `eval/`).
        genes: gene axis to build GT on. Defaults to the run's own prediction columns
            (``eval/logfc_predictions.pq``) or, when the run ships no prediction frame -- the split
            run ``_baselines/cv5_sK`` -- to the published axis :func:`published_gene_axis`.
    """
    from crest.eval.systema.evaluate import _load_experiment_config, load_predictions
    from crest.eval.systema.eval_pipeline import build_or_load_gt
    from crest.data.cell_line_mapper import CellLineMapper

    cfg = _load_experiment_config(run)
    data = load_predictions(run)
    md = data["metadata"]
    cl_map = md.get("cell_line_map", {})
    if genes is None:
        genes = (published_gene_axis() if data["logfc"] is None
                 else [str(g) for g in data["logfc"].columns])
    genes = [str(g) for g in genes]
    mapper = CellLineMapper(cfg.data.get("depmap_model_csv_path"))

    # build_or_load_gt wants the run's own (friendly) test-cell names; its cache is keyed on them.
    test_friendly = [cl_map.get(c, c) for c in md.get("perturbseq_test_cell_lines", [])]
    GT, GTC, _COMB = build_or_load_gt(run, genes, test_friendly, cfg)

    gt_gene = _gt_frame(GT, genes, mapper)
    gt_cmp = _gt_frame(GTC, genes, mapper)
    gt = pd.concat([gt_gene, gt_cmp]) if len(gt_cmp) else gt_gene

    split = split_identity(run)
    test_cells = [c for c in split["test_cell_lines"]
                  if c in set(gt.index.get_level_values(_CELL))]
    return {
        "run": run, "cfg": cfg, "mapper": mapper, "genes": genes,
        "gt": gt, "gt_gene": gt_gene, "gt_compound": gt_cmp,
        "families": gene_set_families(genes),
        "groups": groups_from_gt(gt_gene, gt_cmp),
        "test_cell_lines": test_cells,
        "split": split,
    }


# ----------------------------------------------------------------------------------------------
# transposed retrieval-rank (perturbench) — shared pure core
# ----------------------------------------------------------------------------------------------
def score_retrieval_rank(
    logfc_df: pd.DataFrame,
    logfc_targs_per_cl: Mapping[tuple, np.ndarray],
    test_cell_lines: Sequence[str],
    *,
    compound_names: Iterable[str] | None = None,
    metric: str = "cosine",
    include_combined: bool = False,
    mapper=None,
    log: logging.Logger | None = None,
) -> tuple[dict, dict]:
    """Per-CL transposed retrieval-rank (perturbench), stratified by modality. **Pure — no file I/O.**

    The ranking core is :func:`crest.eval.fast_rank.compute_retrieval_rank_fast`, a BLAS implementation that
    reproduces the vendored reference ``perturbench_eval.compute_retrieval_rank`` exactly (the development
    test suite keeps the reference as the equality oracle).

    This is the single implementation behind ``crest.eval.retrieval.retrieval_rank``, so every family's
    numbers come off one code path.

    For each cell line, the ranking core scores how identifiable each
    perturbation's predicted shift is, in both directions: ``rank_pred_anchored`` (query = a
    prediction, rank the true shifts) and ``rank_gt_anchored`` (query = a GT profile, rank the
    predictions — the transpose). Ranks are in [0, 1]: 0 = perfect, 0.5 = random, lower = better.

    The background pool is **restricted to the same perturbation type**: gene KOs are ranked only
    against other gene KOs, compounds only against compounds (modality from ``compound_names``; a
    ``combined`` mixed pool is optional). Cell lines are matched and NaN-cleaned by
    ``crest.eval.systema.evaluate.align_cell_line``, as in the systema scorer.

    Returns:
        ``(results, cl_frames)`` where ``results = {**per_cl_summaries, "_aggregate": aggregate}``
        (the exact dict written to ``results.json``) and ``cl_frames = {cl: concatenated per-cl
        DataFrame}`` (the exact frames written to ``<cl>/retrieval_rank.pq``).
    """
    from crest.eval.fast_rank import compute_retrieval_rank_fast as compute_retrieval_rank
    from crest.eval.systema.evaluate import align_cell_line

    if log is None:
        log = logging.getLogger(__name__)
    compound_set = set(compound_names) if compound_names else None
    per_cl_summaries: dict[str, dict] = {}
    cl_frames: dict[str, pd.DataFrame] = {}

    for cl in test_cell_lines:
        aligned = align_cell_line(logfc_df, logfc_targs_per_cl, cl, mapper, tag="retrieval_rank",
                                  logger=log)
        if aligned is None:
            continue
        pred_sub, gt_sub = aligned

        # Stratify by perturbation type; each stratum's candidate pool IS its own members, so the
        # retrieval background is restricted to the same type.
        pool_perts = list(pred_sub.index)
        if compound_set is not None:
            strata = {
                "gene": [p for p in pool_perts if p not in compound_set],
                "compound": [p for p in pool_perts if p in compound_set],
            }
            if include_combined:
                strata["combined"] = pool_perts  # mixed-pool reference (optional, expensive)
        else:
            strata = {"combined": pool_perts}

        frames = []
        cl_summary: dict[str, dict] = {}
        for mod, mperts in strata.items():
            if len(mperts) < 2:
                continue
            try:
                ranks = compute_retrieval_rank(pred_sub.loc[mperts], gt_sub.loc[mperts], metric=metric)
            except Exception as e:
                log.error(f"  retrieval_rank: {cl}/{mod} failed: {e}")
                continue
            ranks = ranks.copy()
            ranks["modality"] = mod
            frames.append(ranks)
            cl_summary[mod] = {
                "n_perturbations_scored": int(len(ranks)),
                "mean_rank_pred_anchored": float(np.nanmean(ranks["rank_pred_anchored"].values)),
                "mean_rank_gt_anchored": float(np.nanmean(ranks["rank_gt_anchored"].values)),
            }

        if not frames:
            log.warning(f"  retrieval_rank: no scorable strata for {cl}, skipping")
            continue

        cl_frames[cl] = pd.concat(frames)
        per_cl_summaries[cl] = cl_summary
        log.info(
            f"  retrieval_rank {cl}: "
            + ", ".join(
                f"{mod}(n={s['n_perturbations_scored']}, "
                f"rank_pred={s['mean_rank_pred_anchored']:.4f}, "
                f"rank_gt={s['mean_rank_gt_anchored']:.4f})"
                for mod, s in cl_summary.items()
            )
        )

    # Aggregate: per-modality unweighted macro over the CLs that scored that modality.
    mods_seen = sorted({m for s in per_cl_summaries.values() for m in s})
    aggregate: dict[str, dict] = {}
    for mod in mods_seen:
        vals = [s[mod] for s in per_cl_summaries.values() if mod in s]
        aggregate[mod] = {
            "mean_rank_pred_anchored_macro": float(np.nanmean([v["mean_rank_pred_anchored"] for v in vals])),
            "mean_rank_gt_anchored_macro": float(np.nanmean([v["mean_rank_gt_anchored"] for v in vals])),
            "n_cell_lines": len(vals),
            "n_perturbations_total": int(sum(v["n_perturbations_scored"] for v in vals)),
        }
    aggregate["metric"] = metric

    if mods_seen:
        log.info(
            "  retrieval_rank aggregate: "
            + ", ".join(
                f"{mod}(rank_pred={aggregate[mod]['mean_rank_pred_anchored_macro']:.4f}, "
                f"rank_gt={aggregate[mod]['mean_rank_gt_anchored_macro']:.4f})"
                for mod in mods_seen
            )
        )
    else:
        log.warning("  retrieval_rank: no cell lines produced results")

    return {**per_cl_summaries, "_aggregate": aggregate}, cl_frames


# ----------------------------------------------------------------------------------------------
# scoring + persistence
# ----------------------------------------------------------------------------------------------
def _per_cell(per_sample: pd.DataFrame) -> dict:
    """{"<group>::<gene_set>": {"<cell>": {metric_mean, n_perturbations}}} derived from per_sample."""
    out: dict[str, dict] = {}
    if per_sample.empty:
        return out
    for (grp, fam), sub in per_sample.groupby(["group", "gene_set"], sort=True):
        cells: dict[str, dict] = {}
        for cl, s in sub.groupby(_CELL, sort=True):
            entry = {f"{m}_mean": (float(np.nanmean(s[m])) if np.isfinite(s[m]).any() else float("nan"))
                     for m in _METRICS}
            entry["n_perturbations"] = int(s[_PERT].nunique())
            cells[str(cl)] = entry
        out[f"{grp}::{fam}"] = cells
    return out


def resolve_headline(headline, families: Mapping[str, object]) -> list[str]:
    """Normalize the `headline` argument to the gene sets this readout is headline FOR.

    Accepts ``True`` (all scored families), ``False``/``None``/``[]`` (not headline), or an explicit
    list (every name must be a scored family). Every writer in this repo passes ``True``, ``[]`` or
    all three gene sets.
    """
    if headline is True:
        return [f for f in GENESET_ORDER if f in families]
    if not headline:
        return []
    bad = [f for f in headline if f not in families]
    if bad:
        raise ValueError(f"headline names gene sets that were not scored: {bad}")
    return [f for f in GENESET_ORDER if f in set(headline)]


def score_frame(pred: pd.DataFrame, ctx: dict, *, top_k_de: int = 20,
                families: Mapping[str, Sequence[str] | None] | None = None) -> dict:
    """Score one prediction frame across groups × gene-set families × test cell lines.

    Args:
        families: restrict to a subset of ``ctx["families"]`` (default: all of lm/ag).
    """
    from systema_eval.headline import score_headline

    fams = ctx["families"] if families is None else families
    pred = _canon_index(pred, ctx["mapper"])
    missing = [g for g in ctx["genes"] if g not in pred.columns]
    if missing:
        raise ValueError(f"prediction frame is missing {len(missing)} of the context's genes "
                         f"(first few: {missing[:5]})")
    pred = pred[ctx["genes"]]
    return score_headline(pred, ctx["gt"], gene_set_families=fams,
                          groups=ctx["groups"], test_cell_lines=ctx["test_cell_lines"],
                          top_k_de=top_k_de)


#: The readout label of a decode-family artifact (MSE, WMSE, and CREST's ``W^T z`` decode): the
#: CLI's default ``--method``, so ``score_predictions --run <run>`` writes ``eval/systema/decode/``.
#: The collators, scaling figures and the decode gate below import it rather than re-typing it.
DECODE_READOUT = "decode"


def _refuse_headline_from_decode_frame(ctx: dict, params: dict | None,
                                       resolved_headline: list[str], readout: str) -> None:
    """Refuse to persist a non-decode headline readout scored from this run's decode frame.

    ``<run>/eval/logfc_predictions.pq`` is the run's ``W^T z`` decode; stamping it as headline under
    another readout label (e.g. ``softmax_k50_t0.1``) would put decode numbers into a different
    readout's table row. Refuses when ``params["pred"]`` is this run's canonical decode path, the
    readout is headline for at least one gene set, and the readout is not :data:`DECODE_READOUT`.

    This is a path check: a copy of the decode frame under another filename is not caught.
    """
    if not params:
        return
    pred = params.get("pred")
    if not pred:
        return
    decode_path = os.path.join(ctx["run"], "eval", "logfc_predictions.pq")
    if os.path.normpath(str(pred)) != os.path.normpath(decode_path):
        return
    if not resolved_headline:
        return
    if readout == DECODE_READOUT:
        return
    raise ValueError(
        f"refusing to persist readout={readout!r} as headline={resolved_headline} from "
        f"pred={pred!r}: that path is this run's DECODE frame ({decode_path}), and the only "
        f"readout this repo gives a decode artifact is {DECODE_READOUT!r}. "
        f"A kNN/classical/TabICL readout must be scored from ITS OWN prediction frame, not the "
        f"decode frame -- see this module's docstring."
    )


def persist(result: dict, out_dir: str, *, method: str, readout: str, ctx: dict,
            headline=True, seed=None, params: dict | None = None,
            families: Mapping[str, Sequence[str] | None] | None = None) -> str:
    """Write per_sample.parquet + summary.json for one scored readout."""
    fams = ctx["families"] if families is None else families
    resolved_headline = resolve_headline(headline, fams)
    _refuse_headline_from_decode_frame(ctx, params, resolved_headline, readout)
    os.makedirs(out_dir, exist_ok=True)
    per_sample: pd.DataFrame = result["per_sample"]
    per_sample.to_parquet(os.path.join(out_dir, "per_sample.parquet"), index=False)
    summary = {
        "method": method,
        "readout": readout,
        "headline": resolved_headline,
        "run": ctx["run"],
        "seed": seed,
        "params": params or {},
        "split": ctx["split"],
        "test_cell_lines": ctx["test_cell_lines"],
        "gene_set_sizes": {k: (len(v) if v is not None else len(ctx["genes"]))
                           for k, v in fams.items()},
        "aggregate": result["aggregate"],
        "per_cell": _per_cell(per_sample),
    }
    with open(os.path.join(out_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    return out_dir


def score_and_persist(pred: pd.DataFrame, ctx: dict, *, method: str, readout: str | None = None,
                      headline=True, seed=None, params: dict | None = None,
                      out_root: str | None = None, top_k_de: int = 20,
                      families: Mapping[str, Sequence[str] | None] | None = None,
                      dir_name: str | None = None) -> dict:
    """Score a frame and persist it under ``<run>/eval/systema/<method>[_s<seed>]/``."""
    readout = readout or method
    root = out_root or os.path.join(ctx["run"], "eval", "systema")
    name = dir_name or (method if seed is None else f"{method}_s{seed}")
    res = score_frame(pred, ctx, top_k_de=top_k_de, families=families)
    out_dir = persist(res, os.path.join(root, name), method=method, readout=readout, ctx=ctx,
                      headline=headline, seed=seed, params=params, families=families)
    res["out_dir"] = out_dir
    return res


def print_table(result: dict, label: str = "") -> None:
    """One line per group: top-20-DE and all-gene macro correlation across lm/ag."""
    agg = result["aggregate"]
    if label:
        print(f"--- {label}", flush=True)
    for grp in GROUP_ORDER:
        cells = [agg.get(f"{grp}::{fam}") for fam in GENESET_ORDER]
        if not any(cells):
            continue
        # corr_all leads: it is the headline metric. t20 is shown second, not dropped.
        alls = "/".join("  n/a " if c is None else f"{c['corr_all_macro']:+.3f}" for c in cells)
        t20 = "/".join("  n/a " if c is None else f"{c['corr_top_k_de_macro']:+.3f}" for c in cells)
        print(f"[{grp:8}] corr_all lm/ag {alls} | t20 {t20}", flush=True)


# ----------------------------------------------------------------------------------------------
# user prediction frames (--pred)
# ----------------------------------------------------------------------------------------------
def read_prediction_frame(path: str) -> pd.DataFrame:
    """Read a user prediction parquet as a ``(perturbation, cell_line)`` x genes frame.

    Accepts the index either as a 2-level ``(perturbation, cell_line)`` MultiIndex or as two
    ordinary columns of those names. Gene columns are coerced to ``str``.
    """
    df = pd.read_parquet(path)
    if not isinstance(df.index, pd.MultiIndex) and {_PERT, _CELL} <= set(map(str, df.columns)):
        df = df.set_index([_PERT, _CELL])
    if not isinstance(df.index, pd.MultiIndex) or df.index.nlevels != 2:
        raise SystemExit(f"{path}: expected a (perturbation, cell_line) index (a 2-level MultiIndex "
                         f"or two columns of those names); got index {list(df.index.names)}")
    df.index = df.index.set_names([_PERT, _CELL])
    df.columns = [str(c) for c in df.columns]
    return df


def refuse_out_inside_exp_root(out: str, flag: str = "--out-root") -> None:
    """Refuse an output directory for a user's scores that a collator could later read.

    The collators' ``--roots`` globs and the promoted tables read run directories under
    ``$CREST_EXP_ROOT``; a user's scores written anywhere in there could be collated into, or
    shadow, a reportable row. So user output must live outside it.
    """
    from crest.eval import _paths
    exp_root = str(_paths.exp_root(must_exist=False))  # $CREST_EXP_ROOT, else <checkout>/experiments
    o, r = os.path.realpath(out), os.path.realpath(exp_root)
    if o == r or o.startswith(r.rstrip(os.sep) + os.sep):
        raise SystemExit(f"{flag} {out} is inside the experiments root ({exp_root}), where the collators "
                         f"read the reportable run directories. Write your scores outside it, e.g. "
                         f"{flag} ./my_scores")


# ----------------------------------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run", required=True, help="run dir (config.yaml + splits.json + eval/)")
    ap.add_argument("--pred", default=None,
                    help="prediction parquet (default: <run>/eval/logfc_predictions.pq). With "
                         "--pred, --method and --out-root are required, --out-root must lie outside "
                         "$CREST_EXP_ROOT, and --headline defaults to none.")
    ap.add_argument("--method", default=None,
                    help=f"output subdir name / method label (default without --pred: "
                         f"{DECODE_READOUT}; required with --pred)")
    ap.add_argument("--seed", default=None,
                    help="recorded in summary.json; not an output-dir suffix")
    ap.add_argument("--headline", nargs="*", default=None, metavar="GENESET",
                    help="gene sets this readout is headline FOR (default: all; with --pred: none). "
                         "Pass with no values to mark it appendix-only.")
    ap.add_argument("--out-root", "--out-dir", dest="out_root", default=None,
                    help="override <run>/eval/systema")
    ap.add_argument("--top-k-de", type=int, default=20)
    x = ap.parse_args()

    if x.pred is None:
        method = x.method or DECODE_READOUT
        headline = True if x.headline is None else x.headline
        pred_path = os.path.join(x.run, "eval", "logfc_predictions.pq")
        pred, genes = None, None
    else:
        # A user's own frame: no default label (the decode default would collide with the
        # reportable eval/systema/decode/ dirs), not headline unless asked, written outside
        # $CREST_EXP_ROOT.
        if not x.method:
            ap.error("--method is required with --pred (it names the output dir and the readout)")
        if not x.out_root:
            ap.error("--out-root is required with --pred (a directory outside $CREST_EXP_ROOT)")
        refuse_out_inside_exp_root(x.out_root)
        method = x.method
        headline = [] if x.headline is None else x.headline
        pred_path = x.pred
        pred = read_prediction_frame(pred_path)
        # The run's own decode frame fixes the gene axis when it has one; a split run that ships
        # none takes it from the frame being scored.
        has_own = os.path.exists(os.path.join(x.run, "eval", "logfc_predictions.pq"))
        # The published 10,174 genes in any column order score on the published axis (one GT cache
        # key); only a different gene SET builds its own ground truth.
        genes = (None if has_own or set(pred.columns) == set(published_gene_axis())
                 else list(pred.columns))
        if genes is not None:
            print(f"WARNING: {pred_path} has {len(genes)} gene columns, not the 10,174 of "
                  f"{GENE_ORDER_FILE.name}; its scores are not comparable to the published ones.",
                  flush=True)

    ctx = load_run_context(x.run) if genes is None else load_run_context(x.run, genes=genes)

    if pred is None:
        pred = pd.read_parquet(pred_path)
    res = score_and_persist(pred, ctx, method=method, headline=headline,
                            seed=x.seed, out_root=x.out_root, dir_name=method,
                            top_k_de=x.top_k_de, params={"pred": pred_path})
    print_table(res, label=f"{method} :: {os.path.basename(x.run.rstrip('/'))}")
    print(f"wrote {res['out_dir']}", flush=True)


if __name__ == "__main__":
    main()
