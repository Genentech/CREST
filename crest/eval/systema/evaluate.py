#!/usr/bin/env python
"""Shared evaluation helpers (a library; no CLI).

Loads the predictions a training run exported (``<run>/eval/*.pq``) and the run's config, and
builds ground truth from the training h5ads; no model is loaded. The scorers import from here:
``load_predictions`` / ``_load_experiment_config`` / ``load_run_data_cfg`` (run context),
``_load_logfc_ground_truth`` / ``_h5ad_to_pert_vectors`` (ground truth, via
``crest.eval.systema.eval_pipeline.build_or_load_gt``), ``_load_compound_names`` (modality split),
``align_cell_line`` (per-cell-line prediction/GT alignment, shared with the retrieval-rank scorer)
and ``run_systema_eval`` (per-cell-line systema PearsonDelta, used by the classical baselines).
"""
from __future__ import annotations

import json
import logging
import os

import numpy as np
import pandas as pd
import scipy.sparse as sp

from crest.data.cell_line_mapper import _normalize
from crest.eval import _paths

log = logging.getLogger(__name__)

# The repository root (crest.eval._paths.REPO), as a string.
REPO = str(_paths.REPO)


def _load_experiment_config(experiment_dir: str):
    """Load the Hydra config from an experiment directory."""
    from omegaconf import OmegaConf
    for cfg_name in ["config.yaml", os.path.join(".hydra", "config.yaml")]:
        cfg_path = os.path.join(experiment_dir, cfg_name)
        if os.path.exists(cfg_path):
            return OmegaConf.load(cfg_path)
    return None


#: Key ``run_experiment.sh`` stamps into a run-dir ``config.yaml`` it could NOT resolve. See
#: :func:`load_run_data_cfg` for why an unstamped config is trusted and a stamped one is refused.
UNRESOLVED_CONFIG_KEY = "_crest_config_unresolved"

#: ``data`` keys that must name an absolute directory once resolved, and the environment variable
#: each one is parameterized on. ``oc.env``'s default fires only when a variable is UNSET, so an
#: exported-but-EMPTY value resolves the root to ``""`` and reroots every path under it to ``/lincs/...``.
_ROOT_KEYS = (("shared_data", "CREST_SHARED_DATA"), ("ccle_root", "CREST_CCLE_ROOT"))


def _check_config_is_resolvable_provenance(experiment_dir: str, cfg) -> None:
    """Refuse a run-dir ``config.yaml`` that ``run_experiment.sh`` stamped as unresolved.

    That fallback copy records interpolation strings, not the paths the run read; resolving it here
    would substitute this process's environment for the training job's. An unstamped config is
    trusted (every config written before the stamp existed was resolved or is plain literals).
    """
    if not cfg.get(UNRESOLVED_CONFIG_KEY):
        return
    raise RuntimeError(
        f"{experiment_dir}/config.yaml is stamped {UNRESOLVED_CONFIG_KEY}=true: run_experiment.sh "
        f"could not resolve the Hydra config and fell back to an unresolved copy, so this file "
        f"records interpolation STRINGS, not the paths the run actually read. Resolving them now "
        f"would silently substitute THIS process's CREST_SHARED_DATA/CREST_ROOT for the training "
        f"job's.\n"
        f"To fix, in an environment matching the run's (`source activate.sh`), re-run just the "
        f"resolve step -- the block between the `# >>> resolve-config` and `# <<< resolve-config` "
        f"markers in scripts/run_experiment.sh. It rewrites config.yaml from "
        f".hydra/config.yaml and the stamp goes with it. From the crest root:\n"
        f"    EXP_DIR={experiment_dir} bash -c \"$(sed -n "
        f"'/# >>> resolve-config/,/# <<< resolve-config/p' scripts/run_experiment.sh)\"\n"
        f"⚠ It prints NOTHING on success -- the whole block is wrapped in "
        f"`if [ -f \"$EXP_DIR/.hydra/config.yaml\" ]`, so a missing .hydra/ is also silent. Confirm "
        f"with:\n"
        f"    grep -c {UNRESOLVED_CONFIG_KEY} {experiment_dir}/config.yaml   # expect 0\n"
        f"Nothing clears the stamp for you; if you are certain the two environments agree, delete "
        f"the `{UNRESOLVED_CONFIG_KEY}: true` line by hand instead."
    )


def _check_roots_are_absolute(experiment_dir: str, data: dict) -> None:
    """Fail on a bulk root that resolved to a relative path (typically ``""``).

    ``oc.env``'s default fires only when a variable is UNSET, so an exported-but-empty
    ``CREST_SHARED_DATA`` resolves the root to ``""`` and every bulk path to ``/lincs/...``.
    """
    for key, var in _ROOT_KEYS:
        root = data.get(key)
        if root is None:
            continue
        if not os.path.isabs(str(root)):
            raise ValueError(
                f"{experiment_dir}: data.{key} resolved to {str(root)!r}, which is not an absolute "
                f"path. ${var} is {os.environ.get(var)!r} in this process -- note that oc.env's "
                f"default fires only when the variable is UNSET, so an exported-but-EMPTY value "
                f"reroots every path under data.{key} to the filesystem root. Unset ${var} to take "
                f"the config's default, or point it at the bulk tree."
            )


def load_run_data_cfg(experiment_dir: str) -> dict | None:
    """The run's ``data`` config as a plain dict, with interpolations resolved and checked.

    Use this instead of ``yaml.safe_load(open(run/"config.yaml"))["data"]``: the data config names
    its bulk inputs through ``${.shared_data}`` (itself ``${oc.env:CREST_SHARED_DATA,...}``), and
    Hydra saves ``.hydra/config.yaml`` unresolved, so a plain YAML load returns the interpolation
    strings. Only the ``data`` subtree is resolved (it keeps its parent link, so references outside
    it still resolve); a config stamped unresolved is refused
    (:func:`_check_config_is_resolvable_provenance`), and the bulk roots must come out absolute
    (:func:`_check_roots_are_absolute`).

    Returns ``None`` if the run has no ``config.yaml`` / ``.hydra/config.yaml`` or no ``data``
    node. Raises ``RuntimeError`` for a stamped config and ``ValueError`` for a relative root.
    """
    from omegaconf import OmegaConf
    cfg = _load_experiment_config(experiment_dir)
    if cfg is None:
        return None
    _check_config_is_resolvable_provenance(experiment_dir, cfg)
    node = cfg.get("data")
    if node is None:
        return None
    data = _resolve_with_crest_root(node)
    _check_roots_are_absolute(experiment_dir, data)
    return data


def _resolve_with_crest_root(node) -> dict:
    """Resolve ``node``, supplying THIS checkout as ``CREST_ROOT`` if the process lacks one.

    The bulk roots default to ``${oc.env:CREST_ROOT}/inputs[/ccle]`` -- the in-checkout directory the
    Zenodo release unpacks into -- so an unset ``CREST_ROOT`` would make them relative and
    :func:`_check_roots_are_absolute` refuse. This reader IS crest code and knows which checkout it
    lives in, so it fills the gap for the duration of the resolve only: the process environment is
    restored afterwards, so nothing else starts seeing a ``CREST_ROOT`` it did not set.
    """
    from omegaconf import OmegaConf
    if os.environ.get("CREST_ROOT"):
        return OmegaConf.to_container(node, resolve=True)
    os.environ["CREST_ROOT"] = REPO
    try:
        return OmegaConf.to_container(node, resolve=True)
    finally:
        os.environ.pop("CREST_ROOT", None)


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------

def load_predictions(experiment_dir: str) -> dict:
    """``{"logfc": eval/logfc_predictions.pq or None, "metadata": eval/test_metadata.json or {}}``."""
    eval_dir = os.path.join(experiment_dir, "eval")
    result = {"logfc": None, "metadata": {}}

    meta_path = os.path.join(eval_dir, "test_metadata.json")
    if os.path.exists(meta_path):
        with open(meta_path) as f:
            result["metadata"] = json.load(f)

    logfc_path = os.path.join(eval_dir, "logfc_predictions.pq")
    if os.path.exists(logfc_path):
        result["logfc"] = pd.read_parquet(logfc_path)

    return result


def _h5ad_to_pert_vectors(
    h5ad_paths: list[str],
    gene_names: list[str],
    cell_line_filter: set[str] | None,
    cfg,
) -> dict[tuple[str, str], list[np.ndarray]]:
    """Load h5ad files and build ``{(pert, cell_line): [gene vectors]}`` (keyed per cell line)."""
    import anndata as ad

    pert_col = cfg.data.get("perturb_field", "perturbation")
    cl_col = cfg.data.get("cell_line_field", "cell_line")
    ctrl_key = cfg.data.get("control_key", "control")

    gene_index = {g: i for i, g in enumerate(gene_names)}
    pert_vecs: dict = {}

    for path in h5ad_paths:
        if not os.path.exists(path):
            log.warning(f"h5ad not found, skipping: {path}")
            continue
        adata = ad.read_h5ad(path)

        if cell_line_filter is not None:
            cl_vals = adata.obs[cl_col].astype(str).unique()
            # also drop '.' (DepMap display names such as 'Hs 944.T' vs h5ad 'HS944T')
            filter_normalized = {_normalize(s).replace('.', '') for s in cell_line_filter}
            matched = False
            for cl_name in cl_vals:
                if cl_name in cell_line_filter or _normalize(cl_name).replace('.', '') in filter_normalized:
                    matched = True
                    break
            if not matched:
                log.debug(f"No test CL match in {path} (has {cl_vals}, filter {cell_line_filter})")
                continue

        var_name_to_idx = {g: i for i, g in enumerate(adata.var_names)}
        shared_genes = [(g, var_name_to_idx[g]) for g in gene_names if g in var_name_to_idx]

        mask = adata.obs[pert_col] != ctrl_key
        adata_filt = adata[mask]
        X = adata_filt.X
        if sp.issparse(X):
            X = X.toarray()

        for i in range(adata_filt.n_obs):
            pert = adata_filt.obs[pert_col].iloc[i]
            row = X[i]
            vec = np.full(len(gene_names), np.nan, dtype=np.float32)
            for g, src_idx in shared_genes:
                vec[gene_index[g]] = row[src_idx]
            cl = str(adata_filt.obs[cl_col].iloc[i])
            pert_vecs.setdefault((pert, cl), []).append(vec)

    return pert_vecs


# ---------------------------------------------------------------------------
# Evaluators
# ---------------------------------------------------------------------------

def resolve_cell_line_key(target_cl, keys, mapper=None):
    """The key in ``keys`` naming the same cell line as ``target_cl``, or None.

    Cell lines appear in three forms: friendly names (``'THP-1'``), ACH IDs (``'ACH-000146'``) and
    h5ad raw strings (``'THP1'``). Tries an exact match, then ``_normalize``, then (with a
    ``CellLineMapper``) the ACH ID and the stripped DepMap name.
    """
    norm_lookup = {_normalize(k): k for k in keys}

    def find(name):
        if name in keys:
            return name
        return norm_lookup.get(_normalize(name))

    hit = find(target_cl)
    if hit is None and mapper is not None:
        for to_alt in (mapper.map, mapper.stripped_name):
            alt = to_alt(target_cl)
            if alt:
                hit = find(alt)
                if hit is not None:
                    break
    return hit


def align_cell_line(logfc_df, logfc_targs_per_cl, cl, mapper=None, *, tag="eval", logger=None):
    """``(pred, gt)`` frames (perturbation x genes) for test cell line ``cl``, NaN-cleaned, or None.

    ``logfc_df`` is indexed by ``(perturbation, cell_line)``; ``logfc_targs_per_cl`` maps
    ``(pert, cell) -> GT vector`` over ``logfc_df``'s columns. Perturbations whose GT row is all
    NaN are dropped, then gene columns with NaN in any retained GT or prediction row. Returns None
    (with a warning prefixed by ``tag``) when the line has no GT, no predictions, fewer than two
    shared perturbations or fewer than two valid genes.
    """
    logger = logger or log
    gt_key = resolve_cell_line_key(cl, list({c for (_, c) in logfc_targs_per_cl.keys()}), mapper)
    if gt_key is None:
        logger.warning(f"  {tag}: no GT for {cl}, skipping")
        return None
    df_key = resolve_cell_line_key(
        cl, list(logfc_df.index.get_level_values("cell_line").unique()), mapper)
    if df_key is None:
        logger.warning(f"  {tag}: no predictions for {cl}, skipping")
        return None
    gt_for_cl = {p: v for (p, c), v in logfc_targs_per_cl.items() if c == gt_key}
    try:
        pred_df_cl = logfc_df.xs(df_key, level="cell_line")
    except KeyError:
        logger.warning(f"  {tag}: no predictions for {cl}, skipping")
        return None

    gt_df_cl = pd.DataFrame.from_dict(gt_for_cl, orient="index", columns=list(logfc_df.columns))
    # Drop perts whose entire GT row is NaN (they would poison the reference mean).
    all_nan_rows = gt_df_cl.isna().all(axis=1)
    if all_nan_rows.any():
        gt_df_cl = gt_df_cl.loc[~all_nan_rows]

    shared_perts = pred_df_cl.index.intersection(gt_df_cl.index)
    if len(shared_perts) < 2:
        logger.warning(f"  {tag}: <2 shared perts for {cl}, skipping")
        return None
    pred_sub = pred_df_cl.loc[shared_perts]
    gt_sub = gt_df_cl.loc[shared_perts]

    # Drop gene columns with NaN in any pert's GT or pred.
    valid_cols = ~(gt_sub.isna().any(axis=0) | pred_sub.isna().any(axis=0))
    n_total = len(valid_cols)
    n_valid = int(valid_cols.sum())
    if n_valid < 2:
        logger.warning(f"  {tag}: <2 valid genes for {cl}, skipping")
        return None
    if n_valid < n_total:
        logger.info(f"  {tag} {cl}: {n_valid}/{n_total} genes retained after NaN filter")
        pred_sub = pred_sub.loc[:, valid_cols]
        gt_sub = gt_sub.loc[:, valid_cols]
    return pred_sub, gt_sub


def run_systema_eval(
    logfc_df,
    logfc_targs_per_cl,
    eval_cfg,
    test_cell_lines,
    output_dir,
    mapper=None,
):
    """Per-CL systema PearsonΔ / Δk evaluation.

    For each cell line in ``test_cell_lines``, build per-pert prediction and
    GT-centroid DataFrames from in-memory data, then call
    ``systema_eval.run_systema_evaluation`` with a CL-specific reference (the
    mean of GT centroids in that CL is computed inside ``compute_pearson_delta``).

    Saves one ``<output_dir>/<cl>/`` directory per CL via ``SystemaEvalResult.save``,
    plus ``<output_dir>/results.json`` with per-CL summaries and an ``_aggregate``
    block (unweighted macro means over the CLs that produced results).

    Cell lines are matched and NaN-cleaned by :func:`align_cell_line`.
    """
    from systema_eval.config import SystemaEvalConfig
    from systema_eval.evaluate import run_systema_evaluation

    os.makedirs(output_dir, exist_ok=True)
    top_k = int(eval_cfg.get("top_k_de", 20))
    cfg = SystemaEvalConfig(top_k_de=top_k)

    per_cl_summaries: dict[str, dict] = {}

    for cl in test_cell_lines:
        aligned = align_cell_line(logfc_df, logfc_targs_per_cl, cl, mapper, tag="systema_eval")
        if aligned is None:
            continue
        pred_sub, gt_sub = aligned

        try:
            result = run_systema_evaluation(
                predictions=pred_sub,
                ground_truth=gt_sub,
                config=cfg,
            )
        except Exception as e:
            log.error(f"  systema_eval: {cl} failed: {e}")
            continue

        cl_dir = os.path.join(output_dir, cl)
        result.save(cl_dir)
        per_cl_summaries[cl] = dict(result.summary)
        log.info(
            f"  systema_eval {cl}: n={result.summary.get('n_perturbations_scored', 0)}, "
            f"corr_all={result.summary.get('mean_corr_all', float('nan')):.4f}, "
            f"corr_top{top_k}={result.summary.get('mean_corr_top_k_de', float('nan')):.4f}"
        )

    # Top-level aggregate: unweighted macro means over CLs that produced results.
    n_cls = len(per_cl_summaries)
    if n_cls:
        macro_all = float(np.nanmean(
            [s.get("mean_corr_all", float("nan")) for s in per_cl_summaries.values()]
        ))
        macro_topk = float(np.nanmean(
            [s.get("mean_corr_top_k_de", float("nan")) for s in per_cl_summaries.values()]
        ))
        n_perts_total = int(sum(
            s.get("n_perturbations_scored", 0) for s in per_cl_summaries.values()
        ))
    else:
        macro_all = float("nan")
        macro_topk = float("nan")
        n_perts_total = 0

    aggregate = {
        "mean_corr_all_macro": macro_all,
        "mean_corr_top_k_de_macro": macro_topk,
        "n_cell_lines": n_cls,
        "n_perturbations_total": n_perts_total,
        "top_k_de": top_k,
    }
    out = {**per_cl_summaries, "_aggregate": aggregate}
    with open(os.path.join(output_dir, "results.json"), "w") as f:
        json.dump(out, f, indent=2)
    log.info(
        f"  systema_eval aggregate: n_cls={n_cls}, "
        f"mean_corr_all_macro={macro_all:.4f}, "
        f"mean_corr_top_k_de_macro={macro_topk:.4f}"
    )


def _load_compound_names(experiment_dir) -> set[str] | None:
    """Return the set of compound perturbation names for this experiment, or None.

    Reads the resolved Hydra config (config.yaml or .hydra/config.yaml) for
    data.compound_fp_path, then loads that parquet's index (compound names). Used only
    to split eval metrics by modality (compound vs gene); never required.
    """
    cfg = load_run_data_cfg(experiment_dir)
    if cfg is None:
        return None
    fp_path = cfg.get("compound_fp_path")
    if not fp_path or not os.path.exists(fp_path):
        return None
    df = pd.read_parquet(fp_path)
    return {str(name) for name in df.index}


def _load_logfc_ground_truth(cfg, experiment_dir, test_cell_lines, gene_names):
    """Gene-arm ground truth ``{(pert, cell_line): mean vector}`` over the test cell lines.

    Read from ``data.perturbseq_paths`` (falling back to the compound h5ads for a compound-only
    run). ``{}`` if ``cfg`` is None.
    """
    if cfg is None:
        return {}

    paths = list(cfg.data.get("perturbseq_paths") or [])
    if not paths:
        paths = list(cfg.data.get("compound_paths") or [])

    # Build filter set with both names and ACH IDs for matching h5ad cell lines
    cl_map_path = os.path.join(experiment_dir, "eval", "test_metadata.json")
    cl_map = {}
    if os.path.exists(cl_map_path):
        with open(cl_map_path) as f:
            cl_map = json.load(f).get("cell_line_map", {})
    name_to_ach = {v: k for k, v in cl_map.items()}
    test_cl_set = set(test_cell_lines) | {name_to_ach.get(cl, "") for cl in test_cell_lines} - {""}

    pert_vecs = _h5ad_to_pert_vectors(paths, gene_names, test_cl_set, cfg)
    return {k: np.nanmean(v, axis=0) for k, v in pert_vecs.items()}
