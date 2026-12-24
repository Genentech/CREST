"""Collate the five-split (CV5) evaluation outputs into one long table: one row per value.

Schema: ``method, split, cell_line, metric, value`` with ``split`` in ``S1..S5`` and ``cell_line`` either a held-out
line (DepMap stripped name) or ``_split`` (the split-level aggregate). Metrics:

* ``pearson_{gene,compound,combined}`` -- Pearson Delta (``corr_all``) on gene set ``ag`` (all 10,174 genes) or
  ``lm`` (978 landmarks), from ``systema/<tag>/summary.json``;
* ``rank_{gene,compound}`` -- discrimination rank (prediction-anchored; lower is better), from
  ``retrieval_rank/<tag>/results.json``;
* ``cond_hits10, cond_mrr, pert_hits10, pert_mrr, cl_hits1`` -- pooled retrieval, macro over modality within each
  held-out line, then over lines (per line value = mean over modalities), from ``retrieval_k/<tag>/results.json``;
* ``{cond_hits10,pert_hits10,cl_hits1}_{gene,compound}`` -- the same retrieval scored per modality (split level
  only; condition / perturbation = mean over held-out lines, context = the scorer's ``macro_top1``).

Every value is read from the scorer outputs of one run per model and split (seed 85; seed 0 classical, seed 42
TabICL). :data:`SOURCES` maps each method label to its artifacts under ``--runs-root``:

========================== ===================================================================================
``CREST kNN code (tuned)``  CREST, softmax-kNN readout, (k, T) selected on validation (combined rule)
                            ``knn_readouts/cv5_sK/s85/crest/code_resp``
``CREST (code space)``      CREST retrieval in its embedding space
                            ``cv5/experiments/cv5_sK_final_s85/eval/retrieval_k_code``
``{MSE,WMSE}``              matched backbones, decoder: ``cv5/experiments/cv5_sK_{mse,wmse}_s85/eval``
``{MSE,WMSE} kNN {expr,code} (tuned)``  backbones + atlas retrieval ``knn_readouts/cv5_sK/s85/{mse,wmse}/*_resp``
``PertOmni kNN code (tuned)``  PertOmni-style encoder + kNN ``knn_readouts/retrain_knn/cv5_sK/s85/pertomni/code_resp``
``PertOmni-style encoder``  its embedding-space retrieval ``knn_readouts/cv5_rescore_v2/SK/PertOmni`` (written by
                            ``crest.eval.retrieval.retrieval_k --kind contrastive --run
                            <runs-root>/knn_readouts/retrain/pertomni_cv5_sK_s85 --out-dir <that dir>``)
``PCA-kNN (tuned)``         ``pca_knn/cv5_sK/baseline/input_knn``
``LA``                      PerturBench Latent Additive (op3) ``latent_additive/train/cv5_sK_la_op3_s85/eval``
``Ridge, RF, XGBoost``      ``cv5/experiments/_baselines/cv5_sK/eval``
``TabICL``                  ``cv5/experiments/_tabicl/cv5_sK/tabicl_gradedv2_direct_s42_lincspca/eval``
``Pert. mean, Global mean, Oracle k=10``  reference predictors ``cv5/experiments/_baselines/cv5_sK/eval``
========================== ===================================================================================

    python -m crest.paper.collate --runs-root R --out DIR     # -> DIR/long.csv, DIR/summary.csv
"""
from __future__ import annotations

import json
import math
import warnings
from pathlib import Path
from typing import Callable, Iterable

import numpy as np
import pandas as pd

SPLITS = (1, 2, 3, 4, 5)
COLUMNS = ["method", "split", "cell_line", "metric", "value"]
LOWER_IS_BETTER = {"rank_gene", "rank_compound"}
#: paired-test units: five CV splits x three held-out lines
EXPECTED_UNITS = 15
RETRIEVAL = ("cond_hits10", "cond_mrr", "pert_hits10", "pert_mrr", "cl_hits1")
#: chance level of the reported retrieval metrics (1,000 candidates; three held-out lines)
CHANCE = {"cond_hits10": 0.010, "pert_hits10": 0.010, "cl_hits1": 1 / 3}

_CV5 = "cv5/experiments"
_KNN = "knn_readouts"


def _knn(base: str, method: str) -> dict[str, str]:
    """Artifacts of one kNN-runner task (``crest.eval.baselines_knn.run_baseline``), tuned readout."""
    tag = f"{method}_tuned"
    return {"systema": f"{base}/systema/{tag}/summary.json", "rk": f"{base}/retrieval_k/{tag}/results.json",
            "rank": f"{base}/retrieval_rank/{tag}/results.json"}


def _evaldir(ev: str, systema: str = "systema/decode", rk: str | None = "retrieval_k",
             rank: str | None = "retrieval_rank") -> dict[str, str | None]:
    return {"systema": f"{ev}/{systema}/summary.json", "rk": rk and f"{ev}/{rk}/results.json",
            "rank": rank and f"{ev}/{rank}/results.json"}


def _backbone(m: str) -> Callable[[int], dict]:
    return lambda k: _evaldir(f"{_CV5}/cv5_s{k}_{m.lower()}_s85/eval")


def _classical(tag: str) -> Callable[[int], dict]:
    def f(k: int) -> dict:
        b = f"{_CV5}/_baselines/cv5_s{k}/eval"
        t = f"classical_{tag}_s0_lincspca"
        return {"systema": f"{b}/systema/{t}/summary.json", "rk": f"{b}/retrieval_k/{t}/results.json",
                "rank": f"{b}/retrieval_rank/{t}/results.json"}
    return f


def _reference(tag: str, rank: bool = True) -> Callable[[int], dict]:
    def f(k: int) -> dict:
        b = f"{_CV5}/_baselines/cv5_s{k}/eval"
        return {"systema": f"{b}/systema/{tag}/summary.json", "rk": None,
                "rank": f"{b}/retrieval_rank/{tag}/results.json" if rank else None}
    return f


def _tabicl(k: int) -> dict:
    r = f"{_CV5}/_tabicl/cv5_s{k}/tabicl_gradedv2_direct_s42_lincspca/eval"
    return {"systema": f"{r}/systema/direct_lincspca/summary.json", "rk": f"{r}/retrieval_k/results.json",
            "rank": f"{r}/retrieval_rank/results.json"}


#: method label -> (split k -> {"systema" | "rk" | "rank": path relative to the runs root, or None})
SOURCES: dict[str, Callable[[int], dict]] = {
    "CREST kNN code (tuned)": lambda k: _knn(f"{_KNN}/cv5_s{k}/s85/crest/code_resp", "code_resp"),
    "CREST (code space)": lambda k: {"systema": None, "rank": None,
                                     "rk": f"{_CV5}/cv5_s{k}_final_s85/eval/retrieval_k_code/results.json"},
    "MSE": _backbone("MSE"),
    "WMSE": _backbone("WMSE"),
    "MSE kNN expr (tuned)": lambda k: _knn(f"{_KNN}/cv5_s{k}/s85/mse/expr_resp", "expr_resp"),
    "MSE kNN code (tuned)": lambda k: _knn(f"{_KNN}/cv5_s{k}/s85/mse/code_resp", "code_resp"),
    "WMSE kNN expr (tuned)": lambda k: _knn(f"{_KNN}/cv5_s{k}/s85/wmse/expr_resp", "expr_resp"),
    "WMSE kNN code (tuned)": lambda k: _knn(f"{_KNN}/cv5_s{k}/s85/wmse/code_resp", "code_resp"),
    "PertOmni kNN code (tuned)": lambda k: _knn(f"{_KNN}/retrain_knn/cv5_s{k}/s85/pertomni/code_resp", "code_resp"),
    "PertOmni-style encoder": lambda k: {"systema": None, "rank": None,
                                         "rk": f"{_KNN}/cv5_rescore_v2/S{k}/PertOmni/results.json"},
    "PCA-kNN (tuned)": lambda k: _knn(f"pca_knn/cv5_s{k}/baseline/input_knn", "input_knn"),
    "LA": lambda k: _evaldir(f"latent_additive/train/cv5_s{k}_la_op3_s85/eval"),
    "Ridge": _classical("ridge"),
    "RF": _classical("rf"),
    "XGBoost": _classical("xgb"),
    "TabICL": _tabicl,
    "Pert. mean": _reference("pert_mean"),
    "Global mean": _reference("global_mean"),
    "Oracle k=10": _reference("oracle_k10", rank=False),
}


def _load(path: Path | None) -> dict | None:
    if path is None:
        return None
    with open(path) as f:
        return json.load(f)


def artifact_rows(method: str, split: str, art: dict, names: dict | None = None, gene_set: str = "ag") -> list[dict]:
    """Long rows from one method's loaded scorer outputs on one split.

    Args:
        art: ``{"systema": summary.json, "rk": retrieval_k results.json, "rank": retrieval_rank results.json}``
            (dicts; missing entries / ``None`` are skipped).
        names: DepMap ``ModelID -> display name``; unknown IDs are kept as they are.
        gene_set: systema gene set for Pearson Delta (``ag`` all genes, ``lm`` landmarks).
    """
    names = names or {}
    out: list[dict] = []

    def add(metric: str, cl: str, v) -> None:
        if v is not None and math.isfinite(v):
            out.append({"method": method, "split": split, "cell_line": names.get(cl, cl), "metric": metric,
                        "value": float(v)})

    s = art.get("systema")
    if s:
        for arm in ("combined", "gene", "compound"):
            key = f"{arm}::{gene_set}"
            if key not in s["aggregate"]:
                raise ValueError(f"{method} {split}: systema summary has no {key}")
            add(f"pearson_{arm}", "_split", s["aggregate"][key].get("corr_all_macro"))
            for cl, d in s.get("per_cell", {}).get(key, {}).items():
                add(f"pearson_{arm}", cl, d.get("corr_all_mean"))
    r = art.get("rk")
    if r:
        for metric, blk, key in (("cond_hits10", r, "retrieval_top10_sampled"), ("cond_mrr", r, "mrr_sampled"),
                                 ("pert_hits10", r["perturbation_within_cl"], "retrieval_top10_sampled"),
                                 ("pert_mrr", r["perturbation_within_cl"], "mrr_sampled"),
                                 ("cl_hits1", r["cellline_retrieval"], "top1")):
            if "macro_line_modality" not in blk:
                raise ValueError(f"{method} {split}: retrieval output lacks `macro_line_modality`; re-score it with "
                                 "crest.eval.retrieval.retrieval_k")
            add(metric, "_split", blk["macro_line_modality"][key])
            for cl, by_mod in blk.get("per_cell_line_stratum", {}).items():
                add(metric, cl, float(np.mean([d[key] for d in by_mod.values()])))
                if metric == "cl_hits1":                   # per-modality context units (Table S3)
                    for arm, d in by_mod.items():
                        add(f"{metric}_{arm}", cl, d[key])
        for arm, blk in r.get("by_modality", {}).items():
            for metric, sub, key in (("cond_hits10", blk, "retrieval_top10_sampled"),
                                     ("pert_hits10", blk["perturbation_within_cl"], "retrieval_top10_sampled")):
                per = sub[f"{key}_per_cell_line"]
                add(f"{metric}_{arm}", "_split", sum(per.values()) / len(per))
                for cl, v in per.items():                  # per-modality paired-test units (Table S3)
                    add(f"{metric}_{arm}", cl, v)
            add(f"cl_hits1_{arm}", "_split", blk["cellline_retrieval"].get("macro_top1"))
    q = art.get("rank")
    if q:
        for arm in ("gene", "compound"):
            add(f"rank_{arm}", "_split", q["_aggregate"].get(arm, {}).get("mean_rank_pred_anchored_macro"))
            for cl, d in q.items():
                if not cl.startswith("_") and arm in d:
                    add(f"rank_{arm}", cl, d[arm]["mean_rank_pred_anchored"])
    return out


def long_table(runs_root: str | Path, methods: Iterable[str] | None = None, names: dict | None = None,
               gene_set: str = "ag", splits: Iterable[int] = SPLITS) -> pd.DataFrame:
    """Long table for ``methods`` (default: all of :data:`SOURCES`) over ``splits``.

    Raises FileNotFoundError naming the first missing artifact: a table must never silently lose a cell.
    """
    root = Path(runs_root)
    rows: list[dict] = []
    for m in (list(SOURCES) if methods is None else methods):
        for k in splits:
            paths = {key: (root / p if p else None) for key, p in SOURCES[m](k).items()}
            missing = [str(p) for p in paths.values() if p is not None and not p.exists()]
            if missing:
                raise FileNotFoundError(f"{m} S{k}: missing {missing[0]}")
            rows += artifact_rows(m, f"S{k}", {key: _load(p) for key, p in paths.items()}, names, gene_set)
    return pd.DataFrame(rows, columns=COLUMNS)


def summarize(long: pd.DataFrame) -> pd.DataFrame:
    """Split-level mean, SD (ddof = 1) and count per (metric, method)."""
    s = long[long.cell_line == "_split"]
    return s.groupby(["metric", "method"], sort=False).value.agg(["mean", "std", "count"]).reset_index()


def stats_lookup(summary: pd.DataFrame) -> Callable[[str, str], tuple[float | None, float | None]]:
    """``f(method, metric) -> (mean, sd)`` over the split-level values, ``(None, None)`` if absent."""
    idx = summary.set_index(["method", "metric"])

    def f(method: str, metric: str) -> tuple[float | None, float | None]:
        if (method, metric) not in idx.index:
            return None, None
        r = idx.loc[(method, metric)]
        return float(r["mean"]), (None if pd.isna(r["std"]) else float(r["std"]))
    return f


def unit_values(long: pd.DataFrame, metric: str) -> pd.DataFrame:
    """Per (split, held-out line) values of ``metric``, one column per method (the paired-test units)."""
    d = long[(long.metric == metric) & (long.cell_line != "_split")]
    return d.pivot_table(index=["split", "cell_line"], columns="method", values="value")


def paired_tests(long: pd.DataFrame, reference: str, methods: Iterable[str], metrics: Iterable[str],
                 alternative: str = "two-sided") -> pd.DataFrame:
    """Wilcoxon of ``reference`` vs each method over split x held-out line units, Holm within metric.

    ``alternative`` as :func:`crest.stats.wilcoxon_paired` (``"greater"``: H1 ``reference`` better).

    Units where either value is missing are dropped; ``n`` = units tested (a warning is issued when it is not
    :data:`EXPECTED_UNITS`). Columns: ``metric, vs, n, ref_better, median_diff, p_wilcoxon, p_holm``
    (``median_diff`` = reference - method).
    """
    from crest.stats import holm, wilcoxon_paired

    out = []
    for metric in metrics:
        w = unit_values(long, metric)
        rows = []
        for m in methods:
            if m == reference:
                continue
            pair = w[[reference, m]].dropna()
            if len(pair) != EXPECTED_UNITS:
                warnings.warn(f"paired test {metric}: {reference} vs {m} has {len(pair)} units, "
                              f"expected {EXPECTED_UNITS}", stacklevel=2)
            t = wilcoxon_paired(pair[reference], pair[m], higher_is_better=metric not in LOWER_IS_BETTER,
                                alternative=alternative)
            rows.append({"metric": metric, "vs": m, "n": t["n"], "ref_better": t["wins"],
                         "median_diff": t["median_diff"], "p_wilcoxon": t["p"]})
        if rows:
            df = pd.DataFrame(rows)
            df["p_holm"] = holm(df.p_wilcoxon)
            out.append(df)
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()


def main(argv: list[str] | None = None) -> None:
    from crest.paper.common import cell_line_names, parser, runs_root

    ap = parser(__doc__.splitlines()[0])
    a = ap.parse_args(argv)
    long = long_table(runs_root(a.runs_root), names=cell_line_names())
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    long.to_csv(out / "long.csv", index=False)
    summarize(long).to_csv(out / "summary.csv", index=False)
    print(f"wrote {out}/long.csv ({len(long)} rows), summary.csv")


if __name__ == "__main__":
    main()
