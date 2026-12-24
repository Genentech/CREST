"""tab:robustness -- Condition Retrieval@10 of every model at its default and alternative hyperparameters.

    python -m crest.paper.robustness --runs-root R --out DIR     # -> DIR/robustness.{tex,csv}

One row per (model, setting): mean +- SD over the five CV splits of the split-level Condition Retrieval@10
(``macro_line_modality.retrieval_top10_sampled`` of a ``crest.eval.retrieval.retrieval_k`` artifact: mean hit per
held-out line and modality, then over modalities, then over lines). CREST and the PertOmni-style encoder retrieve
in their embedding space, every other model with its predicted profiles. Defaults are the Table 1 runs.

Artifacts read under ``R`` (``k`` = split 1..5):

* CREST d=128: ``cv5/experiments/cv5_s{k}_final_s85/eval/retrieval_k_code/results.json`` (the Table 1 row);
  d=64/256: ``ablations/dims/cv5_s{k}_cd{d}_s85/eval/retrieval_k_code/results.json``
* MSE / wMSE d=128: ``cv5/experiments/cv5_s{k}_{mse,wmse}_s85/eval/retrieval_k/results.json``;
  d=64/256: ``ablations/backbone_dims/cv5_s{k}_{mse,wmse}_cd{d}_s85/eval/retrieval_k/results.json``
* PertOmni-style d=128: ``knn_readouts/cv5_rescore_v2/S{k}/PertOmni/results.json``;
  d=64/256: ``pertomni/pertomni_dim/_rescore_main/cd{d}_S{k}/results.json`` (both written by
  ``crest.eval.retrieval.retrieval_k --kind contrastive --run RUN --out-dir <that dir>``, RUN =
  ``knn_readouts/retrain/pertomni_cv5_s{k}_s85`` / ``pertomni/pertomni_dim/pertomni_cd{d}_cv5_s{k}_s85``)
* Ridge / RF / XGBoost defaults: ``cv5/experiments/_baselines/cv5_s{k}/eval/retrieval_k/classical_<m>_s0_lincspca/results.json``;
  other settings: ``ablations/baselines/<setting>/cv5_s{k}/eval/retrieval_k/classical_<m>_s0_lincspca/results.json``
* TabICL default: ``cv5/experiments/_tabicl/cv5_s{k}/tabicl_gradedv2_direct_s42_lincspca/eval/retrieval_k/results.json``;
  32 estimators: same under ``ablations/baselines/tabicl_ne32/``
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Callable

import pandas as pd

from crest.paper.common import cell, parser, runs_root as _runs_root, table_float, write_artifact
from crest.stats import mean_sd

NAME = "robustness"
SPLITS = (1, 2, 3, 4, 5)
CAPTION = (r"\textbf{Robustness to hyperparameters.} Condition Retrieval@10 of each model at its default setting and at "
           r"alternative settings of its main hyperparameter (indented). "
           r"Values are the mean\,$\pm$\,SD over five splits.")
HEAD = [r"Model and setting & Condition Retrieval@10 ($\uparrow$) \\"]


def _cv5(k: int, run: str) -> str:
    return f"cv5/experiments/cv5_s{k}_{run}_s85/eval/retrieval_k/results.json"


def _classical(root: str, m: str) -> Callable[[int], str]:
    return lambda k: f"{root}/cv5_s{k}/eval/retrieval_k/classical_{m}_s0_lincspca/results.json"


def _tabicl(root: str) -> Callable[[int], str]:
    return lambda k: f"{root}/cv5_s{k}/tabicl_gradedv2_direct_s42_lincspca/eval/retrieval_k/results.json"


def _dims(model: str, display: str, default: Callable[[int], str], other: Callable[[int, int], str]) -> tuple:
    return (model, display, [(r"$d{=}128$ (default)", default)]
            + [(rf"$d{{=}}{d}$", (lambda k, d=d: other(k, d))) for d in (64, 256)])


B_CV5, B_ABL = "cv5/experiments/_baselines", "ablations/baselines"
#: (model, display name, [(setting label, split -> artifact path relative to the runs root)]); first = default
SPEC: list[tuple[str, str, list[tuple[str, Callable[[int], str]]]]] = [
    _dims("CREST", r"\model", lambda k: f"cv5/experiments/cv5_s{k}_final_s85/eval/retrieval_k_code/results.json",
          lambda k, d: f"ablations/dims/cv5_s{k}_cd{d}_s85/eval/retrieval_k_code/results.json"),
    _dims("MSE", "Matched backbone (MSE)", lambda k: _cv5(k, "mse"),
          lambda k, d: f"ablations/backbone_dims/cv5_s{k}_mse_cd{d}_s85/eval/retrieval_k/results.json"),
    _dims("WMSE", "Matched backbone (wMSE)", lambda k: _cv5(k, "wmse"),
          lambda k, d: f"ablations/backbone_dims/cv5_s{k}_wmse_cd{d}_s85/eval/retrieval_k/results.json"),
    _dims("PertOmni-style encoder", "PertOmni-style encoder",
          lambda k: f"knn_readouts/cv5_rescore_v2/S{k}/PertOmni/results.json",
          lambda k, d: f"pertomni/pertomni_dim/_rescore_main/cd{d}_S{k}/results.json"),
    ("Ridge", "Ridge regression", [(r"$\alpha{=}10$ (default)", _classical(B_CV5, "ridge")),
                                   (r"$\alpha{=}1$", _classical(f"{B_ABL}/ridge_a1", "ridge")),
                                   (r"$\alpha{=}100$", _classical(f"{B_ABL}/ridge_a100", "ridge"))]),
    ("RF", "Random forest", [("unlimited depth (default)", _classical(B_CV5, "rf")),
                             ("max depth $10$", _classical(f"{B_ABL}/rf_d10", "rf")),
                             ("max depth $20$", _classical(f"{B_ABL}/rf_d20", "rf"))]),
    ("XGBoost", "XGBoost", [("max depth $6$ (default)", _classical(B_CV5, "xgb")),
                            ("max depth $3$", _classical(f"{B_ABL}/xgb_d3", "xgb"))]),
    ("TabICL", "TabICL", [("$8$ estimators (default)", _tabicl("cv5/experiments/_tabicl")),
                          ("$32$ estimators", _tabicl(f"{B_ABL}/tabicl_ne32"))]),
]


def condition_hits10(path: Path) -> float:
    """Split-level Condition Retrieval@10 (line x modality macro) of one ``retrieval_k`` artifact."""
    r = json.loads(Path(path).read_text())
    if "macro_line_modality" not in r:
        raise SystemExit(f"{path}: no `macro_line_modality` (scored before the macro); re-score with retrieval_k")
    return float(r["macro_line_modality"]["retrieval_top10_sampled"])


def collect(runs_root: Path) -> pd.DataFrame:
    """Long table ``model, setting, default, split, value`` over every (model, setting, split)."""
    rows = []
    for model, _, settings in SPEC:
        for i, (label, path) in enumerate(settings):
            for k in SPLITS:
                rows.append({"model": model, "setting": label, "default": i == 0, "split": f"S{k}",
                             "metric": "cond_hits10", "value": condition_hits10(runs_root / path(k))})
    return pd.DataFrame(rows)


def render(long: pd.DataFrame) -> str:
    """The ``table`` float from the long table."""
    body = []
    for i, (model, disp, settings) in enumerate(SPEC):
        if i:
            body.append(r"\midrule")
        for j, (label, _) in enumerate(settings):
            v = long[(long.model == model) & (long.setting == label)].value
            if len(v) != len(SPLITS):
                raise SystemExit(f"{model} {label}: {len(v)} splits, expected {len(SPLITS)}")
            c = cell(*mean_sd(v))
            body.append(rf"{disp}, {label} & {c} \\" if j == 0 else rf"\quad {label} & {c} \\")
    tex = table_float("lc", HEAD, body, CAPTION, "tab:robustness")
    return tex


def build(runs_root: str | Path | None, out: str | Path) -> list[Path]:
    """Write ``robustness.tex`` and ``robustness.csv`` (per-split values) into ``out``."""
    long = collect(_runs_root(runs_root))
    return write_artifact(out, NAME, render(long), long, source="robustness")


def main(argv: list[str] | None = None) -> None:
    a = parser(__doc__.splitlines()[0]).parse_args(argv)
    for p in build(a.runs_root, a.out):
        print("wrote", p)


if __name__ == "__main__":
    main()
