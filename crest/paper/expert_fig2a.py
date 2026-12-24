"""tab:expert_fig2a, tab:expert_fig2a_perfold -- single-cell inverse perturbation retrieval (ExPert Fig. 2a benchmark).

Reads the ``fig2a`` stage's tables (``scripts/expert_fig2a/run.sh fig2a``, i.e. ``python -m
crest.eval.expert_bench.fig2a``; written to ``$EXPERT_BENCH_WORK/scored/``), copied to the runs root:

* ``<runs-root>/expert_fig2a/final/scored/per_fold.csv`` -- one row per (method, regime, fold): Recall@k, MRR,
  F1, AUROC, each the mean over the fold's matched held-out views.
* ``<runs-root>/expert_fig2a/final/scored/per_view.csv`` -- one row per (method, fold, view); counts views.

Only the held-out-dataset regime (``regime == "ood"``) is tabulated. Values are mean +- SD over folds (the unit of the
manuscript's tests, :mod:`crest.eval.expert_bench.stats`). Rows of the main table: CREST, ExPert, then every other
method by Recall@10; the per-fold table compares CREST, ExPert and the strongest other method.

``Table4_expert_fig2a_tests.csv`` holds the paired tests quoted in the text (:func:`tests`).

    python -m crest.paper.expert_fig2a --runs-root R --out DIR
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from crest.paper.common import cell, parser, runs_root as _runs_root, table_float, write_artifact

SUBDIR = Path("expert_fig2a/final/scored")
COLS = ["R1", "R10", "MRR", "F1", "AUROC"]
NAMES = {"CREST": r"\model", "ExPert": "ExPert", "fingerprint_perdataset": "Fingerprint (per dataset)",
         "fingerprint_merged": "Fingerprint (merged)", "baseline_centroid_notarget": "Centroid",
         "xgboost_capped": "XGBoost", "linreg": "Linear regression", "cellot": "CellOT", "scgpt": "scGPT",
         "gears": "GEARS", "scouter": "Scouter", "genepert": "GenePert", "baseline_prior": "Frequency",
         "baseline_random": r"\textit{Random predictor}"}
#: held-out datasets of each evaluated fold (folds 5 and 7 hold out only X-Atlas, which is not evaluated)
HELD = {"fold_0": "Marson donor 2; HepG2", "fold_1": "Marson donor 4; RPE-1", "fold_2": "Marson donor 3; Jurkat",
        "fold_3": "Marson donor 1; Wong (TeloHAEC)", "fold_4": "K562 (two screens)", "fold_6": "Mali (iPSC)",
        "fold_8": "Zhuang (hESC)", "fold_9": "Marson resting (all donors)",
        "fold_10": "Marson stimulated 48\\,h (all donors)", "fold_11": "Marson stimulated 8\\,h (all donors)"}
HEAD_MAIN = [r"Method & Recall@1 ($\uparrow$) & Recall@10 ($\uparrow$) & MRR ($\uparrow$) & F1 ($\uparrow$) & "
             r"AUROC ($\uparrow$) \\"]


def load(root: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    d = root / SUBDIR
    pf, pv = pd.read_csv(d / "per_fold.csv"), pd.read_csv(d / "per_view.csv")
    return pf[pf.regime == "ood"], pv[pv.regime == "ood"]


def summarize(pf: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    """(mean, SD over folds, row order)."""
    g = pf.groupby("method")[COLS]
    mu, sd = g.mean(), g.std(ddof=1)
    for m in ("CREST", "ExPert"):
        if m not in mu.index:
            raise ValueError(f"per_fold.csv has no {m} rows")
    rest = mu.drop(index=["CREST", "ExPert"]).sort_values("R10", ascending=False)
    return mu, sd, ["CREST", "ExPert"] + list(rest.index)


def tests(root: Path) -> pd.DataFrame:
    """CREST vs each other method, per metric of the table: paired one-sided Wilcoxon signed-rank test over the folds
    (n = number of evaluated folds; the fold value is the mean over its held-out views), H1 = CREST better (ExPert:
    H1 = ExPert better, the direction of its mean advantage); Holm across the table's metrics within a comparison.
    Columns: ``ref, method, regime, metric, alternative, n_folds, diff_mean, diff_sd, won, lost, p, p_holm``."""
    from crest.eval.expert_bench.stats import compare_all

    pf = pd.read_csv(root / SUBDIR / "per_fold.csv")
    return compare_all(pf, "ood", "CREST", COLS)


def _fold_num(f: str) -> int:
    return int(str(f).split("_")[1])


def build(runs_root: str | Path | None, out: str | Path) -> list[Path]:
    pf, pv = load(_runs_root(runs_root))
    mu, sd, order = summarize(pf)
    n_folds = pf[pf.method == "CREST"].fold.nunique()

    body = []
    for i, m in enumerate(order):
        if i == 2:
            body.append(r"\midrule")
        body.append(f"{NAMES.get(m, m)} & " + " & ".join(cell(mu.loc[m, k], sd.loc[m, k]) for k in COLS) + r" \\")
    cap = (r"\textbf{Single-cell perturbation retrieval on held-out datasets.} Given a query group of up to $10$ "
           r"perturbed single cells from an unseen cellular context (held-out cell line, stimulation state, or donor), "
           r"models recover the causal perturbation by ranking all $1{,}157$ candidate CRISPRi perturbations "
           rf"(\citet{{Schwartz2026}} benchmark). Values are the mean\,$\pm$\,SD over ${n_folds}$ cross-validation "
           r"folds.")
    main = mu.loc[order].add_suffix("_mean").join(sd.loc[order].add_suffix("_sd")).reset_index()
    written = write_artifact(out, "expert_fig2a_main", table_float("lccccc", HEAD_MAIN, body, cap, "tab:expert_fig2a"),
                             main, source="expert_fig2a")
    written += write_artifact(out, "expert_fig2a_main_tests", data=tests(_runs_root(runs_root)), source="expert_fig2a")

    nxt = order[2]                                          # strongest method other than CREST and ExPert
    short = NAMES.get(nxt, nxt)
    trio = ("CREST", "ExPert", nxt)
    rows, recs = [], []
    for f in sorted(pf.fold.unique(), key=_fold_num):
        get = {(m, k): pf[(pf.method == m) & (pf.fold == f)][k].iloc[0] for m in trio for k in ("R10", "MRR")}
        views = int(((pv.method == "CREST") & (pv.fold == f)).sum())
        rows.append(f"{_fold_num(f)} & {HELD.get(f, f)} & "
                    + " & ".join(f"{get[(m, k)]:.3f}" for k in ("R10", "MRR") for m in trio) + r" \\")
        recs.append({"fold": f, "views": views, **{f"{m}_{k}": get[(m, k)] for m in trio for k in ("R10", "MRR")}})
    rows += [r"\midrule", r"\multicolumn{2}{l}{Mean\,$\pm$\,SD over folds} & "
             + " & ".join(cell(mu.loc[m, k], sd.loc[m, k]) for k in ("R10", "MRR") for m in trio) + r" \\"]
    head = [r" & & \multicolumn{3}{c}{Recall@10 ($\uparrow$)} & \multicolumn{3}{c}{MRR ($\uparrow$)} \\",
            r"\cmidrule(lr){3-5}\cmidrule(lr){6-8}",
            rf"Fold & Held-out datasets & \model & ExPert & {short} & \model & ExPert & {short} \\"]
    cap2 = (r"\textbf{Inverse perturbation retrieval on held-out datasets, per fold.} Recall@10 and MRR as in "
            r"Table~\ref{tab:expert_fig2a}; values are the mean over the fold's held-out dataset-by-fold combinations. "
            rf"{NAMES.get(nxt, nxt)} is the strongest method other than \model\ and ExPert. Folds 5 and 7 hold out only "
            r"the X-Atlas datasets and are not evaluated.")
    written += write_artifact(out, "expert_fig2a_perfold",
                              table_float("ll ccc ccc", head, rows, cap2, "tab:expert_fig2a_perfold"),
                              pd.DataFrame(recs), source="expert_fig2a")
    return written


def main(argv: list[str] | None = None) -> None:
    a = parser(__doc__.splitlines()[0]).parse_args(argv)
    for p in build(a.runs_root, a.out):
        print("wrote", p)


if __name__ == "__main__":
    main()
