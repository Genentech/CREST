"""Prediction tables (Pearson Delta, discrimination rank) over the five CV splits.

    python -m crest.paper.prediction --runs-root R --out DIR

writes

* ``systema_main``           ``tab:systema_main`` (main text): every model, gene KO / compound columns
                             (+ ``systema_main_tests.csv``: CREST vs each trained model, two-sided Wilcoxon over the
                             15 split x held-out line units, Holm across models within each column);
* ``knn_readouts``           ``tab:knn_readouts``: matched backbones read out by atlas retrieval;
* ``systema_landmark``       ``tab:systema_landmark``: Pearson Delta on the 978 landmark genes;
* ``systema_percell``        ``tab:systema_percell``: Pearson Delta per held-out line (mean +- SD over the three
                             splits holding it out).

Inputs: :mod:`crest.paper.collate`. Values are mean +- SD over splits; best per column in bold over every model
except the oracle; the oracle's discrimination rank is 0 by construction.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from crest.paper import collate
from crest.paper.common import (best_key, cell, cell_line_names, grouped_rows, parser, runs_root, table_float,
                                write_artifact)

ORACLE = "Oracle k=10"
CREST_ROW = "CREST kNN code (tuned)"
COLS = ("pearson_gene", "pearson_compound", "rank_gene", "rank_compound")
HEAD = [r"& \multicolumn{2}{c}{Pearson $\Delta$ correlation ($\uparrow$)} & "
        r"\multicolumn{2}{c}{Discrimination rank ($\downarrow$)} \\",
        r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}", r"Model & Gene-KO & Compound & Gene-KO & Compound \\"]

#: (new group, display, method label); shared by the main, landmark and per-line tables
MAIN_ROWS = [
    (True, r"\textbf{\model}", "CREST kNN code (tuned)"),
    (False, "Matched backbone (MSE)", "MSE"),
    (False, "Matched backbone (wMSE)", "WMSE"),
    (True, r"PertOmni-style encoder + $k$NN", "PertOmni kNN code (tuned)"),
    (False, r"PCA-$k$NN", "PCA-kNN (tuned)"),
    (True, "Latent Additive (PerturBench)", "LA"),
    (False, "Ridge regression", "Ridge"),
    (False, "Random forest", "RF"),
    (False, "XGBoost", "XGBoost"),
    (False, "TabICL", "TabICL"),
    (True, "Per-perturbation mean", "Pert. mean"),
    (False, "Global mean", "Global mean"),
    (False, "Oracle", ORACLE),
]
#: the appendix tables give the oracle its own group
APPENDIX_ROWS = MAIN_ROWS[:-1] + [(True, "Oracle", ORACLE)]
KNN_ROWS = [
    (False, r"\model", "CREST kNN code (tuned)"),
    (True, r"Matched backbone (MSE) + $k$NN, expression-space keys", "MSE kNN expr (tuned)"),
    (False, r"Matched backbone (MSE) + $k$NN, code-space keys", "MSE kNN code (tuned)"),
    (False, r"Matched backbone (wMSE) + $k$NN, expression-space keys", "WMSE kNN expr (tuned)"),
    (False, r"Matched backbone (wMSE) + $k$NN, code-space keys", "WMSE kNN code (tuned)"),
]
#: trained models CREST is tested against in the text (the reference predictors are not)
TESTED = ["MSE", "WMSE", "PertOmni kNN code (tuned)", "PCA-kNN (tuned)", "LA", "Ridge", "RF", "XGBoost", "TabICL"]
LINES = ("A375", "A549", "MCF7", "HT29", "PC3")
MODALITIES = (("gene", "Gene-KO"), ("compound", "Compound"))

CAPTION_MAIN = (r"\textbf{Cross-context transcriptional response prediction across five cell line holdout splits.} "
                r"Pearson $\Delta$ correlation and discrimination rank by perturbation modality. \model, the "
                r"PertOmni-style encoder, and PCA-$k$NN predict by softmax-weighted $k$NN over the same reference atlas. "
                r"Values are the mean\,$\pm$\,SD over five splits; the oracle's discrimination rank is $0$ by "
                r"construction. $^{*}$Not significantly worse than \model\ (one-sided Wilcoxon signed-rank test, "
                r"Holm-corrected $p \ge 0.05$).")
CAPTION_KNN = (r"\textbf{Matched backbones read out by atlas retrieval.} Pearson $\Delta$ correlation and "
               r"discrimination rank with \model's softmax-$k$NN readout, retrieving neighbors with decoded profiles "
               r"(expression-space keys) or embeddings (code-space keys); \model\ is shown for reference. Values are "
               r"the mean\,$\pm$\,SD over five splits.")
CAPTION_LANDMARK = (r"\textbf{Cross-context transcriptional response prediction on the $978$ L1000 landmark genes.} "
                    r"Pearson $\Delta$ correlation over the directly measured landmark genes, by perturbation "
                    r"modality; models as in Table~\ref{tab:systema_main}. Values are the mean\,$\pm$\,SD over five "
                    r"splits.")
#: appended to the Table S6 / S8 captions only when a row carries a mark (none does in the manuscript)
MARK_LEGEND = (r" $^{*}$Not significantly worse than \model\ (one-sided paired Wilcoxon signed-rank test over the "
               r"$15$ split\,$\times$\,held-out line units, Holm-corrected within column, $p \ge 0.05$).")
CAPTION_PERCELL = (r"\textbf{Per-cell line cross-context transcriptional response prediction.} Pearson $\Delta$ "
                   r"correlation by held-out cell line and perturbation modality; models as in "
                   r"Table~\ref{tab:systema_main}. Values are the mean\,$\pm$\,SD over the three splits holding out "
                   r"each line.")

METHODS = sorted({m for _, _, m in MAIN_ROWS + KNN_ROWS})


def _vals(st, rows, cols) -> dict:
    return {m: {c: st(m, c) for c in cols} for _, _, m in rows}


def _mark(c: str, mark: str | None) -> str:
    """Append a superscript ``mark`` (e.g. ``*``) inside a math cell ``$...$``."""
    return c[:-1] + rf"^{{{mark}}}$" if mark and c.endswith("$") else c


#: significance level for the Table 3 markers (Holm-adjusted, one-sided Wilcoxon over split x line units)
ALPHA = 0.05
#: rows tested against CREST for the markers (oracle excluded: an upper bound, not a competitor)
MARKED = TESTED + ["Pert. mean", "Global mean"]


def significance_marks(long: pd.DataFrame, cols=None, methods=None) -> tuple[dict, pd.DataFrame]:
    """``{(method, col): "*"}`` for the Table 3 cells that are not significantly worse than CREST
    (one-sided Wilcoxon, H1: CREST better, over split x held-out line units, Holm within column, ALPHA)."""
    cols = COLS if cols is None else cols
    methods = MARKED if methods is None else methods
    t = collate.paired_tests(long, CREST_ROW, methods, cols, alternative="greater")
    marks = {(r.vs, r.metric): "*" for r in t.itertuples() if r.p_holm >= ALPHA}
    return marks, t


def _body(rows, vals: dict, cols, *, oracle_rank_zero: bool = False, marks: dict | None = None) -> list[str]:
    """Rows with the best value per column in bold (oracle excluded); optional significance ``marks``."""
    marks = marks or {}
    best = {c: best_key({m: v[c][0] for m, v in vals.items() if m != ORACLE},
                        lower_is_better=str(c).startswith("rank")) for c in cols}

    def render(r) -> str:
        cells = []
        for c in cols:
            if oracle_rank_zero and r[2] == ORACLE and str(c).startswith("rank"):
                cells.append("$0$")
            else:
                cells.append(_mark(cell(*vals[r[2]][c], bold=best[c] == r[2]), marks.get((r[2], c))))
        return f"{r[1]} & " + " & ".join(cells) + r" \\"
    return grouped_rows(rows, render)


def _csv(vals: dict, name_col: str = "metric") -> pd.DataFrame:
    return pd.DataFrame([{"method": m, name_col: c, "mean": v[0], "sd": v[1]}
                         for m, d in vals.items() for c, v in d.items()])


def _check_split_macro(long: pd.DataFrame, methods, metrics) -> None:
    """Each split-level value must equal the mean over its held-out lines (the per-line tables rely on it)."""
    d = long[long.method.isin(methods) & long.metric.isin(metrics)]
    sp = d[d.cell_line == "_split"].set_index(["method", "metric", "split"]).value
    ln = d[d.cell_line != "_split"].groupby(["method", "metric", "split"]).value.mean()
    bad = (sp - ln.reindex(sp.index)).abs()
    if not (bad < 1e-12).all():
        raise ValueError(f"split value != mean over lines for {bad[~(bad < 1e-12)].index[:3].tolist()}")


def _legend(caption: str, marks: dict) -> str:
    """``caption`` plus the significance legend if any row is marked."""
    return caption + MARK_LEGEND if any(marks.values()) else caption


def systema_main(long: pd.DataFrame, out: Path) -> list[Path]:
    vals = _vals(collate.stats_lookup(collate.summarize(long)), MAIN_ROWS, COLS)
    marks, one_sided = significance_marks(long)
    tex = table_float("lcccc", HEAD, _body(MAIN_ROWS, vals, COLS, oracle_rank_zero=True, marks=marks),
                      CAPTION_MAIN, "tab:systema_main", resize=r"0.75\textwidth")
    written = write_artifact(out, "systema_main", tex, _csv(vals), source="prediction")
    tests = collate.paired_tests(long, CREST_ROW, TESTED, COLS)
    written += write_artifact(out, "systema_main_tests", data=tests)
    return written + write_artifact(out, "systema_main_tests_one_sided", data=one_sided)


def knn_readouts(long: pd.DataFrame, out: Path) -> list[Path]:
    vals = _vals(collate.stats_lookup(collate.summarize(long)), KNN_ROWS, COLS)
    marks, tests = significance_marks(long, COLS, [m for _, _, m in KNN_ROWS if m != CREST_ROW])
    body = grouped_rows(KNN_ROWS, lambda r: f"{r[1]} & " + " & ".join(
        _mark(cell(*vals[r[2]][c]), marks.get((r[2], c))) for c in COLS) + r" \\")
    written = write_artifact(out, "knn_readouts", table_float("lcccc", HEAD, body, _legend(CAPTION_KNN, marks),
                                                                  "tab:knn_readouts"),
                             _csv(vals), source="prediction")
    return written + write_artifact(out, "knn_readouts_tests_one_sided", data=tests)


def systema_landmark(long_lm: pd.DataFrame, out: Path) -> list[Path]:
    cols = ("pearson_gene", "pearson_compound")
    _check_split_macro(long_lm, [m for _, _, m in APPENDIX_ROWS], cols)
    vals = _vals(collate.stats_lookup(collate.summarize(long_lm)), APPENDIX_ROWS, cols)
    head = [r"& \multicolumn{2}{c}{Pearson $\Delta$ correlation ($\uparrow$)} \\", r"\cmidrule(lr){2-3}",
            r"Model & Gene-KO & Compound \\"]
    marks, tests = significance_marks(long_lm, cols)
    tex = table_float("lcc", head, _body(APPENDIX_ROWS, vals, cols, marks=marks), _legend(CAPTION_LANDMARK, marks),
                      "tab:systema_landmark")
    written = write_artifact(out, "systema_landmark", tex, _csv(vals), source="prediction")
    return written + write_artifact(out, "systema_landmark_tests_one_sided", data=tests)


def systema_percell(long: pd.DataFrame, out: Path) -> list[Path]:
    methods = [m for _, _, m in APPENDIX_ROWS]
    _check_split_macro(long, methods, ("pearson_gene", "pearson_compound"))
    vals: dict = {m: {} for m in methods}
    for m in methods:
        for mod, _ in MODALITIES:
            for cl in LINES:
                v = long[(long.method == m) & (long.metric == f"pearson_{mod}") & (long.cell_line == cl)].value
                if len(v) != 3:
                    raise ValueError(f"{m} {mod} {cl}: {len(v)} splits hold the line out, expected 3")
                vals[m][(mod, cl)] = (float(v.mean()), float(v.std(ddof=1)))
    nc = len(LINES) + 1
    head = [rf"& \multicolumn{{{len(LINES)}}}{{c}}{{Pearson $\Delta$ correlation ($\uparrow$) by held-out cell line}} \\",
            rf"\cmidrule(lr){{2-{nc}}}", "Model & " + " & ".join(LINES) + r" \\"]
    body = []
    for i, (mod, label) in enumerate(MODALITIES):
        cols = [(mod, cl) for cl in LINES]
        if i:
            body.append(r"\midrule")
        body += [rf"\multicolumn{{{nc}}}{{l}}{{\textit{{{label}}}}} \\", r"\midrule"]
        body += _body(APPENDIX_ROWS, {m: {c: v[c] for c in cols} for m, v in vals.items()}, cols)
    data = pd.DataFrame([{"method": m, "modality": mod, "cell_line": cl, "mean": v[0], "sd": v[1]}
                         for m, d in vals.items() for (mod, cl), v in d.items()])
    tex = table_float("l" + "c" * len(LINES), head, body, CAPTION_PERCELL, "tab:systema_percell")
    return write_artifact(out, "systema_percell", tex, data, source="prediction")


def build(runs_root_: str | Path | None, out: str | Path,
          long: pd.DataFrame | None = None) -> list[Path]:
    """Write all four prediction tables; ``long`` (gene set ``ag``) may be passed in to reuse one collation."""
    root, names, out = runs_root(runs_root_), cell_line_names(), Path(out)
    if long is None:
        long = collate.long_table(root, METHODS, names)
    long_lm = collate.long_table(root, [m for _, _, m in APPENDIX_ROWS], names, gene_set="lm")
    return (systema_main(long, out) + knn_readouts(long, out) + systema_landmark(long_lm, out)
            + systema_percell(long, out))


def main(argv: list[str] | None = None) -> None:
    a = parser(__doc__.splitlines()[0]).parse_args(argv)
    for p in build(a.runs_root, a.out):
        print("wrote", p)


if __name__ == "__main__":
    main()
