"""Retrieval tables: ``tab:retrieval`` (main text, Table 1) and ``tab:retrieval_appendix`` (per modality).

    python -m crest.paper.retrieval --runs-root R --out DIR
        -> DIR/Table1_retrieval.{tex,csv}, DIR/Table1_retrieval_tests.csv, DIR/TableS3_retrieval_appendix.{tex,csv}

Inputs: :mod:`crest.paper.collate` (five CV splits, seed 85). CREST and the PertOmni-style encoder retrieve in their
embedding space; every other row from its predicted profiles (PCA-kNN: its validation-tuned kNN profile). Values are
the mean +- SD over the five split-level values; best per column in bold (random predictor excluded).

``Table1_retrieval_tests.csv`` holds the paired tests quoted in the text: two-sided Wilcoxon signed-rank of CREST vs each row
over the 15 split x held-out line units (per line = mean over modalities, which average exactly to the split
values), Holm-corrected across rows within each metric.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from crest.paper import collate
from crest.paper.common import (best_key, cell, cell_line_names, grouped_rows, parser, runs_root, table_float,
                                write_artifact)

#: (new group, display name, method label in crest.paper.collate; None = random predictor)
ROWS = [
    (True, r"\textbf{\model}", "CREST (code space)"),
    (False, "Matched backbone (MSE)", "MSE"),
    (False, "Matched backbone (wMSE)", "WMSE"),
    (True, "PertOmni-style encoder", "PertOmni-style encoder"),
    (False, r"PCA-$k$NN", "PCA-kNN (tuned)"),
    (True, "Latent Additive (PerturBench)", "LA"),
    (False, "Ridge regression", "Ridge"),
    (False, "Random forest", "RF"),
    (False, "XGBoost", "XGBoost"),
    (False, "TabICL", "TabICL"),
    (True, r"\textit{Random predictor}", None),
]
METRICS = ("cond_hits10", "pert_hits10", "cl_hits1")
METHODS = [m for _, _, m in ROWS if m]
REFERENCE = "CREST (code space)"

CAPTION = (r"\textbf{Candidate retrieval accuracy across five cell line holdout splits.} Condition and perturbation "
           r"retrieval rank the true match among $1{,}000$ candidates; context retrieval ranks the three held-out cell "
           r"lines. \model\ and the PertOmni-style encoder retrieve in their embedding space, while other models "
           r"retrieve with their predicted profiles. Values are the mean\,$\pm$\,SD over five splits.")
HEAD = [r"& \multicolumn{3}{c}{Retrieval accuracy ($\uparrow$)} \\", r"\cmidrule(lr){2-4}",
        r"Model & Condition@10 & Perturbation@10 & Context@1 \\"]

CAPTION_APP = (r"\textbf{Candidate retrieval accuracy by perturbation modality.} Condition (Cond.), perturbation "
               r"(Pert.) and context retrieval as in Table~\ref{tab:retrieval}, scored separately for gene-KO and "
               r"compound queries. Values are the mean\,$\pm$\,SD over five splits.")
HEAD_APP = [r"& \multicolumn{3}{c}{Gene-KO retrieval accuracy ($\uparrow$)} & "
            r"\multicolumn{3}{c}{Compound retrieval accuracy ($\uparrow$)} \\",
            r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}",
            r"Model & Cond.@10 & Pert.@10 & Context@1 & Cond.@10 & Pert.@10 & Context@1 \\"]
METRICS_APP = tuple(f"{m}_{arm}" for arm in ("gene", "compound") for m in METRICS)


def _mark(c: str, mark: str | None) -> str:
    return c[:-1] + rf"^{{{mark}}}$" if mark and c.endswith("$") else c


def _table(summary: pd.DataFrame, metrics: tuple[str, ...], marks: dict | None = None) -> tuple[list[str], pd.DataFrame]:
    """Body rows (bold best per column; optional significance ``marks``) and the long CSV of the displayed values."""
    marks = marks or {}
    st = collate.stats_lookup(summary)
    chance = {m: collate.CHANCE[m.removesuffix("_gene").removesuffix("_compound")] for m in metrics}
    vals = {key: {c: (st(key, c) if key else (chance[c], None)) for c in metrics} for _, _, key in ROWS}
    best = {c: best_key({k: v[c][0] for k, v in vals.items() if k}) for c in metrics}
    body = grouped_rows(ROWS, lambda r: f"{r[1]} & " + " & ".join(
        _mark(cell(*vals[r[2]][c], bold=best[c] == r[2] and r[2] is not None), marks.get((r[2], c)))
        for c in metrics) + r" \\")
    data = pd.DataFrame([{"method": key or "Random predictor", "metric": c, "mean": vals[key][c][0],
                          "sd": vals[key][c][1]} for _, _, key in ROWS for c in metrics])
    return body, data


def build(runs_root_: str | Path | None, out: str | Path,
          long: pd.DataFrame | None = None) -> list[Path]:
    """Write both retrieval tables; ``long`` may be passed in to reuse one collation."""
    if long is None:
        long = collate.long_table(runs_root(runs_root_), METHODS, cell_line_names())
    summary = collate.summarize(long)
    body, data = _table(summary, METRICS)
    written = write_artifact(out, "retrieval", table_float("lccc", HEAD, body, CAPTION, "tab:retrieval",
                                                               resize=r"0.7\textwidth"), data,
                             source="retrieval")
    tests = collate.paired_tests(long, REFERENCE, METHODS, METRICS)
    written += write_artifact(out, "retrieval_tests", data=tests)
    one_sided = collate.paired_tests(long, REFERENCE, METHODS, METRICS_APP, alternative="greater")
    written += write_artifact(out, "retrieval_appendix_tests_one_sided", data=one_sided)
    body, data = _table(summary, METRICS_APP)
    written += write_artifact(out, "retrieval_appendix", table_float("lcccccc", HEAD_APP, body, CAPTION_APP,
                                                                     "tab:retrieval_appendix"), data,
                              source="retrieval")
    return written


def main(argv: list[str] | None = None) -> None:
    a = parser(__doc__.splitlines()[0]).parse_args(argv)
    for p in build(a.runs_root, a.out):
        print("wrote", p)


if __name__ == "__main__":
    main()
