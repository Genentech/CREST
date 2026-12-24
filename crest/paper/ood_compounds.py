"""tab:ood_compounds -- retrieval of structurally novel compounds (unseen, max Tanimoto <= 0.4).

    python -m crest.paper.ood_compounds --runs-root R --out DIR   # -> DIR/ood_compounds.{tex,csv}

A test compound is structurally novel in a split if it is measured in no training line of the split and its maximum
generalized Tanimoto similarity to every training compound (Morgan count fingerprints) is <= 0.4. Each novel
compound--cell line query keeps its rank among the 1,000 candidate conditions of the compound retrieval pool
(999 sampled negatives, as in Table 1). Per split the metrics are pooled over that split's novel queries; the table
reports mean +- SD over the five splits.

Inputs (both written by :mod:`crest.eval.ood_compounds`):

* ``R/ood_compounds/ranks_v3/S{k}.parquet`` -- per-query ranks (columns ``method, perturbation,
  cell_line, rank_cond``), one row per (method, compound test query): ``crest.eval.ood_compounds ranks``.
* ``R/ood_compounds/strata.csv`` -- per (split, compound): ``unseen``, ``max_tanimoto``:
  ``crest.eval.ood_compounds strata``.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from crest.paper.common import best_key, cell, parser, runs_root as _runs_root, table_float, write_artifact
from crest.stats import holm, wilcoxon_paired

NAME = "ood_compounds"
CUTOFF = 0.4
SPLITS = (1, 2, 3, 4, 5)
#: groups of (method label in the ranks files, display name); groups are separated by rules
GROUPS = [[("CREST", r"\textbf{\model}"), ("MSE", "Matched backbone (MSE)"), ("WMSE", "Matched backbone (wMSE)")],
          [("PertOmni", "PertOmni-style encoder"), ("PCAkNN", r"PCA-$k$NN")],
          [("LA", "Latent Additive (PerturBench)"), ("Ridge", "Ridge regression"), ("RF", "Random forest"),
           ("XGBoost", "XGBoost"), ("TabICL", "TabICL")]]
COLS = [("h10", r"Condition Retrieval@10 ($\uparrow$)"), ("h100", r"Condition Retrieval@100 ($\uparrow$)")]
CHANCE = {"h10": "0.010", "h100": "0.100"}
#: significance level of the asterisk marks (one-sided Wilcoxon over split x held-out line units, Holm within column)
ALPHA = 0.05


def caption(n_queries: int) -> str:
    """Manuscript caption with the number of novel compound--cell line queries."""
    n = f"{n_queries:,}".replace(",", "{,}")
    return (r"\textbf{Retrieval of structurally novel compounds.} Test compounds absent from training with maximum "
            rf"Tanimoto similarity $\le 0.4$ to every training compound (${n}$ compound--cell line queries), "
            r"ranked among $1{,}000$ candidate conditions. Values are the mean\,$\pm$\,SD over five splits. "
            r"$^{*}$Not significantly worse than \model\ (one-sided paired Wilcoxon signed-rank test over split\,"
            r"$\times$\,held-out line units, Holm-corrected $p \ge 0.05$)")  # verbatim, as printed (no final period)


def novel_queries(ranks: pd.DataFrame, strata: pd.DataFrame, cutoff: float = CUTOFF) -> pd.DataFrame:
    """Rows of ``ranks`` (with ``split``) whose compound is unseen and has max Tanimoto <= ``cutoff`` in that split;
    adds per-query ``h10``, ``h100``."""
    s = strata[["split", "compound", "unseen", "max_tanimoto"]].rename(columns={"compound": "perturbation"})
    r = ranks.merge(s, on=["split", "perturbation"], validate="many_to_one")
    o = r[r.unseen.astype(bool) & (r.max_tanimoto <= cutoff + 1e-12)].copy()
    o["h10"] = (o.rank_cond <= 10).astype(float)
    o["h100"] = (o.rank_cond <= 100).astype(float)
    return o


def per_split(novel: pd.DataFrame) -> pd.DataFrame:
    """Per (method, split): metrics pooled over the split's novel queries, and the query count."""
    g = novel.groupby(["method", "split"])
    return g[["h10", "h100"]].mean().join(g.size().rename("n_queries")).reset_index()


def per_line(novel: pd.DataFrame) -> pd.DataFrame:
    """Per (method, split, held-out line): metrics over that unit's novel queries (the paired-test units)."""
    g = novel.groupby(["method", "split", "cell_line"])
    return g[["h10", "h100"]].mean().join(g.size().rename("n_queries")).reset_index()


def line_tests(pl: pd.DataFrame, ref: str = "CREST") -> pd.DataFrame:
    """One-sided paired Wilcoxon (H1: ``ref`` better) of ``ref`` vs each method over split x held-out line units
    that have novel queries, Holm within column."""
    out = []
    for c, _ in COLS:
        w = pl.pivot_table(index=["split", "cell_line"], columns="method", values=c)
        rows = []
        for m in [m for g in GROUPS for m, _ in g if m != ref]:
            pair = w[[ref, m]].dropna()
            t = wilcoxon_paired(pair[ref], pair[m], alternative="greater")
            rows.append({"metric": c, "vs": m, "n": t["n"], "ref_better": t["wins"], "p": t["p"]})
        df = pd.DataFrame(rows)
        df["p_holm"] = holm(df.p)
        out.append(df)
    return pd.concat(out, ignore_index=True)


def render(ps: pd.DataFrame, tests: pd.DataFrame | None = None) -> str:
    """The ``table`` float from the per-split table; ``tests`` (:func:`line_tests`) adds the asterisk marks."""
    marks = set() if tests is None else {(r.vs, r.metric) for r in tests.itertuples() if r.p_holm >= ALPHA}
    stats = {m: {c: (float(d[c].mean()), float(d[c].std(ddof=1))) for c, _ in COLS}
             for m, d in ps.groupby("method")}
    order = [m for g in GROUPS for m, _ in g]
    missing = [m for m in order if m not in stats or (ps.method == m).sum() != len(SPLITS)]
    if missing:
        raise SystemExit(f"methods without all {len(SPLITS)} splits: {missing}")
    best = {c: best_key({m: stats[m][c][0] for m in order}) for c, _ in COLS}
    body = []
    for gi, grp in enumerate(GROUPS):
        if gi:
            body.append(r"\midrule")
        for m, disp in grp:
            cells = []
            for c, _ in COLS:
                x = cell(*stats[m][c], bold=best[c] == m)
                cells.append(x[:-1] + "^{*}$" if (m, c) in marks else x)
            body.append(f"{disp} & " + " & ".join(cells) + r" \\")
    body += [r"\midrule", r"\textit{Random predictor} & " + " & ".join(f"${CHANCE[c]}$" for c, _ in COLS) + r" \\"]
    n_q = int(ps[ps.method == "CREST"].n_queries.sum())
    head = ["Model & " + " & ".join(h for _, h in COLS) + r" \\"]
    return table_float("l" + "c" * len(COLS), head, body, caption(n_q), "tab:ood_compounds")


def load(runs_root: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(ranks with a ``split`` column, strata)."""
    base = runs_root / "ood_compounds"
    ranks = pd.concat([pd.read_parquet(base / f"ranks_v3/S{k}.parquet").assign(split=f"S{k}") for k in SPLITS],
                      ignore_index=True)
    return ranks, pd.read_csv(base / "strata.csv")


def build(runs_root: str | Path | None, out: str | Path) -> list[Path]:
    """Write ``ood_compounds.tex``, ``ood_compounds.csv`` (per method x split) and ``ood_compounds_tests.csv``."""
    ranks, strata = load(_runs_root(runs_root))
    novel = novel_queries(ranks, strata)
    ps, tests = per_split(novel), line_tests(per_line(novel))
    return write_artifact(out, NAME, render(ps, tests), ps, source="ood_compounds") + write_artifact(out, f"{NAME}_tests", data=tests)


def main(argv: list[str] | None = None) -> None:
    a = parser(__doc__.splitlines()[0]).parse_args(argv)
    for p in build(a.runs_root, a.out):
        print("wrote", p)


if __name__ == "__main__":
    main()
