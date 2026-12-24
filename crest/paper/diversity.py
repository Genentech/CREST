"""tab:diversity -- context diversity at a fixed number of training observations (Appendix).

Reads ``<runs-root>/diversity/runs/<run>/eval/retrieval_k_code/results.json`` for the gene-KO-only
CREST runs (seed 85, batch 512) on the five CV splits:

* ``cv5_s{K}_L{L}_n4000_b512_s85`` (r = 1), ``cv5_s{K}_r{r}_L{L}_n4000_b512_s85`` (r >= 2),
* ``cv5_s{K}_full_b512_s85`` (all lines, all gene-KO rows; reference).

Per split value = the scorer's line x modality macro (gene arm only here); per (split, held-out line) unit = mean
over modalities of the per-(line, modality) value. Table: Condition Retrieval@10, mean +- SD over splits, bold =
best per row (rows with more than one L). Statistics (``<name>_tests.csv``): each (r, L) vs the smallest L at the
same r, two-sided Wilcoxon over the 15 split x held-out line units, Holm over all 18 tests (3 metrics x 6
comparisons), as in Appendix "Context diversity".

    python -m crest.paper.diversity --runs-root R --out DIR
"""
from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from crest.paper.common import cell, parser, runs_root as _runs_root, table_float, write_artifact
from crest.stats import holm, mean_sd, wilcoxon_paired

NAME = "diversity"
SPLITS = (1, 2, 3, 4, 5)
RS = LS = (1, 2, 3, 6)
GRID = [(r, L) for r in RS for L in LS if L >= r]
#: paired-test units: five CV splits x three held-out lines (gene arm)
EXPECTED_UNITS = 15
METRICS = {"cond_hits10": ((), "retrieval_top10_sampled"),
           "pert_hits10": (("perturbation_within_cl",), "retrieval_top10_sampled"),
           "cl_hits1": (("cellline_retrieval",), "top1")}
CAPTION = (r"\textbf{Context diversity at a fixed number of training observations.} Condition Retrieval@10 of "
           r"gene-KO-only \model\ models trained on the same $4{,}000$ KOs, each observed in $r$ cell lines spread "
           r"over $L$ training lines. Values are the mean\,$\pm$\,SD over five splits.")
#: legend of the optional ``\S`` marks (:func:`body` with ``tests``); the manuscript table shows no marks
MARK_LEGEND = (r" $^{\S}$Higher than the smallest $L$ at the same $r$ (one-sided Wilcoxon signed-rank test over the $15$ "
               r"split\,$\times$\,held-out line units, Holm-corrected over all $18$ comparisons, $p < 0.05$).")
#: significance level of the ``*`` marks
ALPHA = 0.05
HEAD = [r"Observations per KO & $N$ & $L{=}1$ & $L{=}2$ & $L{=}3$ & $L{=}6$ \\"]


def config_key(cfg: tuple[int, int] | str) -> str:
    """``(r, L) -> "r{r}_L{L}"``; ``"full"`` passes through."""
    return cfg if cfg == "full" else f"r{cfg[0]}_L{cfg[1]}"


def run_dir(root: Path, k: int, cfg: tuple[int, int] | str) -> Path:
    base = root / "diversity" / "runs"
    if cfg == "full":
        return base / f"cv5_s{k}_full_b512_s85"
    r, L = cfg
    return base / (f"cv5_s{k}_L{L}_n4000_b512_s85" if r == 1 else f"cv5_s{k}_r{r}_L{L}_n4000_b512_s85")


def retrieval_rows(results: dict) -> list[dict]:
    """Split-level (``cell_line = "_split"``) and per-held-out-line rows of one ``retrieval_k`` artifact."""
    rows = []
    for metric, (path, key) in METRICS.items():
        b = results
        for p in path:
            b = b[p]
        rows.append({"metric": metric, "cell_line": "_split", "value": float(b["macro_line_modality"][key])})
        for cl, by_mod in b["per_cell_line_stratum"].items():
            rows.append({"metric": metric, "cell_line": cl, "value": float(np.mean([v[key] for v in by_mod.values()]))})
    return rows


def collect(root: Path) -> pd.DataFrame:
    """Long table (split, config, metric, cell_line, value) over every configuration and split."""
    rows = []
    for k in SPLITS:
        for cfg in GRID + ["full"]:
            p = run_dir(root, k, cfg) / "eval" / "retrieval_k_code" / "results.json"
            if not p.exists():
                raise SystemExit(f"missing {p}")
            rows += [{"split": f"S{k}", "config": config_key(cfg), **r} for r in retrieval_rows(json.loads(p.read_text()))]
    return pd.DataFrame(rows)


def paired_tests(long: pd.DataFrame, alternative: str = "two-sided") -> pd.DataFrame:
    """Each (r, L) vs the smallest L at the same r over split x line units; Holm over all tests.

    Units where either configuration is missing are dropped (as in :func:`crest.paper.collate.paired_tests`);
    ``n`` = units tested, with a warning when it is not :data:`EXPECTED_UNITS`."""
    units = long[long.cell_line != "_split"]
    tests = []
    for r in RS:
        row = [c for c in GRID if c[0] == r]
        base = row[0]
        for cfg in row[1:]:
            for metric in METRICS:
                w = units[units.metric == metric].pivot_table(index=["split", "cell_line"], columns="config",
                                                             values="value")
                pair = w[[config_key(cfg), config_key(base)]].dropna()
                if len(pair) != EXPECTED_UNITS:
                    warnings.warn(f"diversity test {metric}: {config_key(cfg)} vs {config_key(base)} has "
                                  f"{len(pair)} units, expected {EXPECTED_UNITS}", stacklevel=2)
                a, b = pair[config_key(cfg)], pair[config_key(base)]
                t = wilcoxon_paired(a, b, alternative=alternative)
                tests.append({"config": config_key(cfg), "vs": config_key(base), "metric": metric, "n": t["n"],
                              "n_higher": t["wins"], "mean_delta": float((a - b).mean()), "p": t["p"]})
    t = pd.DataFrame(tests)
    t["p_holm"] = holm(t.p)
    return t


def summarize(long: pd.DataFrame) -> pd.DataFrame:
    split = long[long.cell_line == "_split"]
    rows = [{"config": c, "metric": m, **dict(zip(("mean", "sd"), mean_sd(g.value)))}
            for (c, m), g in split.groupby(["config", "metric"], sort=False)]
    return pd.DataFrame(rows)


def body(summary: pd.DataFrame, metric: str = "cond_hits10", tests: pd.DataFrame | None = None) -> list[str]:
    """Rows of the diversity table; ``tests`` (one-sided :func:`paired_tests`) marks significant cells with ``\\S``."""
    s = summary[summary.metric == metric].set_index("config")
    sig = set() if tests is None else set(tests[(tests.metric == metric) & (tests.p_holm < ALPHA)].config)
    lines = []
    for r in RS:
        have = [L for L in LS if (r, L) in GRID]
        cells = []
        for L in LS:
            if L not in have:
                cells.append("--")
                continue
            m, sd = s.loc[config_key((r, L)), ["mean", "sd"]]
            c = cell(m, sd)
            cells.append(c[:-1] + r"^{\S}$" if config_key((r, L)) in sig else c)
        lines.append(rf"$r{{=}}{r}$ & ${4000 * r:,}$".replace(",", "{,}") + " & " + " & ".join(cells) + r" \\")
    m, sd = s.loc["full", ["mean", "sd"]]
    lines.append(r"all lines, all data & $34{,}672$--$35{,}534$ & \multicolumn{4}{c}{" + cell(m, sd) + r"} \\")
    return lines


def build(runs_root: str | Path | None, out: str | Path) -> list[Path]:
    """Write ``diversity.tex``, ``diversity.csv`` (summary) and ``diversity_tests.csv``."""
    long = collect(_runs_root(runs_root))
    summary = summarize(long)
    one_sided = paired_tests(long, alternative="greater")
    # as in the manuscript, no significance marks in the table; the one-sided tests are written to the CSV
    tex = table_float("llcccc", HEAD, body(summary), CAPTION, "tab:diversity")
    written = write_artifact(out, NAME, tex, summary, source="diversity")
    written += write_artifact(out, f"{NAME}_tests", data=paired_tests(long))
    written += write_artifact(out, f"{NAME}_tests_one_sided", data=one_sided)
    return written


def main(argv: list[str] | None = None) -> None:
    a = parser(__doc__.splitlines()[0]).parse_args(argv)
    for p in build(a.runs_root, a.out):
        print("wrote", p)


if __name__ == "__main__":
    main()
