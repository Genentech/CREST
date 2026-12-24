"""fig:cellline_ood_retrieval / fig:cellline_ood_pearson -- CREST on held-out lines vs similarity to training lines.

    python -m crest.paper.cellline_ood --runs-root R --out DIR [--ccle-expression CSV]
        # -> DIR/cellline_ood_{retrieval,pearson}.{pdf,png}, DIR/fig_cellline_ood_{retrieval,pearson}.tex,
        #    DIR/FigS1_FigS2_cellline_ood.csv (15 split x held-out line rows)

Similarity of a held-out line in split k = its maximum Pearson correlation with any training line of the split in
CCLE expression (DepMap 24Q4 log2(TPM+1)), over the 5,000 genes most variable across the split's training lines.
CREST metrics per split x held-out line: Condition Retrieval@10 in the embedding space (mean over modalities) and
Pearson Delta of the validation-tuned softmax-kNN readout (mean of the gene-KO and compound values). Each figure
plots the per-line mean +- SD over the three splits holding the line out (faint dots: individual splits); the title
gives the Pearson r over the five line means (descriptive, n = 5).

Inputs:

* CCLE expression CSV: ``--ccle-expression``, else
  ``$CREST_CCLE_ROOT/OmicsExpressionProteinCodingGenesTPMLogp1BatchCorrected.csv`` (rows = DepMap ModelID).
* ``R/cv5/experiments/cv5_s{k}_final_s85/splits.json`` -- training / held-out lines of split k.
* ``R/cv5/experiments/cv5_s{k}_final_s85/eval/retrieval_k_code/results.json`` -- code-space retrieval
  (``per_cell_line_stratum``).
* ``R/knn_readouts/cv5_s{k}/s85/crest/code_resp/systema/code_resp_tuned/summary.json`` -- tuned softmax-kNN Pearson Delta.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from crest.paper.numbering import numbered
from crest.paper.common import cell_line_names, parser, runs_root as _runs_root

SPLITS = (1, 2, 3, 4, 5)
LINES = ["A375", "A549", "MCF7", "HT29", "PC3"]
PALETTE = ["#08306B", "#D55E00", "#009E73", "#E69F00", "#CC79A7"]
CCLE_FILE = "OmicsExpressionProteinCodingGenesTPMLogp1BatchCorrected.csv"
N_GENES = 5000
XLABEL = "Similarity to nearest training line\n(CCLE expression, Pearson $r$)"
_CAP_TAIL = (r" on held-out cell lines versus similarity to the training lines.} Similarity is the maximum Pearson "
             r"correlation of baseline CCLE expression with any training line, over the $5{,}000$ genes most variable "
             r"across the training lines. Markers and bars show the mean\,$\pm$\,SD over the three splits holding out "
             r"each line; faint dots, individual splits.")
#: metric -> (file stem, label, y-axis label, caption)
FIGS = {
    "cond_hits10": ("cellline_ood_retrieval", "fig:cellline_ood_retrieval", "Condition Retrieval@10 (↑)",
                    r"\textbf{\model\ Condition Retrieval@10" + _CAP_TAIL),
    "pearson": ("cellline_ood_pearson", "fig:cellline_ood_pearson", r"Pearson $\Delta$ (↑)",
                r"\textbf{\model\ Pearson $\Delta$" + _CAP_TAIL),
}


def read_ccle(path: str | os.PathLike) -> pd.DataFrame:
    """CCLE expression, rows = DepMap ModelID, numeric gene columns only, first occurrence of duplicated IDs."""
    e = pd.read_csv(path, index_col=0)
    if "ModelID" in e.columns:
        e = e.set_index("ModelID")
    e = e.select_dtypes("number")
    return e[~e.index.duplicated()]


def similarity(expr: pd.DataFrame, train: list[str], held_out: list[str], others: list[str] = (),
               n_genes: int = N_GENES) -> pd.DataFrame:
    """Per held-out line: max Pearson r with any training line over the ``n_genes`` genes most variable across the
    training lines (rows of ``expr`` restricted to the split's lines); ``native_max_r``, ``native_nn``."""
    lines = sorted((set(train) | set(held_out) | set(others)) & set(expr.index))
    tr = [c for c in train if c in expr.index]
    genes = expr.loc[tr].var().nlargest(n_genes).index
    sub = expr.loc[lines, genes]
    corr = pd.DataFrame(np.corrcoef(sub.values), index=lines, columns=lines)
    rows = []
    for t in held_out:
        cand = [c for c in train if c in corr.columns and c != t]
        s = corr.loc[t, cand].sort_values(ascending=False)
        rows.append({"ach": t, "native_max_r": float(s.iloc[0]), "native_nn": s.index[0]})
    return pd.DataFrame(rows)


def crest_metrics(runs_root: Path, k: int) -> pd.DataFrame:
    """CREST per held-out line of split k: ``cond_hits10``, ``pert_hits10`` (code space, mean over modalities),
    ``pearson_gene``, ``pearson_compound``, ``pearson`` (tuned softmax-kNN, mean of the two)."""
    rk = json.loads((runs_root / f"cv5/experiments/cv5_s{k}_final_s85/eval/retrieval_k_code/results.json")
                    .read_text())
    sy = json.loads((runs_root / f"knn_readouts/cv5_s{k}/s85/crest/code_resp/systema/code_resp_tuned/summary.json")
                    .read_text())
    out: dict[str, dict] = {}
    for name, blk in (("cond_hits10", rk), ("pert_hits10", rk["perturbation_within_cl"])):
        for cl, by_mod in blk["per_cell_line_stratum"].items():
            out.setdefault(cl, {})[name] = float(np.mean([d["retrieval_top10_sampled"] for d in by_mod.values()]))
    for arm in ("gene", "compound"):
        for cl, d in sy["per_cell"][f"{arm}::ag"].items():
            out.setdefault(cl, {})[f"pearson_{arm}"] = float(d["corr_all_mean"])
    df = pd.DataFrame.from_dict(out, orient="index").rename_axis("ach").reset_index()
    df["pearson"] = df[["pearson_gene", "pearson_compound"]].mean(axis=1)
    return df


def collect(runs_root: Path, expr: pd.DataFrame, names: dict[str, str]) -> pd.DataFrame:
    """15 split x held-out line rows: similarity and CREST metrics."""
    parts = []
    for k in SPLITS:
        sp = json.loads((runs_root / f"cv5/experiments/cv5_s{k}_final_s85/splits.json").read_text())
        train = sorted(set(sp["perturbseq_train_cell_lines"]) | set(sp["compound_train_cell_lines"]))
        sim = similarity(expr, train, sp["perturbseq_test_cell_lines"], sp["perturbseq_val_cell_lines"])
        df = sim.merge(crest_metrics(runs_root, k), on="ach", how="left", validate="one_to_one")
        if df[["cond_hits10", "pearson"]].isna().any().any():
            raise SystemExit(f"S{k}: missing CREST metrics for some held-out line")
        parts.append(df.assign(split=f"S{k}"))
    df = pd.concat(parts, ignore_index=True)
    df["cell_line"] = df.ach.map(lambda a: names.get(a, a))
    df["native_nn"] = df.native_nn.map(lambda a: names.get(a, a))
    return df[["split", "cell_line", "ach", "native_max_r", "native_nn", "cond_hits10", "pert_hits10",
               "pearson_gene", "pearson_compound", "pearson"]]


def per_line(df: pd.DataFrame, lines: list[str] = LINES) -> pd.DataFrame:
    """Per line: mean similarity, and mean / SD (ddof = 1) of each metric over the splits holding it out."""
    cols = ["cond_hits10", "pert_hits10", "pearson"]
    g = df.groupby("cell_line")
    out = g[["native_max_r"]].mean().join(g[cols].mean()).join(g[cols].std(ddof=1).add_suffix("_sd"))
    return out.loc[[c for c in lines if c in out.index]]


def figure(df: pd.DataFrame, lm: pd.DataFrame, metric: str, path_stem: Path) -> float:
    """Draw one single-panel figure (PDF + PNG); returns the Pearson r over the line means."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from scipy.stats import pearsonr

    color = dict(zip(lm.index, PALETTE))
    span = lm.native_max_r.max() - lm.native_max_r.min()
    r = float(pearsonr(lm.native_max_r, lm[metric])[0])
    with plt.rc_context({"axes.spines.top": False, "axes.spines.right": False}):
        fig, ax = plt.subplots(1, 1, figsize=(2.8, 2.5))
        for line in lm.index:
            g = df[df.cell_line == line]
            ax.scatter(g.native_max_r, g[metric], s=12, color=color[line], alpha=0.35, linewidth=0, zorder=2)
            ax.errorbar(lm.at[line, "native_max_r"], lm.at[line, metric], yerr=lm.at[line, metric + "_sd"], fmt="o",
                        ms=5.5, color=color[line], ecolor=color[line], elinewidth=1.2, capsize=2.5, zorder=3)
            ax.annotate(line, (lm.at[line, "native_max_r"], lm.at[line, metric]), xytext=(5, 0),
                        textcoords="offset points", va="center", ha="left", fontsize=7)
        ax.set_title(f"Pearson $r$ = {r:.2f} (n = {len(lm)} lines)", fontsize=7.5, pad=4)
        ax.set_xlim(lm.native_max_r.min() - 0.10 * span, lm.native_max_r.max() + 0.22 * span)
        ax.set_xlabel(XLABEL, fontsize=8)
        ax.set_ylabel(FIGS[metric][2], fontsize=8)
        ax.tick_params(labelsize=7)
        fig.tight_layout()
        fig.savefig(path_stem.with_suffix(".png"), dpi=600, bbox_inches="tight")
        fig.savefig(path_stem.with_suffix(".pdf"), bbox_inches="tight")
        plt.close(fig)
    return r


def figure_tex(metric: str) -> str:
    """The ``figure`` float as ``\\input`` by the manuscript."""
    stem, label, _, cap = FIGS[metric]
    stem = numbered(stem)
    return "\n".join([r"\begin{figure}[htbp]", r"\centering",
                      rf"\includegraphics[width=0.55\textwidth]{{figures/{stem}.pdf}}", rf"\caption{{{cap}}}",
                      rf"\label{{{label}}}", r"\end{figure}", ""])


def build(runs_root: str | Path | None, out: str | Path,
          ccle_expression: str | os.PathLike | None = None) -> list[Path]:
    """Write both figures (PDF/PNG + .tex wrapper) and ``FigS1_FigS2_cellline_ood.csv`` into ``out``."""
    if ccle_expression is None:
        root = os.environ.get("CREST_CCLE_ROOT")
        if not root:
            raise SystemExit("no CCLE expression: pass --ccle-expression or export CREST_CCLE_ROOT")
        ccle_expression = Path(root) / CCLE_FILE
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    df = collect(_runs_root(runs_root), read_ccle(ccle_expression), cell_line_names())
    lm = per_line(df)
    written = []
    for metric, (stem, *_rest) in FIGS.items():
        fig_stem, wrapper = numbered(stem), numbered(f"fig_{stem}")
        r = figure(df, lm, metric, out / fig_stem)
        df[f"r_line_means_{metric}"] = r
        tex = out / f"{wrapper}.tex"
        tex.write_text("% Generated by python -m crest.paper.cellline_ood -- do not edit by hand.\n" + figure_tex(metric))
        written += [out / f"{fig_stem}.pdf", out / f"{fig_stem}.png", tex]
    data = out / f"{numbered('cellline_ood')}.csv"
    df.to_csv(data, index=False)
    return written + [data]


def main(argv: list[str] | None = None) -> None:
    ap = parser(__doc__.splitlines()[0])
    ap.add_argument("--ccle-expression", default=None, help=f"CCLE CSV (default $CREST_CCLE_ROOT/{CCLE_FILE})")
    a = ap.parse_args(argv)
    for p in build(a.runs_root, a.out, a.ccle_expression):
        print("wrote", p)


if __name__ == "__main__":
    main()
