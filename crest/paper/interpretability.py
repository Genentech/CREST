"""Table 2 (``tab:interpretability``, alias ``tab:phenocopy``): biological structure of CREST's response space.

Panels and inputs:

(a) GO enrichment of the response projector W -- top 4 GO Biological Process terms per direction (highest /
    lowest consensus importance, by NES) of the preranked GSEA on the five-split consensus ranking
    (``python -m crest.gsea.interpret_encoder_weights --exp-root <CV5 runs> --out-dir
    <runs-root>/interpretability/gsea_cv5_s85``), read from
    ``<runs-root>/interpretability/gsea_cv5_s85/enrichment_prerank_GO_Biological_Process_2023.csv``
    (columns ``Term, NES, FDR q-val``). Per direction (sign of NES) the 8 terms with the lowest FDR q (ties: larger
    |NES|) are taken, as in the appendix GSEA figure, and the 4 with the most extreme NES among them are shown.
    ``*`` = FDR q < 0.05. Term labels are shortened by :data:`TERM_SHORT` (hand-chosen abbreviations as in the
    manuscript).
(b) MoA coherence -- percentage of compound MoA classes with significant cross-cell-line coherence
    (``cross_sig``) per split, mean +- SD over the five splits, per representation. Input: the per-split coherence
    tables ``<runs-root>/interpretability/coherence/crosscell_cv5_s{k}_s85.parquet`` written by
    ``python -m crest.embedding_geometry.coherence --run-set cv5_s{k}_s85 --exp-root <CV5 runs> --out ...``.
    Statistics (CSV only): CREST vs each baseline, paired t over splits (Holm over the three baselines) and exact
    McNemar over (split, class) units (discordant counts summed over splits), as in Appendix "MoA coherence".
(c) Gene KO--compound matching -- Retrieval@100 and MRR (``main`` filter, at most three targets): per-anchor values
    -> split mean (held-out lines pooled) -> mean +- SD over the five splits. Input: the per-anchor CSV written by
    ``python -m crest.phenocopy collate --pairs '<runs-root>/phenocopy/pairs/cv5/*.parquet' --out
    <runs-root>/phenocopy/anchors/cv5.csv`` (default :data:`ANCHORS`; schema ``split, cell_line, gene, label,
    n_queries, hit100, rr, hit100_decoy, rr_decoy``), or CSV(s) of that schema passed with ``--phenocopy-anchors``
    (repeatable; for a label present in several files the first file wins). Random predictor = ``crest.phenocopy.CHANCE_HIT`` / ``CHANCE_MRR`` (uniform rank over 1,000 candidates).

    python -m crest.paper.interpretability --runs-root R --out DIR
"""
from __future__ import annotations

from pathlib import Path
from typing import Sequence

import pandas as pd

from crest import phenocopy
from crest.paper import common
from crest.stats import holm, mcnemar_counts, mcnemar_exact, paired_t

NAME = "interpretability"
SPLITS = (1, 2, 3, 4, 5)
N_TERMS = 4
#: candidate terms per direction (the appendix figure's ranking by FDR q, then |NES|)
N_CANDIDATES = 8
GSEA_TABLE = "interpretability/gsea_cv5_s85/enrichment_prerank_GO_Biological_Process_2023.csv"
COHERENCE_DIR = "interpretability/coherence"
#: (c) default per-anchor CSV below the runs root (``crest.phenocopy collate`` over the five CV splits)
ANCHORS = "phenocopy/anchors/cv5.csv"

#: Manuscript abbreviations of GO term labels (unknown labels are printed as given).
TERM_SHORT = {
    "Regulation Of Protein Serine/Threonine Kinase Activity": r"Reg.\ of protein Ser/Thr kinase activity",
    "Mitotic Sister Chromatid Segregation": "Mitotic sister chromatid segregation",
    "Positive Regulation Of Mitotic Cell Cycle Phase Transition": r"Pos.\ reg.\ of mitotic cell cycle phase transition",
    "Negative Regulation Of Anoikis": r"Neg.\ reg.\ of anoikis",
    "Cytoplasmic Translation": "Cytoplasmic translation",
    "Potassium Ion Transmembrane Transport": "Potassium ion transmembrane transport",
    "Potassium Ion Transport": "Potassium ion transport",
    "Peptide Biosynthetic Process": "Peptide biosynthetic process",
}

#: (a) term labels longer than this (printed characters) wrap with a hanging indent, as in the manuscript
WRAP_CHARS = 45

#: (b) representation -> display, in table order; the first is the reference.
COHERENCE_ROWS = {"CREST": r"\textbf{\model}", "MSE": "Matched backbone (MSE)", "WMSE": "Matched backbone (wMSE)",
                  "RawResponse": "Raw response"}

#: (c) (new group, display, anchor label); ``None`` = random predictor.
PHENOCOPY_ROWS = [
    (True, r"\textbf{\model}", "CREST:resp2code"),
    (False, "Matched backbone (MSE)", "MSE:resp2code"),
    (False, "Matched backbone (wMSE)", "WMSE:resp2code"),
    (True, "PertOmni-style encoder", "PertOmni:resp2code"),
    (False, r"PCA-$k$NN", "pcaknn:resp2pred"),
    (True, "Latent Additive", "LA:resp2pred"),
    (False, "Ridge regression", "ridge:resp2pred"),
    (False, "Random forest", "rf:resp2pred"),
    (False, "XGBoost", "xgb:resp2pred"),
    (False, "TabICL", "tabicl:resp2pred"),
    (True, r"\textit{Random predictor}", None),
]
CHANCE = {"hit100": phenocopy.CHANCE_HIT, "rr": phenocopy.CHANCE_MRR}

CAPTION = (r"\textbf{Biological structure of \model's response space.} \textbf{(a)} Top GO Biological Process terms "
           r"(Preranked GSEA NES) for genes with the highest and lowest consensus importance in the response projector "
           r"$W$; $^{*}$FDR $q < 0.05$. \textbf{(b)} Percentage of compound MoA classes with significant cross-cell-line "
           r"coherence. \textbf{(c)} Retrieval of the compound targeting a held-out gene KO among $1{,}000$ compounds "
           r"profiled in the same cell line. Mean\,$\pm$\,SD over five cross-validation splits.")


# ---------------------------------------------------------------------------------------------- (a)
def gsea_terms(prerank: pd.DataFrame, n: int = N_TERMS, candidates: int = N_CANDIDATES) -> pd.DataFrame:
    """Per direction: the ``candidates`` terms with the lowest FDR q (ties: larger |NES|), then the ``n`` with the
    highest NES (``high``, NES > 0) / lowest NES (``low``, NES < 0) among them. Adds ``label`` (GO id stripped)."""
    df = prerank.assign(label=prerank.Term.str.replace(r"\s*\(GO:\d+\)$", "", regex=True), abs_nes=prerank.NES.abs())

    def pick(mask: pd.Series, direction: str) -> pd.DataFrame:
        cand = df[mask].sort_values(["FDR q-val", "abs_nes"], ascending=[True, False]).head(candidates)
        return cand.sort_values("NES", ascending=direction == "low").head(n).assign(direction=direction)

    return pd.concat([pick(df.NES > 0, "high"), pick(df.NES < 0, "low")], ignore_index=True)


def gsea_rows(terms: pd.DataFrame) -> list[str]:
    out = []
    for i, r in terms.reset_index(drop=True).iterrows():
        if i and r.direction != terms.direction.iloc[i - 1]:
            out.append(r"\midrule")
        star = "^{*}" if r["FDR q-val"] < 0.05 else ""
        label = TERM_SHORT.get(r.label, r.label)
        if len(label.replace("\\ ", " ")) > WRAP_CHARS:
            # GO-term column = column width - 34pt (NES values are 28pt wide, plus a 6pt gap); hanging indent
            label = (r"\parbox[t]{\dimexpr\linewidth-34pt\relax}{\raggedright\hangindent=1em\hyphenpenalty=10000 "
                     + label + r"\strut}")
        out.append(f"{label} & ${r.NES:+.2f}{star}$ \\\\")
    return out


# ---------------------------------------------------------------------------------------------- (b)
def coherence_by_split(cross: pd.DataFrame) -> pd.DataFrame:
    """% coherent MoA classes per (split, representation) from concatenated per-split coherence tables."""
    moa = cross[cross.source == "moa"]
    g = moa.groupby(["split", "family"]).cross_sig
    return pd.DataFrame({"n_classes": g.size(), "n_coherent": g.sum().astype(int),
                         "pct": 100 * g.mean()}).reset_index()


def coherence_tests(cross: pd.DataFrame, ref: str = "CREST") -> pd.DataFrame:
    """CREST vs each baseline: paired t over split percentages (Holm) and pooled exact McNemar over classes."""
    moa = cross[cross.source == "moa"]
    pct = coherence_by_split(cross).pivot(index="split", columns="family", values="pct")
    rows = []
    for base in [m for m in COHERENCE_ROWS if m != ref and m in pct]:
        b = c = 0
        for _, d in moa.groupby("split"):
            w = d.pivot(index="group_name", columns="family", values="cross_sig").astype(bool)
            r = mcnemar_exact(w[ref], w[base])
            b, c = b + r["x_only"], c + r["y_only"]
        t = paired_t(pct[ref], pct[base])
        rows.append({"baseline": base, "diff_mean": t["mean_diff"], "diff_sd": t["sd_diff"],
                     "n_splits_ref_higher": int((pct[ref] > pct[base]).sum()), "paired_t_p": t["p"],
                     "pooled_ref_only": b, "pooled_base_only": c, "pooled_mcnemar_p": mcnemar_counts(b, c)})
    out = pd.DataFrame(rows)
    out["paired_t_p_holm"] = holm(out.paired_t_p)
    return out


def load_coherence(directory: Path) -> pd.DataFrame:
    parts = []
    for k in SPLITS:
        p = directory / f"crosscell_cv5_s{k}_s85.parquet"
        if not p.exists():
            raise SystemExit(f"missing coherence table {p}")
        parts.append(pd.read_parquet(p).assign(split=k))
    return pd.concat(parts, ignore_index=True)


# ---------------------------------------------------------------------------------------------- (c)
ANCHOR_COLUMNS = ["split", "cell_line", "gene", "label", "hit100", "rr", "hit100_decoy", "rr_decoy"]


def normalize_anchors(a: pd.DataFrame) -> pd.DataFrame:
    """The ``crest.phenocopy collate`` columns the table uses (``SystemExit`` when one is missing)."""
    missing = [c for c in ANCHOR_COLUMNS if c not in a]
    if missing:
        raise SystemExit(f"phenocopy anchors lack columns {missing}: expected the crest.phenocopy collate schema")
    return a[ANCHOR_COLUMNS]


def load_anchors(paths: Sequence[Path]) -> pd.DataFrame:
    """Concatenate anchor CSVs; a label already provided by an earlier file is not taken again."""
    out, seen = [], set()
    for p in paths:
        a = normalize_anchors(pd.read_csv(p))
        a = a[~a.label.isin(seen)]
        seen |= set(a.label)
        out.append(a)
    return pd.concat(out, ignore_index=True)


def phenocopy_tests(anchors: pd.DataFrame, ref: str = "CREST:resp2code") -> pd.DataFrame:
    """Panel (c): CREST vs each other table row, per metric (``hit100``, ``rr``): one-sided paired Wilcoxon signed-rank
    test (H1: CREST better) over the gene-KO anchors (units = split x held-out cell line x gene), Holm across the
    table's other rows within a metric. Columns: ``metric, vs, n, ref_better, median_diff, p_wilcoxon, p_holm``."""
    from crest.stats import wilcoxon_paired

    key = ["split", "cell_line", "gene"]
    labels = [lab for _, _, lab in PHENOCOPY_ROWS if lab is not None and lab != ref]
    out = []
    for metric in ("hit100", "rr"):
        w = anchors.pivot(index=key, columns="label", values=metric)
        rows = []
        for lab in labels:
            pair = w[[ref, lab]].dropna()
            t = wilcoxon_paired(pair[ref], pair[lab], alternative="greater")
            rows.append({"metric": metric, "vs": lab, "n": t["n"], "ref_better": t["wins"],
                         "median_diff": t["median_diff"], "p_wilcoxon": t["p"]})
        df = pd.DataFrame(rows)
        df["p_holm"] = holm(df.p_wilcoxon)
        out.append(df)
    return pd.concat(out, ignore_index=True)


def phenocopy_summary(anchors: pd.DataFrame) -> pd.DataFrame:
    """Mean and SD over splits of the per-split anchor means, per label (:func:`crest.phenocopy.summarize`)."""
    return phenocopy.summarize(anchors)


# ---------------------------------------------------------------------------------------------- assembly
def render(terms: pd.DataFrame, coh: pd.DataFrame, phe: pd.DataFrame) -> str:
    """The float, in the manuscript's two-column layout."""
    mu, sd = coh.groupby("family").pct.mean(), coh.groupby("family").pct.std()
    if list(COHERENCE_ROWS) != ["CREST", "MSE", "WMSE", "RawResponse"]:
        raise ValueError("panel (b) header is laid out for CREST, MSE, WMSE, RawResponse")
    best = max(mu[m] for m in COHERENCE_ROWS)
    coh_cells = []
    for m in COHERENCE_ROWS:
        v = f"{mu[m]:.1f}"
        if mu[m] == best:
            v = r"\mathbf{" + v + "}"
        coh_cells.append(f"${v}_{{\\pm{sd[m]:.1f}}}$")
    p = phe.set_index("label")
    labels = [lab for _, _, lab in PHENOCOPY_ROWS if lab is not None]
    missing = [lab for lab in labels if lab not in p.index]
    if missing:
        raise SystemExit(f"phenocopy anchors lack labels {missing}")
    bests = {m: common.best_key({lab: p.loc[lab, f"{m}_mean"] for lab in labels}) for m in ("hit100", "rr")}

    def phe_row(r: tuple) -> str:
        _, disp, lab = r
        if lab is None:
            return f"{disp} & ${CHANCE['hit100']:.3f}$ & ${CHANCE['rr']:.3f}$ \\\\"
        cells = [common.cell(p.loc[lab, f"{m}_mean"], p.loc[lab, f"{m}_sd"], bests[m] == lab) for m in ("hit100", "rr")]
        return f"{disp} & " + " & ".join(cells) + r" \\"

    # Layout (as in the manuscript): two top-aligned columns of equal height, (a) above (b) on the left (177pt),
    # (c) on the right (the rest of \textwidth), separated by a 10pt gutter. (b) is a single row so the left column
    # is not taller than (c); every tabular is a tabular* exactly as wide as its column; (a)'s header row gets the
    # height of (c)'s two-line header via \vphantom; \arraystretch in (c) lines its bottom rule up with (b)'s.
    lines = [
        r"\begin{table}[t]", r"\centering", r"\footnotesize",
        r"\setlength{\tabcolsep}{0pt}% column gaps come from \extracolsep{\fill}",
        r"\begin{minipage}[t]{177pt}", r"\centering",
        r"\textbf{(a)} Response projector GO enrichment\\[2pt]",
        r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lr}", r"\toprule",
        r"GO Biological Process\vphantom{\shortstack{Retrieval@100\\($\uparrow$)}} & NES \\",
        r"\midrule", *gsea_rows(terms), r"\bottomrule", r"\end{tabular*}\\[6pt]",
        r"\textbf{(b)} Cross-cell-line MoA coherence (\%, $\uparrow$)\\[2pt]",
        r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}cccc}", r"\toprule",
        r"& \multicolumn{2}{c}{Matched backbone} & \\", r"\cmidrule(lr){2-3}",
        r"\textbf{\model} & (MSE) & (wMSE) & Raw response \\", r"\midrule", " & ".join(coh_cells) + r" \\",
        r"\bottomrule", r"\end{tabular*}", r"\end{minipage}\hfill% 10pt gutter",
        r"\begin{minipage}[t]{\dimexpr\textwidth-187pt\relax}", r"\centering",
        r"\textbf{(c)} Gene KO--compound matching\\[2pt]",
        r"\renewcommand{\arraystretch}{1.31}% stretches (c) to the height of the left column",
        r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lcc}", r"\toprule",
        r"Model & \shortstack{Retrieval@100\\($\uparrow$)} & \shortstack{MRR\\($\uparrow$)} \\", r"\midrule",
        *common.grouped_rows(PHENOCOPY_ROWS, phe_row), r"\bottomrule", r"\end{tabular*}", r"\end{minipage}",
        rf"\caption{{{CAPTION}}}", r"\label{tab:interpretability}\label{tab:phenocopy}", r"\end{table}", "",
    ]
    return "\n".join(lines)


def long_table(terms: pd.DataFrame, coh: pd.DataFrame, tests: pd.DataFrame, phe: pd.DataFrame) -> pd.DataFrame:
    """All numbers of the table (and the coherence tests) in one long frame."""
    a = pd.DataFrame({"panel": "a", "row": terms.label, "metric": "NES", "mean": terms.NES,
                      "fdr_q": terms["FDR q-val"], "direction": terms.direction})
    g = coh.groupby("family").pct
    b = pd.DataFrame({"panel": "b", "row": list(COHERENCE_ROWS), "metric": "pct_coherent",
                      "mean": [g.mean()[m] for m in COHERENCE_ROWS], "sd": [g.std()[m] for m in COHERENCE_ROWS],
                      "n": [g.size()[m] for m in COHERENCE_ROWS]})
    b = b.merge(tests.rename(columns={"baseline": "row"}), on="row", how="left")
    c = pd.concat([pd.DataFrame({"panel": "c", "row": phe.label, "metric": m, "mean": phe[f"{m}_mean"],
                                 "sd": phe[f"{m}_sd"], "n": phe.n_splits}) for m in ("hit100", "rr")])
    c = c[c.row.isin([lab for _, _, lab in PHENOCOPY_ROWS])]
    chance = pd.DataFrame({"panel": "c", "row": "random", "metric": list(CHANCE), "mean": list(CHANCE.values())})
    return pd.concat([a, b, c, chance], ignore_index=True)


def build(runs_root: str | Path | None, out: str | Path, *,
          phenocopy_anchors: Sequence[str | Path] | None = None) -> list[Path]:
    """Build ``interpretability.tex`` / ``.csv`` in ``out``; returns the written paths."""
    runs = common.runs_root(runs_root)
    terms = gsea_terms(pd.read_csv(runs / GSEA_TABLE))
    cross = load_coherence(runs / COHERENCE_DIR)
    coh, tests = coherence_by_split(cross), coherence_tests(cross)
    if not phenocopy_anchors:
        phenocopy_anchors = [runs / ANCHORS]
    anchors = load_anchors([Path(p) for p in phenocopy_anchors])
    phe = phenocopy_summary(anchors)
    written = common.write_artifact(out, NAME, render(terms, coh, phe), long_table(terms, coh, tests, phe),
                                    source="interpretability")
    return written + common.write_artifact(out, NAME + "_tests", data=phenocopy_tests(anchors),
                                           source="interpretability")


def main(argv: list[str] | None = None) -> None:
    ap = common.parser(__doc__.splitlines()[0])
    ap.add_argument("--phenocopy-anchors", action="append", default=None, help="per-anchor CSV (repeatable)")
    a = ap.parse_args(argv)
    for p in build(a.runs_root, a.out, phenocopy_anchors=a.phenocopy_anchors):
        print("wrote", p)


if __name__ == "__main__":
    main()
