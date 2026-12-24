"""Figure 3 (``fig:scaling``) and Figure S6 (``fig:scaling-genesets``): scaling with a fixed reference atlas.

Figure 3 panels: Condition Retrieval@10 | gene KO--compound matching Retrieval@100 | Pearson Delta.
Figure S6 panels: Perturbation Retrieval@10 | Context Retrieval@1 | discrimination rank.
Series: CREST, matched backbones (MSE, wMSE), PertOmni-style encoder, random forest; x = training cell
line--modality pairs of the nested subsets (7, 26, 46, 72, 92); points = mean over the five splits, bands = +-1 SD.

Inputs (``<scaling>`` = ``<runs-root>/scaling``; ``f`` in f08/f28/f50/f78/f100, f100 = the full-size run):

* retrieval (Table 1 aggregate, line x modality macro): ``<scaling>/retrieval_macro/<series>/cv5_s<k>_<f>/results.json``
  (CREST / PertOmni-style in code space, the others in expression space of their predictions), written by
  ``python -m crest.eval.retrieval.retrieval_k --out-dir <that dir>`` with ``--kind contrastive --run RUN`` (crest,
  pertomni), ``--kind deep --run RUN`` (mse, wmse) or ``--kind classical --model {ridge,rf,xgb} --seed 0
  --split-run HOST`` (classical hosts below). RUN = the series' training run at that size (:func:`run_name`; f100
  CREST / MSE / wMSE = ``cv5/experiments/cv5_s<k>_<fam>_s85``, f100 PertOmni-style =
  ``knn_readouts/retrain/pertomni_cv5_s<k>_s85``, nested PertOmni-style =
  ``pertomni/pertomni_scaling/pertomni_cv5_s<k>_<f>_s85``, nested others = ``<scaling>/experiments``).
* Pearson Delta (``combined::ag`` ``corr_all_macro``) and discrimination rank (``combined`` pred-anchored macro):
  CREST / PertOmni-style = softmax-kNN ``code_resp`` on the fixed full atlas,
  ``<scaling>/cv5/cv5_s<k>/<fam>/<run>/code_resp/{full | own at f100}``, readout ``tuned_both``: (k, T) chosen by the
  manuscript's rule (``crest.eval.baselines_knn.tune.select_rule``) over the DISTINCT 21-point grid
  (``tune.grid_points(distinct=True)``, k = 1 entered once) by ``python -m crest.eval.baselines_knn.reselect --cell
  CELL --rank``. This is not the Table 2 selection: the Table 2 cells (``run_baseline``'s ``tuned`` readout) select
  over the 24-point PRODUCT grid, and the two grids can pick different points. Matched backbones = decoder,
  ``<scaling>/cv5/cv5_s<k>/<fam>/<run>/decode``; random forest = classical fit (``rf_s0_lincspca``) hosted in a run dir
  of the same split and training subset: ``<scaling>/_classical_hosts/cv5_s<k>`` at f100 and the nested MSE training run
  ``<scaling>/experiments/cv5_s<k>_mse_<f>_s85`` otherwise. In each host:
  ``python -m crest.baselines.classical.classical_baselines --run HOST --model rf --seed 0``
  (-> ``eval/classical/rf_s0_lincspca.json``) and ``python -m crest.eval.retrieval.retrieval_rank --kind classical
  --model rf --seed 0 --include-combined --split-run HOST``
  (-> ``eval/retrieval_rank/classical_rf_s0_lincspca/results.json``).
* gene KO--compound matching Retrieval@100 per split and size: the ``crest.phenocopy collate`` anchor CSV of the
  nested runs (``split`` = ``<point>_s<k>``; split means are taken), default :data:`PHENOCOPY_ANCHORS`, written by
  ``python -m crest.phenocopy collate --pairs '<runs-root>/phenocopy/pairs/nested/*.parquet' --out
  <runs-root>/phenocopy/anchors/nested.csv`` (override with ``--phenocopy-anchors``).
* tests only: per-perturbation mean, ``<runs-root>/cv5/experiments/_baselines/cv5_s<k>/eval/systema/pert_mean``
  and ``<scaling>/refs/cv5_s<k>/retrieval_rank/pert_mean`` (``python -m crest.eval.retrieval.retrieval_rank --kind
  references --reference pert_mean --include-combined --split-run <runs-root>/cv5/experiments/_baselines/cv5_s<k>
  --out-dir <scaling>/refs/cv5_s<k>/retrieval_rank``).

Tests (``scaling_tests.csv``): CREST vs each comparator at 92 and at 7 pairs, per metric (Condition Retrieval@10,
discrimination rank, Pearson Delta), two-sided Wilcoxon signed-rank over the 15 split x held-out line units, Holm within
each (size, metric) family. Comparators without per-line values (random forest / ridge / XGBoost Pearson Delta) are
listed with ``p`` = NaN and excluded from the family.

    python -m crest.paper.scaling --runs-root R --out DIR
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Callable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from crest.paper import common  # noqa: E402
from crest.stats import holm, wilcoxon_paired  # noqa: E402

SPLITS = (1, 2, 3, 4, 5)
PTS = ("f08", "f28", "f50", "f78", "f100")
PAIRS = {"f08": 7, "f28": 26, "f50": 46, "f78": 72, "f100": 92}
FULL = 92
READOUT = "tuned_both"
#: default nested-run phenocopy anchor CSV below the runs root (``crest.phenocopy collate``)
PHENOCOPY_ANCHORS = "phenocopy/anchors/nested.csv"
SERIES = {"CREST": ("CREST", "#08306B"), "MSE": ("Matched backbone (MSE)", "#D55E00"),
          "WMSE": ("Matched backbone (wMSE)", "#009E73"), "PertOmni": ("PertOmni-style encoder", "#56B4E9"),
          "RF": ("Random forest", "#CC79A7")}
ZORDER = {"CREST": 3, "PertOmni": 3, "MSE": 2, "WMSE": 2, "RF": 2}
PHENOCOPY_LABEL = {"CREST": "CREST:resp2code", "MSE": "MSE:resp2code", "WMSE": "WMSE:resp2code",
             "PertOmni": "PertOmni:resp2code", "RF": "rf:resp2pred"}
COND, PERT, CTX, PHENO, PD, RANK = ("condition_hits10", "perturbation_hits10", "cellline_hits1", "phenocopy_hits100",
                                    "corr_all", "discrimination_rank_pred_anchored")
YLABEL = {COND: "Condition retrieval@10 (↑)", PHENO: "Gene KO–compound matching R@100 (↑)",
          PD: "Pearson Δ correlation (↑)", PERT: "Perturbation retrieval@10 (↑)", CTX: "Context retrieval@1 (↑)",
          RANK: "Discrimination rank score (↓)"}
CHANCE = {COND: 0.01, PERT: 0.01, CTX: 1 / 3, PHENO: 0.1, RANK: 0.5, PD: None}
FIG3, FIGS6 = [COND, PHENO, PD], [PERT, CTX, RANK]

CAPTION_FIG3 = (r"\textbf{Data scaling with a fixed reference atlas.} Condition Retrieval@10, gene KO--compound matching "
                r"Retrieval@100 (compounds unmeasured in the held-out line) and Pearson $\Delta$ versus the number of "
                r"training cell line--modality pairs (nested subsets). Atlas-based predictions use the full reference "
                r"atlas at every size. Points: mean over five splits; bands: $\pm$1 SD; dotted: random predictor.")
CAPTION_FIGS6 = (r"\textbf{Further scaling metrics.} Perturbation Retrieval@10, Context Retrieval@1 and discrimination "
                 r"rank versus the number of training cell line--modality pairs, for the models and nested subsets of "
                 r"Figure~\ref{fig:scaling}. Atlas-based predictions use the full reference atlas at every size. Points: "
                 r"mean over five splits; bands: $\pm$1 SD; dotted: random predictor.")


def _json(p: Path) -> dict:
    with open(p) as f:
        return json.load(f)


def run_name(fam: str, k: int, f: str) -> str:
    """Training run name of a series at split ``k`` and size ``f``."""
    if fam == "crest":
        return f"cv5_s{k}_final_s85" if f == "f100" else f"cv5_s{k}_final_{f}_s85"
    if fam == "pertomni":
        return f"pertomni_cv5_s{k}_s85" if f == "f100" else f"pertomni_cv5_s{k}_{f}_s85"
    return f"cv5_s{k}_{fam}_s85" if f == "f100" else f"cv5_s{k}_{fam}_{f}_s85"


class Layout:
    """Paths of the scaling inputs below ``<runs-root>``."""

    def __init__(self, runs: Path):
        self.runs, self.scaling = runs, runs / "scaling"

    def retrieval(self, series: str, k: int, f: str) -> Path:
        return self.scaling / "retrieval_macro" / series / f"cv5_s{k}_{f}" / "results.json"

    def knn_cell(self, fam: str, k: int, f: str) -> Path:
        return self.scaling / "cv5" / f"cv5_s{k}" / fam / run_name(fam, k, f) / "code_resp" / ("own" if f == "f100" else "full")

    def decode(self, fam: str, k: int, f: str) -> Path:
        return self.scaling / "cv5" / f"cv5_s{k}" / fam / run_name(fam, k, f) / "decode"

    def classical_host(self, k: int, f: str) -> Path:
        if f == "f100":
            return self.scaling / "_classical_hosts" / f"cv5_s{k}"
        return self.scaling / "experiments" / f"cv5_s{k}_mse_{f}_s85"   # the nested MSE training run


# ------------------------------------------------------------------------------------------- split-level values
def retrieval_values(d: dict) -> dict[str, float]:
    """Table 1 aggregates (condition@10, perturbation@10, context@1) of one retrieval artifact."""
    pw, cl = d.get("perturbation_within_cl") or {}, d.get("cellline_retrieval") or {}
    vals = {COND: d["macro_line_modality"]["retrieval_top10_sampled"],
            PERT: (pw.get("macro_line_modality") or {}).get("retrieval_top10_sampled"),
            CTX: (cl.get("macro_line_modality") or {}).get("top1")}
    return {m: float(v) for m, v in vals.items() if v is not None}


def split_values(lay: Layout) -> pd.DataFrame:
    """Long frame ``model, metric, split, point, value`` of every plotted series (except phenocopy)."""
    rows: list[dict] = []

    def add(model: str, metric: str, k: int, f: str, v: float) -> None:
        rows.append(dict(model=model, metric=metric, split=k, point=f, value=float(v)))

    for k in SPLITS:
        for f in PTS:
            for model, series in (("CREST", "crest"), ("MSE", "mse"), ("WMSE", "wmse"), ("PertOmni", "pertomni"),
                                  ("RF", "rf")):
                d = _json(lay.retrieval(series, k, f))
                for m, v in retrieval_values(d).items():
                    add(model, m, k, f, v)
            for model, fam in (("CREST", "crest"), ("PertOmni", "pertomni")):
                c = lay.knn_cell(fam, k, f)
                add(model, PD, k, f, _json(c / "systema" / f"code_resp_{READOUT}" / "summary.json")
                    ["aggregate"]["combined::ag"]["corr_all_macro"])
                add(model, RANK, k, f, _json(c / "retrieval_rank" / f"code_resp_{READOUT}" / "results.json")
                    ["_aggregate"]["combined"]["mean_rank_pred_anchored_macro"])
            for model, fam in (("MSE", "mse"), ("WMSE", "wmse")):
                c = lay.decode(fam, k, f)
                add(model, PD, k, f, _json(c / "systema/decode/summary.json")["aggregate"]["combined::ag"]["corr_all_macro"])
                add(model, RANK, k, f, _json(c / "retrieval_rank/decode/results.json")
                    ["_aggregate"]["combined"]["mean_rank_pred_anchored_macro"])
            h = lay.classical_host(k, f)
            add("RF", PD, k, f, _json(h / "eval/classical/rf_s0_lincspca.json")["systema"]["combined"]["all_ag"])
            add("RF", RANK, k, f, _json(h / "eval/retrieval_rank/classical_rf_s0_lincspca/results.json")
                ["_aggregate"]["combined"]["mean_rank_pred_anchored_macro"])
    return pd.DataFrame(rows)


def phenocopy_values(anchors: pd.DataFrame) -> pd.DataFrame:
    """Phenocopy Retrieval@100 per series, split and size from a ``crest.phenocopy collate`` anchor table whose
    ``split`` is ``<point>_s<k>``."""
    from crest.phenocopy import split_means

    t = split_means(anchors)
    t = t.assign(point=t.split.str.rsplit("_s", n=1).str[0], seed=t.split.str.rsplit("_s", n=1).str[1].astype(int))
    rows = []
    for model, lab in PHENOCOPY_LABEL.items():
        d = t[t.label == lab]
        if len(d) != len(PTS) * len(SPLITS) or set(d.point) != set(PTS):
            raise SystemExit(f"phenocopy scaling: {lab} has {len(d)} rows, expected {len(PTS) * len(SPLITS)}")
        rows += [dict(model=model, metric=PHENO, split=int(r.seed), point=r.point, value=float(r.hit100))
                 for r in d.itertuples()]
    return pd.DataFrame(rows)


def reduce(long: pd.DataFrame) -> pd.DataFrame:
    """Mean / SD / n over splits per (model, metric, pairs), in the figures' row order."""
    long = long.assign(pairs=long.point.map(PAIRS))
    red = long.groupby(["model", "metric", "pairs"]).value.agg(mean="mean", sd="std", n="count").reset_index()
    red["series"] = red.model.map(lambda m: SERIES[m][0])
    red["fraction"] = (red.pairs / FULL).round(4)
    red["figure"] = red.metric.map(lambda m: "Fig3" if m in FIG3 else "FigS3")   # manuscript numbers
    red["chance"] = red.metric.map(CHANCE)
    order = (red.metric.map((FIG3 + FIGS6).index), red.model.map(list(SERIES).index))
    red = red.assign(_m=order[0], _s=order[1]).sort_values(["_m", "_s", "pairs"]).drop(columns=["_m", "_s"])
    return red[["figure", "metric", "series", "model", "pairs", "fraction", "mean", "sd", "n", "chance"]]


# ------------------------------------------------------------------------------------------- per-unit tests
def _per_line_rank(d: dict) -> dict[str, float]:
    return {c: v["combined"]["mean_rank_pred_anchored"] for c, v in d.items() if not c.startswith("_")}


def _per_line_pd(d: dict) -> dict[str, float]:
    return {c: v["corr_all_mean"] for c, v in d["per_cell"]["combined::ag"].items()}


def per_line_retrieval(d: dict) -> dict[str, float]:
    """Per held-out line: mean over modalities of the (line, modality) Condition Retrieval@10 (averages to Table 1)."""
    st = d["per_cell_line_stratum"]
    return {c: float(np.mean([v["retrieval_top10_sampled"] for v in st[c].values()])) for c in st}


COMPARATORS = ["PertOmni-style encoder", "Matched backbone (MSE)", "Matched backbone (wMSE)",
               "Matched backbone (MSE) + kNN", "Matched backbone (wMSE) + kNN", "Ridge regression", "Random forest",
               "XGBoost", "Per-perturbation mean"]


def unit_values(lay: Layout, points: tuple[str, ...] = ("f100", "f08")) -> pd.DataFrame:
    """Per (split, held-out line) values of CREST and the comparators: ``model, point, metric, unit, value``."""
    rows: list[dict] = []

    def add(model: str, f: str, metric: str, k: int, vals: dict[str, float]) -> None:
        rows.extend(dict(model=model, point=f, metric=metric, unit=f"cv5_s{k}:{c}", value=float(v)) for c, v in vals.items())

    knn: Callable[[Path], tuple[dict, dict]] = lambda c: (
        _per_line_pd(_json(c / "systema" / f"code_resp_{READOUT}" / "summary.json")),
        _per_line_rank(_json(c / "retrieval_rank" / f"code_resp_{READOUT}" / "results.json")))
    for k in SPLITS:
        for f in points:
            for model, fam in (("CREST", "crest"), ("PertOmni-style encoder", "pertomni"),
                               ("Matched backbone (MSE) + kNN", "mse"), ("Matched backbone (wMSE) + kNN", "wmse")):
                p, r = knn(lay.knn_cell(fam, k, f))
                add(model, f, PD, k, p)
                add(model, f, RANK, k, r)
            for model, series in (("CREST", "crest"), ("PertOmni-style encoder", "pertomni"),
                                  ("Matched backbone (MSE)", "mse"), ("Matched backbone (wMSE)", "wmse"),
                                  ("Ridge regression", "ridge"), ("Random forest", "rf"), ("XGBoost", "xgb")):
                add(model, f, COND, k, per_line_retrieval(_json(lay.retrieval(series, k, f))))
            for model, fam in (("Matched backbone (MSE)", "mse"), ("Matched backbone (wMSE)", "wmse")):
                c = lay.decode(fam, k, f)
                add(model, f, PD, k, _per_line_pd(_json(c / "systema/decode/summary.json")))
                add(model, f, RANK, k, _per_line_rank(_json(c / "retrieval_rank/decode/results.json")))
            h = lay.classical_host(k, f)
            for model, m in (("Ridge regression", "ridge"), ("Random forest", "rf"), ("XGBoost", "xgb")):
                add(model, f, RANK, k, _per_line_rank(_json(h / f"eval/retrieval_rank/classical_{m}_s0_lincspca/results.json")))
            base = lay.runs / "cv5/experiments/_baselines" / f"cv5_s{k}" / "eval/systema/pert_mean/summary.json"
            add("Per-perturbation mean", f, PD, k, _per_line_pd(_json(base)))
            add("Per-perturbation mean", f, RANK, k, _per_line_rank(
                _json(lay.scaling / "refs" / f"cv5_s{k}" / "retrieval_rank/pert_mean/results.json")))
    return pd.DataFrame(rows)


def paired_tests(units: pd.DataFrame) -> pd.DataFrame:
    """CREST vs each comparator per (size, metric): Wilcoxon over units, Holm within the family."""
    out = []
    for f in units.point.unique():
        for m in (COND, RANK, PD):
            sel = units[(units.point == f) & (units.metric == m)]
            ref = sel[sel.model == "CREST"].set_index("unit").value
            fam = []
            for c in COMPARATORS:
                if c.endswith("+ kNN") and m == COND:
                    continue
                b = sel[sel.model == c].set_index("unit").value
                row = dict(pairs=PAIRS[f], metric=m, a="CREST", b=c)
                if b.empty:
                    fam.append({**row, "p": np.nan, "note": "no per-line values"})
                    continue
                idx = ref.index.intersection(b.index)
                r = wilcoxon_paired(ref[idx], b[idx], higher_is_better=m != RANK)
                fam.append({**row, "n_units": r["n"], "mean_a": ref[idx].mean(), "mean_b": b[idx].mean(),
                            "mean_diff": float((ref[idx] - b[idx]).mean()), "n_favour_a": r["wins"], "p": r["p"],
                            "note": ""})
            ok = [r for r in fam if not np.isnan(r["p"])]
            for r, q in zip(ok, holm([r["p"] for r in ok])):
                r["p_holm"] = q
            out += fam
    return pd.DataFrame(out)


# ------------------------------------------------------------------------------------------- plotting
PANEL_W, PANEL_H, FS, FS_TOP = 2.6, 2.7, 8, 7


def panel(ax: plt.Axes, red: pd.DataFrame, metric: str) -> dict:
    """One panel; returns legend handles by label."""
    h = {}
    for model, (lab, col) in SERIES.items():
        s = red[(red.model == model) & (red.metric == metric)].sort_values("pairs")
        if not len(s):
            continue
        x, mu, sd = s.pairs.to_numpy(), s["mean"].to_numpy(), s.sd.to_numpy()
        (h[lab],) = ax.plot(x, mu, marker="o", ms=4.5, lw=1.8, color=col, ls="-", zorder=ZORDER[model])
        ax.fill_between(x, mu - sd, mu + sd, color=col, alpha=0.15, lw=0, zorder=ZORDER[model] - 1)
    if CHANCE[metric] is not None:
        h["Random predictor"] = ax.axhline(CHANCE[metric], ls=":", color="black", lw=1.0, zorder=0)
    ax.set_xlabel("Training cell line–modality pairs", fontsize=FS)
    ax.set_ylabel(YLABEL[metric], fontsize=FS)
    ax.set_xticks(list(PAIRS.values()))
    if metric in (COND, PERT):
        ax.set_ylim(bottom=0)
    ax.tick_params(labelsize=FS)
    top = ax.secondary_xaxis("top", functions=(lambda a: a / FULL, lambda f: f * FULL))
    top.set_xticks([p / FULL for p in PAIRS.values()])
    top.set_xticklabels([f"{p / FULL:.2f}" for p in PAIRS.values()])
    top.set_xlabel("Training set fraction", fontsize=FS, labelpad=4)
    top.tick_params(axis="x", labelsize=FS_TOP)
    return h


def figure(red: pd.DataFrame, metrics: list[str], stem: str, out: Path) -> list[Path]:
    """Draw one figure (PDF + PNG)."""
    fig, axs = plt.subplots(1, len(metrics), figsize=(PANEL_W * len(metrics), PANEL_H))
    hs: dict = {}
    for ax, m in zip(axs, metrics):
        hs.update(panel(ax, red, m))
    hs = {k: hs[k] for k in [v[0] for v in SERIES.values()] + ["Random predictor"] if k in hs}
    fig.legend(hs.values(), hs.keys(), fontsize=FS, frameon=False, loc="center left", bbox_to_anchor=(1.0, 0.6))
    fig.tight_layout()
    paths = [out / f"{stem}.pdf", out / f"{stem}.png"]
    fig.savefig(paths[0], bbox_inches="tight")
    fig.savefig(paths[1], dpi=300, bbox_inches="tight")
    plt.close(fig)
    return paths


def figure_tex(pdf: str, caption: str, label: str, placement: str) -> str:
    return "\n".join([rf"\begin{{figure}}[{placement}]", r"\centering",
                      rf"\includegraphics[width=\textwidth]{{figures/{pdf}}}", rf"\caption{{{caption}}}",
                      rf"\label{{{label}}}", r"\end{figure}", ""])


def build(runs_root: str | Path | None, out: str | Path, *,
          phenocopy_anchors: str | Path | None = None,
          tests: bool = True) -> list[Path]:
    """Build both figures, their wrappers, the plotted values and the tests (file names: crest.paper.numbering)."""
    from crest.paper.numbering import numbered
    lay = Layout(common.runs_root(runs_root))
    pheno = Path(phenocopy_anchors) if phenocopy_anchors else lay.runs / PHENOCOPY_ANCHORS
    long = pd.concat([split_values(lay), phenocopy_values(pd.read_csv(pheno))], ignore_index=True)
    red = reduce(long)
    need = len(SERIES) * len(PTS) * len(FIG3 + FIGS6)
    if len(red) != need or not (red.n == len(SPLITS)).all():
        raise SystemExit(f"scaling: {len(red)} cells (expected {need}) or incomplete splits")
    out = Path(out)
    paths = common.write_artifact(out, "scaling", data=red)
    f3, fs3 = numbered("fig3_scaling"), numbered("figS6_scaling")
    paths += figure(red, FIG3, f3, out) + figure(red, FIGS6, fs3, out)
    paths += common.write_artifact(out, "fig_scaling", figure_tex(f"{f3}.pdf", CAPTION_FIG3, "fig:scaling", "t"),
                                   source="scaling")
    paths += common.write_artifact(out, "fig_scaling_appendix",
                                   figure_tex(f"{fs3}.pdf", CAPTION_FIGS6, "fig:scaling-genesets", "h!"),
                                   source="scaling")
    if tests:
        paths += common.write_artifact(out, "scaling_tests", data=paired_tests(unit_values(lay)))
    return paths


def main(argv: list[str] | None = None) -> None:
    ap = common.parser(__doc__.splitlines()[0])
    ap.add_argument("--phenocopy-anchors", default=None, help="nested-run phenocopy anchor CSV (crest.phenocopy collate)")
    a = ap.parse_args(argv)
    for p in build(a.runs_root, a.out, phenocopy_anchors=a.phenocopy_anchors):
        print("wrote", p)


if __name__ == "__main__":
    main()
