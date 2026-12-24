"""tab:neighbor_same_pert -- which atlas profiles CREST retrieves (Appendix "Atlas coverage").

Reads, per CV split K, CREST's top-50 atlas neighbor tables
``<runs-root>/neighbors/neighbors/cv5_s{K}_{neighbors,queries,atlas}.parquet``: the long-format export of
CREST run ``cv5_s{K}_final_s85``'s softmax-kNN cache (``<run>/eval/knn_neighbors_k50.npz``) with atlas rows labelled
by perturbation / cell line / modality, written by
``python -m crest.eval.neighbors --run <run> --name cv5_s{K} --out-dir <runs-root>/neighbors/neighbors``.

Rows (CREST only; per split, values averaged within held-out line and modality, then over lines; mean +- SD over
the five splits):

* Top-1: fraction of queries whose nearest atlas row has the query's perturbation and modality.
* Same perturbation: median Jaccard of top-50 neighbor sets over every pair of queries with the same
  perturbation in two different held-out lines (per split median).
* Different perturbations: mean Jaccard over 20,000 random query pairs per (held-out line, modality) with
  different perturbations (``numpy.random.default_rng(42)`` per split; per split mean).

    python -m crest.paper.neighbor_same_pert --runs-root R --out DIR
"""
from __future__ import annotations

import itertools
from pathlib import Path

import numpy as np
import pandas as pd

from crest.paper.common import cell, parser, runs_root as _runs_root, table_float, write_artifact
from crest.stats import mean_sd

NAME = "neighbor_same_pert"
SPLITS = (1, 2, 3, 4, 5)
MODS = ("gene", "compound")
N_RANDOM_PAIRS = 20_000
CAPTION = (r"\textbf{Which atlas profiles \model\ retrieves.} \emph{Top-1}: fraction of held-out queries whose "
           r"nearest atlas profile carries the query's perturbation. \emph{Overlap}: Jaccard similarity of top-$50$ "
           r"neighbor sets for the same perturbation in two held-out lines or different perturbations in one line. "
           r"Values are the mean\,$\pm$\,SD over five splits.")
HEAD = [r" & Gene KO & Compound \\"]
ROWS = (("top1", "Top-1 neighbor is the query's perturbation, measured in another cell line"),
        None,
        ("jaccard_same", "Top-50 neighbor overlap (Jaccard), same perturbation in two held-out cell lines"),
        ("jaccard_diff", "Top-50 neighbor overlap (Jaccard), different perturbations in the same held-out cell line"))


def load_split(root: Path, k: int) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """(neighbors, queries indexed by ``q``, atlas indexed by ``t``) of split ``k``."""
    base = root / "neighbors" / "neighbors" / f"cv5_s{k}"
    n = pd.read_parquet(f"{base}_neighbors.parquet")
    q = pd.read_parquet(f"{base}_queries.parquet").set_index("q")
    a = pd.read_parquet(f"{base}_atlas.parquet").set_index("t")
    return n, q, a


def top1_fraction(n: pd.DataFrame, q: pd.DataFrame, a: pd.DataFrame) -> pd.Series:
    """Per modality: mean over held-out lines of the fraction of queries whose top-1 neighbor shares perturbation."""
    top = n[n["rank"] == 1].join(q[["q_pert", "q_mod", "q_cell"]], on="q").join(a[["t_pert", "t_mod"]], on="t")
    top["same"] = ((top.q_pert == top.t_pert) & (top.q_mod == top.t_mod)).astype(float)
    return top.groupby(["q_mod", "q_cell"]).same.mean().groupby("q_mod").mean()


def jaccard_pairs(n: pd.DataFrame, q: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    """Same-perturbation (all cross-line pairs) and random different-perturbation (same line) Jaccards."""
    sets = n.groupby("q").t.apply(lambda s: frozenset(s.to_numpy()))
    jac = lambda i, j: len(sets[i] & sets[j]) / len(sets[i] | sets[j])  # noqa: E731
    rows = []
    for (_, mod), g in q.groupby(["q_pert", "q_mod"]):
        for i, j in itertools.combinations(g.index, 2):
            if g.at[i, "q_cell"] != g.at[j, "q_cell"]:
                rows.append((mod, "same", jac(i, j)))
    for (_, mod), g in q.groupby(["q_cell", "q_mod"]):
        idx, pert = g.index.to_numpy(), g.q_pert.to_numpy()
        for i, j in rng.integers(0, len(idx), size=(N_RANDOM_PAIRS, 2)):
            if pert[i] != pert[j]:
                rows.append((mod, "diff", jac(idx[i], idx[j])))
    return pd.DataFrame(rows, columns=["modality", "pair_type", "jaccard"])


def per_split(root: Path) -> pd.DataFrame:
    """One row per (split, modality, statistic)."""
    out = []
    for k in SPLITS:
        n, q, a = load_split(root, k)
        for mod, v in top1_fraction(n, q, a).items():
            out.append({"split": f"S{k}", "modality": mod, "statistic": "top1", "value": float(v)})
        pairs = jaccard_pairs(n, q, np.random.default_rng(42))
        for mod, g in pairs.groupby("modality"):
            out.append({"split": f"S{k}", "modality": mod, "statistic": "jaccard_same",
                        "value": float(g[g.pair_type == "same"].jaccard.median())})
            out.append({"split": f"S{k}", "modality": mod, "statistic": "jaccard_diff",
                        "value": float(g[g.pair_type == "diff"].jaccard.mean())})
    return pd.DataFrame(out)


def summarize(by_split: pd.DataFrame) -> pd.DataFrame:
    rows = [{"statistic": s, "modality": m, **dict(zip(("mean", "sd"), mean_sd(g.value)))}
            for (s, m), g in by_split.groupby(["statistic", "modality"])]
    return pd.DataFrame(rows)


def body(summary: pd.DataFrame) -> list[str]:
    s = summary.set_index(["statistic", "modality"])
    lines = []
    for row in ROWS:
        if row is None:
            lines.append(r"\midrule")
            continue
        stat, label = row
        cells = [cell(*s.loc[(stat, m), ["mean", "sd"]]) if (stat, m) in s.index else "--" for m in MODS]
        lines.append(f"{label} & " + " & ".join(cells) + r" \\")
    return lines


def build(runs_root: str | Path | None, out: str | Path) -> list[Path]:
    """Write ``neighbor_same_pert.tex`` / ``.csv`` (summary) and ``neighbor_same_pert_by_split.csv``."""
    by_split = per_split(_runs_root(runs_root))
    summary = summarize(by_split)
    tex = table_float("lcc", HEAD, body(summary), CAPTION, "tab:neighbor_same_pert")
    return write_artifact(out, NAME, tex, summary, source="neighbor_same_pert") + write_artifact(out, f"{NAME}_by_split", data=by_split)


def main(argv: list[str] | None = None) -> None:
    a = parser(__doc__.splitlines()[0]).parse_args(argv)
    for p in build(a.runs_root, a.out):
        print("wrote", p)


if __name__ == "__main__":
    main()
