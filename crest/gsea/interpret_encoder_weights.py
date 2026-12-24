"""Interpret CREST's linear response-encoder weights (encoder GSEA, panel (a) of the interpretability table).

The response encoder is ``OrthogonalLogFCProjector`` -- a single
``nn.Linear(10174 -> 128, bias=False)`` whose rows are Householder-orthonormal
(``W @ W.T == I_128``), operating on raw MODZ z-scores over 10,174 named genes.
Because the input space is genes (not PCA), a per-gene weight interpretation is
valid, and because the InfoNCE objective is invariant to an orthogonal rotation
of the code space, the *rotation-invariant* per-gene quantity is the column L2
norm ``||W[:, g]||`` (= sqrt of the retained-subspace leverage ``(W.T W)[g, g]``).

Pipeline:
  1. per-run importance = column L2 norm of each run's W (the five CV splits, seed 85),
  2. consensus (mean; scale is fixed by orthonormality so direct averaging is valid),
  3. enrichment of the consensus ranking -- GSEA prerank -- against the 10,174-gene
     panel as background,
  4. per-run enrichment -> number of splits (of 5) in which a pathway is significant (``seeds_sig``).

Writes ``gene_importance.csv`` and ``enrichment_prerank_<library>.csv``.

Run (from the repository root, after ``source activate.sh``)::

    $PY -m crest.gsea.interpret_encoder_weights --out-dir $CREST_OUT_DIR

``--exp-root`` defaults to ``$CREST_EXP_ROOT``, else this repo's ``experiments/``.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from crest.eval._paths import GENE_ORDER_FILE, exp_root

# --- defaults -----------------------------------------------------------------

# The five cross-validation splits, one seed (85). Keys are the SPLIT index 1..5 (not a seed), so the
# per-run columns are imp_s1..imp_s5 = split k, the consensus is the mean over the five splits' W, and
# ``seeds_sig`` counts splits (of 5) in which a term is significant on its own.
RUNS = {k: f"cv5_s{k}_final_s85" for k in (1, 2, 3, 4, 5)}
DEFAULT_LIBRARIES = [
    "MSigDB_Hallmark_2020",
    "Reactome_2022",
    "GO_Biological_Process_2023",
]
PRERANK_FDR = 0.25  # GSEA-standard significance


# --- gene axis ----------------------------------------------------------------

def load_gene_order() -> list[str]:
    """Gene axis of ``W``'s columns: the tracked ``data/lincs_gene_order_10174.txt``."""
    return [g for g in GENE_ORDER_FILE.read_text().split() if g]


# --- weights & importance -----------------------------------------------------

def load_W(exp_root: str, run: str) -> np.ndarray:
    return np.load(os.path.join(exp_root, run, "eval", "W.npy"))


def orthonormality_dev(W: np.ndarray) -> float:
    """Max abs deviation of ``W W.T`` from the identity (rows orthonormal)."""
    g = W @ W.T
    return float(np.abs(g - np.eye(g.shape[0])).max())


def column_norm_importance(W: np.ndarray) -> np.ndarray:
    """Per-gene importance = L2 norm of that gene's weight column."""
    return np.linalg.norm(W, axis=0)


# --- enrichment ---------------------------------------------------------------

def load_library(name: str, cache_dir: str) -> dict[str, list[str]]:
    """Fetch an Enrichr gene-set library, caching the raw dict to JSON so reruns
    are reproducible/offline."""
    import gseapy

    os.makedirs(cache_dir, exist_ok=True)
    cache = os.path.join(cache_dir, f"{name}.json")
    if os.path.exists(cache):
        with open(cache) as fh:
            return json.load(fh)
    lib = gseapy.get_library(name=name, organism="Human")
    with open(cache, "w") as fh:
        json.dump(lib, fh)
    return lib


def run_prerank(
    ranking: pd.Series, lib: dict, seed: int, min_size: int, max_size: int
) -> pd.DataFrame:
    """GSEA prerank. Universe = the ranking's index (the 10k panel), so the
    10k-gene background is enforced implicitly. Positive NES = prioritized
    (concentrated among high-importance genes); negative = de-prioritized."""
    import gseapy

    rnk = ranking.sort_values(ascending=False).reset_index()
    rnk.columns = ["gene", "score"]
    res = gseapy.prerank(
        rnk=rnk,
        gene_sets=lib,
        permutation_num=1000,
        min_size=min_size,
        max_size=max_size,
        seed=seed,
        threads=4,
        outdir=None,
        no_plot=True,
        verbose=False,
    )
    df = res.res2d.copy()
    for c in ("ES", "NES", "NOM p-val", "FDR q-val"):
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    return df


def seed_confidence(
    consensus_terms: pd.DataFrame, per_seed: dict[int, pd.DataFrame]
) -> pd.Series:
    """For each consensus term, count seeds where it is prerank-significant
    (FDR < PRERANK_FDR) with the same NES sign."""
    counts = []
    for _, row in consensus_terms.iterrows():
        term, sign = row["Term"], np.sign(row["NES"])
        n = 0
        for df in per_seed.values():
            hit = df[df["Term"] == term]
            if len(hit) and hit["FDR q-val"].iloc[0] < PRERANK_FDR and np.sign(
                hit["NES"].iloc[0]
            ) == sign:
                n += 1
        counts.append(n)
    return pd.Series(counts, index=consensus_terms.index, name="seeds_sig")


# --- main ---------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--exp-root", default=None,
                    help="run directories (default: $CREST_EXP_ROOT, else <repo>/experiments)")
    ap.add_argument("--out-dir", default=os.environ.get("CREST_OUT_DIR", "./encoder_interp_out"))
    ap.add_argument("--gmt-cache", default=None, help="default: <out-dir>/gmt_cache")
    ap.add_argument("--libraries", nargs="+", default=DEFAULT_LIBRARIES)
    ap.add_argument("--min-size", type=int, default=15)
    ap.add_argument("--max-size", type=int, default=500)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--no-per-seed", action="store_true",
                    help="skip per-run enrichment (the seeds_sig column)")
    args = ap.parse_args()
    runs = RUNS
    args.exp_root = str(exp_root(args.exp_root))

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    gmt_cache = args.gmt_cache or str(out / "gmt_cache")
    np.random.seed(args.seed)

    # 1. gene axis + weights + per-seed importance -----------------------------
    genes = load_gene_order()
    print(f"[genes] {len(genes)} genes on the encoder input axis")

    seeds = sorted(runs)
    imp = {}
    ortho = {}
    for s in seeds:
        W = load_W(args.exp_root, runs[s])
        assert W.shape[1] == len(genes), (W.shape, len(genes))
        ortho[s] = orthonormality_dev(W)
        imp[s] = column_norm_importance(W)
        print(f"[seed {s}] W{W.shape}  ||WWt-I||_max={ortho[s]:.2e}")

    imp_df = pd.DataFrame({f"imp_s{s}": imp[s] for s in seeds}, index=genes)
    imp_df["imp_consensus"] = imp_df.mean(axis=1)
    imp_df = imp_df.sort_values("imp_consensus", ascending=False)
    imp_df.insert(0, "rank", np.arange(1, len(imp_df) + 1))
    imp_df.index.name = "gene"
    imp_df.to_csv(out / "gene_importance.csv")

    consensus = imp_df["imp_consensus"]  # indexed by gene

    # 3-4. enrichment ----------------------------------------------------------
    for name in args.libraries:
        print(f"\n=== {name} ===")
        lib = load_library(name, gmt_cache)

        # ---- GSEA prerank (primary), consensus + per-seed confidence
        pre = run_prerank(consensus, lib, args.seed, args.min_size, args.max_size)
        per_seed = {}
        if not args.no_per_seed:
            for s in seeds:
                rs = pd.Series(imp[s], index=genes)
                per_seed[s] = run_prerank(rs, lib, args.seed, args.min_size,
                                          args.max_size)
            pre["seeds_sig"] = seed_confidence(pre, per_seed).values
        pre = pre.sort_values("FDR q-val")
        pre.to_csv(out / f"enrichment_prerank_{name}.csv", index=False)
        n_sig = int((pre["FDR q-val"] < PRERANK_FDR).sum())
        print(f"[prerank] {n_sig} terms FDR<{PRERANK_FDR} "
              f"(+{int((pre['NES'] > 0).sum())} / -{int((pre['NES'] < 0).sum())})")

    print(f"\n[done] outputs in {out}")


if __name__ == "__main__":
    main()
