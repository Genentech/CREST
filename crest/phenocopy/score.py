"""Score one method on one split (query-level ranks) and aggregate ranks to the anchor / split level."""
from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from typing import Callable

import numpy as np
import pandas as pd

from . import core
from . import inputs as I

log = logging.getLogger("crest.phenocopy")


@dataclass(frozen=True)
class Family:
    """How a method family is scored: similarity ``modes`` and, for ``resp2pred``, the prediction kind."""

    modes: tuple[str, ...]
    pred_kind: str | None = None


# resp2code: cos(W s_KO, z(cpd, c)); resp2resp: cos(W s_KO, W s_cpd) (measured setting);
# resp2pred: cos(s_KO, predicted compound response in c); landmark: cos(s_KO, s_cpd) on the 978 L1000 landmarks.
FAMILIES: dict[str, Family] = {
    "CREST": Family(("resp2code", "resp2resp")),
    "PertOmni": Family(("resp2code",)),
    "MSE": Family(("resp2code",)),
    "WMSE": Family(("resp2code",)),
    "pcaknn": Family(("resp2pred",), "pcaknn"),
    "LA": Family(("resp2pred",), "run"),
    "ridge": Family(("resp2pred",), "classical"),
    "rf": Family(("resp2pred",), "classical"),
    "xgb": Family(("resp2pred",), "classical"),
    "tabicl": Family(("resp2pred",), "tabicl"),
    "L1000": Family(("landmark",)),
}

PAIR_COLUMNS = ["split", "cell_line", "gene", "compound", "decoy", "label", "rank", "rank_decoy"]
ANCHOR_KEY = ["split", "cell_line", "gene", "label"]
METRICS = ["hit100", "rr", "hit100_decoy", "rr_decoy"]


@dataclass
class Resources:
    """External tables: CMap compound annotations, CCLE expression (log2 TPM+1) and DepMap gene effect."""

    compoundinfo: str
    ccle_expression: str
    gene_effect: str


def _similarity(mode: str, S_ko, ZS_ko, cpd: dict) -> np.ndarray:
    fns: dict[str, Callable[[], np.ndarray]] = {
        "resp2code": lambda: core.cosine(ZS_ko, cpd["Z"]),
        "resp2resp": lambda: core.cosine(ZS_ko, cpd["ZS"]),
        "resp2pred": lambda: core.cosine(S_ko, cpd["pred"]),
        "landmark": lambda: core.cosine(S_ko[:, cpd["lm"]], cpd["S"][:, cpd["lm"]]),
    }
    return fns[mode]()


def score(split_run: str | os.PathLike, family: str, source: str | os.PathLike | None, res: Resources,
          split_name: str = "split", split: I.Split | None = None) -> pd.DataFrame:
    """Rank every main-filter query of the split's held-out lines for the labels of ``family``.

    Args:
        split_run: run dir defining the split (its CREST run); every method of a split uses the same one, so
            queries, negatives and decoys are identical across methods.
        family: key of :data:`FAMILIES`.
        source: run dir (embedding families, ``LA``), classical npz, TabICL root or ``input_knn`` dir;
            unused for ``L1000``.
        res: external tables.
        split_name: value of the ``split`` column.
        split: pre-loaded :class:`inputs.Split` (skips the GT load).

    Returns:
        Query-level frame with :data:`PAIR_COLUMNS` (one row per query and label).
    """
    spec = FAMILIES[family]
    split = split or I.load_split(split_run, split_name)
    targets = core.load_targets(res.compoundinfo)
    expr = I.read_depmap_rows(res.ccle_expression, split.test_cells)
    eff = I.read_depmap_rows(res.gene_effect, split.test_cells)
    emb = I.load_embeddings(source, split) if "resp2code" in spec.modes else None
    pred = I.load_prediction(spec.pred_kind, source, split) if spec.pred_kind else None

    rows = []
    for c in split.test_cells:
        kos, cps = split.kos(c), split.compounds(c)
        e_c = expr.loc[c] if c in expr.index else pd.Series(dtype=float)
        g_c = eff.loc[c] if c in eff.index else pd.Series(dtype=float)
        dep = {g for g in g_c.index[(g_c <= core.DEP_CUTOFF).to_numpy()] if e_c.get(g, 0.0) >= core.EXPR_CUTOFF}
        qs = core.build_queries(kos, cps, targets, cell=c, dependency_genes=dep)
        if not qs:
            continue
        # similarities over every anchor with a positive (as in the published runs), queries kept: main filter
        anchors = sorted({q.gene for q in qs})
        a_ix = {g: k for k, g in enumerate(anchors)}
        S_ko = split.gt_gene.xs(c, level="cell_line").loc[anchors].to_numpy(np.float64)
        cpd = {"S": split.gt_compound.xs(c, level="cell_line").loc[cps].to_numpy(np.float64),
               "lm": split.landmark_idx,
               "Z": None if emb is None else I.rows_at(emb.Z, c, cps),
               "ZS": None if emb is None else I.rows_at(emb.ZS, c, cps),
               "pred": None if pred is None else I.rows_at(pred, c, cps)}
        ZS_ko = None if emb is None else I.rows_at(emb.ZS, c, anchors)
        sims = {m: _similarity(m, S_ko, ZS_ko, cpd) for m in spec.modes}
        kept = [q for q in qs if q.gene in dep]
        for q in kept:
            for mode, sim in sims.items():
                s = sim[a_ix[q.gene]]
                rows.append((split_name, c, q.gene, cps[q.positive], None if q.decoy is None else cps[q.decoy],
                             f"{family}:{mode}", core.rank_of(s, q.positive, q.negatives),
                             np.nan if q.decoy is None else core.rank_of(s, q.decoy, q.negatives)))
        log.info("%s %s: %d queries (%d main filter), %d dependency genes", split_name, c, len(qs), len(kept), len(dep))
    return pd.DataFrame(rows, columns=PAIR_COLUMNS)


def anchor_table(pairs: pd.DataFrame) -> pd.DataFrame:
    """Per-anchor (split, cell_line, gene, label) means of Retrieval@100 and reciprocal rank, target and decoy.

    Decoy means skip queries without a decoy. Returns :data:`ANCHOR_KEY` + ``n_queries`` + :data:`METRICS`.
    """
    q = pairs[ANCHOR_KEY].copy()
    q["hit100"] = (pairs["rank"] <= core.TOP_K).astype(float)
    q["rr"] = 1.0 / pairs["rank"]
    q["hit100_decoy"] = np.where(pairs["rank_decoy"].notna(), (pairs["rank_decoy"] <= core.TOP_K).astype(float), np.nan)
    q["rr_decoy"] = 1.0 / pairs["rank_decoy"]
    g = q.groupby(ANCHOR_KEY, sort=True)
    return pd.concat([g.size().rename("n_queries"), g[METRICS].mean()], axis=1).reset_index()


def split_means(anchors: pd.DataFrame) -> pd.DataFrame:
    """Mean over anchors per (split, label), held-out lines pooled; adds ``n_anchor``."""
    g = anchors.groupby(["split", "label"])
    return pd.concat([g.size().rename("n_anchor"), g[METRICS].mean()], axis=1).reset_index()


def summarize(anchors: pd.DataFrame) -> pd.DataFrame:
    """Mean and sd (ddof=1) over splits of the split means, per label (``<metric>_mean`` / ``<metric>_sd``)."""
    g = split_means(anchors).groupby("label")
    return pd.concat([g[METRICS].mean().add_suffix("_mean"), g[METRICS].std().add_suffix("_sd"),
                      g["split"].nunique().rename("n_splits")], axis=1).reset_index()
