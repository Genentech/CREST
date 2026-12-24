"""Pure core of gene KO-compound matching: protocol constants, target annotations, queries, ranks.

No crest or file-system dependencies apart from :func:`load_targets` (reads one CMap table).
"""
from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass
from typing import Iterable, Sequence

import numpy as np
import pandas as pd

SEED: int = 42
N_NEG: int = 999                 # negatives per query (pool = 1 positive + 999)
MAX_TARGETS: int = 3             # a positive / decoy has <= 3 annotated targets
EXPR_CUTOFF: float = 1.0         # CCLE log2(TPM+1) >= 1: KO target expressed in the line
DEP_CUTOFF: float = -0.5         # DepMap CRISPRGeneEffect <= -0.5: KO target is a dependency of the line
TOP_K: int = 100                 # Retrieval@100
CHANCE_HIT: float = TOP_K / (N_NEG + 1)
CHANCE_MRR: float = float(np.sum(1.0 / np.arange(1, N_NEG + 2)) / (N_NEG + 1))


def load_targets(path: str | os.PathLike) -> pd.DataFrame:
    """Distinct ``(cmap_name, target)`` pairs from CMap ``compoundinfo_beta.txt``.

    Targets are ``|``-separated; the union over a compound's BRD ids is taken.
    """
    ci = pd.read_csv(path, sep="\t", usecols=["cmap_name", "target"], dtype=str).dropna()
    ci = ci[ci["target"].str.strip() != ""]
    t = ci.assign(target=ci["target"].str.split("|")).explode("target")
    t["target"] = t["target"].str.strip()
    t = t[t["target"] != ""]
    return t.drop_duplicates().reset_index(drop=True)


def target_counts(targets: pd.DataFrame) -> pd.Series:
    """Number of distinct annotated targets per ``cmap_name``."""
    return targets.groupby("cmap_name")["target"].nunique()


def pair_seed(*parts) -> int:
    """Deterministic 32-bit seed from ``parts`` and :data:`SEED` (md5 of ``"|".join(parts + (SEED,))``)."""
    return int(hashlib.md5("|".join(map(str, parts + (SEED,))).encode()).hexdigest()[:8], 16)


@dataclass(frozen=True)
class Query:
    """One query: KO anchor ``gene`` vs ``positive``; indices refer to the line's compound list."""

    cell: str
    gene: str
    positive: int
    negatives: np.ndarray
    decoy: int | None


def build_queries(kos: Sequence[str], compounds: Sequence[str], targets: pd.DataFrame, *, cell: str,
                  dependency_genes: Iterable[str], n_neg: int = N_NEG) -> list[Query]:
    """All queries of one held-out line.

    Positives of anchor g: compounds of the line annotated to g with <= :data:`MAX_TARGETS` targets.
    Negatives: ``n_neg`` compounds drawn without replacement (``pair_seed(cell, g, compound)``) from the
    line's annotated compounds not annotated to g. Decoy: a compound with <= :data:`MAX_TARGETS` targets,
    not annotated to g, annotated to a gene in ``dependency_genes`` (``pair_seed(cell, g, compound,
    "decoy")``); ``None`` when there is no candidate.

    Raises:
        ValueError: an anchor with a positive has fewer than ``n_neg`` eligible negatives.
    """
    compounds = list(compounds)
    c_ix = {c: j for j, c in enumerate(compounds)}
    ntarg = target_counts(targets)
    annotated = np.array([c in ntarg.index for c in compounds], bool)
    by_gene = targets[targets["cmap_name"].isin(c_ix)].groupby("target")["cmap_name"].apply(list)

    few = targets[targets["cmap_name"].isin(c_ix) & targets["cmap_name"].map(ntarg).le(MAX_TARGETS)]
    dec_names = list(few[few["target"].isin(set(dependency_genes))].groupby("cmap_name").size().index)
    all_targets = few.groupby("cmap_name")["target"].apply(set)

    out: list[Query] = []
    for g in kos:
        hits = by_gene.get(g, [])
        pos = [c for c in hits if ntarg[c] <= MAX_TARGETS]
        if not pos:
            continue
        elig = annotated.copy()
        elig[np.array([c_ix[c] for c in hits], int)] = False
        elig_ix = np.flatnonzero(elig)
        if len(elig_ix) < n_neg:
            raise ValueError(f"{cell}/{g}: only {len(elig_ix)} eligible negatives")
        pool = [x for x in dec_names if g not in all_targets[x]]
        for c in pos:
            negs = np.random.default_rng(pair_seed(cell, g, c)).choice(elig_ix, n_neg, replace=False)
            decoy = None
            if pool:
                decoy = c_ix[pool[np.random.default_rng(pair_seed(cell, g, c, "decoy")).integers(len(pool))]]
            out.append(Query(cell, g, c_ix[c], negs, decoy))
    return out


def rank_of(scores: np.ndarray, idx: int, negatives: np.ndarray) -> int:
    """Pessimistic rank of candidate ``idx``: 1 + #negatives (other than ``idx``) scoring >= it."""
    negatives = np.asarray(negatives)
    negatives = negatives[negatives != idx]
    return 1 + int((scores[negatives] >= scores[idx]).sum())


def cosine(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Cosine similarity ``[len(A), len(B)]`` in float64; raises on zero-norm or non-finite rows."""
    def l2(X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, np.float64)
        n = np.linalg.norm(X, axis=1, keepdims=True)
        if np.any(n == 0) or not np.all(np.isfinite(X)):
            raise ValueError("zero-norm or non-finite rows")
        return X / n

    return l2(A) @ l2(B).T
