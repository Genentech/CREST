"""Test-time embedding-space retrieval metrics for contrastive (z, z_lfc) co-embeddings.

Operates on the parquets written by ContrastiveHarness.on_test_epoch_end:
  - z_embeddings.pq      (perturbation, cell_line) -> z_0..z_{r-1}
  - z_lfc_embeddings.pq  (perturbation, cell_line) -> z_lfc_0..z_lfc_{r-1}

Both metrics expect the two DataFrames to share the same multi-index (same row count, same
(perturbation, cell_line) keys, in the same order). Neither loads the model checkpoint or touches
the scorers -- they're pure linear-algebra readouts. ``fixed_set_retrieval_at_k`` is the ranking
core of ``crest.eval.retrieval.retrieval_k`` (Table 1 / S2) and of the harness's validation retrieval;
``perturbation_retrieval_within_cl`` is its exhaustive within-cell-line variant."""

from __future__ import annotations

import numpy as np
import pandas as pd


def _normalize(X: np.ndarray) -> np.ndarray:
    """L2-normalize rows. Zero-norm rows pass through unchanged (they'll just contribute 0)."""
    norms = np.linalg.norm(X, axis=-1, keepdims=True)
    norms = np.where(norms < 1e-12, 1.0, norms)
    return X / norms


def perturbation_retrieval_within_cl(
    z: pd.DataFrame,
    z_lfc: pd.DataFrame,
    ks: tuple[int, ...] = (1, 10),
) -> dict:
    """Metric 2 — perturbation-specific retrieval, CONDITIONED on the correct cell line.

    Blocks candidates by cell line: for each test row (p, c), query = z_lfc(p,c) and candidates =
    the model embeddings z(p', c) of all perturbations measured in the SAME cell line c. A hit means
    the true perturbation's z(p,c) is in the top-k. Isolates "given the cell line, can we identify
    the perturbation" (removes cross-cell-line confusion). Export-only (no counterfactual).

    Returns per-k accuracy, MRR, the exact mean random baseline (mean k/pool), and coverage.
    """
    if len(z) != len(z_lfc):
        raise ValueError("z and z_lfc must align 1:1")
    cls = z.index.get_level_values("cell_line").to_numpy()
    Zn = _normalize(z.values)
    Ln = _normalize(z_lfc.values)
    ranks, pools = [], []
    n_cl = 0
    for c in np.unique(cls):
        idx = np.where(cls == c)[0]
        n = len(idx)
        if n < 2:
            continue
        n_cl += 1
        sim = Ln[idx] @ Zn[idx].T              # [n, n] query=z_lfc, candidates=z (same cell line)
        order = np.argsort(-sim, axis=1)
        rk = (order == np.arange(n)[:, None]).argmax(1)   # rank position of the true perturbation
        ranks.append(rk)
        pools.append(np.full(n, n))
    if not ranks:
        return {"n_rows": 0}
    ranks = np.concatenate(ranks)
    pools = np.concatenate(pools)
    out = {"n_rows": int(len(ranks)), "n_cell_lines": n_cl,
           "mean_pool": float(pools.mean()), "mrr": float(np.mean(1.0 / (ranks + 1)))}
    for k in ks:
        out[f"perturbation_top{k}_diag"] = float(np.mean(ranks < k))
        out[f"random_top{k}"] = float(np.mean(np.minimum(k, pools) / pools))
    return out


def fixed_set_ranks(z: pd.DataFrame, z_lfc: pd.DataFrame, *, neg_size: int = 999, seed: int = 42,
                    within_cell_line: bool = False) -> np.ndarray:
    """Per-row rank of the true partner ``z_lfc[i]`` in the sampled pool of :func:`fixed_set_retrieval_at_k`
    (1 + the number of sampled negatives strictly more similar; same arguments, normalization and RNG draws)."""
    if len(z) != len(z_lfc):
        raise ValueError(
            f"z and z_lfc must have the same number of rows; got {len(z)} and {len(z_lfc)}."
        )
    sim = _normalize(z.values) @ _normalize(z_lfc.values).T  # [N, N]; sim[i, j] = cos(z[i], z_lfc[j])
    N = sim.shape[0]
    cls = z.index.get_level_values("cell_line").to_numpy() if within_cell_line else None
    cl_members = {cl: np.flatnonzero(cls == cl) for cl in np.unique(cls)} if within_cell_line else {}
    rng = np.random.default_rng(seed)
    all_idx = np.arange(N)
    ranks = np.empty(N, dtype=np.int64)
    for i in range(N):
        pool = cl_members[cls[i]] if within_cell_line else all_idx
        pool = pool[pool != i]  # exclude self
        m = min(neg_size, pool.shape[0])
        if m > 0:
            negs = rng.choice(pool, size=m, replace=False)
            # ties -> min rank: 1 + (# negatives strictly more similar than the true partner)
            ranks[i] = int((sim[i, negs] > sim[i, i]).sum()) + 1
        else:
            ranks[i] = 1
    return ranks


def fixed_set_retrieval_at_k(
    z: pd.DataFrame,
    z_lfc: pd.DataFrame,
    ks: tuple[int, ...] = (1, 10),
    neg_size: int = 999,
    seed: int = 42,
    within_cell_line: bool = False,
    strata: np.ndarray | None = None,
) -> dict:
    """Fixed-set (sampled-background) retrieval@k.

    Instead of ranking each row's true ``z_lfc[i]`` partner against the
    *entire* held-out set, we draw a fixed number of random
    negatives per query to form a constant-size candidate pool of ``neg_size+1``
    (self + negatives) and ask whether the true partner lands in the top-k of
    that pool. This normalizes retrieval difficulty to a constant pool size
    regardless of N.

    Role-symmetric: the first argument is the query and
    the second the candidate pool, so passing ``(z_lfc, z)`` scores the
    response-anchored direction.

    Negatives are sampled **without replacement**; when the available pool is
    smaller than ``neg_size`` (e.g. a small cell line under
    ``within_cell_line``), the effective pool is clamped to what's available. A
    row whose pool is empty (a singleton cell line under ``within_cell_line``)
    trivially ranks its target at 1, so any k gives a hit for that row.

    Args:
        z: Query embeddings, multi-indexed by (perturbation, cell_line).
        z_lfc: Target embeddings, same rows in the same order as ``z``.
        ks: Rank thresholds for Hits@K.
        neg_size: Number of negatives sampled per query.
        seed: RNG seed for reproducible negative sampling.
        within_cell_line: If True, draw negatives only from rows sharing the
            query's cell line (retrieve the right perturbation within a cell
            line); otherwise draw from all other rows globally.
        strata: Optional per-row label (e.g. modality), aligned with ``z``. It does
            not change the pool or any rank; it only adds a breakdown of the same
            hits per (cell line, label) under ``per_cell_line_stratum`` and the
            reported aggregate ``macro_line_modality`` (mean over labels within each
            cell line, then mean over cell lines; see
            :func:`macro_over_line_and_stratum`).

    Returns:
        Flat dict with one key per k (`retrieval_top{k}_sampled`, the Hits@K
        rate) plus per-cell-line breakdowns (`retrieval_top{k}_sampled_per_cell_line`),
        the mean reciprocal rank over the same pool (`mrr_sampled`,
        `mrr_sampled_per_cell_line`), and provenance fields `n_rows`, `neg_size`,
        `within_cell_line`.
    """
    ranks = fixed_set_ranks(z, z_lfc, neg_size=neg_size, seed=seed, within_cell_line=within_cell_line)
    N = len(ranks)
    cls = z.index.get_level_values("cell_line").to_numpy()

    out: dict = {
        "n_rows": int(N),
        "neg_size": int(neg_size),
        "within_cell_line": bool(within_cell_line),
    }
    for k in ks:
        hits = ranks <= k
        out[f"retrieval_top{k}_sampled"] = float(hits.mean())
        per_cl = {str(cl): float(hits[cls == cl].mean()) for cl in np.unique(cls)}
        out[f"retrieval_top{k}_sampled_per_cell_line"] = per_cl
    # Mean reciprocal rank over the same ranks and the same sampled pool as Hits@K (ties -> min rank,
    # as above), so it is chance-comparable across arms in the same way. Computed after the ranking,
    # it draws nothing from the RNG: every Hits@K number is unchanged by its presence.
    rr = 1.0 / ranks
    out["mrr_sampled"] = float(rr.mean())
    out["mrr_sampled_per_cell_line"] = {str(cl): float(rr[cls == cl].mean()) for cl in np.unique(cls)}
    if strata is not None:
        lab = np.asarray(strata).astype(str)
        if lab.shape[0] != N:
            raise ValueError(f"strata has {lab.shape[0]} labels for {N} rows")
        per: dict = {}
        for cl in np.unique(cls):
            for st in np.unique(lab[cls == cl]):
                m = (cls == cl) & (lab == st)
                per.setdefault(str(cl), {})[st] = {
                    **{f"retrieval_top{k}_sampled": float((ranks[m] <= k).mean()) for k in ks},
                    "mrr_sampled": float(rr[m].mean()), "n": int(m.sum())}
        out["per_cell_line_stratum"] = per
        keys = [f"retrieval_top{k}_sampled" for k in ks] + ["mrr_sampled"]
        out["macro_line_modality"] = {key: macro_over_line_and_stratum(per, key) for key in keys}
    return out


def macro_over_line_and_stratum(per_cell_line_stratum: dict, key: str) -> float:
    """Mean over strata (modalities) present within each cell line, then mean over cell lines.

    Every held-out cell line weighs the same, and within a line every modality weighs the same,
    whatever their numbers of queries. ``per_cell_line_stratum`` is ``{cell line: {label: {key: v}}}``.
    """
    lines = [np.mean([d[key] for d in by_label.values()]) for by_label in per_cell_line_stratum.values()]
    return float(np.mean(lines))
