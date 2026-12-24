"""Fixed-N training subsets for the context-diversity study (gene-KO arm).

Disentangles the number of training cell lines (contexts) ``L`` from the number of training observations ``N``:
every configuration trains on the same ``N`` perturbations, each observed exactly once, spread evenly over ``L``
lines. Only ``L`` changes between configurations of one split and seed.

Rules (all seeded by ``seed``; nothing depends on ``L`` except the split into chunks):

* rich lines = the split's training lines with at least ``min_rows`` perturbation rows, in one seeded permutation
  (nested: the first ``L`` lines of the same order for every ``L``);
* ``P`` = ``n`` perturbations drawn (seeded) from the in-vocabulary perturbations measured in **all** rich lines,
  so every perturbation in ``P`` can be placed in any line;
* assignment = a seeded shuffle of ``P`` split into ``L`` balanced chunks (``numpy.array_split``), chunk ``i`` ->
  line ``i`` of the order. One row per (perturbation, line) is kept (the first in obs order).
* replication ``repeats = r`` (default 1): chunk ``i`` goes to lines ``i, i+1, ..., i+r-1`` (mod L), so every
  perturbation is measured in exactly r distinct lines — real measurements, nothing is duplicated — and the
  training set has ``n * r`` rows. P and r are fixed across L; r = 1 is the rule above.
"""
from __future__ import annotations

import hashlib

import numpy as np


def rich_lines(obs_lines, obs_perts, train_lines, min_rows: int, control_key: str = "control") -> list[str]:
    """Training lines with at least ``min_rows`` non-control rows, sorted."""
    lines = np.asarray(obs_lines).astype(str)
    perts = np.asarray(obs_perts).astype(str)
    keep = perts != control_key
    out = []
    for ln in sorted(map(str, set(train_lines))):
        if int(((lines == ln) & keep).sum()) >= int(min_rows):
            out.append(ln)
    return out


def fixed_n_assignment(obs_lines, obs_perts, train_lines, *, n: int, n_lines: int, seed: int,
                       min_rows: int, vocab, control_key: str = "control",
                       repeats: int = 1) -> tuple[np.ndarray, dict]:
    """Boolean mask over obs rows (the kept training rows) and a report.

    ``repeats`` (r, 1 <= r <= ``n_lines``): every perturbation in ``P`` is observed in exactly r DISTINCT lines (real
    measurements, one row per (perturbation, line)), so the training set has ``n * r`` rows; ``P`` and the per-
    perturbation count are the same for every L. r = 1 reproduces the original single-observation subsets exactly.

    Raises ``ValueError`` if fewer than ``n_lines`` rich lines exist or fewer than ``n`` perturbations are shared
    by all rich lines.
    """
    lines = np.asarray(obs_lines).astype(str)
    perts = np.asarray(obs_perts).astype(str)
    n, n_lines, seed = int(n), int(n_lines), int(seed)
    if n < 1 or n_lines < 1:
        raise ValueError(f"n and n_lines must be >= 1, got {n}, {n_lines}")
    pool = rich_lines(lines, perts, train_lines, min_rows, control_key)
    if n_lines > len(pool):
        raise ValueError(f"n_lines={n_lines} > {len(pool)} training lines with >= {min_rows} rows: {pool}")
    order = [pool[i] for i in np.random.default_rng(seed).permutation(len(pool))]
    vocab = set(map(str, vocab))
    shared = None
    for ln in pool:
        s = set(perts[(lines == ln) & (perts != control_key)]) & vocab
        shared = s if shared is None else shared & s
    shared = sorted(shared or ())
    if n > len(shared):
        raise ValueError(f"n={n} > {len(shared)} perturbations measured in all {len(pool)} rich lines")
    P = [shared[i] for i in np.random.default_rng(seed + 1).permutation(len(shared))[:n]]
    shuffled = [P[i] for i in np.random.default_rng(seed + 2).permutation(n)]
    repeats = int(repeats)
    if not 1 <= repeats <= n_lines:
        raise ValueError(f"repeats={repeats} must be in [1, n_lines={n_lines}] (each copy in a distinct line)")
    chunks = np.array_split(np.array(shuffled, dtype=object), n_lines)
    # chunk i -> lines i, i+1, ..., i+repeats-1 (mod L) of the nested order; repeats = 1 is the original rule.
    target: dict[str, set] = {}
    for i, ch in enumerate(chunks):
        lns = {order[(i + j) % n_lines] for j in range(repeats)}
        for p in ch:
            target[str(p)] = lns
    mask = np.zeros(len(perts), bool)
    seen = set()
    for j, (p, ln) in enumerate(zip(perts, lines)):
        if ln in target.get(p, ()) and (p, ln) not in seen:
            mask[j] = True
            seen.add((p, ln))
    if len(seen) != n * repeats:             # cannot happen: every p in P is measured in every rich line
        raise AssertionError(f"assigned {len(seen)} of {n * repeats} (perturbation, line) rows")
    used = order[:n_lines]
    report = {
        "n": n, "n_lines": n_lines, "repeats": repeats, "n_rows": n * repeats,
        "seed": seed, "min_rows": int(min_rows),
        "rich_pool": order, "train_lines": used,
        "n_per_line": {ln: int(((lines == ln) & mask).sum()) for ln in used},
        "n_shared": len(shared),
        "perturbation_set_sha256": hashlib.sha256("\n".join(sorted(P)).encode()).hexdigest(),
    }
    return mask, report
