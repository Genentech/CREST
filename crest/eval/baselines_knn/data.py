"""Train / validation / test responses for a run's split, condition means and the validation scorer.

Nothing here hardcodes a cell line or a split: membership always comes from the run's
``splits.json``. The h5ads are read ONCE: ``_load_raw_s`` is called with each modality's test slot
set to that modality's test + val lines, and the returned "test" slot is split into val and test.

``_load_raw_s`` assigns a row to a role by the UNION of both modalities' cell lines.

* train: the union semantics of the paper's CREST readout (``knn_cache``) are kept: a row is train
  when its cell line is in either modality's train list. A leak guard then drops every row whose
  cell line is in ANY modality's val or test list.
* val / test: a row is kept only if its cell line is in its own modality's val / test list.

Rows removed by the leak guard or the per-modality val/test filter are counted per role and
modality in ``load_responses(...).filter_report``.

Validation ground truth is the per-(perturbation, cell line) mean of the measured validation
responses: the same KIND of data the atlas is built from, not the official consensus GT that the
test scorer uses. It is used ONLY to choose (k, tau); reported test numbers come from the official
scorer (``score_predictions``).
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass

import numpy as np
import pandas as pd

from crest.eval.systema.knn_response_predict import _load_raw_s

INDEX_NAMES = ["perturbation", "cell_line"]


@dataclass
class Split:
    S: np.ndarray   # [N, G] float32 responses
    P: np.ndarray   # [N] perturbation names
    C: np.ndarray   # [N] cell lines (ACH ids)
    M: np.ndarray   # [N] modality: "gene" | "compound"


def read_splits(run: str, splits_json: str | None = None) -> dict:
    with open(splits_json or os.path.join(run, "splits.json")) as f:
        return json.load(f)


ROLES = ("train", "val", "test")
MODALITY_PREFIX = {"gene": "perturbseq", "compound": "compound"}


def _role_lines(splits: dict, mod: str, role: str) -> list[str]:
    return [str(c) for c in (splits.get(f"{MODALITY_PREFIX[mod]}_{role}_cell_lines", []) or [])]


def check_role_disjoint(splits: dict) -> None:
    """Within each modality, the train / val / test cell-line lists must be pairwise disjoint."""
    for mod, prefix in MODALITY_PREFIX.items():
        for i, r1 in enumerate(ROLES):
            for r2 in ROLES[i + 1:]:
                both = sorted(set(_role_lines(splits, mod, r1)) & set(_role_lines(splits, mod, r2)))
                if both:
                    raise ValueError(f"{prefix}_{r1}_cell_lines and {prefix}_{r2}_cell_lines overlap: {both}")


def _own_role_mask(sp: Split, splits: dict, role: str) -> np.ndarray:
    C, M = sp.C.astype(str), sp.M.astype(str)
    keep = np.zeros(len(C), bool)
    for mod in MODALITY_PREFIX:
        keep |= (M == mod) & np.isin(C, _role_lines(splits, mod, role))
    return keep


def _subset(sp: Split, keep: np.ndarray) -> Split | None:
    if not keep.any():
        return None
    return Split(sp.S[keep], sp.P[keep], sp.C[keep], sp.M[keep])


def _count_by_mod(M: np.ndarray, mask: np.ndarray) -> dict:
    return {m: int(((M == m) & mask).sum()) for m in MODALITY_PREFIX}


class Responses(dict):
    """``{"train", "val", "test"}`` -> :class:`Split`, plus ``filter_report`` (rows dropped per role/modality)."""

    filter_report: dict


def load_responses(run: str, genes: list[str], splits: dict) -> Responses:
    """``{"train", "val", "test"}`` -> :class:`Split` (a key is absent when that role has no rows).

    One ``_load_raw_s`` call: each modality's test slot carries its test + val lines, and the
    returned "test" slot is split by role per modality. See the module docstring for the train
    (union + leak guard) and val/test (own modality) rules.
    """
    check_role_disjoint(splits)
    one = dict(splits)
    for mod, prefix in MODALITY_PREFIX.items():
        one[f"{prefix}_test_cell_lines"] = _role_lines(splits, mod, "test") + _role_lines(splits, mod, "val")
    raw = {slot: Split(*v) for slot, v in _load_raw_s(run, genes, one).items()}

    held = {"val": set(), "test": set()}
    for mod in MODALITY_PREFIX:
        for role in held:
            held[role].update(_role_lines(splits, mod, role))
    report = {role: dict.fromkeys(MODALITY_PREFIX, 0) for role in ROLES}
    out = Responses()
    if "train" in raw:
        tr = raw["train"]
        leak = np.isin(tr.C.astype(str), sorted(held["val"] | held["test"]))
        report["train"] = _count_by_mod(tr.M.astype(str), leak)
        sp = _subset(tr, ~leak)
        if sp is not None:
            out["train"] = sp
    if "test" in raw:
        ho = raw["test"]
        is_val, is_test = _own_role_mask(ho, splits, "val"), _own_role_mask(ho, splits, "test")
        dropped = ~(is_val | is_test)
        C, M = ho.C.astype(str), ho.M.astype(str)
        in_val_any = np.isin(C, sorted(held["val"]))
        report["val"] = _count_by_mod(M, dropped & in_val_any)
        report["test"] = _count_by_mod(M, dropped & ~in_val_any)
        for role, mask in (("val", is_val), ("test", is_test)):
            sp = _subset(ho, mask)
            if sp is not None:
                out[role] = sp
    out.filter_report = report
    return out


def _modality_lut(P, C, M) -> dict:
    lut = {}
    for p, c, m in zip(P, C, M):
        key, m = (str(p), str(c)), str(m)
        if lut.setdefault(key, m) != m:
            raise ValueError(f"condition {key} carries two modalities ({lut[key]!r}, {m!r})")
    return lut


def condition_means(sp: Split) -> tuple[pd.MultiIndex, np.ndarray, np.ndarray]:
    """Unique (perturbation, cell line) in first-seen order, their mean responses and modality."""
    lut = _modality_lut(sp.P, sp.C, sp.M)
    keys = list(zip(sp.P.astype(str), sp.C.astype(str)))
    order, pos = [], {}
    for k in keys:
        if k not in pos:
            pos[k] = len(order); order.append(k)
    inv = np.array([pos[k] for k in keys])
    sums = np.zeros((len(order), sp.S.shape[1]), np.float64)
    np.add.at(sums, inv, sp.S.astype(np.float64))
    counts = np.bincount(inv, minlength=len(order))[:, None]
    mods = np.array([lut[k] for k in order], dtype=object)
    return pd.MultiIndex.from_tuples(order, names=INDEX_NAMES), (sums / counts).astype(np.float32), mods.astype(str)


def modality_fallback(sp: Split) -> dict[str, np.ndarray]:
    """Per modality, the mean over conditions of the per-condition mean response (float32 [G])."""
    _, M, mods = condition_means(sp)
    return {str(m): M[mods == m].astype(np.float64).mean(axis=0).astype(np.float32) for m in sorted(set(mods))}


def kept_condition_means(val: Split, keep: np.ndarray | None = None):
    """:func:`condition_means` restricted to the rows of the bool mask ``keep`` (all when None); raises when
    nothing is left to score."""
    idx, gt, mods = condition_means(val)
    if keep is not None:
        keep = np.asarray(keep)
        if keep.dtype != bool or keep.shape != (len(idx),):
            raise ValueError(f"keep must be a bool mask of length {len(idx)} (got {keep.dtype} {keep.shape})")
        idx, gt, mods = idx[keep], gt[keep], mods[keep]
    if not len(idx):
        raise ValueError("no validation conditions to score")
    return idx, gt, mods


def fast_val_scorer(val: Split, genes: list[str], *, keep: np.ndarray | None = None):
    """``score(pred [n_kept, G], k, tau) -> {group: macro corr_all}`` on all genes: the validation Pearson Δ.

    ``keep`` is an optional bool mask over the rows of ``condition_means(val)``; only kept conditions are
    scored (prediction and ground truth alike), so ``pred`` must have exactly ``keep.sum()`` rows (all
    conditions when ``keep`` is None). The scored index is ``score.index``.

    Computes only what tuning uses, the macro (over cell lines) of the per-cell-line mean (over
    perturbations, NaN ignored) of the all-gene PearsonDelta, in float64: for each (group, cell line)
    slice the reference is the column mean of the slice's ground truth, ``r = sum(a*b) / sqrt(sum(a^2) *
    sum(b^2))`` on the row-centred shifts, and a row is NaN when either shift has zero spread. The
    ground-truth side is precomputed once, so a call only does prediction-side work. Agrees with the
    full systema scorer (``systema_eval.headline.score_headline``, the reference in the development
    test suite) to ~1e-12.
    """
    idx, gt, mods = kept_condition_means(val, keep)
    gt = gt.astype(np.float64)
    perts = idx.get_level_values(0).to_numpy()
    cell_of = idx.get_level_values(1).to_numpy()
    groups = {g: set(perts[mods == g]) for g in ("gene", "compound") if (mods == g).any()}
    cells = sorted(set(cell_of))
    # per (group, cell line): rows, reference, centred GT shifts, their sum of squares, zero-spread flag
    slices: dict[str, list] = {g: [] for g in groups}
    for g, gperts in groups.items():
        in_g = np.fromiter((p in gperts for p in perts), bool, len(perts))
        for c in cells:
            rows = np.where(in_g & (cell_of == c))[0]
            if not len(rows):
                continue
            g_rows = gt[rows]
            ref = g_rows.mean(axis=0)
            dt = g_rows - ref
            bad = (np.std(dt, axis=1) == 0) | (dt.shape[1] < 2)
            dt -= dt.mean(axis=1, keepdims=True)
            slices[g].append((rows, ref, dt, np.einsum("ij,ij->i", dt, dt), bad))

    def score(pred: np.ndarray, _k: int, _tau) -> dict:
        pred = np.asarray(pred)
        if pred.shape != gt.shape:
            raise ValueError(f"prediction has shape {pred.shape}; expected {gt.shape} "
                             "(rows = scored validation conditions, columns = genes)")
        out = {}
        for g, entries in slices.items():
            per_cell = []
            for rows, ref, dt, sa, bad in entries:
                dp = pred[rows].astype(np.float64) - ref
                bad = bad | (np.std(dp, axis=1) == 0)
                dp -= dp.mean(axis=1, keepdims=True)
                with np.errstate(divide="ignore", invalid="ignore"):
                    r = np.einsum("ij,ij->i", dt, dp) / np.sqrt(sa * np.einsum("ij,ij->i", dp, dp))
                r = r[~bad]
                per_cell.append(float(r.mean()) if len(r) else float("nan"))
            vals = np.asarray(per_cell, dtype=float)
            out[g] = float(np.nanmean(vals)) if np.isfinite(vals).any() else float("nan")
        return out

    score.index = idx
    return score


def test_queries(run: str) -> tuple[pd.MultiIndex, list[str]]:
    """The run's test query index and output gene axis (from ``eval/logfc_predictions.pq``)."""
    from crest.eval.systema.knn_cache import _query_index_and_genes

    q_pert, q_cell, genes, names = _query_index_and_genes(run)
    return pd.MultiIndex.from_arrays([q_pert, q_cell], names=names), list(genes)


def modality_of(index: pd.MultiIndex, sp: Split) -> np.ndarray:
    """Modality per query row, looked up from the measured rows of the same condition."""
    lut = _modality_lut(sp.P, sp.C, sp.M)
    out = np.array([lut.get((str(p), str(c)), "") for p, c in index])
    if (out == "").any():
        raise ValueError(f"{int((out == '').sum())} query conditions have no measured row")
    return out
