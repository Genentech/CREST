"""ExPert-data's per-dataset label cleaning and cell QC, as used by the ``aggregate`` stage, plus the streaming h5ad reader.

Vendored verbatim from ExPert-data (``_vendor/expert_data``; ``src/canonical.py`` and ``src/statics.py``) and used
as is, because they are behaviourally identical to the port the benchmark aggregates were built with
(the development test suite checks this against the original functions):

* :func:`clean_labels` (strip ``^ES.sg\\d*.``, keep the first ``_`` token; NaN -> None), :func:`is_ctrl`
  (cleaned label in ``CTRL_KEYS``, case-insensitive), :func:`is_valid` (not None / ``MISC_LABELS_KEYS``),
  :func:`single_perturbation_mask` (no ``+ , ; |``);
* :func:`qc_mask_from_metrics`: outlier if ``|x - median| > 5`` raw MADs on log1p total counts, log1p genes detected,
  or percent counts in the top 50 genes, or mito percent ``> 3`` MADs or above 20 % (cancer) / 12 % (other), with the
  medians/MADs computed over the candidate cells;
* :func:`perturbation_column`: the dataset's ``p_col`` when given and present, else the first ``P_COLS`` column
  present (ExPert-data's datasheet override + ``detect_p_col``).

Deliberate deviations from ExPert-data, kept so the per-cell QC decisions stay exactly those of the shipped aggregates:

1. Mitochondrial genes (:data:`MT13`, :func:`mito_mask`): the 13 mitochondrially encoded protein-coding genes,
   matched on the dataset's gene symbols. ExPert-data uses its gene vocabulary's ``is_mito`` flag via an Ensembl
   mapping, which can include more MT genes and depends on the mapping.
2. Per-cell metrics (:func:`qc_metrics`): row sums are taken in the matrix's own dtype by scipy and the top-50 sum via
   ``np.partition`` on the stored values; percentages are ``100 * part / total``. ExPert-data's
   ``stream_qc_metrics`` casts to float64 first and computes ``part / total * 100.0``. Both give the same values up to
   floating-point rounding, which can move a cell lying exactly on a MAD threshold; we keep our arithmetic.
3. Control subsample (:func:`draw_controls`): same rule as ExPert-data (``default_rng(seed).choice`` of
   ``min(n_ctrl, available)`` valid controls without replacement, sorted), written as a function here because
   ExPert-data has it inline in ``canonicalize_dataset``.
"""
from __future__ import annotations

import h5py
import numpy as np
import pandas as pd
import scipy.sparse as sp

from crest.eval.expert_bench._vendor.expert_data.canonical import (  # noqa: F401  (re-exported)
    QC_MT_NMADS,
    QC_NMADS,
    QC_PERCENT_TOP,
    clean_labels,
    detect_p_col,
    is_ctrl,
    is_valid,
    qc_mask_from_metrics,
    single_perturbation_mask,
)
from crest.eval.expert_bench._vendor.expert_data.statics import (  # noqa: F401  (re-exported)
    CTRL_KEYS,
    MISC_LABELS_KEYS,
    P_COLS,
    SETTINGS,
)

N_CTRL = 10_000            # controls kept per dataset before QC (ExPert-data canonicalize_dataset n_ctrl)
CTRL_SEED = 42             # seed of the control subsample (canonicalize_dataset seed)
MIN_CELLS = 50             # QC-pass cells per perturbation (ExPert-data min_cells_per_perturbation)

# Deviation 1 (see module docstring): our mitochondrial gene definition.
MT13 = frozenset({"MT-ND1", "MT-ND2", "MT-CO1", "MT-CO2", "MT-ATP8", "MT-ATP6", "MT-CO3", "MT-ND3", "MT-ND4L",
                  "MT-ND4", "MT-ND5", "MT-ND6", "MT-CYB"})


def perturbation_column(obs_columns, p_col: str | None = None) -> str:
    """ExPert-data's choice of the source label column: datasheet ``p_col`` if present, else :func:`detect_p_col`."""
    return p_col if (p_col and p_col in list(obs_columns)) else detect_p_col(obs_columns)


def mito_mask(symbols: np.ndarray) -> np.ndarray:
    """Deviation 1: genes whose symbol is one of the 13 mitochondrial protein-coding genes."""
    return np.isin(np.asarray(symbols).astype(str), sorted(MT13))


def draw_controls(ctrl: np.ndarray, valid: np.ndarray, n_ctrl: int = N_CTRL, seed: int = CTRL_SEED) -> np.ndarray:
    """Sorted positions of the controls kept before QC (ExPert-data's rule, see deviation 3)."""
    pos = np.flatnonzero(ctrl & valid)
    rng = np.random.default_rng(seed)
    return np.sort(rng.choice(pos, size=min(n_ctrl, len(pos)), replace=False))


def qc_metrics(reader: "Reader", mito: np.ndarray, percent_top: int = QC_PERCENT_TOP) -> dict[str, np.ndarray]:
    """Per-cell QC metrics in one pass (deviation 2), keyed like ExPert-data's ``stream_qc_metrics``."""
    n = reader.shape[0]
    total = np.zeros(n); ngen = np.zeros(n); mt = np.zeros(n); top = np.zeros(n)
    for i, j, B in reader.blocks():
        B = B.tocsr()
        total[i:j] = np.asarray(B.sum(1)).ravel()
        ngen[i:j] = np.diff(B.indptr)
        mt[i:j] = np.asarray(B[:, mito].sum(1)).ravel() if mito.any() else 0.0
        d, p = B.data, B.indptr
        for r in range(B.shape[0]):
            row = d[p[r]:p[r + 1]]
            top[i + r] = row.sum() if len(row) <= percent_top else np.partition(row, len(row) - percent_top)[-percent_top:].sum()
    with np.errstate(divide="ignore", invalid="ignore"):
        pct_top = np.where(total > 0, 100 * top / total, 0.0)
        pct_mt = np.where(total > 0, 100 * mt / total, 0.0)
    return {"total_counts": total, "n_genes_by_counts": ngen, "pct_counts_mt": pct_mt,
            f"pct_counts_in_top_{percent_top}_genes": pct_top}


def select_cells(obs: pd.DataFrame, p_col: str | None = None, n_ctrl: int = N_CTRL, seed: int = CTRL_SEED) -> dict:
    """Labels and pre-QC candidate set of one dataset (ExPert-data ``canonicalize_dataset`` with
    ``remove_invalid_labels=True``): valid single-perturbation non-control cells plus the control subsample."""
    pcol = perturbation_column(obs.columns, p_col)
    lab = clean_labels(obs[pcol])
    ctrl, valid, single = is_ctrl(lab), is_valid(lab), single_perturbation_mask(lab)
    ctrl_keep = draw_controls(ctrl, valid, n_ctrl, seed)
    cand = valid & single & ~ctrl
    cand[ctrl_keep] = True
    return {"p_col": pcol, "labels": lab, "ctrl": ctrl, "valid": valid, "single": single,
            "n_ctrl_valid": int((ctrl & valid).sum()), "ctrl_keep": ctrl_keep, "candidate": cand}


def qc_pass(metrics: dict[str, np.ndarray], candidate: np.ndarray, cancer: bool) -> tuple[np.ndarray, dict]:
    """Boolean QC-pass mask over all cells (False outside ``candidate``) and ExPert-data's threshold record."""
    sub = {k: v[candidate] for k, v in metrics.items()}
    keep, thr = qc_mask_from_metrics(sub, cancer=cancer)
    out = np.zeros(len(candidate), bool)
    out[np.flatnonzero(candidate)[keep]] = True
    return out, thr


class Reader:
    """Row-block reader for dense (possibly chunked) or CSR ``X`` in an h5ad file; yields ``(i, j, csr_block)``."""

    def __init__(self, path: str):
        self.f = h5py.File(path, "r")
        self.X = self.f["X"]
        self.dense = isinstance(self.X, h5py.Dataset)
        if self.dense:
            self.shape = self.X.shape
            ch = self.X.chunks[0] if self.X.chunks else 4096
            self.block = max(ch, (20000 // ch) * ch)
        else:
            self.shape = tuple(self.X.attrs["shape"])
            self.indptr = self.X["indptr"][:]
            self.block = 50000

    def blocks(self):
        n, g = self.shape
        for i in range(0, n, self.block):
            j = min(n, i + self.block)
            if self.dense:
                yield i, j, sp.csr_matrix(self.X[i:j, :])
            else:
                a, b = self.indptr[i], self.indptr[j]
                data = self.X["data"][a:b]
                ind = self.X["indices"][a:b]
                ptr = self.indptr[i:j + 1] - a
                yield i, j, sp.csr_matrix((data, ind, ptr), shape=(j - i, g))

    def close(self) -> None:
        self.f.close()
