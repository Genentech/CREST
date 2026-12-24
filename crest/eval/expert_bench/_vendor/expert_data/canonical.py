# Vendored from ExPert-data (github.com/GoyalLab/ExPert-data, MIT; see LICENSE and README.md in this directory).
# Source file: src/canonical.py. Function bodies are verbatim; only imports were trimmed.
from __future__ import annotations

import numpy as np
import pandas as pd

from .statics import CTRL_KEYS, MISC_LABELS_KEYS, P_COLS, SETTINGS

QC_NMADS = 5
QC_MT_NMADS = 3
QC_PERCENT_TOP = 50


# ---------------------------------------------------------------------------
# obs-level helpers (mirrors of src.preprocess, applied to categories not rows)
# ---------------------------------------------------------------------------

def detect_p_col(obs_columns) -> str:
    """Mirror read_subset's P_COLS auto-detection."""
    t = np.array(list(obs_columns))
    r = np.array(P_COLS)
    _, idx = np.where(r.reshape(-1, 1) == t)
    if idx.shape[0] == 0:
        raise ValueError(f'No perturbation column found among {list(obs_columns)}')
    return str(t[idx[0]])


def clean_labels(col: pd.Series) -> np.ndarray:
    """NaN-safe equivalent of src.preprocess.clean_perturbation_labels.

    Applied to the CATEGORIES rather than the rows.  The lookup table appends None so
    code -1 (NaN) does not alias the last category -- Marson2025_D4_Rest is 35% NaN and
    naive decoding inflates its last category from 155 to 940,390 cells.
    """
    cat = col.astype('category')
    cats = (pd.Index(cat.cat.categories.astype(str))
            .str.replace(r'^ES.sg\d*.', '', regex=True)
            .str.split('_').str[0])
    lut = np.append(np.asarray(cats, dtype=object), None)
    return lut[cat.cat.codes.to_numpy()]


def is_ctrl(labels: np.ndarray) -> np.ndarray:
    keys = {k.lower() for k in CTRL_KEYS}
    return np.array([(str(x).lower() in keys) if x is not None else False
                     for x in labels])


def is_valid(labels: np.ndarray) -> np.ndarray:
    misc = {str(m).lower() for m in MISC_LABELS_KEYS}
    return np.array([(x is not None) and (str(x).lower() not in misc)
                     for x in labels])


def single_perturbation_mask(labels: np.ndarray) -> np.ndarray:
    """True where the label denotes a single perturbation (no separator)."""
    return np.array([
        (x is not None) and not any(sep in str(x) for sep in ('+', ',', ';', '|'))
        for x in labels])


# ---------------------------------------------------------------------------
# QC
# ---------------------------------------------------------------------------

def _outlier(v: np.ndarray, nmads: float) -> np.ndarray:
    """Mirror of src.preprocess.is_outlier (raw MAD, scipy default scale=1.0)."""
    from scipy.stats import median_abs_deviation
    med = np.median(v)
    mad = median_abs_deviation(v)
    return (v < med - nmads * mad) | (med + nmads * mad < v)


def qc_mask_from_metrics(metrics: dict, cancer: bool) -> tuple[np.ndarray, dict]:
    """Reproduce _compute_qc_mask from per-cell scalars alone.

    scanpy computes the outlier tests on log1p_total_counts and
    log1p_n_genes_by_counts, and on the raw pct_counts_in_top_N and pct_counts_mt.
    """
    mt_per = SETTINGS.MT_PERCENT_CANCER if cancer else SETTINGS.MT_PERCENT_NORMAL
    log_total = np.log1p(metrics['total_counts'])
    log_genes = np.log1p(metrics['n_genes_by_counts'].astype(np.float64))
    pct_top = metrics[f'pct_counts_in_top_{QC_PERCENT_TOP}_genes']
    pct_mt = metrics['pct_counts_mt']

    outlier = (_outlier(log_total, QC_NMADS)
               | _outlier(log_genes, QC_NMADS)
               | _outlier(pct_top, QC_NMADS))
    mt_outlier = _outlier(pct_mt, QC_MT_NMADS) | (pct_mt > mt_per)
    keep = (~outlier) & (~mt_outlier)

    thresholds = {
        'mt_per': int(mt_per),
        'nmads': QC_NMADS,
        'mt_nmads': QC_MT_NMADS,
        'percent_top': QC_PERCENT_TOP,
        'n_input': int(len(keep)),
        'n_keep': int(keep.sum()),
    }
    for nm, v, k in (('log1p_total_counts', log_total, QC_NMADS),
                     ('log1p_n_genes_by_counts', log_genes, QC_NMADS),
                     (f'pct_counts_in_top_{QC_PERCENT_TOP}_genes', pct_top, QC_NMADS),
                     ('pct_counts_mt', pct_mt, QC_MT_NMADS)):
        from scipy.stats import median_abs_deviation
        med, mad = float(np.median(v)), float(median_abs_deviation(v))
        thresholds[nm] = {'median': med, 'mad': mad,
                          'lo': med - k * mad, 'hi': med + k * mad}
    return keep, thresholds
