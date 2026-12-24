# Vendored from ExPert-data (github.com/GoyalLab/ExPert-data, MIT; see LICENSE and README.md in this directory).
# Source file: src/statics.py. Function bodies are verbatim; only imports were trimmed.
from typing import NamedTuple


class _SETTINGS(NamedTuple):
    MT_PERCENT_CANCER: int = 20
    MT_PERCENT_NORMAL: int = 12

def _perturbation_cols():
    return [
        'perturbation',
        'gene',
        'perturbed_gene_name',
        'perturbation_1',
        'target',
        'gene_target',
        'guides_collapsed_by_gene'
    ]

def _ctrl_keys():
    return [
        'control',
        'non-targeting',
        'nt',
        'ntc',
        # Non-targeting / safe-harbor guide nomenclature (e.g. Wong2026 when its
        # genetic perturbation label is taken from `gene_target`).  Matched after
        # label cleaning, which splits on '_': SAFE_TARGET -> 'safe',
        # NO-TARGET -> 'no-target'.
        'safe',
        'safe-target',
        'no-target',
        'non_targeting'
    ]

def _misc_labels_keys():
    return ['unknown', 'Non', 'NA']


SETTINGS = _SETTINGS()
P_COLS = _perturbation_cols()
CTRL_KEYS = _ctrl_keys()
MISC_LABELS_KEYS = _misc_labels_keys()
