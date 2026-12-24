"""Configuration for systema-eval."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass
class SystemaEvalConfig:
    """Config for the systema PearsonΔ metric.

    Attributes:
        top_k_de: k for the top-k DE variants of the PearsonΔ metric.

    The upstream config also switched centroid accuracy and phenotype ROC-AUC on and off, and
    named the AnnData ``obs`` column / control label for building centroids from cells. crest
    disabled both metrics at every call site and passes centroids directly, so those fields were
    removed with the code they configured (see ``evaluation/README.md``).
    """

    top_k_de: int = 20
