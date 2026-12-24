"""Base interface for data sources."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from torch.utils.data import Dataset

from ..cell_line_embeddings import CellLineEmbeddings


class DataSource(ABC):
    """
    Base class for a training data source.

    Each source loads its own raw data, reports which perturbation genes
    it covers, and creates train/val/test Dataset objects on demand.
    """

    @abstractmethod
    def perturbation_genes(self) -> set[str]:
        """Return all gene symbols used as perturbation targets in this source."""

    @abstractmethod
    def create_datasets(
        self,
        pert_gene_names: list[str],
        cl_embeddings: CellLineEmbeddings,
        split: dict[str, list[str]],
    ) -> dict[str, Dataset | dict[str, Dataset]]:
        """Create train/val/test datasets with the unified perturbation gene index.

        Args:
            pert_gene_names: Unified perturbation gene list (shared across all sources).
            cl_embeddings: Shared cell line embedding lookup.
            split: {"train": [cell_line_ids], "val": [...], "test": [...]}

        Returns:
            {"train": Dataset, "val": Dataset, "test": Dataset}
        """
