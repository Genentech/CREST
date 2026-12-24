"""Shared cell line embedding lookup: the shipped CCLE-PCA context, or one fitted from a CCLE file."""

from __future__ import annotations

import hashlib
import logging
import os
import warnings
from functools import lru_cache

import numpy as np

from .ccle_loader import CCLELoader
from .cell_line_context import PAPER_CCLE_SHA256, load_shipped

log = logging.getLogger(__name__)


@lru_cache(maxsize=None)
def _sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(1 << 23):
            h.update(block)
    return h.hexdigest()


class CellLineEmbeddings:
    """
    Shared cell line embedding object. All datasets hold a reference to
    the same instance and call .get(cell_line_id) in __getitem__.

    Two sources, the same vectors for the cell lines both have:

    * ``"shipped"``: the data release's PCA embeddings for the paper's cell lines, for the PCA
      settings the paper's runs use (``$CREST_SHARED_DATA/cell_line_context``;
      :mod:`crest.data.cell_line_context`).
    * ``"raw"``: fit :class:`CCLELoader` on the CCLE expression file at ``ccle_path`` (every CCLE
      line, any setting). Matches the shipped context only on the DepMap release the paper used;
      another release gives other embeddings, so trained models and paper numbers will differ.

    ``source="auto"`` (the default) reads ``ccle_path`` if that file exists, else the shipped
    context.
    """

    def __init__(self, ccle_path: str | None = None, pca_components: int = 512,
                 standardize: bool = False, holdout_cell_lines: list[str] | None = None,
                 source: str = "auto"):
        if source == "auto":
            source = "raw" if ccle_path and os.path.isfile(str(ccle_path)) else "shipped"
        self.source = source
        if source == "raw":
            if _sha256(str(ccle_path)) != PAPER_CCLE_SHA256:
                warnings.warn(
                    f"cell-line context fitted from {ccle_path}, which is not the CCLE matrix the "
                    "paper used (DepMap 24Q4): embeddings, trained models and scores will differ "
                    "from the paper's", stacklevel=2)
            loader = CCLELoader(ccle_path, pca_components=pca_components, standardize=standardize,
                                holdout_cell_lines=holdout_cell_lines).fit()
            self._cell_lines = loader.cell_lines
            self._embeddings: dict[str, np.ndarray] = {
                cl: loader.transform([cl])[0] for cl in self._cell_lines}
            self._dim = loader.output_dim
        elif source == "shipped":
            ids, emb = load_shipped(pca_components, standardize, holdout_cell_lines or [])
            self._cell_lines = ids
            self._embeddings = {cl: emb[i].copy() for i, cl in enumerate(ids)}
            self._dim = emb.shape[1]
            log.info("cell-line context: shipped CCLE-PCA embeddings for %d cell lines", len(ids))
        else:
            raise ValueError(f"source must be 'auto', 'raw' or 'shipped', not {source!r}")

    def get(self, cell_line_id: str) -> np.ndarray:
        """Return embedding for a cell line. Unknown cell lines get zeros."""
        return self._embeddings.get(
            cell_line_id, np.zeros(self.dim, dtype=np.float32)
        )

    @property
    def dim(self) -> int:
        return self._dim

    @property
    def cell_lines(self) -> list[str]:
        return list(self._cell_lines)

    @property
    def as_dict(self) -> dict[str, np.ndarray]:
        """Dict view for backward compatibility with existing dataset constructors."""
        return self._embeddings
