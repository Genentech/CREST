"""Load and preprocess CCLE baseline expression for cell line context."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA


class CCLELoader:
    """
    Loads CCLE baseline RNA-seq expression and optionally reduces dimensionality.

    Args:
        expression_path: Path to CSV (cell lines x genes), e.g. CCLE_expression.csv.
        pca_components: If set, reduce to this many PCA components. None = raw.
        standardize: Z-score each gene across (fit) cell lines before PCA. No shipped CREST run
            sets it (``data.ccle_standardize: false``); the baselines read the same setting from the run config.
        holdout_cell_lines: Cell lines excluded from the scaler/PCA fit (still transformed).
    """

    def __init__(
        self,
        expression_path: str,
        pca_components: int | None = None,
        standardize: bool = False,
        holdout_cell_lines: list[str] | None = None,
    ):
        self.expression_path = expression_path
        self.pca_components = pca_components
        self.standardize = standardize
        # Cell lines (ACH ids) whose expression must NOT influence the StandardScaler / PCA fit
        # (the val/test split) — they are still transformed, just excluded from fitting. Leakage-free.
        self.holdout_cell_lines = set(holdout_cell_lines or [])

        self._df: pd.DataFrame | None = None  # cell lines x features (after reduction)
        self._pca: PCA | None = None
        self._scaler = None               # StandardScaler when standardize (kept for the exported projection)
        self.feature_names: list[str] = []
        self.n_fit = 0
        self._output_dim: int | None = None

    def fit(self) -> "CCLELoader":
        """Load data, fit the optional scaler/PCA on training cell lines."""
        # Parquet supported (far faster/smaller than CSV for large matrices).
        # Both formats: rows = cell lines (ACH ids), columns = features.
        if str(self.expression_path).endswith(".parquet"):
            raw = pd.read_parquet(self.expression_path)
        else:
            raw = pd.read_csv(self.expression_path, index_col=0)

        # Rows used to FIT the scaler/PCA: exclude held-out (val/test) cell lines to avoid leakage.
        # All rows are still transformed below (held-out lines get embeddings, just don't shape the fit).
        fit_mask = np.array([cl not in self.holdout_cell_lines for cl in raw.index])
        if not fit_mask.any():           # safety: nothing to fit on -> fall back to all rows
            fit_mask = np.ones(len(raw), dtype=bool)

        values = raw.values
        self.feature_names = [str(c) for c in raw.columns]
        self.n_fit = int(fit_mask.sum())
        # Optional per-gene standardization (z-score each gene across cell lines) BEFORE PCA, so
        # high-variance genes don't dominate the principal components. PCA only centers, not scales.
        if self.standardize:
            from sklearn.preprocessing import StandardScaler
            scaler = StandardScaler().fit(values[fit_mask])      # fit on train-only
            values = scaler.transform(values)                    # transform all
            self._scaler = scaler

        if self.pca_components is not None and self.pca_components < values.shape[1]:
            self._pca = PCA(n_components=self.pca_components, random_state=42)
            self._pca.fit(values[fit_mask])                      # fit on train-only
            reduced = self._pca.transform(values)                # transform all
            self._df = pd.DataFrame(reduced, index=raw.index)
        else:
            self._df = pd.DataFrame(values, index=raw.index, columns=raw.columns)

        self._output_dim = self._df.shape[1]
        return self

    def transform(self, cell_lines: list[str]) -> np.ndarray:
        """
        Return feature matrix for the requested cell lines.

        Unknown cell lines receive a zero vector with a warning.
        """
        assert self._df is not None, "Call fit() first."
        rows = []
        for cl in cell_lines:
            if cl in self._df.index:
                rows.append(self._df.loc[cl].values)
            else:
                rows.append(np.zeros(self._output_dim, dtype=np.float32))
        return np.stack(rows, axis=0).astype(np.float32)

    @property
    def output_dim(self) -> int:
        assert self._output_dim is not None, "Call fit() first."
        return self._output_dim

    @property
    def cell_lines(self) -> list[str]:
        assert self._df is not None, "Call fit() first."
        return list(self._df.index)
