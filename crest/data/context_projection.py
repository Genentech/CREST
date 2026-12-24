"""Context projections: embed a cell line or dataset the models never saw, with the training-time PCA.

A trained run conditions on a low-dimensional context vector. The models archive stores the projection that made
those vectors next to each checkpoint, so a new sample can be embedded the same way:

* LINCS runs (``models/lincs/<run>/ccle_pca.npz``): the run's CCLE-PCA (fitted on every CCLE line except the run's
  held-out lines). Input: one row per cell line of DepMap ``OmicsExpressionProteinCodingGenesTPMLogp1BatchCorrected``
  values, columns as in that file (``"TP53 (7157)"``). Use with :meth:`crest.api.CREST.add_cell_line`.
* Perturb-seq folds (``models/expert_fig2a/fold_<N>/context_pca.npz``): the fold's PCA of control pseudobulks.
  Input: the summed raw UMI counts of a dataset's control cells over all measured genes (gene symbols); the
  projection applies log2(CPM + 1) itself, as :func:`crest.eval.expert_bench.fold.pca_control_contexts` did.

The arithmetic is the training code's (float64, then float32), so projecting a training cell line or dataset
reproduces its shipped context vector (bitwise where the matrix products round as they did at training time;
otherwise to ~1e-7). A sample from another source or pipeline (for example expression that is not
DepMap's batch-corrected TPM, or a different count matrix) lands in the same space only approximately.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

#: ``input`` values: what :meth:`ContextProjection.project` expects
CCLE_TPM_LOGP1 = "ccle_tpm_logp1"
CONTROL_SUM_COUNTS = "control_sum_counts"


@dataclass
class ContextProjection:
    """A fitted context projection: optional per-feature z-score, then centred PCA.

    ``context = ((x - scaler_mean) / scaler_scale - mean) @ components.T`` (the z-score only when stored).
    """

    features: list[str]
    mean: np.ndarray                    # [F] float64, PCA centring
    components: np.ndarray              # [d, F] float64
    input: str                          # CCLE_TPM_LOGP1 or CONTROL_SUM_COUNTS
    scaler_mean: np.ndarray | None = None
    scaler_scale: np.ndarray | None = None
    info: dict | None = None            # provenance (source, n_fit, holdout, explained variance)

    @property
    def dim(self) -> int:
        return int(self.components.shape[0])

    # ------------------------------------------------------------------ I/O
    def save(self, path: str | os.PathLike) -> None:
        arrays = {"features": np.array(self.features), "mean": self.mean, "components": self.components,
                  "input": np.array(self.input)}
        if self.scaler_mean is not None:
            arrays["scaler_mean"], arrays["scaler_scale"] = self.scaler_mean, self.scaler_scale
        for k, v in (self.info or {}).items():
            arrays[f"info_{k}"] = np.asarray(v)
        np.savez(path, **arrays)

    @classmethod
    def load(cls, path: str | os.PathLike) -> "ContextProjection":
        z = np.load(path, allow_pickle=False)
        info = {k[len("info_"):]: (z[k].item() if z[k].ndim == 0 else z[k].tolist())
                for k in z.files if k.startswith("info_")}
        return cls(features=[str(f) for f in z["features"]], mean=z["mean"], components=z["components"],
                   input=str(z["input"]), scaler_mean=z["scaler_mean"] if "scaler_mean" in z.files else None,
                   scaler_scale=z["scaler_scale"] if "scaler_scale" in z.files else None, info=info)

    # ------------------------------------------------------------------ projection
    def _matrix(self, X: pd.DataFrame | pd.Series, missing: str) -> np.ndarray:
        if isinstance(X, pd.Series):
            X = X.to_frame().T
        if not isinstance(X, pd.DataFrame):
            raise TypeError("give a pandas DataFrame (rows = samples, columns = features) or a Series (one sample)")
        if self.input == CONTROL_SUM_COUNTS:
            # per sample: duplicate symbols summed, CPM over ALL given genes, then log2(CPM + 1)
            X = X.T.groupby(level=0).sum().T.astype(np.float64)
            X = np.log2(X.div(X.sum(axis=1), axis=0) * 1e6 + 1.0)
        absent = [f for f in self.features if f not in X.columns]
        if absent:
            msg = (f"{len(absent)} of {len(self.features)} projection features are missing from the input "
                   f"(e.g. {', '.join(absent[:5])})")
            if missing == "error":
                raise ValueError(msg + "; pass missing='mean' to fill them with the training mean "
                                       "(they then do not move the context)")
            if missing != "mean":
                raise ValueError("missing must be 'error' or 'mean'")
            import warnings
            warnings.warn(msg + "; filled with the training mean", stacklevel=3)
        fill = self.scaler_mean if self.scaler_mean is not None else self.mean
        M = X.reindex(columns=self.features).to_numpy(dtype=np.float64)
        if absent:
            idx = np.isnan(M)
            M[idx] = np.broadcast_to(fill, M.shape)[idx]
        if np.isnan(M).any():
            raise ValueError("input has NaN values in projection features")
        return M

    def project(self, X: pd.DataFrame | pd.Series, missing: str = "error") -> np.ndarray:
        """``[n, dim]`` float32 context vectors, one per row of ``X`` (or ``[1, dim]`` for a Series)."""
        M = self._matrix(X, missing)
        if self.scaler_mean is not None:
            M = (M - self.scaler_mean) / self.scaler_scale
        return ((M - self.mean) @ self.components.T).astype(np.float32)


def from_ccle_loader(loader, source: str = "", source_sha256: str = "") -> ContextProjection:
    """The projection of a fitted :class:`crest.data.ccle_loader.CCLELoader` (``pca_components`` set)."""
    pca, sc = loader._pca, loader._scaler
    if pca is None:
        raise ValueError("the loader has no PCA (pca_components unset or >= the number of genes)")
    if getattr(pca, "whiten", False):
        raise ValueError("whitened PCA is not supported")
    return ContextProjection(
        features=[str(c) for c in loader.feature_names], mean=np.asarray(pca.mean_, np.float64),
        components=np.asarray(pca.components_, np.float64), input=CCLE_TPM_LOGP1,
        scaler_mean=None if sc is None else np.asarray(sc.mean_, np.float64),
        scaler_scale=None if sc is None else np.asarray(sc.scale_, np.float64),
        info={"source": source, "source_sha256": source_sha256, "n_fit": int(loader.n_fit),
              "holdout_cell_lines": sorted(loader.holdout_cell_lines),
              "explained_variance_ratio": np.asarray(pca.explained_variance_ratio_, np.float64)})


def load_run_projection(run_dir: str | os.PathLike, name: str = "ccle_pca.npz") -> ContextProjection:
    """The projection stored next to a run's checkpoint; FileNotFoundError with guidance if absent."""
    p = Path(run_dir) / name
    if not p.exists():
        raise FileNotFoundError(
            f"no {name} in {run_dir}: the crest-models archive (0.4.0+) stores it next to each checkpoint; "
            "for your own runs, write it with python -m crest.data_prep.export_context_projection")
    return ContextProjection.load(p)
