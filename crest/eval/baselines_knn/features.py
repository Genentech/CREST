"""Input features for the PCA-kNN baseline, mirroring the classical baselines' featurization.

Perturbation block: gene KO -> ``lincs_pca`` embedding (mean response over TRAIN cell lines, then
PCA; ``build_lincs_gene_embedding``); compound -> Morgan fingerprint reduced by a PCA fit on the
train rows. Context block: leakage-free CCLE PCA (512-d; the split's val+test lines held out).
Each block is z-scored on the train rows of its modality.
"""
from __future__ import annotations

from typing import Callable

import numpy as np

from crest.baselines.classical.classical_baselines import zfit

Lookup = Callable[[str], "np.ndarray | None"]


def _l2(X: np.ndarray) -> np.ndarray:
    return X / np.clip(np.linalg.norm(X, axis=1, keepdims=True), 1e-12, None)


def compose_blocks(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """[l2(A) ; l2(B)] / sqrt(2): cosine of composed rows = mean of the two block cosines."""
    return np.hstack([_l2(A), _l2(B)]) / np.sqrt(2.0)


def pad_to_width(X: np.ndarray, width: int) -> np.ndarray:
    assert width >= X.shape[1], f"pad width {width} < current width {X.shape[1]}"
    out = np.zeros((X.shape[0], width), X.dtype)
    out[:, :X.shape[1]] = X
    return out


class Featurizer:
    """Lookup-based (perturbation block, context block) features, z-scored with train statistics."""

    def __init__(self, pert_lookup: Lookup, ctx_lookup: Lookup, pert_transform=None):
        self.pert_lookup, self.ctx_lookup, self.pert_transform = pert_lookup, ctx_lookup, pert_transform

    def _raw(self, perts, cells):
        pv = [self.pert_lookup(str(p)) for p in perts]
        cv = [self.ctx_lookup(str(c)) for c in cells]
        ok = np.array([a is not None and b is not None for a, b in zip(pv, cv)], dtype=bool)
        if not ok.any():
            return None, None, ok
        keep = np.where(ok)[0]
        Xp = np.stack([pv[i] for i in keep]).astype(np.float64)
        Xc = np.stack([cv[i] for i in keep]).astype(np.float64)
        if self.pert_transform is not None:
            Xp = self.pert_transform(Xp)
        return Xp, Xc, ok

    def fit(self, perts, cells) -> "Featurizer":
        Xp, Xc, _ = self._raw(perts, cells)
        if Xp is None:
            raise ValueError(f"Featurizer.fit: no usable rows among {len(perts)} (every row lacks a "
                             "perturbation feature or a context vector)")
        self.p_mu, self.p_sd = zfit(Xp)
        self.c_mu, self.c_sd = zfit(Xc)
        return self

    def transform(self, perts, cells):
        """``(Xp [n_ok, dp], Xc [n_ok, dc], ok [n] bool)``; rows with a missing lookup are dropped."""
        Xp, Xc, ok = self._raw(perts, cells)
        if Xp is None:
            return np.zeros((0, len(self.p_mu))), np.zeros((0, len(self.c_mu))), ok
        return (Xp - self.p_mu) / self.p_sd, (Xc - self.c_mu) / self.c_sd, ok


def build_featurizers(run: str, train, splits: dict, *, pert_pca: int = 256) -> dict[str, Featurizer]:
    """``{"gene": Featurizer, "compound": Featurizer}`` fit on the split's train rows."""
    import pandas as pd
    from sklearn.decomposition import PCA

    from crest.baselines.classical.classical_baselines import MORGAN, build_lincs_gene_embedding
    from crest.data.cell_line_embeddings import CellLineEmbeddings
    from crest.eval.systema.evaluate import _load_experiment_config

    cfg = _load_experiment_config(run)
    holdout = set()
    for k in ("perturbseq_val_cell_lines", "perturbseq_test_cell_lines",
              "compound_val_cell_lines", "compound_test_cell_lines"):
        holdout.update(splits.get(k, []) or [])
    emb = CellLineEmbeddings(cfg.data.get("ccle_expression_path"), pca_components=512,
                             standardize=bool(cfg.data.get("ccle_standardize", False)),
                             holdout_cell_lines=sorted(holdout))
    have = set(emb.cell_lines)

    def ctx(c):
        return emb.get(c) if c in have else None

    out = {}
    gm = train.M == "gene"
    if gm.any():
        lincs_emb, _ = build_lincs_gene_embedding(train.S, train.P, train.M, pert_pca)
        out["gene"] = Featurizer(lincs_emb.get, ctx).fit(train.P[gm], train.C[gm])
    cm = train.M == "compound"
    if cm.any():
        morgan = pd.read_parquet(MORGAN)
        mset = set(morgan.index.astype(str))

        def fp(p):
            return morgan.loc[p].to_numpy(np.float64) if p in mset else None

        have_fp = [fp(str(p)) for p in train.P[cm] if str(p) in mset]
        if not have_fp:
            raise ValueError(f"none of the {int(cm.sum())} train compound rows has a Morgan fingerprint")
        tr_fp = np.stack(have_fp)
        pca = PCA(n_components=min(pert_pca, tr_fp.shape[1], len(tr_fp) - 1), random_state=0).fit(tr_fp)
        out["compound"] = Featurizer(fp, ctx, pert_transform=pca.transform).fit(train.P[cm], train.C[cm])
    return out
