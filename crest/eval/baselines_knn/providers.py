"""One function per method id -> :class:`Embeddings` (validation queries, test queries, atlas keys).

The kNN providers retrieve from ``inp.atlas_split()``: the split's training responses
(``data.Split`` "train") unless an atlas override is given. A provider
may drop atlas rows it cannot represent (``atlas_rows``) and queries it cannot embed (``*_ok``);
counts go into ``meta`` / the runner's coverage block, never hidden.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from crest.eval.baselines_knn import data as D
from crest.eval.baselines_knn.embed import embed_conditions, load_encoder
from crest.eval.baselines_knn.features import build_featurizers, compose_blocks, pad_to_width

#: The atlas readouts of the trained backbones (``tab:systema_main``, ``tab:knn_readouts``).
READOUT_METHODS = ("code_resp", "expr_resp")
#: PCA-kNN (kNN over the [perturbation PCA ; cell-line context PCA] input representation).
PCA_KNN_METHODS = ("input_knn",)
DECODE_ATOL = 1e-3
ENCODER_RTOL = 1e-3
MIN_FINITE = 0.99


@dataclass
class Inputs:
    run: str
    splits: dict
    genes: list[str]
    resp: dict                      # {"train"/"val"/"test": data.Split}
    val_index: pd.MultiIndex
    val_mods: np.ndarray
    test_index: pd.MultiIndex
    test_mods: np.ndarray
    device: str = "cpu"
    seed: int = 42
    atlas: "D.Split | None" = None   # rows the kNN readout retrieves from; None = resp["train"]

    def atlas_split(self):
        """The atlas: ``atlas`` if set, else the fit split ``resp["train"]`` (default)."""
        return self.resp["train"] if self.atlas is None else self.atlas


@dataclass
class Embeddings:
    q_val: np.ndarray
    q_test: np.ndarray
    keys: np.ndarray
    atlas_rows: np.ndarray                      # indices into the atlas split (inp.atlas_split())
    q_val_ok: np.ndarray
    q_test_ok: np.ndarray
    key_groups: np.ndarray | None = None        # set => neighbours restricted to the query's modality
    meta: dict = field(default_factory=dict)


def check_decode(z: np.ndarray, W: np.ndarray, decoded: np.ndarray) -> None:
    """Guard: the run's exported decode must equal ``z @ W`` (val and test queries use one map).

    Also requires >= 99% of the rows of ``z`` and of ``decoded`` to be finite: an index miss on
    reindexing yields all-NaN rows, which ``nanmax`` alone would silently skip.
    """
    for name, X in (("z", z), ("decode", decoded)):
        frac = float(np.isfinite(X).all(axis=1).mean()) if len(X) else 0.0
        if frac < MIN_FINITE:
            raise ValueError(f"only {frac:.1%} of the {name} rows are finite (< {MIN_FINITE:.0%}): "
                             "index mismatch between the run's exports and the test queries?")
    err = float(np.nanmax(np.abs(z.astype(np.float64) @ W.astype(np.float64) - decoded)))
    if err > DECODE_ATOL:
        raise ValueError(f"exported decode differs from z @ W by {err:.3g} (> {DECODE_ATOL})")


def check_encoder(enc, inp: Inputs, z_test: np.ndarray, W: np.ndarray, n: int = 256,
                  seed: int = 42) -> dict:
    """Guard: the ``crest.api`` encoder (validation queries) matches the run's exports (test queries).

    Re-embeds a seeded sample of up to ``n`` test conditions with ``enc`` and compares them with the
    exported ``z_test`` rows, and compares ``enc.W`` (``[d, G]`` in ``enc.genes`` order, reordered to
    ``inp.genes``) with the exported ``W``. Both relative errors (``max|diff| / max|export|``) must be
    <= 1e-3. Returns ``{"z_rel_err", "w_rel_err", "n_checked"}``.
    """
    pos = {str(g): i for i, g in enumerate(enc.genes)}
    missing = [g for g in inp.genes if g not in pos]
    if missing:
        raise ValueError(f"{len(missing)} output genes are not in the encoder's gene axis, e.g. {missing[:3]}")
    W_api = np.asarray(enc.W, np.float64)[:, [pos[g] for g in inp.genes]]
    W = np.asarray(W, np.float64)
    if W_api.shape != W.shape:
        raise ValueError(f"encoder W has shape {W_api.shape}, exported W has {W.shape}")
    w_err = float(np.abs(W_api - W).max() / max(np.abs(W).max(), 1e-12))

    z_test = np.asarray(z_test, np.float64)
    cand = np.where(np.isfinite(z_test).all(axis=1))[0]
    if not len(cand):
        raise ValueError("no finite exported test embeddings to check the encoder against")
    rng = np.random.default_rng(seed)
    pick = np.sort(rng.choice(cand, size=min(int(n), len(cand)), replace=False))
    P = inp.test_index.get_level_values(0).to_numpy()[pick]
    C = inp.test_index.get_level_values(1).to_numpy()[pick]
    Z_api, ok = embed_conditions(enc, P, C, np.asarray(inp.test_mods)[pick])
    if not ok.any():
        raise ValueError("the encoder cannot embed any of the sampled test conditions")
    Ze = z_test[pick][ok]
    z_err = float(np.abs(Z_api[ok].astype(np.float64) - Ze).max() / max(np.abs(Ze).max(), 1e-12))
    out = {"z_rel_err": z_err, "w_rel_err": w_err, "n_checked": int(ok.sum())}
    if z_err > ENCODER_RTOL:
        raise ValueError(f"api z differs from the exported z_embeddings by {z_err:.3g} (relative, > {ENCODER_RTOL})")
    if w_err > ENCODER_RTOL:
        raise ValueError(f"api W differs from the exported W.npy by {w_err:.3g} (relative, > {ENCODER_RTOL})")
    return out


def _test_z(inp: Inputs) -> np.ndarray:
    z = pd.read_parquet(os.path.join(inp.run, "eval", "z_embeddings.pq"))
    return z.reindex(inp.test_index).to_numpy(np.float64)


def _val_z(inp: Inputs, enc) -> tuple[np.ndarray, np.ndarray]:
    P = inp.val_index.get_level_values(0).to_numpy(); C = inp.val_index.get_level_values(1).to_numpy()
    return embed_conditions(enc, P, C, inp.val_mods)


def _W(inp: Inputs) -> np.ndarray:
    return np.load(os.path.join(inp.run, "eval", "W.npy")).astype(np.float64)   # [d, G]


def code_resp(inp: Inputs) -> Embeddings:
    W, tr = _W(inp), inp.atlas_split()
    enc = load_encoder(inp.run, inp.device)
    zv, okv = _val_z(inp, enc)
    zt = _test_z(inp)
    chk = check_encoder(enc, inp, zt, W, seed=inp.seed)
    return Embeddings(zv, zt, tr.S.astype(np.float64) @ W.T, np.arange(len(tr.P)), okv,
                      ~np.isnan(zt).any(1), meta={"keys": "S_train @ W.T", "query": "z", "encoder_check": chk})


def expr_resp(inp: Inputs) -> Embeddings:
    W, tr = _W(inp), inp.atlas_split()
    enc = load_encoder(inp.run, inp.device)
    zv, okv = _val_z(inp, enc)
    zt = _test_z(inp)
    chk = check_encoder(enc, inp, zt, W, seed=inp.seed)
    dec = pd.read_parquet(os.path.join(inp.run, "eval", "logfc_predictions.pq"))
    dec = dec.reindex(inp.test_index)[inp.genes].to_numpy(np.float64)
    check_decode(zt, W, dec)
    return Embeddings(np.nan_to_num(zv) @ W, dec, tr.S, np.arange(len(tr.P)), okv,
                      ~np.isnan(dec).any(1), meta={"keys": "S_train", "query": "W^T z", "encoder_check": chk})


def stack_groups(blocks: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    width = max(b.shape[1] for b in blocks.values())
    K = np.vstack([pad_to_width(b, width) for b in blocks.values()])
    groups = np.concatenate([[g] * len(b) for g, b in blocks.items()])
    return K, groups


def _per_modality(inp: Inputs):
    """Yield (mod, train rows, (Xp, Xc) train, (val rows, Xp, Xc), (test rows, Xp, Xc))."""
    tr = inp.resp["train"]
    fzs = build_featurizers(inp.run, tr, inp.splits)
    vP, vC = inp.val_index.get_level_values(0).to_numpy(), inp.val_index.get_level_values(1).to_numpy()
    tP, tC = inp.test_index.get_level_values(0).to_numpy(), inp.test_index.get_level_values(1).to_numpy()
    for mod, fz in fzs.items():
        trm = np.where(tr.M == mod)[0]
        Xp, Xc, ok = fz.transform(tr.P[trm], tr.C[trm])
        vm = np.where(inp.val_mods == mod)[0]; tm = np.where(inp.test_mods == mod)[0]
        vXp, vXc, vok = fz.transform(vP[vm], vC[vm])
        tXp, tXc, tok = fz.transform(tP[tm], tC[tm])
        yield mod, trm[ok], (Xp, Xc), (vm[vok], vXp, vXc), (tm[tok], tXp, tXc)


def _atlas_blocks(inp: Inputs) -> dict:
    """Per modality, (atlas rows with features, composed key block) for a separate atlas (``inp.atlas``).

    The featurizers are fit on the FIT split only (``resp["train"]``: perturbation PCA, compound fingerprint PCA,
    z-scoring); the atlas rows are featurized with them. Rows whose perturbation / context has no feature under the
    fit-split featurizers are left out of the atlas (reported by ``coverage_report`` as atlas coverage).
    """
    tr, at = inp.resp["train"], inp.atlas_split()
    out = {}
    for mod, fz in build_featurizers(inp.run, tr, inp.splits).items():
        am = np.where(at.M == mod)[0]
        Xp, Xc, ok = fz.transform(at.P[am], at.C[am])
        out[mod] = (am[ok], compose_blocks(Xp, Xc))
    return out


def input_knn(inp: Inputs) -> Embeddings:
    """PCA-kNN: [perturbation PCA ; CCLE PCA] of the query vs the same features of the atlas rows, same modality.

    Default atlas (``inp.atlas is None``): keys = the fit split's rows, exactly as before. With ``--atlas-from``
    (fixed-atlas scaling): features are still fit on the fit split, keys are the separate atlas's rows.
    """
    blocks, rows_by, qv_parts, qt_parts = {}, {}, {}, {}
    sep = _atlas_blocks(inp) if inp.atlas is not None else None
    for mod, rows, (Xp, Xc), (vr, vXp, vXc), (tr_, tXp, tXc) in _per_modality(inp):
        if sep is None:
            blocks[mod], rows_by[mod] = compose_blocks(Xp, Xc), rows
        elif mod in sep:
            rows_by[mod], blocks[mod] = sep[mod]
        qv_parts[mod] = (vr, compose_blocks(vXp, vXc) if len(vr) else None)
        qt_parts[mod] = (tr_, compose_blocks(tXp, tXc) if len(tr_) else None)
    keys, groups = stack_groups(blocks)
    width = keys.shape[1]
    q_val = np.zeros((len(inp.val_index), width)); q_test = np.zeros((len(inp.test_index), width))
    okv = np.zeros(len(q_val), bool); okt = np.zeros(len(q_test), bool)
    for parts, Q, ok in ((qv_parts, q_val, okv), (qt_parts, q_test, okt)):
        for r, X in parts.values():
            if X is not None:
                Q[r], ok[r] = pad_to_width(X, width), True
    atlas_rows = np.concatenate([rows_by[m] for m in blocks])
    return Embeddings(q_val, q_test, keys, atlas_rows, okv, okt, key_groups=groups,
                      meta={"keys": "[l2 pert ; l2 CCLE]/sqrt2", "restricted_to_modality": True,
                            "atlas": "fit split" if sep is None else "separate (--atlas-from); features fit on the fit split"})


PROVIDERS = {"code_resp": code_resp, "expr_resp": expr_resp, "input_knn": input_knn}
