"""Inputs of gene KO-compound matching: split ground truth, model embeddings / predictions, DepMap rows."""
from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .core import SEED

_CELL = "cell_line"


def read_depmap_rows(csv: str | os.PathLike, row_ids: list[str]) -> pd.DataFrame:
    """Rows ``row_ids`` (ACH ids) of a DepMap wide csv (CCLE expression, CRISPRGeneEffect).

    Columns ``"SYMBOL (Entrez)"`` become ``SYMBOL`` (first duplicate kept); blank cells become NaN. The
    file is streamed and reading stops once every requested row has been found.
    """
    want = set(row_ids)
    rows: dict[str, np.ndarray] = {}
    with open(csv) as f:
        header = f.readline().rstrip("\n").split(",")
        if want:
            for line in f:
                mid = line[: line.find(",")]
                if mid in want:
                    rows[mid] = np.array([float(v) if v else np.nan for v in line.rstrip("\n").split(",")[1:]])
                    if len(rows) == len(want):
                        break
    df = pd.DataFrame.from_dict(rows, orient="index", columns=[c.split(" (")[0] for c in header[1:]])
    return df.loc[:, ~df.columns.duplicated()]


def rows_at(df: pd.DataFrame, cell: str, names: list[str]) -> np.ndarray:
    """float64 rows ``names`` of line ``cell`` from a (perturbation, cell_line)-indexed frame."""
    return df.xs(cell, level=_CELL).loc[names].to_numpy(np.float64)


def _names(df: pd.DataFrame, cell: str) -> list[str]:
    if cell not in set(df.index.get_level_values(_CELL)):
        return []
    return sorted(df.xs(cell, level=_CELL).index)


@dataclass
class Split:
    """Consensus ground truth of a split's held-out lines (``load_run_context`` of the split run)."""

    name: str
    run: str
    genes: list[str]
    gt_gene: pd.DataFrame
    gt_compound: pd.DataFrame
    test_cells: list[str]
    landmark_idx: np.ndarray

    def kos(self, cell: str) -> list[str]:
        """Sorted KO genes measured in ``cell``."""
        return _names(self.gt_gene, cell)

    def compounds(self, cell: str) -> list[str]:
        """Sorted compounds measured in ``cell``."""
        return _names(self.gt_compound, cell)


def load_split(run: str | os.PathLike, name: str) -> Split:
    """Ground truth of the split defined by ``run`` (a run dir with ``config.yaml`` / ``splits.json``)."""
    from crest.eval._paths import LANDMARK_FILE
    from crest.eval.systema.score_predictions import load_run_context

    ctx = load_run_context(str(run))
    genes = list(ctx["genes"])
    lm = {ln.strip() for ln in open(LANDMARK_FILE) if ln.strip()}
    return Split(name, str(run), genes, ctx["gt_gene"], ctx["gt_compound"], list(ctx["test_cell_lines"]),
                 np.array([i for i, g in enumerate(genes) if g in lm], dtype=int))


@dataclass
class Embeddings:
    """Run exports: ``Z`` = z(p, c) condition codes, ``ZS`` = W s (projected responses), ``W`` [d, G]."""

    Z: pd.DataFrame
    ZS: pd.DataFrame
    W: np.ndarray


def load_embeddings(run_dir: str | os.PathLike, split: Split) -> Embeddings:
    """``eval/{z_embeddings.pq, z_lfc_embeddings.pq, W.npy}`` of a run, checked against the split GT.

    Raises:
        ValueError: W does not match the gene axis, a GT row of a held-out line is missing, or
            ``||S W^T - ZS|| / ||ZS|| > 1e-3`` on the first 64 KO rows of a line (GT / export mismatch).
    """
    E = Path(run_dir) / "eval"
    Z, ZS, W = pd.read_parquet(E / "z_embeddings.pq"), pd.read_parquet(E / "z_lfc_embeddings.pq"), np.load(E / "W.npy")
    if W.ndim != 2 or W.shape[1] != len(split.genes):
        raise ValueError(f"W {W.shape} vs {len(split.genes)} genes")
    for cell in split.test_cells:
        kos, cps = split.kos(cell), split.compounds(cell)
        zi, zsi = set(_names(Z, cell)), set(_names(ZS, cell))
        for kind, names, have in (("KO", kos, zsi), ("compound", cps, zi & zsi)):
            if missing := sorted(set(names) - have):
                raise ValueError(f"{cell}: {len(missing)} GT {kind} rows missing from embeddings, e.g. {missing[:3]}")
        if kos:
            S = split.gt_gene.xs(cell, level=_CELL).loc[kos[:64]].to_numpy(np.float64)
            zs = rows_at(ZS, cell, kos[:64])
            if (rel := np.linalg.norm(S @ W.T - zs) / np.linalg.norm(zs)) > 1e-3:
                raise ValueError(f"{cell}: z_lfc != W @ gt (rel err {rel:.2e})")
    return Embeddings(Z, ZS, W)


def pcaknn_frame(baseline_dir: str | os.PathLike, split: Split) -> pd.DataFrame:
    """PCA-kNN compound predictions rebuilt from a ``crest.eval.baselines_knn`` ``input_knn`` output dir.

    Uses the stored test neighbours (``neighbors_test.npz``: top-100 same-modality TRAIN rows and their
    cosines) and the validation-selected compound readout ``meta.json["choice"]["compound"] = {k, tau}``;
    prediction = ``readout.predict`` over the split's TRAIN responses, i.e. the frame the baseline scored.
    """
    from crest.eval.baselines_knn.data import load_responses, read_splits
    from crest.eval.baselines_knn.readout import predict

    d = Path(baseline_dir)
    meta = json.loads((d / "meta.json").read_text())
    if hashlib.sha256((Path(split.run) / "splits.json").read_bytes()).hexdigest() != meta["splits_sha256"]:
        raise ValueError(f"{d}: splits.json differs from the split run's")
    if meta.get("atlas", {}).get("reused_fit") is not True:
        raise ValueError(f"{d}: separate atlas; stored neighbour indices do not index the TRAIN responses")
    ch = meta["choice"]["compound"]
    k, tau = int(ch["k"]), None if ch["tau"] in (None, "uniform") else float(ch["tau"])
    z = np.load(d / "neighbors_test.npz")
    if [str(g) for g in z["genes"]] != list(split.genes):
        raise ValueError(f"{d}: gene axis differs from the split's")
    tr = load_responses(split.run, split.genes, read_splits(split.run))["train"]
    if not np.array_equal(z["Ptr"], tr.P.astype(str)):
        raise ValueError(f"{d}: stored TRAIN perturbation labels differ from load_responses()['train']")
    idx = z["idx"].astype(np.int64)
    sel = np.flatnonzero(tr.M.astype(str)[idx[:, 0]] == "compound")
    pred = predict(idx[sel], z["cos"][sel].astype(np.float64), tr.S, k, tau)
    index = pd.MultiIndex.from_arrays([z["q_pert"][sel].astype(str), z["q_cell"][sel].astype(str)],
                                      names=["perturbation", _CELL])
    return pd.DataFrame(pred, index=index, columns=split.genes)


def load_prediction(kind: str, source: str | os.PathLike, split: Split) -> pd.DataFrame:
    """Predicted compound responses of the split's held-out lines, (perturbation, cell_line) x ``split.genes``.

    ``kind``: ``"run"`` (``source`` = run dir, ``eval/logfc_predictions.pq``; Latent Additive), ``"classical"``
    (npz of ``crest.baselines.classical``), ``"tabicl"`` (TabICL experiment root, direct mode, seed 42) or
    ``"pcaknn"`` (``input_knn`` output dir, :func:`pcaknn_frame`).

    Raises:
        ValueError: unknown kind, a gene is missing, or a GT compound row of a held-out line is missing
            or non-finite.
    """
    if kind == "run":
        frame = pd.read_parquet(Path(source) / "eval" / "logfc_predictions.pq")
    elif kind == "classical":
        from crest.baselines.classical.classical_baselines import load_pred_frame
        frame = load_pred_frame(str(source))[0]
    elif kind == "tabicl":
        from crest.baselines.tabicl.score_tabicl import combined_frame
        frame = combined_frame(str(source), "direct", SEED)
    elif kind == "pcaknn":
        frame = pcaknn_frame(source, split)
    else:
        raise ValueError(f"unknown prediction kind {kind!r}")
    frame.columns = [str(g) for g in frame.columns]
    if absent := [g for g in split.genes if g not in frame.columns]:
        raise ValueError(f"{kind}: {len(absent)} genes missing from predictions, e.g. {absent[:3]}")
    frame = frame[frame.index.isin(split.gt_compound.index)].reindex(columns=split.genes)
    for cell in split.test_cells:
        keys = pd.MultiIndex.from_arrays([split.compounds(cell), [cell] * len(split.compounds(cell))])
        if len(missing := keys[~keys.isin(frame.index)]):
            raise ValueError(f"{cell}: {len(missing)} GT compound rows missing from predictions, e.g. {list(missing[:3])}")
        if not np.all(np.isfinite(frame.loc[keys].to_numpy(np.float64))):
            raise ValueError(f"{cell}: non-finite predictions")
    return frame
