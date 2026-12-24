"""The readout embedding behind the MoA-coherence analysis (fig:moa_coherent_umap, tab:interpretability (b)).

``report.ipynb`` and :mod:`crest.embedding_geometry.coherence` call :func:`compute_embedding`, so the formula is
written down once.

``X = (R @ W.T)``, L2-normalised per row. ``R`` is the stacked raw LINCS response matrix of the run set's
test lines; ``W`` is the tied, orthonormal response projector (``W @ W.T == I_128``, checked here to
< 1e-5) saved by training as ``<run>/eval/W.npy``. ``seed=None`` -- the RawResponse control -- skips the
projection and normalises ``R`` itself.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np

from crest.embedding_geometry import paths

#: Named sets of (family, seed) -> run directory holding ``eval/W.npy`` (under ``$CREST_EXP_ROOT``).
#: ``cv5_s1`` = the first cross-validation split (test lines A375 / A549 / MCF7), three seeds: the run set of
#: the MoA UMAP figure. Select with ``$CREST_EG_RUN_SET`` (default ``cv5_s1``).
RUN_SETS: dict[str, dict[tuple[str, int], str]] = {
    "cv5_s1": {
        (fam, seed): f"cv5_s1_{recipe}_s{seed}"
        for fam, recipe in (("CREST", "final"), ("MSE", "mse"), ("WMSE", "wmse"))
        for seed in (85, 86, 87)
    },
}

#: The revision's five cross-validation splits with one seed (85): run sets ``cv5_s{k}_s85``, one per split,
#: each {CREST, MSE, wMSE} x seed 85 (the CV5 runs ``cv5_s{k}_{final,mse,wmse}_s85``). Each split has its own three
#: test lines (crest/configs/splits/cv5_s{k}.yaml, ``perturbseq_test_cell_lines``), so report.ipynb takes its
#: TEST_FILES / CELL_LINES from :data:`SPLIT_TEST_LINES` for these sets (cv5_s1 uses the notebook defaults).
#: Run one report.ipynb per split and aggregate over splits downstream (mean +- SD over splits).
CV5_SPLITS: tuple[int, ...] = (1, 2, 3, 4, 5)
CV5_S85: tuple[str, ...] = tuple(f"cv5_s{k}_s85" for k in CV5_SPLITS)
SPLIT_TEST_LINES: dict[str, tuple[str, ...]] = {
    "cv5_s1_s85": ("A375", "A549", "MCF7"),
    "cv5_s2_s85": ("A549", "MCF7", "HT29"),
    "cv5_s3_s85": ("MCF7", "HT29", "PC3"),
    "cv5_s4_s85": ("HT29", "PC3", "A375"),
    "cv5_s5_s85": ("PC3", "A375", "A549"),
}
#: Cell line -> (DepMap id, label, colour) for every line held out in some split.
CELL_LINE_INFO: dict[str, tuple[str, str, str]] = {
    "A375": ("ACH-000219", "A375 (melanoma)", "#E7298A"),
    "A549": ("ACH-000681", "A549 (lung)", "#1B9E77"),
    "MCF7": ("ACH-000019", "MCF7 (breast)", "#7570B3"),
    "HT29": ("ACH-000552", "HT29 (colon)", "#E6AB02"),
    "PC3": ("ACH-000090", "PC3 (prostate)", "#66A61E"),
}
for _k in CV5_SPLITS:
    RUN_SETS[f"cv5_s{_k}_s85"] = {
        (fam, 85): f"cv5_s{_k}_{recipe}_s85"
        for fam, recipe in (("CREST", "final"), ("MSE", "mse"), ("WMSE", "wmse"))
    }
del _k


def test_lines(run_set: str) -> tuple[str, ...]:
    """The three held-out test lines of ``run_set`` (``cv5_s1`` = split 1's, as ``cv5_s1_s85``)."""
    return SPLIT_TEST_LINES["cv5_s1_s85" if run_set == "cv5_s1" else run_set]


def test_files(lines: tuple[str, ...]) -> list[tuple[str, str, str]]:
    """(modality, DepMap id, h5ad filename) of ``lines``: gene KO (96 h) then compound (24 h, 10 uM), in line
    order -- the same files the training data config reads for those lines."""
    return ([("gene", CELL_LINE_INFO[c][0], f"LINCS2020xpr.{c}_96h.z_score.h5ad") for c in lines]
            + [("cmpd", CELL_LINE_INFO[c][0], f"LINCS2020cp.{c}_24h_10uM.z_score.h5ad") for c in lines])


def split_test_files(run_set: str) -> list[tuple[str, str, str]]:
    """report.ipynb's TEST_FILES for a per-split run set (:func:`test_files` of its test lines)."""
    return test_files(SPLIT_TEST_LINES[run_set])


def split_cell_lines(run_set: str) -> dict[str, tuple[str, str]]:
    """report.ipynb's CELL_LINES for a per-split run set: DepMap id -> (label, colour), in test order."""
    return {CELL_LINE_INFO[c][0]: CELL_LINE_INFO[c][1:] for c in SPLIT_TEST_LINES[run_set]}


RUN_SET: str = os.environ.get("CREST_EG_RUN_SET", "cv5_s1")
if RUN_SET not in RUN_SETS:
    raise ValueError(f"CREST_EG_RUN_SET={RUN_SET!r}; choose one of {sorted(RUN_SETS)}")

#: (family, seed) -> run directory for the selected run set. report.ipynb's CONFIG cell takes its
#: ``RUN_DIR`` from here.
RUN_DIR: dict[tuple[str, int], str] = RUN_SETS[RUN_SET]

#: Every trained (family, seed) pair -- i.e. every key of RUN_DIR, which deliberately excludes
#: the RawResponse control (seed=None has no run directory and no projector).
TRAINED_RUNS: list[tuple[str, int]] = sorted(RUN_DIR)


def load_W(family: str, seed: int, run_set: str | None = None, exp_root: str | os.PathLike | None = None) -> np.ndarray:
    """One run's orthonormal response projector, float32 ``[128, 10174]``.

    ``run_set`` defaults to the selected :data:`RUN_SET`, ``exp_root`` to ``$CREST_EXP_ROOT``. Raises an
    ``AssertionError`` (not a silent pass-through) if ``W @ W.T`` has drifted from ``I_128`` by more than 1e-5.
    """
    run = RUN_SETS[run_set or RUN_SET][(family, seed)]
    path = (Path(exp_root) / run / "eval" / "W.npy") if exp_root else paths.run_artifact(run, "eval", "W.npy")
    W = np.load(path).astype(np.float32)
    err = np.abs(W @ W.T - np.eye(W.shape[0], dtype=np.float32)).max()
    assert err < 1e-5, f"{family} s{seed}: W not orthonormal ({err:.2e})"
    return W


def compute_embedding(R: np.ndarray, family: str, seed: int | None, run_set: str | None = None,
                      exp_root: str | os.PathLike | None = None) -> np.ndarray:
    """L2-normalised representation of every profile (row) in ``R``.

    ``seed=None`` is the RawResponse control: returns ``R`` itself, L2-normalised, with no
    projection and no dependence on ``family``. Otherwise projects through ``family``/``seed``'s
    ``W`` (of ``run_set``, under ``exp_root``; see :func:`load_W`): ``X = R @ W.T``.
    """
    X = R if seed is None else R @ load_W(family, seed, run_set, exp_root).T
    return X / np.clip(np.linalg.norm(X, axis=1, keepdims=True), 1e-12, None)
