"""Where crest's inputs, run directories and checkpoints live.

Everything is derived from this file's location, so a checkout can be moved or cloned without
editing anything. Four roots (``activate.sh`` exports ``CREST_EXP_ROOT`` and ``CREST_SHARED_DATA``;
an unset or empty variable means the default):

* :func:`repo` -- the checkout this file is in;
* :func:`exp_root` -- run directories: ``$CREST_EXP_ROOT``, else ``<repo>/experiments``;
* :func:`shared_data` -- the untracked bulk inputs: ``$CREST_SHARED_DATA``, else ``<repo>/inputs``;
* :func:`models_root` -- checkpoints: ``$CREST_MODELS_ROOT``, else ``<repo>/models``.

The small tracked gene lists under ``data/`` are module constants (``LANDMARK_FILE`` etc.);
``CREST_DATA`` relocates them. It is a different root from ``CREST_SHARED_DATA`` -- the two hold
disjoint files, and pointing ``CREST_DATA`` at the bulk tree would make these paths silently wrong
(the development test suite checks the separation).
"""
from __future__ import annotations

import os
from pathlib import Path

# _paths.py -> crest/eval -> crest -> repository root
REPO = Path(__file__).resolve().parents[2]

DATA = Path(os.environ.get("CREST_DATA") or REPO / "data")

# The tracked gene lists. Import them from here rather than re-deriving the paths.
LANDMARK_FILE = DATA / "lincs_landmark_978.txt"
# The published 10,174-gene output axis, in the column order every shipped prediction frame uses
# (the classical npz frames, the W.npy rows read by crest/gsea/). The scorers fall back to it when a run
# directory ships no eval/logfc_predictions.pq to take the gene axis from (e.g. the split run).
GENE_ORDER_FILE = DATA / "lincs_gene_order_10174.txt"


def _env_path(var: str, default: Path) -> Path:
    # `or`, not `os.environ.get(var, default)`: an exported-but-EMPTY variable must fall back to
    # the default too (as activate.sh's `${VAR:-default}` does), not become the cwd-relative "".
    return Path(os.environ.get(var) or default)


def repo() -> Path:
    """The checkout this module belongs to."""
    return REPO


def exp_root(explicit: str | os.PathLike | None = None, *, must_exist: bool = True) -> Path:
    """The run-directory root: ``explicit`` if given, else ``$CREST_EXP_ROOT``, else
    ``<repo>/experiments``.

    Raises SystemExit naming the directory and how to set it when ``must_exist`` and it is not a
    directory.
    """
    root = Path(explicit) if explicit else _env_path("CREST_EXP_ROOT", REPO / "experiments")
    if must_exist and not root.is_dir():
        raise SystemExit(
            f"experiments root {root} does not exist. Pass --exp-root or export CREST_EXP_ROOT "
            f"(default {REPO / 'experiments'}; README.md, \"Data and model release\").")
    return root


def shared_data() -> Path:
    """The bulk-input root: ``$CREST_SHARED_DATA``, else ``<repo>/inputs``."""
    return _env_path("CREST_SHARED_DATA", REPO / "inputs")


def models_root() -> Path:
    """The checkpoint root: ``$CREST_MODELS_ROOT``, else ``<repo>/models``."""
    return _env_path("CREST_MODELS_ROOT", REPO / "models")


def portable_path(path) -> str:
    """A path as a provenance LABEL that names no machine: for manifests and summaries.

    Under the repo -> repo-relative (``evaluation``, ``experiments/<run>/eval/...``); under
    ``$CREST_EXP_ROOT`` -> ``experiments/...``; under ``$CREST_SHARED_DATA`` ->
    ``$CREST_SHARED_DATA/...`` (literally); anywhere else -> ``<external>/<basename>``. Labels are
    for humans, never for opening the file.
    """
    p = Path(os.path.abspath(str(path)))
    roots = [(REPO, None), (os.environ.get("CREST_EXP_ROOT"), "experiments"),
             (os.environ.get("CREST_SHARED_DATA"), "$CREST_SHARED_DATA")]
    for root, label in roots:
        if not root:
            continue
        try:
            rel = p.relative_to(Path(os.path.abspath(str(root)))).as_posix()
        except ValueError:
            continue
        if label is None:
            return rel or "."
        return label if rel == "." else f"{label}/{rel}"
    return f"<external>/{p.name}"
