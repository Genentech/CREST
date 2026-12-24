"""Where this analysis reads from: crest's two roots, as resolved by ``crest.eval._paths``.

``shared_data()``
    The bulk LINCS / membership tree: ``$CREST_SHARED_DATA``, else ``<repo>/inputs``.
``exp_root()``
    Run directories: ``$CREST_EXP_ROOT``, else ``<repo>/experiments``. Every per-run artifact is read
    from here (:func:`run_artifact`).
"""

from __future__ import annotations

from pathlib import Path

from crest.eval import _paths


#: The study's output directory (untracked, at the repository root): ``cache_<set>/`` written by
#: report.ipynb and ``figures_<set>/`` written by final_figures.ipynb.
DATA_DIR = _paths.repo() / "embedding_geometry"


def shared_data() -> Path:
    """Bulk LINCS/membership tree (``$CREST_SHARED_DATA``, default ``<repo>/inputs``)."""
    return _paths.shared_data()


def exp_root() -> Path:
    """crest's experiment tree (``$CREST_EXP_ROOT``, default ``<repo>/experiments``)."""
    return _paths.exp_root(must_exist=False)


def run_artifact(run: str, *parts: str) -> Path:
    """Locate one per-run artifact under crest's experiment tree.

    Raises with the remedy when it is absent, rather than returning a path that will fail later
    somewhere less informative.
    """
    rel = Path(run).joinpath(*parts)
    here = exp_root() / rel
    if here.exists():
        return here
    raise FileNotFoundError(
        f"{rel} is not under $CREST_EXP_ROOT ({exp_root()}): point $CREST_EXP_ROOT at the run directories."
    )
