"""The cell-line context: CCLE-PCA embeddings and a name -> DepMap ID table, read from the data root.

CREST conditions on a cell line through a PCA embedding of its baseline CCLE expression
(:class:`crest.data.ccle_loader.CCLELoader`). The expression matrix is not redistributed. Instead,
the data release's ``cell_line_context/`` holds the embeddings the code computes from it, only for
the cell lines the paper's datasets and evaluations use, plus the Model.csv columns
:class:`crest.data.cell_line_mapper.CellLineMapper` and the scorers read (``ModelID``, ``StrippedCellLineName``,
``CellLineName``) for those lines (``cell_lines.csv``). ``python -m crest.data_prep.build_cell_line_context`` builds
it from DepMap files.

Location: ``$CREST_CELL_LINE_CONTEXT`` if set, else ``$CREST_SHARED_DATA/cell_line_context``
(default ``<repo>/inputs/cell_line_context``).

A *setting* is one way the code fits the PCA: ``(pca_components, standardize, holdout)``. The
holdout is the set of cell lines left out of the fit (they are still embedded). Each setting is one
``<setting id>.npz`` (``model_id`` [n] str, ``embedding`` [n, pca_components] float32, rows in the
CCLE file's row order), indexed by ``settings.json``.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Iterable

import numpy as np

#: sha256 of the CCLE expression matrix the released context was computed from (DepMap 24Q4,
#: consortium release, OmicsExpressionProteinCodingGenesTPMLogp1BatchCorrected.csv).
PAPER_CCLE_SHA256 = "1c41be3718fae324a954e82efbaf9764db6fe15043bdfa5506fd84d4d4f8f9e7"

_HOW = ("It comes with the CREST data release (unpack it so that cell_line_context/ sits under "
        "$CREST_SHARED_DATA, or set CREST_CELL_LINE_CONTEXT), or build it from your own DepMap "
        "files with `python -m crest.data_prep.build_cell_line_context --ccle ... --model-csv ...`.")


def context_dir() -> Path:
    """``$CREST_CELL_LINE_CONTEXT``, else ``<shared data>/cell_line_context``."""
    from crest.eval._paths import shared_data

    return Path(os.environ.get("CREST_CELL_LINE_CONTEXT") or shared_data() / "cell_line_context")


def _require(path: Path) -> Path:
    if not path.exists():
        raise FileNotFoundError(f"no cell-line context at {path}. {_HOW}")
    return path


def mapping_file() -> Path:
    """The shipped name -> DepMap ID table (raises with instructions if absent)."""
    return _require(context_dir() / "cell_lines.csv")


def cell_line_names(column: str = "CellLineName", model_csv: str | os.PathLike | None = None) -> dict[str, str]:
    """``{DepMap ModelID: name}`` from a DepMap Model.csv ``column`` (``CellLineName``, e.g. ``MCF-7``, or
    ``StrippedCellLineName``, e.g. ``MCF7``).

    Reads ``model_csv`` when it exists, else the shipped ``cell_lines.csv`` (the same columns, for the paper's cell
    lines), else returns ``{}`` (callers then use the IDs as names).
    """
    import pandas as pd

    if model_csv and os.path.isfile(str(model_csv)):
        path = Path(model_csv)
    else:
        try:
            path = context_dir() / "cell_lines.csv"
        except Exception:  # no shared-data root configured
            return {}
    if not path.is_file():
        return {}
    df = pd.read_csv(path)
    if not {"ModelID", column} <= set(df.columns):
        return {}
    df = df[["ModelID", column]].drop_duplicates("ModelID")
    return dict(zip(df["ModelID"], df[column]))


def setting_id(pca_components: int | None, standardize: bool, holdout: Iterable[str]) -> str:
    """Stable name of a PCA setting, e.g. ``pca512_center_h1a2b3c4d``."""
    h = hashlib.sha256("\n".join(sorted(set(map(str, holdout)))).encode()).hexdigest()[:8]
    return f"pca{pca_components}_{'zscore' if standardize else 'center'}_h{h}"


def shipped_settings(root: Path | None = None) -> dict:
    """``{setting id: {pca_components, standardize, holdout_cell_lines, file, n_cell_lines, used_by}}``."""
    return json.loads(_require(Path(root or context_dir()) / "settings.json").read_text())


def load_shipped(pca_components: int | None, standardize: bool, holdout: Iterable[str],
                 root: Path | None = None) -> tuple[list[str], np.ndarray]:
    """``(model_ids, embeddings [n, d] float32)`` of a released setting.

    Raises ``FileNotFoundError`` if the context is absent and ``LookupError`` naming the available
    settings if this one is not among them.
    """
    root = Path(root or context_dir())
    holdout = sorted(set(map(str, holdout)))
    sid = setting_id(pca_components, standardize, holdout)
    settings = shipped_settings(root)
    if sid not in settings:
        have = "; ".join(f"{k} ({v['pca_components']} components, standardize={v['standardize']}, "
                         f"holdout {v['holdout_cell_lines']})" for k, v in settings.items()) or "none"
        raise LookupError(
            f"no cell-line context for pca_components={pca_components}, standardize={standardize}, "
            f"holdout={holdout} (setting {sid}) in {root}. Available: {have}. Other settings need "
            "the CCLE expression matrix: set data.ccle_expression_path to a DepMap "
            "OmicsExpressionProteinCodingGenesTPMLogp1BatchCorrected.csv you have.")
    with np.load(root / settings[sid]["file"]) as z:
        ids = [str(x) for x in z["model_id"]]
        emb = z["embedding"]
    assert emb.dtype == np.float32 and emb.shape == (len(ids), pca_components), (sid, emb.shape)
    return ids, emb
