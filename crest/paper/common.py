"""Shared helpers for the manuscript artifact builders: roots, CLI, LaTeX table assembly, output.

Roots (CLI flag, else environment variable):

* ``--runs-root`` / ``$CREST_RUNS_ROOT`` -- run and evaluation outputs, one directory per experiment
  (``<runs-root>/<experiment>/...``; the layouts each builder reads are listed in its docstring).
* ``$CREST_SHARED_DATA`` -- ``depmap/Model.csv`` for cell line display names.

Every builder writes ``<out>/<Number>_<name>.tex`` (see :mod:`crest.paper.numbering`) (the float as ``\\input`` by the manuscript) and
``<out>/<name>.csv`` (the numbers in the table, long format).
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Callable, Iterable, Sequence

import pandas as pd

from crest.stats import fmt_mean_sd

RESIZE_OPEN = r"\small\resizebox{\ifdim\width>\textwidth\textwidth\else\width\fi}{!}{%"


def _root(explicit: str | os.PathLike | None, env: str, flag: str) -> Path:
    root = explicit or os.environ.get(env)
    if not root:
        raise SystemExit(f"no {flag}: pass {flag} or export {env}")
    root = Path(root)
    if not root.is_dir():
        raise SystemExit(f"{flag} {root} is not a directory")
    return root


def runs_root(explicit: str | os.PathLike | None = None) -> Path:
    """``explicit``, else ``$CREST_RUNS_ROOT``."""
    return _root(explicit, "CREST_RUNS_ROOT", "--runs-root")


def cell_line_names(model_csv: str | os.PathLike | None = None) -> dict[str, str]:
    """DepMap ``ModelID -> StrippedCellLineName`` (``$CREST_SHARED_DATA/depmap/Model.csv`` by default, else the data
    release's ``cell_line_context/cell_lines.csv``).

    Returns an empty mapping (IDs are then used as labels) when neither is available.
    """
    from crest.data.cell_line_context import cell_line_names as _names

    if model_csv is None:
        shared = os.environ.get("CREST_SHARED_DATA")
        model_csv = Path(shared) / "depmap" / "Model.csv" if shared else None
    return _names("StrippedCellLineName", model_csv)


def cell(mean: float | None, sd: float | None = None, bold: bool = False) -> str:
    """Table cell ``$0.582_{\\pm0.035}$`` (3 decimals), ``--`` if missing."""
    return fmt_mean_sd(mean, sd, bold=bold)


def best_key(values: dict, lower_is_better: bool = False):
    """Key of the best non-missing value (first one on ties, in insertion order)."""
    vals = {k: v for k, v in values.items() if v is not None and v == v}
    if not vals:
        return None
    return (min if lower_is_better else max)(vals, key=vals.get)


def grouped_rows(rows: Sequence[tuple], render: Callable[[tuple], str]) -> list[str]:
    """Render ``rows`` whose first field is a "new group" flag; groups are separated by ``\\midrule``."""
    out = []
    for i, r in enumerate(rows):
        if r[0] and i:
            out.append(r"\midrule")
        out.append(render(r))
    return out


def table_float(colspec: str, head: Iterable[str], body: Iterable[str], caption: str, label: str, *,
                resize: bool | str = True, placement: str = "htbp") -> str:
    """A complete ``table`` float in the manuscript's style (booktabs, optional auto-shrink to text width).

    ``resize``: ``True`` shrinks to the text width if wider (:data:`RESIZE_OPEN`); a LaTeX width (``0.7\\textwidth``)
    scales the tabular to exactly that width, as some manuscript floats do; ``False`` leaves it at natural size.
    """
    lines = [rf"\begin{{table}}[{placement}]", r"\centering"]
    if isinstance(resize, str):
        lines.append(rf"\resizebox{{{resize}}}{{!}}{{%")
    elif resize:
        lines.append(RESIZE_OPEN)
    lines += [rf"\begin{{tabular}}{{{colspec}}}", r"\toprule", *head, r"\midrule", *body, r"\bottomrule",
              r"\end{tabular}" + ("}" if resize else ""), rf"\caption{{{caption}}}", rf"\label{{{label}}}",
              r"\end{table}", ""]
    return "\n".join(lines)


def _caller_module() -> str:
    """Short module name (``retrieval``) of the first caller outside this module; the ``-m crest.paper.<x>`` target."""
    import inspect
    for frame in inspect.stack()[1:]:
        mod = frame.frame.f_globals.get("__name__", "")
        if mod != __name__:
            return mod.rsplit(".", 1)[-1] if mod.startswith("crest.paper.") else mod
    return "collate"


def write_artifact(out: str | os.PathLike, name: str, tex: str | None = None, data: pd.DataFrame | None = None,
                   source: str = "") -> list[Path]:
    """Write ``<out>/<Number>_<name>.tex`` (with a provenance comment) and ``.csv``; returns the paths.

    ``source`` is the builder module (``crest.paper.<source>``) named in the provenance comment; it defaults to the
    calling module. ``name`` is the internal stem; files carry their manuscript number (:func:`crest.paper.numbering.numbered`).
    """
    from crest.paper.numbering import numbered
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    name = numbered(name)
    written = []
    if tex is not None:
        p = out / f"{name}.tex"
        head = f"% Generated by python -m crest.paper.{source or _caller_module()} -- do not edit by hand.\n"
        p.write_text(head + tex)
        written.append(p)
    if data is not None:
        p = out / f"{name}.csv"
        data.to_csv(p, index=False)
        written.append(p)
    return written


def parser(description: str) -> argparse.ArgumentParser:
    """Standard builder CLI: ``--runs-root``, ``--out``."""
    ap = argparse.ArgumentParser(description=description)
    ap.add_argument("--runs-root", default=None, help="run/eval outputs root (default $CREST_RUNS_ROOT)")
    ap.add_argument("--out", required=True, help="output directory for <Number>_<name>.tex / .csv")
    return ap
