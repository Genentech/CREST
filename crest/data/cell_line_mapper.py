"""Map free-text cell line names to DepMap ACH identifiers."""

from __future__ import annotations

import os

import pandas as pd


DEFAULT_ALIASES: dict[str, str] = {
    "DLD-1": "DLD1",
    # hTERT RPE-1 (Replogle genome-wide Perturb-seq). DepMap has no parental RPE1 — only six
    # single-cell subclones (RPE1-ss*, all "Eye" lineage) with pairwise expression r=0.98-0.99
    # and r>=0.993 to their mean. Map to one representative subclone so RPE1 gets a real CCLE
    # embedding instead of silently falling back to a zero context vector.
    "RPE1": "RPE1-ss48",
    "RPE-1": "RPE1-ss48",
    # Replogle K562 Perturb-seq sublibrary label variants -> DepMap K562 (ACH-000551).
    "K562_Adamson": "K562",
}


def _normalize(name: str) -> str:
    return name.upper().replace("-", "").replace(" ", "").replace("_", "")


class CellLineMapper:
    """
    Maps informal cell line names to DepMap ModelID (ACH-XXXXXX) using Model.csv.

    Lookup chain: input → _normalize() → alias table → StrippedCellLineName → ModelID.

    ``model_csv_path`` is a DepMap Model.csv; if it is None or does not exist, the data release's
    ``cell_line_context/cell_lines.csv`` is read instead (the same two columns, for the paper's
    cell lines only), so names outside the paper's datasets map to None.
    """

    def __init__(self, model_csv_path: str | None = None):
        if not model_csv_path or not os.path.isfile(str(model_csv_path)):
            from .cell_line_context import mapping_file
            model_csv_path = mapping_file()
        df = pd.read_csv(model_csv_path, usecols=["ModelID", "StrippedCellLineName"])
        self._lookup: dict[str, str] = {}
        self._reverse: dict[str, str] = {}
        for _, row in df.iterrows():
            key = _normalize(row["StrippedCellLineName"])
            self._lookup[key] = row["ModelID"]
            self._reverse[row["ModelID"]] = row["StrippedCellLineName"]

        self._aliases: dict[str, str] = dict(DEFAULT_ALIASES)

    def map(self, name: str) -> str | None:
        normalized = _normalize(name)
        if normalized in self._lookup:
            return self._lookup[normalized]
        alias_target = self._aliases.get(name)
        if alias_target:
            return self._lookup.get(_normalize(alias_target))
        return None

    def stripped_name(self, ach_id: str) -> str | None:
        """Return StrippedCellLineName for a given ACH ID."""
        return self._reverse.get(ach_id)
