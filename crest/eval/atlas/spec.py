"""Atlas specification: "the train cell lines of run X", resolved against the scored run's split.

An atlas is always defined by cell lines (both arms), never by an arbitrary row list, so it is
reproducible from ``splits.json`` files alone. Resolution applies the leak guard: any line that is
val or test for the SCORED run (either arm) is dropped, whatever run the lines come from.
Row semantics match the paper readout (``knn_response_predict._load_raw_s`` via
``baselines_knn.data.load_responses``): a measured row is in the atlas when its cell line is in
either arm's atlas list.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field

from crest.eval.baselines_knn import data as D

OWN = "own"
FULL_LINES = 92          # 14 + 78 (paper) = 15 + 77 (cv5): denominator of the realized-fraction axis


def train_lines(splits: dict) -> dict[str, list[str]]:
    """``{"gene": [...], "compound": [...]}`` train lines of a split, sorted."""
    return {mod: sorted(set(D._role_lines(splits, mod, "train"))) for mod in D.MODALITY_PREFIX}


def heldout_lines(splits: dict) -> set[str]:
    """Every line that is val or test in either arm."""
    return {c for mod in D.MODALITY_PREFIX for role in ("val", "test") for c in D._role_lines(splits, mod, role)}


def _guard(lines: dict[str, list[str]], held: set[str]) -> dict[str, list[str]]:
    """Per-arm lines with every held-out line removed."""
    return {m: [c for c in v if c not in held] for m, v in lines.items()}


def lines_id(lines: dict[str, list[str]]) -> str:
    """Stable 10-hex id of a per-arm line set (order-free)."""
    blob = json.dumps({m: sorted(v) for m, v in sorted(lines.items())}, separators=(",", ":"))
    return hashlib.sha256(blob.encode()).hexdigest()[:10]


@dataclass
class ResolvedAtlas:
    name: str
    lines_from: str | None
    lines: dict[str, list[str]]
    dropped_lines: list[str] = field(default_factory=list)

    @property
    def atlas_id(self) -> str:
        return lines_id(self.lines)

    def is_own(self, scored_splits: dict) -> bool:
        return self.lines == _guard(train_lines(scored_splits), heldout_lines(scored_splits))

    def fraction(self, denominator: int = FULL_LINES) -> float:
        return sum(len(v) for v in self.lines.values()) / denominator

    def report(self) -> dict:
        return {"name": self.name, "atlas_id": self.atlas_id, "lines_from": self.lines_from,
                "n_lines": {m: len(v) for m, v in self.lines.items()}, "lines": self.lines,
                "dropped_lines": self.dropped_lines, "fraction": round(self.fraction(), 4)}


@dataclass(frozen=True)
class AtlasSpec:
    """``name`` labels the atlas in outputs; ``lines_from`` is a run dir (``None`` = the scored run)."""

    name: str
    lines_from: str | None = None

    def __post_init__(self):
        if not self.name:
            raise ValueError("atlas name must be non-empty")
        if self.name == OWN and self.lines_from is not None:
            raise ValueError(f"'{OWN}' is reserved for the scored run's own train lines")

    def resolve(self, scored_splits: dict) -> ResolvedAtlas:
        src = scored_splits if self.lines_from is None else D.read_splits(self.lines_from)
        raw = train_lines(src)
        held = heldout_lines(scored_splits)
        kept = _guard(raw, held)
        dropped = sorted({c for v in raw.values() for c in v if c in held})
        return ResolvedAtlas(self.name, self.lines_from, kept, dropped)
