"""Compare the numbers in generated LaTeX tables with a reference copy (e.g. the manuscript's ``tables/``).

    python -m crest.paper.compare BUILT_DIR REFERENCE_DIR [NAME ...]

For every generated ``<Number>_<name>.tex`` with a reference ``<name>.tex`` (or the same numbered name), the data rows (lines with ``&`` ending in ``\\\\``, comments
dropped) are matched in order and their numeric tokens compared exactly as printed. Prints one verdict per table
(``same`` / ``differs`` with the first differing rows) and exits non-zero if any table differs.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

_NUM = re.compile(r"[-+]?\d+(?:\.\d+)?")


def data_rows(tex: str) -> list[tuple[str, list[str]]]:
    """``(label, numeric tokens)`` for every data row of a LaTeX table."""
    rows = []
    for line in tex.splitlines():
        line = line.split("%", 1)[0] if not line.lstrip().startswith("%") else ""
        line = line.strip()
        if "&" not in line or not line.endswith("\\\\") or line.startswith((r"\multicolumn", "&")):
            continue
        label, rest = line.split("&", 1)
        rows.append((label.strip(), _NUM.findall(rest.replace(r"\pm", " "))))
    return rows


def compare(built: Path, reference: Path) -> list[str]:
    """Differences between the data rows of two table files (empty list = identical numbers and labels)."""
    a, b = data_rows(built.read_text()), data_rows(reference.read_text())
    diffs = [f"row count {len(a)} vs {len(b)}"] if len(a) != len(b) else []
    for (la, na), (lb, nb) in zip(a, b):
        if la != lb or na != nb:
            diffs.append(f"{la!r}: {na} vs {lb!r}: {nb}")
    return diffs


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    from crest.paper.numbering import unnumbered
    built, ref, names = Path(argv[0]), Path(argv[1]), argv[2:]
    # built files carry manuscript numbers (Table1_retrieval.tex); a manuscript tables/ dir uses the internal stems
    # (retrieval.tex). A reference file with the numbered name is used as is.
    def ref_for(n: str) -> Path:
        return ref / f"{n}.tex" if (ref / f"{n}.tex").exists() else ref / f"{unnumbered(n)}.tex"
    names = names or sorted(p.stem for p in built.glob("*.tex") if ref_for(p.stem).exists())
    bad = 0
    for n in names:
        d = compare(built / f"{n}.tex", ref_for(n))
        print(f"{n}: {'same' if not d else 'differs'}")
        for x in d[:5]:
            print("   ", x)
        bad += bool(d)
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
