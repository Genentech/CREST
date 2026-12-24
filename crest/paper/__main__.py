"""Build every manuscript table and figure.

    python -m crest.paper --runs-root R --out DIR [--only NAME ...] [--compare TABLES_DIR]

Runs each builder of :data:`BUILDERS` (``crest.paper.<name>.build``) into ``DIR``. A builder whose inputs are missing
is reported and skipped; the exit status is non-zero if any builder failed. ``--compare`` then checks the numbers of
every generated ``.tex`` table against a reference directory (:mod:`crest.paper.compare`).
"""
from __future__ import annotations

import argparse
import importlib
import sys
import traceback

from crest.paper import collate
from crest.paper.common import cell_line_names, runs_root

#: builder modules, in manuscript order
BUILDERS = ["retrieval", "interpretability", "moa_umap", "prediction", "scaling", "robustness",
            "ood_compounds", "cellline_ood", "neighbor_same_pert", "diversity", "expert_fig2a"]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--runs-root", default=None, help="run/eval outputs root (default $CREST_RUNS_ROOT)")
    ap.add_argument("--results-root", default=None,
                    help="ignored: every builder reads the runs root (kept so older command lines still run)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--only", nargs="+", choices=BUILDERS, default=None)
    ap.add_argument("--compare", default=None, help="reference tables directory (e.g. the manuscript's tables/)")
    a = ap.parse_args(argv)
    shared_long = None
    failed = []
    for name in a.only or BUILDERS:
        try:
            mod = importlib.import_module(f"crest.paper.{name}")
        except ModuleNotFoundError as e:
            if e.name == f"crest.paper.{name}":
                print(f"[{name}] no such builder, skipped", file=sys.stderr)
                continue
            raise
        try:
            if name in ("retrieval", "prediction"):   # share one collation of the CV5 scorer outputs
                if shared_long is None:
                    from crest.paper.prediction import METHODS as P
                    from crest.paper.retrieval import METHODS as R
                    shared_long = collate.long_table(runs_root(a.runs_root), sorted(set(P) | set(R)),
                                                     cell_line_names())
                written = mod.build(a.runs_root, a.out, long=shared_long)
            else:
                written = mod.build(a.runs_root, a.out)
            for p in written:
                print(f"[{name}] wrote {p}")
        except (FileNotFoundError, SystemExit, ValueError, KeyError) as e:
            failed.append(name)
            print(f"[{name}] FAILED: {type(e).__name__}: {e}", file=sys.stderr)
            traceback.print_exc(limit=2)
    status = 1 if failed else 0
    if a.compare:
        from crest.paper.compare import main as compare_main
        status |= compare_main([a.out, a.compare])
    if failed:
        print(f"failed builders: {failed}", file=sys.stderr)
    return status


if __name__ == "__main__":
    raise SystemExit(main())
