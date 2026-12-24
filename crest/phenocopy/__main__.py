"""CLI: ``python -m crest.phenocopy {score,collate}`` (see the package docstring for protocol and schemas)."""
from __future__ import annotations

import argparse
import glob
import logging
import os
import sys

import pandas as pd

from .score import FAMILIES, Resources, anchor_table, score, summarize


def _default(env: str, rel: str) -> str | None:
    root = os.environ.get(env)
    return os.path.join(root, rel) if root else None


def cmd_score(a: argparse.Namespace) -> int:
    if a.family != "L1000" and not a.source:
        raise SystemExit(f"--source is required for family {a.family}")
    res = Resources(a.compoundinfo, a.ccle_expression, a.gene_effect)
    if missing := [k for k, v in vars(res).items() if not v]:
        raise SystemExit(f"missing input paths {missing} (set the flags or CREST_SHARED_DATA / CREST_CCLE_ROOT)")
    df = score(a.split_run, a.family, a.source, res, split_name=a.split)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    tmp = f"{a.out}.tmp.{os.getpid()}"
    df.to_parquet(tmp, index=False)
    os.replace(tmp, a.out)
    print(summarize(anchor_table(df)).round(4).to_string(index=False))
    return 0


def cmd_collate(a: argparse.Namespace) -> int:
    paths = sorted({p for g in a.pairs for p in glob.glob(g)})
    if not paths:
        raise SystemExit(f"no files matched {a.pairs}")
    pairs = pd.concat([pd.read_parquet(p) for p in paths], ignore_index=True)
    if pairs.duplicated(["split", "cell_line", "gene", "compound", "label"]).any():
        raise SystemExit("duplicate (split, query, label) rows: a job was collated twice")
    anchors = anchor_table(pairs)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    anchors.to_csv(a.out, index=False)
    print(f"{len(paths)} files -> {a.out} ({len(anchors)} rows)")
    print(summarize(anchors).round(4).to_string(index=False))
    return 0


def main(argv: list[str] | None = None) -> int:
    """Entry point."""
    p = argparse.ArgumentParser(prog="python -m crest.phenocopy", description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("score", help="rank one method on one split -> query-level parquet")
    s.add_argument("--split", required=True, help="split label written to the output (e.g. S1, f28_s3)")
    s.add_argument("--split-run", required=True, help="run dir defining the split (the split's CREST run)")
    s.add_argument("--family", required=True, choices=list(FAMILIES))
    s.add_argument("--source", help="run dir | classical npz | TabICL root | input_knn dir (not for L1000)")
    s.add_argument("--out", required=True, help="output parquet")
    s.add_argument("--compoundinfo", default=_default("CREST_SHARED_DATA", "lincs/compoundinfo_beta.txt"))
    s.add_argument("--gene-effect", default=_default("CREST_SHARED_DATA", "depmap/CRISPRGeneEffect.csv"))
    s.add_argument("--ccle-expression", default=_default(
        "CREST_CCLE_ROOT", "OmicsExpressionProteinCodingGenesTPMLogp1BatchCorrected.csv"))
    s.set_defaults(fn=cmd_score)
    c = sub.add_parser("collate", help="query-level parquets -> per-anchor CSV")
    c.add_argument("--pairs", nargs="+", required=True, help="glob(s) of score outputs")
    c.add_argument("--out", required=True, help="per-anchor CSV")
    c.set_defaults(fn=cmd_collate)
    a = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    return a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
