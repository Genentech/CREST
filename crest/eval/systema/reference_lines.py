"""Model-independent reference lines (global-mean / pert-mean / oracle) for one split.

These depend only on the SPLIT, not on any model, so they are computed **once per split** into
``experiments/_baselines/<split-id>/eval/systema/`` and reused by every run on that split. Each
baseline is persisted in exactly the schema ``crest.eval.systema.score_predictions`` writes for
models, so the collator reads one shape.

Everything written here is model-independent: the ``_baselines`` directory must hold no links
into a model's run directory, so a reference line never depends on which model was trained.

Usage (CPU)::

    $PY -m crest.eval.systema.reference_lines --run $CREST_EXP_ROOT/_baselines/cv5_s1
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
import pandas as pd

from crest.eval.systema.score_predictions import (
    _CELL, _PERT, GENESET_ORDER, GROUP_ORDER, load_run_context, persist,
)

WHICH = ("global_mean", "pert_mean", "oracle")


def load_train_frame(ctx: dict) -> pd.DataFrame:
    """Training responses as a (perturbation, cell_line=ACH) × genes frame.

    ``_load_raw_s`` already maps cell lines to ACH IDs, so no further canonicalization is needed.
    """
    from crest.eval.systema.knn_response_predict import _load_raw_s

    run, genes = ctx["run"], ctx["genes"]
    splits = json.load(open(os.path.join(run, "splits.json")))
    raw = _load_raw_s(run, genes, splits)
    S, perts, cells = raw["train"][0], raw["train"][1], raw["train"][2]
    idx = pd.MultiIndex.from_arrays([[str(p) for p in perts], [str(c) for c in cells]],
                                    names=[_PERT, _CELL])
    return pd.DataFrame(np.asarray(S, dtype=np.float64), index=idx, columns=genes)


def compute(ctx: dict, *, which=WHICH, oracle_k=(1, 10), top_k_de: int = 20) -> dict:
    from systema_eval.headline import reference_baselines

    train = load_train_frame(ctx)
    print(f"[ref] train rows={len(train)} cells={train.index.get_level_values(_CELL).nunique()}",
          flush=True)
    return reference_baselines(
        train, ctx["gt"], gene_set_families=ctx["families"], groups=ctx["groups"],
        test_cell_lines=ctx["test_cell_lines"], top_k_de=top_k_de,
        which=which, oracle_k=oracle_k,
    )


def persist_each(res: dict, ctx: dict, *, out_root: str | None = None) -> list[str]:
    """Split the combined result into one directory per baseline, in the model schema."""
    root = out_root or os.path.join(ctx["run"], "eval", "systema")
    per_sample: pd.DataFrame = res["per_sample"]
    written = []
    for name, agg in res["aggregate"].items():
        sub = per_sample[per_sample["baseline"] == name].drop(columns=["baseline"])
        one = {"per_sample": sub.reset_index(drop=True), "aggregate": agg}
        written.append(persist(one, os.path.join(root, name), method=name, readout=name,
                               ctx=ctx, headline=True, seed=None,
                               params={"kind": "reference_line"}))
        print(f"[ref] wrote {written[-1]}", flush=True)
    return written


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run", required=True, help="a dir carrying the split's splits.json + config")
    ap.add_argument("--which", nargs="+", default=list(WHICH))
    ap.add_argument("--oracle-k", nargs="+", type=int, default=[1, 10])
    ap.add_argument("--out-root", "--out-dir", dest="out_root", default=None,
                    help="override <run>/eval/systema")
    ap.add_argument("--top-k-de", type=int, default=20)
    x = ap.parse_args()

    # `reference_baselines` silently skips names it does not recognise, so a typo (or a quoted
    # "a b c" arriving as one word from a launcher) would exit 0 having written nothing at all.
    bad = [w for w in x.which if w not in WHICH]
    if bad:
        raise SystemExit(f"unknown --which {bad}; choose from {list(WHICH)}")

    ctx = load_run_context(x.run)
    res = compute(ctx, which=tuple(x.which), oracle_k=tuple(x.oracle_k), top_k_de=x.top_k_de)
    if not res["aggregate"]:
        raise SystemExit(f"reference_baselines returned no baselines for which={x.which}")
    persist_each(res, ctx, out_root=x.out_root)
    for name, agg in sorted(res["aggregate"].items()):
        for grp in GROUP_ORDER:
            cells = [agg.get(f"{grp}::{fam}") for fam in GENESET_ORDER]
            if not any(cells):
                continue
            t20 = "/".join("  n/a " if c is None else f"{c['corr_top_k_de_macro']:+.3f}" for c in cells)
            print(f"[{name:12} {grp:8}] t20 {'/'.join(GENESET_ORDER)} {t20}", flush=True)


if __name__ == "__main__":
    main()
