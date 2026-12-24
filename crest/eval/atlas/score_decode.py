"""Score a run's atlas-free decode readout (``W^T z``) with the same scorer as the kNN cells.

    $PY -m crest.eval.atlas.score_decode --run <run_dir> --out <out_dir>

Reads the run's ``eval/logfc_predictions.pq`` and scores it on the run's own split through
:func:`crest.eval.baselines_knn.run_baseline.score_frame` (systema corr, retrieval@k in expression
space, retrieval rank incl. the combined pool), so decode and kNN rows are directly comparable.

Writes ``<out>/systema/decode/``, ``<out>/retrieval_k/decode/results.json`` and
``<out>/retrieval_rank/decode/`` only. The run dir is never written. Set ``CREST_EXP_ROOT`` to a
writable root: the scorer's ground-truth cache goes to ``$CREST_EXP_ROOT/_cache``.
"""
from __future__ import annotations

import argparse
import os

import pandas as pd

from crest.eval.baselines_knn import data as D
from crest.eval.baselines_knn.run_baseline import check_writable_outputs, preflight_scoring, score_frame

TAG = "decode"


def decode_predictions(run: str, ctx: dict, test_index: pd.MultiIndex, genes: list[str]) -> pd.DataFrame:
    """The run's decode predictions reindexed to ``test_index`` x ``genes``; refuses missing rows/genes."""
    from crest.eval.retrieval.retrieval_rank import _deep_pred

    raw = _deep_pred(run, ctx)
    dup = int(raw.index.duplicated().sum())
    if dup:
        raise SystemExit(f"decode predictions of {run} have {dup} duplicate (perturbation, cell_line) rows")
    pred = raw.reindex(index=test_index, columns=list(genes))
    if pred.isna().any().any():
        raise SystemExit(f"decode predictions of {run} miss test rows or genes ({int(pred.isna().sum().sum())} NaN)")
    return pred


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    run, out = os.path.realpath(a.run), os.path.realpath(a.out)

    from crest.eval.systema.eval_pipeline import gt_cache_dir

    check_writable_outputs(run, out, gt_cache_dir(), [os.environ.get("CREST_PROTECTED_ROOT", "")])

    if not os.path.exists(os.path.join(run, "eval", "logfc_predictions.pq")):
        raise SystemExit(f"no eval/logfc_predictions.pq in {run}")
    splits = D.read_splits(run)
    test_index, genes = D.test_queries(run)
    resp = D.load_responses(run, genes, splits)
    if "test" not in resp:
        raise SystemExit("this split has no test rows: there is nothing to score")
    test_mods = D.modality_of(test_index, resp["test"])
    pf = preflight_scoring(run, test_index, test_mods)
    pred = decode_predictions(run, pf["ctx"], test_index, genes)

    from crest.eval.retrieval.retrieval_rank import _compound_names

    score_frame(pred, pf, TAG, out, {"method": TAG, "run": run}, compound_names=_compound_names(run), rank=True)


if __name__ == "__main__":
    main()
