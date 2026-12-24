"""Score a contrastive (CREST) run's softmax-kNN readout through the shared systema scorer.

The readout is retrieval-then-average in the frozen embedding: query = test ``z``, keys =
``S_train @ W.T``, values = the raw training responses, combined Nadaraya-Watson style with
weights ``softmax(cos / tau)`` over the top ``k`` neighbours. The neighbour list comes from the
shared cache ``<run>/eval/knn_neighbors_k50.npz`` (:mod:`crest.eval.systema.knn_cache`). It is written to
``<run>/eval/systema/softmax_k50_t0.1/`` with full per-sample records.

CREST reports two readouts in every results table (:data:`REPORTED_READOUTS`): this one, and the
``W^T z`` decode (``decode``), which ``crest.eval.systema.score_predictions --run <run>`` scores from the
run's own ``eval/logfc_predictions.pq``.

``softmax_k50_t0.1`` names the LINCS readout directory. The ``knn_``-prefixed spelling is a
different thing (the perturb-seq transfer method key), not an alias.

Usage (CPU)::

    $PY -m crest.eval.systema.score_contrastive_knn --run <run_dir> [--seed 85]
"""
from __future__ import annotations

import argparse
import os

from crest.eval.systema.score_predictions import (
    DECODE_READOUT, load_run_context, print_table, score_and_persist,
)

#: The headline predictor's knobs: softmax kernel, k neighbours, temperature tau.
HEADLINE_MODE, HEADLINE_K, HEADLINE_TAU = "softmax", 50, 0.1

#: CREST's softmax-kNN readout label -- the directory this module writes, and the ``method`` /
#: ``readout`` its summary carries.
CREST_SOFTMAX_READOUT = f"{HEADLINE_MODE}_k{HEADLINE_K}_t{HEADLINE_TAU}"

#: The two readouts CREST reports, in table order: softmax-kNN, then the ``W^T z`` decode. Every
#: other family reports exactly one; the collator and gates fail on a missing, extra or
#: unexpected CREST readout.
REPORTED_READOUTS: tuple[str, str] = (CREST_SOFTMAX_READOUT, DECODE_READOUT)


def readout_label(k: int, tau: float) -> str:
    """Directory / readout name for a softmax-kNN readout with these knobs."""
    return f"{HEADLINE_MODE}_k{k}_t{tau}"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run", required=True)
    ap.add_argument("--seed", default=None, help="recorded in summary.json; not an output-dir suffix")
    ap.add_argument("--tau", type=float, default=HEADLINE_TAU)
    ap.add_argument("--ksoft", type=int, default=HEADLINE_K)
    ap.add_argument("--top-k-de", type=int, default=20)
    ap.add_argument("--out-root", "--out-dir", dest="out_root", default=None,
                    help="override <run>/eval/systema")
    x = ap.parse_args()

    from crest.eval.systema.knn_cache import (
        DEFAULT_K_MAX, build_or_load_neighbors, gather_train_responses, predict_from_cache,
    )

    ctx = load_run_context(x.run)
    cache = build_or_load_neighbors(x.run, k_max=max(x.ksoft, DEFAULT_K_MAX))
    strain = gather_train_responses(x.run, cache)

    label = readout_label(x.ksoft, x.tau)
    pred = predict_from_cache(x.run, k=x.ksoft, tau=x.tau, cache=cache, strain=strain)
    res = score_and_persist(
        pred, ctx, method=label, readout=label, headline=True,
        seed=x.seed, out_root=x.out_root, top_k_de=x.top_k_de, dir_name=label,
        # `cache.path` names the file actually read: --ksoft above DEFAULT_K_MAX widens the cache.
        params={"source": os.path.basename(cache.path), "k": x.ksoft, "mode": HEADLINE_MODE,
                "tau": x.tau},
    )
    print_table(res, label=f"{label}  [HEADLINE]")
    print(f"wrote {res['out_dir']}", flush=True)


if __name__ == "__main__":
    main()
