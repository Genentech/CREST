"""Atomic writes for the artifacts a training run is judged by.

Every export at the end of ``trainer.test()`` used to go straight onto its final path --
``df.to_parquet(path)``, ``np.save(path, W)``, ``json.dump(obj, open(path))``. That is the one
moment in a 24-hour job when a walltime cap, an OOM kill or a preemption is most likely to land, so
an interrupted export left a TRUNCATED file at exactly the path everything downstream checks for.
``scripts/submit_train.sh`` used to accept that with ``[ -f "$PRED" ]`` and print
``OK: ... (N bytes)`` over it.

The wrapper now probes ``logfc_predictions.pq`` with pandas, which turns the silent case loud. This
module removes it instead: write beside the target, ``os.replace`` into place. ``os.replace`` is
atomic within a filesystem, and the temp file is a sibling, so a reader either sees the previous
contents or the complete new ones -- never a prefix. A killed job then leaves NO file, which the
wrapper reports as "the run did not finish": the true diagnosis, and the one the probe cannot give
for ``z_embeddings.pq``, ``z_lfc_embeddings.pq``, ``W.npy`` or ``test_metadata.json``, none of which
it checks at all.

Same idiom as ``crest/eval/systema/eval_pipeline.py``'s ground-truth cache, and deliberately torch-free so
it can be tested without importing the training stack.
"""
from __future__ import annotations

import json
import os
from typing import Any


def _tmp_for(path: str) -> str:
    """A sibling temp path. SIBLING, not ``/tmp``: ``os.replace`` is only atomic within one
    filesystem, and a run directory on shared storage is rarely on the same one as ``/tmp``.
    The pid keeps two processes exporting the same run from colliding."""
    return f"{path}.tmp.{os.getpid()}"


def _replace_or_clean(tmp: str, path: str) -> None:
    try:
        os.replace(tmp, path)
    except BaseException:
        # Leaving a stray .tmp beside a missing artifact is its own small confusion.
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


def atomic_to_parquet(df, path: str, **kwargs: Any) -> None:
    """``df.to_parquet(path)``, but the path only ever holds a complete file."""
    tmp = _tmp_for(path)
    try:
        df.to_parquet(tmp, **kwargs)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise
    _replace_or_clean(tmp, path)


def atomic_np_save(path: str, arr) -> None:
    """``np.save(path, arr)``, atomically.

    ``np.save`` appends ``.npy`` when the name lacks it, which would defeat the rename -- so the
    temp name keeps the caller's suffix and the array is written through an open handle instead.
    """
    import numpy as np

    tmp = _tmp_for(path)
    try:
        with open(tmp, "wb") as fh:
            np.save(fh, arr)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise
    _replace_or_clean(tmp, path)


def atomic_json_dump(obj: Any, path: str, **kwargs: Any) -> None:
    """``json.dump(obj, open(path, "w"))``, atomically."""
    tmp = _tmp_for(path)
    try:
        with open(tmp, "w") as fh:
            json.dump(obj, fh, **kwargs)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise
    _replace_or_clean(tmp, path)
