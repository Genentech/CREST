"""Load a resolved atlas's measured rows from the SCORED run's data (same h5ads, gene axis and filters)."""
from __future__ import annotations

import numpy as np

from crest.eval.atlas.spec import ResolvedAtlas
from crest.eval.baselines_knn import data as D


def build_atlas(resolved: ResolvedAtlas, scored_run: str, genes: list[str], scored_splits: dict,
                fit: D.Split) -> tuple[D.Split, dict]:
    """``(atlas rows, report)``.

    When the atlas lines equal the scored run's own train lines, ``fit`` (the already loaded train
    split) is returned as-is, so the default path is bit-identical to the plain retrieval baseline. Otherwise the scored run's
    split is copied with both arms' train lists replaced by the atlas lines and loaded through
    ``data.load_responses`` (paper union semantics + leak guard); its "train" role is the atlas.

    Note: the non-own path re-reads the scored run's data (h5ads) a second time; the val/test rows
    that come back with it are discarded.
    """
    if resolved.is_own(scored_splits):
        sp, reused = fit, True
    else:
        atlas_splits = dict(scored_splits)
        for mod, prefix in D.MODALITY_PREFIX.items():
            atlas_splits[f"{prefix}_train_cell_lines"] = list(resolved.lines[mod])
        resp = D.load_responses(scored_run, genes, atlas_splits)
        if "train" not in resp:
            raise ValueError(f"atlas {resolved.name!r} ({resolved.atlas_id}) has no rows")
        sp, reused = resp["train"], False
    M = np.asarray(sp.M).astype(str)
    report = {**resolved.report(), "reused_fit": reused,
              "n_rows": {m: int((M == m).sum()) for m in D.MODALITY_PREFIX}}
    return sp, report
