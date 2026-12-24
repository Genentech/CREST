"""Embed arbitrary (perturbation, cell line) conditions with a run's checkpoint via ``crest.api``.

``crest.api.CREST(run_dir)`` loads ``best.ckpt``, rebuilds W and refits the CCLE-PCA context with
the run's own holdout (``ccle_pca_meta.json``), so it follows whatever split the run was trained
on; it accepts CREST, MSE and WMSE runs (same architecture). A PertOmni-style run is loaded with
``crest.baselines.pertomni.PertOmniEncoder`` (same embedding interface). Conditions the encoder cannot embed
(perturbation outside the vocabulary / fingerprint table, cell line without context) are masked
and counted rather than raising, so callers report coverage.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def load_encoder(run: str, device: str = "cpu"):
    """The run's frozen encoder: :class:`crest.baselines.pertomni.PertOmniEncoder` for a PertOmni-style run,
    else :class:`crest.api.CREST`."""
    from crest.baselines.pertomni import PertOmniEncoder, is_pertomni_run

    if is_pertomni_run(run):
        return PertOmniEncoder(run, device=device)
    from crest.api import CREST

    return CREST(run, device=device)


def known_compounds(enc) -> set[str]:
    return set(pd.read_parquet(enc.config.data.compound_fp_path).index.astype(str))


def embed_conditions(enc, perts, cells, mods, *, batch: int = 1024) -> tuple[np.ndarray, np.ndarray]:
    """``(Z [n, d] float32, NaN rows where not embeddable; ok [n] bool)``; each unique condition once."""
    perts, cells, mods = (np.asarray(x).astype(str) for x in (perts, cells, mods))
    bad = sorted(set(mods) - {"gene", "compound"})
    if bad:
        raise ValueError(f"unknown modality {bad}: expected 'gene' or 'compound'")
    cell_ok = set(map(str, enc.cell_lines))
    gene_ok = set(map(str, enc.perturbation_genes))
    cmp_ok = known_compounds(enc) if (mods == "compound").any() else set()
    ok = np.array([(c in cell_ok) and ((p in gene_ok) if m == "gene" else (p in cmp_ok))
                   for p, c, m in zip(perts, cells, mods)], dtype=bool)
    Z = None
    for mod in ("gene", "compound"):
        rows = np.where(ok & (mods == mod))[0]
        if not len(rows):
            continue
        uniq, inv = np.unique(np.stack([perts[rows], cells[rows]], 1), axis=0, return_inverse=True)
        inv = np.asarray(inv).reshape(-1)
        if mod == "gene":
            Zu = enc.embed_geneko(list(uniq[:, 0]), list(uniq[:, 1]), batch=batch)
        else:
            Zu = enc.embed_compound(list(uniq[:, 0]), list(uniq[:, 1]), lincs_names=True, batch=batch)
        if Z is None:
            Z = np.full((len(perts), Zu.shape[1]), np.nan, np.float32)
        Z[rows] = Zu[inv]
    if Z is None:
        raise ValueError("no embeddable conditions")
    return Z, ok
