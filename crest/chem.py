"""Compound featurization: the Morgan count fingerprints CREST's compound encoder was trained on.

``morgan_fingerprints`` reproduces every row of the shipped ``compound_morgan_fp.parquet`` exactly
(27,839/27,839 LINCS compounds, from their first non-empty ``canonical_smiles`` in
``compoundinfo_beta.txt``): an RDKit hashed Morgan **count** fingerprint, radius 3, 2,048 bits, on
the molecule exactly as parsed. No salt stripping, standardization, chirality or feature
invariants: each of those changes the fingerprint and breaks the match.

The parquet was built with RDKit 2026.03.3 and reproduces with 2026.09.1.
"""
from __future__ import annotations

from typing import Sequence

import numpy as np

MORGAN_RADIUS = 3
MORGAN_BITS = 2048


def morgan_fingerprints(smiles: Sequence[str]) -> np.ndarray:
    """``[n, 2048]`` float32 Morgan count fingerprints, one row per SMILES string.

    Raises ``ValueError`` listing every SMILES that RDKit cannot parse (never a zero row: the
    model saw no all-zero fingerprint in training) and ``ImportError`` if RDKit is not installed.
    """
    try:
        from rdkit import Chem, RDLogger
        from rdkit.Chem import rdFingerprintGenerator
    except ImportError as e:  # pragma: no cover - exercised only without rdkit
        raise ImportError("SMILES input needs RDKit: conda install -c conda-forge rdkit "
                          "(or pip install rdkit)") from e
    smiles = [smiles] if isinstance(smiles, str) else list(smiles)
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=MORGAN_RADIUS, fpSize=MORGAN_BITS)
    out = np.zeros((len(smiles), MORGAN_BITS), np.float32)
    bad = []
    RDLogger.DisableLog("rdApp.*")
    try:
        for i, s in enumerate(smiles):
            mol = Chem.MolFromSmiles(s) if isinstance(s, str) and s else None
            if mol is None:
                bad.append(f"{i}: {s!r}")
                continue
            out[i] = gen.GetCountFingerprintAsNumPy(mol)
    finally:
        RDLogger.EnableLog("rdApp.*")
    if bad:
        shown = ", ".join(bad[:10]) + (" ..." if len(bad) > 10 else "")
        raise ValueError(f"{len(bad)} SMILES could not be parsed: {shown}")
    return out
