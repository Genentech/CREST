"""Write a LINCS run's CCLE-PCA projection (``ccle_pca.npz``) next to its checkpoint.

The crest-models archive already holds ``ccle_pca.npz`` for every shipped run; this is for your own runs, or to
rebuild them. It refits the run's CCLE-PCA exactly as training did (the run's ``data.ccle_pca_components`` and
``data.ccle_standardize``, with the held-out lines from its ``ccle_pca_meta.json``) on a DepMap CCLE expression
matrix, and stores the fitted projection (:class:`crest.data.context_projection.ContextProjection`). With the
paper's matrix (DepMap 24Q4, consortium release) it reproduces the shipped context vectors.

Usage::

    python -m crest.data_prep.export_context_projection --run models/lincs/<run> \\
        --ccle Omics...BatchCorrected.csv [--out <run>/ccle_pca.npz]

Perturb-seq folds get ``context_pca.npz`` from :func:`crest.eval.expert_bench.fold.build_fold` itself.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from omegaconf import OmegaConf

from crest.data.ccle_loader import CCLELoader
from crest.data.cell_line_context import PAPER_CCLE_SHA256
from crest.data.context_projection import ContextProjection, from_ccle_loader


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def run_projection(run_dir: str | Path, ccle: str | Path) -> ContextProjection:
    """Refit ``run_dir``'s CCLE-PCA on ``ccle`` and return the projection."""
    run_dir, ccle = Path(run_dir), Path(ccle)
    cfgp = run_dir / "config.yaml"
    if not cfgp.exists():
        cfgp = run_dir / ".hydra" / "config.yaml"
    d = OmegaConf.load(cfgp).data
    holdout = json.loads((run_dir / "ccle_pca_meta.json").read_text()).get("holdout_cell_lines", [])
    loader = CCLELoader(str(ccle), pca_components=int(d.ccle_pca_components),
                        standardize=bool(d.get("ccle_standardize", False)), holdout_cell_lines=holdout).fit()
    sha = _sha256(ccle)
    if sha != PAPER_CCLE_SHA256:
        print(f"note: {ccle.name} is not the paper's CCLE matrix (DepMap 24Q4); the projection will not "
              "reproduce the shipped context")
    return from_ccle_loader(loader, source=ccle.name, source_sha256=sha)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--run", required=True, help="run directory (config.yaml + ccle_pca_meta.json)")
    ap.add_argument("--ccle", required=True, help="DepMap OmicsExpressionProteinCodingGenesTPMLogp1BatchCorrected.csv")
    ap.add_argument("--out", help="default: <run>/ccle_pca.npz")
    a = ap.parse_args()
    proj = run_projection(a.run, a.ccle)
    out = Path(a.out or Path(a.run) / "ccle_pca.npz")
    proj.save(out)
    print(f"wrote {out}: {proj.dim} components over {len(proj.features)} genes "
          f"(fit on {proj.info['n_fit']} cell lines)")


if __name__ == "__main__":
    main()
