"""Build ``cell_line_context/`` from a DepMap CCLE expression matrix and Model.csv.

For whoever has the raw DepMap files. The data release's context was built from DepMap 24Q4
(``OmicsExpressionProteinCodingGenesTPMLogp1BatchCorrected.csv`` and ``Model.csv``); another
release gives other embeddings (a warning says so), and trained models and scores will not match
the paper's.

What is written (see :mod:`crest.data.cell_line_context`):

* ``cell_lines.csv`` -- ``ModelID``, ``StrippedCellLineName``, ``CellLineName`` of the Model.csv rows the paper's
  cell-line names resolve through (Model.csv order, so ties resolve as with the full file);
* ``<setting>.npz`` -- for each PCA setting the paper's code uses (:data:`SETTINGS`) and each paper split
  (:data:`SPLITS`: the default split and the five cross-validation splits, which hold out different lines), the
  embedding :class:`crest.data.cell_line_embeddings.CellLineEmbeddings` computes from the raw file,
  for the paper's cell lines only;
* ``settings.json`` (the index), ``provenance.json`` (sha256 of the inputs), ``README.md``,
  ``SHA256SUMS.txt``.

The paper's cell lines are the ``obs.cell_line`` values of the data config's 100 LINCS h5ads, its
validation/test line names, and the Perturb-seq transfer line K562.

Usage::

    python -m crest.data_prep.build_cell_line_context --ccle Omics...BatchCorrected.csv \\
        --model-csv Model.csv [--inputs $CREST_SHARED_DATA] [--out $CREST_SHARED_DATA/cell_line_context]
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from crest.data.cell_line_context import PAPER_CCLE_SHA256, context_dir, setting_id
from crest.data_prep.build_inputs import config_h5ads, data_config
from crest.data.cell_line_embeddings import CellLineEmbeddings
from crest.data.cell_line_mapper import DEFAULT_ALIASES, CellLineMapper, _normalize

#: The Perturb-seq line (K562) kept in the shipped context for embedding single-cell screens,
#: and the names it arrives under.
TRANSFER_NAMES = ["K562", "K562_Adamson"]
TRANSFER_IDS = ["ACH-000551"]

#: The paper's splits: ``None`` = the default data config, else a ``crest/configs/splits/<name>.yaml`` override.
SPLITS: list[str | None] = [None] + [f"cv5_s{k}" for k in range(1, 6)]

#: The PCA settings of the paper's code paths; the holdout comes from :func:`_holdout`, per split.
SETTINGS = [
    {"pca_components": 512, "standardize": False,
     "used_by": ["crest.train (recipes final, mse, wmse; every seed and scaling run)",
                 "crest.api"]},
    {"pca_components": 512, "standardize": True,
     "used_by": ["crest.baselines.classical.classical_baselines (and its scaling cells)",
                 "crest.baselines.tabicl.build_tabicl_arrays"]},
]

README = """\
# cell_line_context/

Cell line embeddings that CREST takes as input, for the paper's {n_lines} cell lines.

Each embedding is a PCA of CCLE gene expression (DepMap 24Q4, consortium release). There are 12 files named
`pca512_<setting>_<hash>.npz`: two settings (`center`, used by CREST; `zscore`, used by the baselines) for each
of six splits (the default split and `cv5_s1` ... `cv5_s5`). Each split leaves its own held-out cell lines out of
the PCA fit. Each file holds `model_id` (DepMap IDs) and `embedding` ({n_lines} x 512, float32).

- `settings.json`: which file belongs to which split and setting, and the held-out lines
- `cell_lines.csv`: DepMap ID, short name and full name of the {n_lines} lines
- `provenance.json`: checksums of the DepMap source files

Point CREST at this folder with `CREST_CELL_LINE_CONTEXT` (or set `CREST_SHARED_DATA` to the `data/` folder).

The DepMap files are not redistributed. To rebuild from them:

    python -m crest.data_prep.build_cell_line_context --ccle <...BatchCorrected.csv> --model-csv <Model.csv>
"""


def paper_cell_line_names(inputs: Path) -> list[str]:
    """Every cell-line name the paper's datasets, splits and transfer pass to the mapper."""
    import anndata as ad

    names: set[str] = set(TRANSFER_NAMES)
    for rel in (p for paths in config_h5ads().values() for p in paths):
        a = ad.read_h5ad(inputs / rel, backed="r")
        names.update(map(str, a.obs["cell_line"].unique()))
        a.file.close()
    d = data_config()
    for k in ("perturbseq_val_cell_lines", "perturbseq_test_cell_lines",
              "compound_val_cell_lines", "compound_test_cell_lines"):
        names.update(map(str, d.get(k) or []))
    return sorted(names)


def _holdout(mapper: CellLineMapper, split: str | None = None) -> list[str]:
    """The PCA holdout of a paper split: its gene-arm val + test lines, as DepMap IDs.

    crest.train computes it this way (and records it in ``ccle_pca_meta.json``); the baselines take val + test
    of both arms from ``splits.json``, where the compound arm follows the gene-arm lists (datamodule), so the
    set is the same. The data config's own ``compound_*`` lists are not what training uses.
    """
    d = data_config([f"+splits={split}"] if split else None)
    names = list(d.perturbseq_val_cell_lines) + list(d.perturbseq_test_cell_lines)
    return sorted({mapper.map(n) or n for n in names})


def _sha(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(1 << 23):
            h.update(block)
    return h.hexdigest()


def build(ccle: Path, model_csv: Path, inputs: Path, out: Path) -> dict:
    """Write the context for the paper's cell lines and PCA settings into ``out``."""
    out.mkdir(parents=True, exist_ok=True)
    mapper = CellLineMapper(str(model_csv))
    names = paper_cell_line_names(inputs)
    ids = {mapper.map(n) for n in names} | set(TRANSFER_IDS)
    ids.discard(None)

    model = pd.read_csv(model_csv, usecols=["ModelID", "StrippedCellLineName", "CellLineName"])
    keys = {_normalize(n) for n in names} | {_normalize(t) for a, t in DEFAULT_ALIASES.items() if a in names}
    keep = model["StrippedCellLineName"].map(_normalize).isin(keys) | model["ModelID"].isin(ids)
    model[keep].to_csv(out / "cell_lines.csv", index=False)

    index, rows = {}, []
    for split in SPLITS:
        for s in SETTINGS:
            holdout = _holdout(mapper, split)
            sid = setting_id(s["pca_components"], s["standardize"], holdout)
            if sid in index:                          # another split with the same holdout
                index[sid]["splits"].append(split or "default")
                continue
            emb = CellLineEmbeddings(str(ccle), pca_components=s["pca_components"],
                                     standardize=s["standardize"], holdout_cell_lines=holdout, source="raw")
            rows = [cl for cl in emb.cell_lines if cl in ids]
            np.savez(out / f"{sid}.npz", model_id=np.array(rows),
                     embedding=np.stack([emb.get(cl) for cl in rows]).astype(np.float32))
            index[sid] = {"pca_components": s["pca_components"], "standardize": s["standardize"],
                          "holdout_cell_lines": holdout, "file": f"{sid}.npz", "n_cell_lines": len(rows),
                          "splits": [split or "default"], "used_by": s["used_by"],
                          "sha256": _sha(out / f"{sid}.npz")}
            print(f"[cell_line_context] {split or 'default'} {sid}: {len(rows)} cell lines x "
                  f"{s['pca_components']}", flush=True)
    ccle_sha, model_sha = _sha(Path(ccle)), _sha(Path(model_csv))
    (out / "settings.json").write_text(json.dumps(index, indent=2) + "\n")
    (out / "provenance.json").write_text(json.dumps({
        "ccle_expression": {"name": Path(ccle).name, "sha256": ccle_sha},
        "model_csv": {"name": Path(model_csv).name, "sha256": model_sha},
        "ids_without_ccle_profile": sorted(ids - set(rows))}, indent=2) + "\n")
    table = "".join(f"| `{v['file']}` | {v['pca_components']} components, "
                    f"{'per-gene z-score then PCA' if v['standardize'] else 'centred PCA'}, "
                    f"split {', '.join(v['splits'])}: {', '.join(v['used_by'])} |\n" for v in index.values())
    (out / "README.md").write_text(README.format(
        release="24Q4 (consortium release)" if ccle_sha == PAPER_CCLE_SHA256 else "(unrecorded release)",
        ccle_name=Path(ccle).name, ccle_sha=ccle_sha, model_name=Path(model_csv).name,
        model_sha=model_sha, rows=table, n_map=int(keep.sum()), n_lines=len(rows)))
    files = sorted(p.name for p in out.iterdir() if p.is_file() and p.name != "SHA256SUMS.txt")
    (out / "SHA256SUMS.txt").write_text("".join(f"{_sha(out / f)}  {f}\n" for f in files))
    print(f"[cell_line_context] {len(names)} names -> {len(ids)} DepMap IDs "
          f"({len(ids - set(rows))} without a CCLE profile); {int(keep.sum())} mapping rows -> {out}")
    return index


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ccle", type=Path, required=True)
    ap.add_argument("--model-csv", type=Path, required=True)
    ap.add_argument("--inputs", type=Path, default=None,
                    help="the built LINCS inputs (default $CREST_SHARED_DATA, else <repo>/inputs)")
    ap.add_argument("--out", type=Path, default=None,
                    help="default $CREST_CELL_LINE_CONTEXT, else <inputs>/cell_line_context")
    args = ap.parse_args(argv)
    from crest.eval._paths import shared_data

    build(args.ccle, args.model_csv, args.inputs or shared_data(), args.out or context_dir())


if __name__ == "__main__":
    main()
