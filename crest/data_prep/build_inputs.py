"""Build CREST's bulk inputs from the public LINCS 2020 files (step 2 of "Building the inputs").

Reads the four files ``fetch_inputs.sh`` downloads and writes every file the composed data config
names, at the paths it expects::

    <out>/lincs/h5ad/LINCS2020xpr.<cell>_96h.z_score.h5ad        19 CRISPR-KO lines
    <out>/lincs/h5ad/LINCS2020cp.<cell>_24h_10uM.z_score.h5ad    81 compound lines
    <out>/lincs/compound_morgan_fp.parquet                      27,839 compounds x 2,048
    <out>/lincs/compoundinfo_beta.txt                           as downloaded
    <out>/SHA256SUMS.txt

No DepMap file is involved: the cell-line context ships in ``data/cell_line_context/``
(:mod:`crest.data.cell_line_context`).

Processing (deterministic; no randomness, no thresholds beyond those listed):

1. **Gene axis.** The 10,174 BING genes: ``geneinfo_beta.txt`` rows whose ``feature_space`` is
   ``landmark`` or ``best inferred``, in the gctx's own row order, labelled by ``gene_symbol``.
2. **Signatures.** ``siginfo_beta.txt`` rows present in the gctx, by ``pert_type``: ``trt_xpr``
   (CRISPR KO) at ``pert_itime == "96 h"``, ``trt_cp`` (compounds) at ``"24 h"`` and
   ``pert_idose == "10 uM"``, one file per ``cell_iname``. Rows are read in gctx order.
3. **Replicate collapse.** Level-5 values are already replicate-collapsed (MODZ) z-scores. Where
   one perturbation still has several signatures in a cell line (several sgRNA sets or batches),
   they are averaged (float32 mean) into one row, ordered by first appearance.
4. **Compounds** are named by ``cmap_name`` and kept only if they have a fingerprint (step 5).
5. **Fingerprints.** :func:`crest.chem.morgan_fingerprints` of each ``cmap_name``'s first non-empty
   ``canonical_smiles`` in ``compoundinfo_beta.txt``; the 4 SMILES RDKit cannot parse are dropped.

Each h5ad has ``X`` float32 (perturbations x genes), ``obs.perturbation`` (gene symbol or
``cmap_name``, also the obs index), ``obs.cell_line`` (``cell_iname``) and ``var_names`` = genes.

Usage::

    python -m crest.data_prep.build_inputs --raw RAW_DIR [--out OUT_DIR]
        [--steps fingerprints,h5ad,copy,sums]

``--out`` defaults to ``$CREST_SHARED_DATA``, else ``<repo>/inputs``. The fingerprint step needs
RDKit; the others need h5py, anndata and pandas.
"""
from __future__ import annotations

import argparse
import hashlib
import os
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd

GCTX = "level5_beta_all_n1201944x12328.gctx"
BING = ("landmark", "best inferred")
XPR_TIME = "96 h"
CP_TIME, CP_DOSE = "24 h", "10 uM"
MIN_COMPOUNDS = 10


def _log(msg: str) -> None:
    print(f"[build_inputs {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _cell_token(cell_iname: str) -> str:
    """File-name token for a LINCS cell line (``A375.311`` -> ``A375_311``)."""
    return str(cell_iname).replace(".", "_").replace(" ", "").replace("/", "-")


CONFIG_DIR = Path(__file__).resolve().parents[1] / "configs"
_SENTINEL = "/crest-shared-data-sentinel"


def data_config(overrides: list[str] | None = None):
    """The composed ``data`` config node, exactly as ``crest.train`` builds it (default: no overrides;
    e.g. ``["+splits=cv5_s1"]`` for a cross-validation split)."""
    from hydra import compose, initialize_config_dir

    with initialize_config_dir(config_dir=str(CONFIG_DIR), version_base="1.3"):
        return compose(config_name="config", overrides=list(overrides or [])).data


def config_h5ads() -> dict[str, list[str]]:
    """``{"perturbseq_paths": [...], "compound_paths": [...]}``: the h5ads the data config names, as paths
    relative to ``$CREST_SHARED_DATA`` (resolved against a sentinel root, so no bulk data is touched)."""
    old = os.environ.get("CREST_SHARED_DATA")
    os.environ["CREST_SHARED_DATA"] = _SENTINEL
    try:
        d = data_config()
        return {k: [str(p).removeprefix(_SENTINEL + "/") for p in d[k]]
                for k in ("perturbseq_paths", "compound_paths")}
    finally:
        if old is None:
            os.environ.pop("CREST_SHARED_DATA", None)
        else:
            os.environ["CREST_SHARED_DATA"] = old


def target_h5ads() -> dict[str, list[str]]:
    """``{"xpr": [cell tokens], "cp": [cell tokens]}`` named by the composed data config."""
    h = config_h5ads()
    return {"xpr": [Path(p).name.removeprefix("LINCS2020xpr.").removesuffix("_96h.z_score.h5ad")
                    for p in h["perturbseq_paths"]],
            "cp": [Path(p).name.removeprefix("LINCS2020cp.").removesuffix("_24h_10uM.z_score.h5ad")
                   for p in h["compound_paths"]]}


# ------------------------------------------------------------------------------------------------
# Fingerprints
# ------------------------------------------------------------------------------------------------
def build_fingerprints(compoundinfo: Path, out_path: Path) -> pd.DataFrame:
    """Morgan count fingerprints of each compound's first non-empty SMILES; unparseable ones dropped."""
    from rdkit import Chem, RDLogger

    from crest.chem import MORGAN_BITS, morgan_fingerprints

    ci = pd.read_csv(compoundinfo, sep="\t", low_memory=False)
    valid = ci["canonical_smiles"].map(lambda s: isinstance(s, str) and s.strip() not in ("", '""'))
    ci = ci[valid].drop_duplicates(subset=["cmap_name"])
    RDLogger.DisableLog("rdApp.*")
    parses = ci["canonical_smiles"].map(lambda s: Chem.MolFromSmiles(s) is not None)
    RDLogger.EnableLog("rdApp.*")
    _log(f"fingerprints: {len(ci)} compounds with SMILES, {int((~parses).sum())} unparseable "
         f"({', '.join(ci.loc[~parses, 'cmap_name'].astype(str))})")
    ci = ci[parses]
    fp = pd.DataFrame(morgan_fingerprints(ci["canonical_smiles"].tolist()),
                      index=pd.Index(ci["cmap_name"].astype(str).tolist(), name="cmap_name"),
                      columns=[f"fp_{i}" for i in range(MORGAN_BITS)])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fp.to_parquet(out_path)
    _log(f"wrote {out_path} {fp.shape}")
    return fp


# ------------------------------------------------------------------------------------------------
# LINCS h5ads
# ------------------------------------------------------------------------------------------------
def bing_genes(geneinfo: Path, gctx_gene_ids: list[str]) -> tuple[np.ndarray, list[str]]:
    """Positions (in gctx gene order) and symbols of the BING genes; a repeated symbol keeps its first."""
    g = pd.read_csv(geneinfo, sep="\t", low_memory=False)
    g["gene_id"] = g["gene_id"].astype(str)
    lut = g.set_index("gene_id")
    pos, sym, seen = [], [], set()
    for i, gid in enumerate(gctx_gene_ids):
        if gid in lut.index and lut.at[gid, "feature_space"] in BING:
            s = str(lut.at[gid, "gene_symbol"])
            if s not in seen:
                pos.append(i)
                sym.append(s)
                seen.add(s)
    return np.asarray(pos, dtype=int), sym


def _collapse(values: np.ndarray, labels: list[str], genes: list[str]) -> pd.DataFrame:
    """Perturbation x gene frame; signatures sharing a label are averaged, first appearance first."""
    df = pd.DataFrame(values.astype(np.float32, copy=False), index=labels, columns=genes)
    if df.index.duplicated().any():
        df = df.groupby(level=0, sort=False).mean().astype(np.float32)
    return df


def _write_h5ad(df: pd.DataFrame, cell_line: str, out_path: Path) -> None:
    import anndata as ad

    index = df.index.astype(str)
    adata = ad.AnnData(
        X=df.to_numpy(dtype=np.float32),
        obs=pd.DataFrame({"perturbation": index, "cell_line": cell_line}, index=index),
        var=pd.DataFrame(index=df.columns.astype(str)),
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    adata.write_h5ad(out_path)


def build_h5ads(raw: Path, out: Path, fp_names: set[str]) -> None:
    """Write the CRISPR-KO and compound h5ads the data config names (module docstring, steps 1-4)."""
    import h5py

    targets = target_h5ads()
    sig = pd.read_csv(raw / "siginfo_beta.txt", sep="\t", low_memory=False)
    with h5py.File(raw / GCTX, "r") as f:
        sig_ids = [x.decode() for x in f["0/META/COL/id"][:]]
        gene_ids = [x.decode() for x in f["0/META/ROW/id"][:]]
        mat = f["0/DATA/0/matrix"]                      # (signatures, genes) float32, never loaded whole
        gene_pos, genes = bing_genes(raw / "geneinfo_beta.txt", gene_ids)
        _log(f"gctx {mat.shape} {mat.dtype}; {len(genes)} BING genes")
        row_of = {s: i for i, s in enumerate(sig_ids)}
        sig = sig[sig["sig_id"].isin(row_of)].copy()
        sig["_row"] = sig["sig_id"].map(row_of).astype(int)
        sig["_cell"] = sig["cell_iname"].map(_cell_token)

        def rows(sub: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray]:
            sub = sub.sort_values("_row", kind="stable")
            return sub, mat[sub["_row"].to_numpy(), :][:, gene_pos]

        xpr = sig[sig["pert_type"] == "trt_xpr"].dropna(subset=["cell_iname", "pert_itime", "cmap_name"])
        xpr = xpr[xpr["pert_itime"] == XPR_TIME]
        for cell in targets["xpr"]:
            sub, vals = rows(xpr[xpr["_cell"] == cell])
            df = _collapse(vals, sub["cmap_name"].astype(str).tolist(), genes)
            (cell_line,) = sub["cell_iname"].astype(str).unique()
            path = out / "lincs" / "h5ad" / f"LINCS2020xpr.{cell}_96h.z_score.h5ad"
            _write_h5ad(df, cell_line, path)
            _log(f"wrote {path.name} ({len(sub)} signatures -> {df.shape[0]} genes knocked out)")

        cp = sig[sig["pert_type"] == "trt_cp"].dropna(
            subset=["cell_iname", "pert_itime", "cmap_name", "pert_idose"])
        cp = cp[(cp["pert_itime"] == CP_TIME) & (cp["pert_idose"] == CP_DOSE)]
        for cell in targets["cp"]:
            sub, vals = rows(cp[cp["_cell"] == cell])
            df = _collapse(vals, sub["cmap_name"].astype(str).tolist(), genes)
            df = df[df.index.isin(fp_names)]
            if len(df) < MIN_COMPOUNDS:
                raise RuntimeError(f"{cell}: {len(df)} fingerprinted compounds < {MIN_COMPOUNDS}")
            (cell_line,) = sub["cell_iname"].astype(str).unique()
            path = out / "lincs" / "h5ad" / f"LINCS2020cp.{cell}_24h_10uM.z_score.h5ad"
            _write_h5ad(df, cell_line, path)
            _log(f"wrote {path.name} ({len(sub)} signatures -> {df.shape[0]} compounds)")


# ------------------------------------------------------------------------------------------------
# Copies and checksums
# ------------------------------------------------------------------------------------------------
def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(1 << 23):
            h.update(block)
    return h.hexdigest()


def copy_inputs(raw: Path, out: Path) -> None:
    """compoundinfo_beta.txt, as downloaded (the compound MoA annotation of Figures 2 and S2)."""
    dest = out / "lincs" / "compoundinfo_beta.txt"
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(raw / "compoundinfo_beta.txt", dest)
    _log(f"copied {raw / 'compoundinfo_beta.txt'} -> {dest}")


def write_sums(out: Path) -> Path:
    """``SHA256SUMS.txt`` over every built file, sorted by path, in ``sha256sum -c`` format."""
    rels = sorted(p.relative_to(out).as_posix() for p in out.rglob("*")
                  if p.is_file() and p.name != "SHA256SUMS.txt" and "raw" not in p.relative_to(out).parts)
    path = out / "SHA256SUMS.txt"
    path.write_text("".join(f"{sha256(out / r)}  {r}\n" for r in rels))
    _log(f"wrote {path} ({len(rels)} files)")
    return path


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", type=Path, required=True, help="directory fetch_inputs.sh wrote to")
    ap.add_argument("--out", type=Path, default=None,
                    help="default: $CREST_SHARED_DATA, else <repo>/inputs")
    ap.add_argument("--steps", default="fingerprints,h5ad,copy,sums",
                    help="comma-separated subset of fingerprints,h5ad,copy,sums")
    args = ap.parse_args(argv)
    root = Path(__file__).resolve().parents[2]
    out = args.out or Path(os.environ.get("CREST_SHARED_DATA") or root / "inputs")
    steps = set(args.steps.split(","))
    fp_path = out / "lincs" / "compound_morgan_fp.parquet"
    t0 = time.time()
    if "fingerprints" in steps:
        build_fingerprints(args.raw / "compoundinfo_beta.txt", fp_path)
    if "h5ad" in steps:
        build_h5ads(args.raw, out, set(pd.read_parquet(fp_path, columns=[]).index.astype(str)))
    if "copy" in steps:
        copy_inputs(args.raw, out)
    if "sums" in steps:
        write_sums(out)
    _log(f"done in {time.time() - t0:.0f} s -> {out}")


if __name__ == "__main__":
    main()
