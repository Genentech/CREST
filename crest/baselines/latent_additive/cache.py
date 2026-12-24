"""Cache CREST's exact train/val/test rows and inputs as flat arrays for the Latent Additive baseline.

The arrays come from CREST's own data module (``crest.train._build_datamodule``) built from a CREST
run's resolved ``config.yaml``, so the baseline sees the same rows, targets, KO vocabulary, Morgan
fingerprints and per-split CCLE PCA context (val+test lines held out of the PCA fit) as CREST and its
matched MSE/WMSE models. Nothing is re-derived from the source h5ads here.

Layout of ``<out>/`` (one ``.npy`` per array so training can memory-map them)::

    meta.json                         gene names, KO vocab, compound + context tables' names, counts
    config.yaml splits.json ccle_pca_meta.json      copied/written as for a CREST run
    comp_fp.npy   [C, 2048]           Morgan count fingerprints of every compound row's compound
    ctx.npy       [L, 512]            CCLE PCA context of every cell line that has rows
    <split>_X.npy        [N, G]       level-5 z-scores (target)
    <split>_arm.npy      [N] int8     0 = gene KO, 1 = compound
    <split>_comp.npy     [N] int32    row into comp_fp (-1 for gene rows / compounds without a fingerprint)
    <split>_ctx.npy      [N] int32    row into ctx (-1: no context -> zeros, as in CREST)
    <split>_ko_indptr.npy, <split>_ko_indices.npy   CSR of KO-vocab indices per row (empty for compounds)
    <split>_keys.parquet               perturbation, cell_line (ACH id), arm

Row order per split is the gene arm then the compound arm, each in dataset order -- the order of CREST's
sequential test loader, and so of its ``eval/logfc_predictions.pq``.

Usage (CPU; loads every LINCS h5ad, so run it as a batch job with ~90 GB of memory)::

    $PY -m crest.baselines.latent_additive.cache --run-config <CREST run>/config.yaml --out <cache dir>
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)

SPLITS = ("train", "val", "test")


def _arm_arrays(ds, arm: int, vocab_index: dict, comp_index: dict, ctx_index: dict):
    perts = np.asarray(ds.perturbations).astype(str)
    cls = np.asarray(ds.cell_lines).astype(str)
    X = np.asarray(ds.logfc, dtype=np.float32)
    n = len(perts)
    indptr = np.zeros(n + 1, dtype=np.int64)
    indices: list[int] = []
    comp = np.full(n, -1, dtype=np.int32)
    if arm == 0:
        for i, p in enumerate(perts):
            for g in p.split("+"):  # same parsing as GeneKODataset._pert_indicator
                j = vocab_index.get(g)
                if j is not None:
                    indices.append(j)
            indptr[i + 1] = len(indices)
    else:
        for i, p in enumerate(perts):
            comp[i] = comp_index.get(p, -1)
    ctx = np.array([ctx_index.get(c, -1) for c in cls], dtype=np.int32)
    keys = pd.DataFrame({"perturbation": perts, "cell_line": cls, "arm": np.full(n, arm, dtype=np.int8)})
    return X, indptr, np.asarray(indices, dtype=np.int32), comp, ctx, keys


def _concat_csr(parts):
    indptr = [np.zeros(1, dtype=np.int64)]
    indices = []
    offset = 0
    for ip, ix in parts:
        indptr.append(ip[1:] + offset)
        indices.append(ix)
        offset += len(ix)
    return np.concatenate(indptr), (np.concatenate(indices) if indices else np.zeros(0, np.int32))


def build_cache(run_config: str | Path, out: str | Path) -> dict:
    from omegaconf import OmegaConf

    from crest.train import _build_datamodule, _write_split_sidecars

    run_config = Path(run_config)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    cfg = OmegaConf.load(run_config)
    dm, holdout_ach, fp_dim = _build_datamodule(cfg)
    _write_split_sidecars(str(out), dm, holdout_ach)
    shutil.copyfile(run_config, out / "config.yaml")

    vocab = list(dm.pert_gene_names)
    vocab_index = {g: i for i, g in enumerate(vocab)}
    genes = list(dm.output_gene_names)

    # Compound table: every compound appearing in any compound split, with CREST's fingerprint lookup.
    fp_lookup = None
    comp_names: list[str] = []
    for s in SPLITS:
        ds = getattr(dm, f"{s}_compound")
        if ds is not None:
            fp_lookup = ds.fp_lookup
            comp_names += [p for p in np.asarray(ds.perturbations).astype(str)]
    comp_names = sorted(set(comp_names))
    have_fp = [c for c in comp_names if c in fp_lookup] if fp_lookup is not None else []
    comp_index = {c: i for i, c in enumerate(have_fp)}
    comp_fp = (np.stack([np.asarray(fp_lookup[c], dtype=np.float32) for c in have_fp])
               if have_fp else np.zeros((0, fp_dim or 2048), np.float32))

    # Context table: the same CCLE PCA embedding dict CREST's datasets hold.
    ctx_lookup = None
    for s in SPLITS:
        for arm in ("perturbseq", "compound"):
            ds = getattr(dm, f"{s}_{arm}")
            if ds is not None:
                ctx_lookup = ds.ccle_embeddings
                break
        if ctx_lookup is not None:
            break
    cl_names = sorted({c for s in SPLITS for arm in ("perturbseq", "compound")
                       if (ds := getattr(dm, f"{s}_{arm}")) is not None
                       for c in np.asarray(ds.cell_lines).astype(str)})
    have_ctx = [c for c in cl_names if c in ctx_lookup]
    ctx_index = {c: i for i, c in enumerate(have_ctx)}
    ctx = np.stack([np.asarray(ctx_lookup[c], dtype=np.float32) for c in have_ctx])

    np.save(out / "comp_fp.npy", comp_fp)
    np.save(out / "ctx.npy", ctx)
    counts: dict = {}
    for s in SPLITS:
        parts = []
        for arm, attr in ((0, "perturbseq"), (1, "compound")):
            ds = getattr(dm, f"{s}_{attr}")
            if ds is not None and len(ds) > 0:
                parts.append(_arm_arrays(ds, arm, vocab_index, comp_index, ctx_index))
        X = np.concatenate([p[0] for p in parts])
        n_nan = int(np.isnan(X).sum())
        if n_nan:
            raise ValueError(
                f"{s}: {n_nan} NaN targets. Upstream LatentAdditive's loss cannot mask them; decide on the "
                "masked-loss deviation from upstream before training.")
        indptr, indices = _concat_csr([(p[1], p[2]) for p in parts])
        keys = pd.concat([p[5] for p in parts], ignore_index=True)
        np.save(out / f"{s}_X.npy", X)
        np.save(out / f"{s}_arm.npy", keys["arm"].to_numpy(np.int8))
        np.save(out / f"{s}_comp.npy", np.concatenate([p[3] for p in parts]))
        np.save(out / f"{s}_ctx.npy", np.concatenate([p[4] for p in parts]))
        np.save(out / f"{s}_ko_indptr.npy", indptr)
        np.save(out / f"{s}_ko_indices.npy", indices)
        keys.to_parquet(out / f"{s}_keys.parquet")
        gene_rows = keys["arm"].to_numpy() == 0
        counts[s] = {
            "rows": int(len(keys)), "gene_rows": int(gene_rows.sum()), "compound_rows": int((~gene_rows).sum()),
            "gene_rows_no_vocab_ko": int((np.diff(indptr)[gene_rows] == 0).sum()),
            "compound_rows_no_fp": int((np.concatenate([p[3] for p in parts])[~gene_rows] < 0).sum()),
            "rows_no_context": int((np.concatenate([p[4] for p in parts]) < 0).sum()),
            "duplicate_keys": int(keys.duplicated(["perturbation", "cell_line"]).sum()),
            "cell_lines": sorted(keys["cell_line"].unique().tolist()),
        }
        log.info(f"{s}: {counts[s]}")
    meta = {
        "run_config": str(run_config), "genes": genes, "ko_vocab": vocab, "compounds": have_fp,
        "context_cell_lines": have_ctx, "n_fp_bits": int(comp_fp.shape[1]), "ctx_dim": int(ctx.shape[1]),
        "holdout_cell_lines": sorted(set(holdout_ach)), "split_manifest": dm.split_manifest, "counts": counts,
    }
    with open(out / "meta.json", "w") as f:
        json.dump(meta, f, indent=1)
    return meta


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--run-config", required=True, help="resolved config.yaml of a CREST cv5 run")
    ap.add_argument("--out", required=True)
    x = ap.parse_args()
    os.environ.setdefault("CREST_ROOT", str(Path(__file__).resolve().parents[3]))
    meta = build_cache(x.run_config, x.out)
    print(json.dumps(meta["counts"], indent=1))


if __name__ == "__main__":
    main()
