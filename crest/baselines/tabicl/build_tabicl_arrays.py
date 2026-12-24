"""Build the TabICL npz arrays (gene-KO or compound) for the LINCS graded-v2 cross-cell-line split.

Features mirror ``crest/baselines/classical/classical_baselines.py``: the perturbation is the
``lincs_pca`` gene-KO embedding (``classical_baselines.build_lincs_gene_embedding``, used as-is --
it already is PCA coordinates) or the Morgan fingerprint reduced by PCA-256 for compounds, and the
cell line is the leakage-free CCLE-PCA-512 embedding (val+test cell lines held out of the fit).
The gene space is exactly the final run's ``logfc_predictions.pq`` columns.

One arm per invocation: the gene array (default) lands in ``arrays_lincspca/``; ``--compound``
builds the compound array, which does not depend on the gene featurization, into the untagged
``arrays/``. ``score_tabicl.arm_dir`` reads them the same way. ``--pert-repr`` is accepted for
compatibility (``lincs_pca`` only).

Usage, from the crest repo root::

    source activate.sh
    $PY -m crest.baselines.tabicl.build_tabicl_arrays --out-dir "$CREST_OUT_DIR"              # gene arm
    $PY -m crest.baselines.tabicl.build_tabicl_arrays --compound --out-dir "$CREST_OUT_DIR"   # compound arm
    # another fold: --base-run $CREST_EXP_ROOT/_baselines/cv5_sK --gene-space-run $CREST_EXP_ROOT/cv5_sK_final_s85

Reads (read-only):
  - ``<exp-root>/_baselines/cv5_s1/{config.yaml,splits.json}``  (the shared split artifact; ``--base-run``)
  - ``<exp-root>/cv5_s1_final_s85/eval/logfc_predictions.pq``  (schema only: the output gene space;
    ``--gene-space-run``)
Writes ``lincs_gradedv2_{gene|compound}.npz`` under ``--out-dir`` (default
``<exp-root>/_tabicl/<split>/arrays[_lincspca]``, ``<split>`` = the base run's directory name).
"""
import argparse
import os
import json

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from sklearn.decomposition import PCA

PERT_PCA = 256

from crest.eval._paths import exp_root                                   # noqa: E402
from crest.eval.systema.knn_response_predict import _load_raw_s          # noqa: E402
from crest.eval.systema.evaluate import load_run_data_cfg                # noqa: E402
# MORGAN is imported so both families read the fingerprints from the same $CREST_SHARED_DATA root.
from crest.baselines.featurization import REPR_TAG, add_pert_repr_arg  # noqa: E402
from crest.baselines.classical.classical_baselines import (  # noqa: E402
    MORGAN, build_lincs_gene_embedding,
)
from crest.data.cell_line_embeddings import CellLineEmbeddings    # noqa: E402


def default_out_dir(exp_root: str, compound: bool = False, split: str = "cv5_s1") -> str:
    """Where arrays land when ``--out-dir`` is not given: ``<exp-root>/_tabicl/<split>/arrays_lincspca``
    for the gene arm, the untagged ``arrays`` for the compound arm."""
    tag = "" if compound else REPR_TAG
    return os.path.join(exp_root, "_tabicl", split, f"arrays{tag}")


def build(base_run: str, gene_space_run: str, out_dir: str, morgan: str,
          compound: bool = False) -> None:
    """Write ``lincs_gradedv2_compound.npz`` (``compound``) or ``lincs_gradedv2_gene.npz`` into
    ``out_dir``."""
    os.makedirs(out_dir, exist_ok=True)

    # ---- 1. gene space: EXACT same output space as the final CREST run / classical baselines ----
    logfc_path = f"{gene_space_run}/eval/logfc_predictions.pq"
    schema = pq.ParquetFile(logfc_path).schema_arrow
    genes = [n for n in schema.names if n not in ("perturbation", "cell_line")]
    print(f"[genes] {len(genes)} output genes (gene-space run schema, metadata-only read)", flush=True)

    # ---- 2. split config + cell-line assignment ----
    # Resolving load, not yaml.safe_load: ccle_expression_path / depmap_model_csv_path are
    # written as ${.ccle_root}/... and ${.shared_data}/... and Hydra saves interpolations
    # unresolved, so a plain yaml load would feed CellLineEmbeddings a literal "${...}"
    # string. See crest.eval.systema.evaluate.load_run_data_cfg.
    cfg = load_run_data_cfg(base_run)
    # None means "no config found at all". Subscripting it below would raise
    # `TypeError: 'NoneType' object is not subscriptable`, which names neither the split artifact
    # nor the file that is missing from it.
    if cfg is None:
        raise FileNotFoundError(
            f"no data config in the split artifact {base_run}: expected {base_run}/config.yaml or "
            f"{base_run}/.hydra/config.yaml (pass --base-run if the split lives elsewhere)"
        )
    splits = json.load(open(f"{base_run}/splits.json"))

    # ---- 3. raw per-(pert,cell) response matrices, train/test, both modalities, from the h5ads ----
    raw = _load_raw_s(base_run, genes, splits)
    Strain, Ptr, Ctr, Mtr = raw["train"]
    Stest, Pte, Cte, Mte = raw["test"]
    print(f"[raw] train rows={len(Ptr)} (gene={int((Mtr=='gene').sum())} "
          f"compound={int((Mtr=='compound').sum())})  "
          f"test rows={len(Pte)} (gene={int((Mte=='gene').sum())} "
          f"compound={int((Mte=='compound').sum())})", flush=True)
    leak = set(map(str, Ctr)) & set(map(str, Cte))
    assert not leak, f"LEAKAGE: train/test cell lines overlap: {sorted(leak)}"

    # ---- 4. leakage-free CCLE-PCA-512 context (holdout = val UNION test ACH ids, from splits.json) ----
    holdout = set(
        splits.get("perturbseq_val_cell_lines", []) + splits.get("perturbseq_test_cell_lines", [])
        + splits.get("compound_val_cell_lines", []) + splits.get("compound_test_cell_lines", [])
    )
    emb = CellLineEmbeddings(cfg["ccle_expression_path"], pca_components=512,
                             standardize=bool(cfg.get("ccle_standardize", False)),
                             holdout_cell_lines=list(holdout))
    have_cell = set(emb.cell_lines)
    print(f"[ccle] {len(have_cell)} cell lines embedded (dim={emb.dim}); "
          f"{len(holdout)} held out of the PCA fit (val+test ACH ids)", flush=True)

    # ---- 5. perturbation representations ----
    # morgan_df/mgidx back the compound arm (``--compound``); gene_df/gpidx the gene arm.
    morgan_df = pd.read_parquet(morgan); mgidx = set(map(str, morgan_df.index))
    # Data-derived gene-KO embedding, built by the classical path's own function so the two
    # families cannot drift apart. Strain/Ptr/Mtr are train-only, so the test cells' responses
    # never enter the average -- this is the intended mirror of the deep model's learned
    # per-gene token, not leakage (see build_lincs_gene_embedding's docstring).
    lincs_emb, lincs_d = build_lincs_gene_embedding(Strain, Ptr, Mtr, PERT_PCA)
    # As a DataFrame the coverage filter and .loc gather below need no special-casing.
    gene_df = pd.DataFrame.from_dict(lincs_emb, orient="index")
    print(f"[pert] lincs_pca gene embedding: {gene_df.shape[0]} KOs x {lincs_d} dims "
          f"(train-cell-line means, then PCA)", flush=True)
    gpidx = set(map(str, gene_df.index))

    def pertsrc(mod):
        return (gene_df, gpidx) if mod == "gene" else (morgan_df, mgidx)

    for mod in (["compound"] if compound else ["gene"]):
        tr = np.where(Mtr == mod)[0]
        te = np.where(Mte == mod)[0]
        if len(tr) == 0 or len(te) == 0:
            print(f"[{mod}] no train or test rows, skipping", flush=True)
            continue
        n_tr0, n_te0 = len(tr), len(te)
        src, srcidx = pertsrc(mod)

        # perturbation-embedding coverage filter
        ktr = [i for i in tr if str(Ptr[i]) in srcidx]
        kte = [i for i in te if str(Pte[i]) in srcidx]
        cov_tr = 100.0 * len(ktr) / n_tr0
        cov_te = 100.0 * len(kte) / n_te0

        Ptr_m = src.loc[[str(Ptr[i]) for i in ktr]].to_numpy(np.float32)
        Pte_m = src.loc[[str(Pte[i]) for i in kte]].to_numpy(np.float32)

        # cell-line-embedding coverage filter
        cv_tr = [emb.get(c) if c in have_cell else None for c in Ctr[ktr]]
        cv_te = [emb.get(c) if c in have_cell else None for c in Cte[kte]]
        mtr = [i for i, v in enumerate(cv_tr) if v is not None]
        mte = [i for i, v in enumerate(cv_te) if v is not None]
        ktr_f = [ktr[i] for i in mtr]; kte_f = [kte[i] for i in mte]
        Ptr_m = Ptr_m[mtr]; Pte_m = Pte_m[mte]
        Ctr_v = np.stack([cv_tr[i] for i in mtr])
        Cte_v = np.stack([cv_te[i] for i in mte])

        n_tr, n_te = len(ktr_f), len(kte_f)
        print(f"[{mod}] pert-embedding coverage: train {len(ktr)}/{n_tr0} ({cov_tr:.1f}%), "
              f"test {len(kte)}/{n_te0} ({cov_te:.1f}%);  "
              f"after cell-embedding filter: train {n_tr}/{len(ktr)}, test {n_te}/{len(kte)}", flush=True)

        if mod == "gene":
            # The embedding already is PCA coordinates; re-fitting PCA would rotate it away from
            # the classical family's identical features.
            Ptr_p, Pte_p = Ptr_m, Pte_m
        else:
            pp = PCA(n_components=min(PERT_PCA, Ptr_m.shape[1], n_tr - 1), random_state=0).fit(Ptr_m)
            Ptr_p, Pte_p = pp.transform(Ptr_m), pp.transform(Pte_m)
        Zb = np.hstack([Ptr_p, Ctr_v]).astype(np.float32)
        Zq = np.hstack([Pte_p, Cte_v]).astype(np.float32)
        Sb = Strain[ktr_f].astype(np.float32)
        Sq = Stest[kte_f].astype(np.float32)
        Pb = np.array([str(Ptr[i]) for i in ktr_f])
        kept_syms = [str(Pte[i]) for i in kte_f]
        kept_cells = [str(Cte[i]) for i in kte_f]
        # tfm_baseline.pred_index() turns these labels into the prediction frame's index, and for
        # the single-cell-line shape it falls back to `c.split("+")[0]`; compute_pearson_delta then
        # does `.loc[pert]` per index value, which REQUIRES a unique index. A gene KO'd in 3 test cell lines (or a compound id that
        # happens to itself contain a literal "+", which DOES occur in this Morgan/compound
        # namespace -- caught by the assertion below on a first pass) would otherwise collide.
        # Fix: put the row index FIRST, before any "+", so split("+")[0] is always exactly
        # str(j) -- unique by construction, independent of what characters pert/cell contain.
        kept_conds = [f"{j}+{kept_syms[j]}+{kept_cells[j]}" for j in range(n_te)]
        split_idx = [c.split("+")[0] for c in kept_conds]
        assert len(set(split_idx)) == len(split_idx), \
            "split('+')[0] of kept_conds not unique per row -- would break compute_pearson_delta's .loc[pert]"

        npz_path = f"{out_dir}/lincs_gradedv2_{mod}.npz"
        np.savez_compressed(
            npz_path,
            Zb=Zb, Sb=Sb, Zq=Zq, Sq=Sq, Pb=Pb,
            kept_syms=np.array(kept_syms), kept_conds=np.array(kept_conds),
            common_genes=np.array(genes),
            query=f"lincs_gradedv2_{mod}", seed=42, run=base_run,
        )
        print(f"[{mod}] wrote {npz_path}: Zb={Zb.shape} Sb={Sb.shape} Zq={Zq.shape} Sq={Sq.shape} "
              f"n_genes={len(genes)}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--exp-root", default=None, help="default: $CREST_EXP_ROOT")
    ap.add_argument("--base-run", default=None,
                    help="split artifact dir (default <exp-root>/_baselines/cv5_s1)")
    ap.add_argument("--gene-space-run", "--car1l2-run", dest="gene_space_run", default=None,
                    help="run whose eval/logfc_predictions.pq defines the output gene space "
                         "(default <exp-root>/cv5_s1_final_s85; --car1l2-run is an alias)")
    ap.add_argument("--out-dir", default=None,
                    help="where the npz files go (default <exp-root>/_tabicl/<split>/arrays[_lincspca], "
                         "<split> = the base run's directory name). Sandbox with CREST_OUT_DIR.")
    ap.add_argument("--morgan", default=str(MORGAN))
    add_pert_repr_arg(ap)
    ap.add_argument("--compound", action="store_true",
                    help="build the COMPOUND array (Morgan fingerprints) instead of the gene array; "
                         "defaults to the untagged arrays/ directory")
    x = ap.parse_args()

    x.exp_root = str(exp_root(x.exp_root))
    base_run = x.base_run or f"{x.exp_root}/_baselines/cv5_s1"
    gene_space_run = x.gene_space_run or f"{x.exp_root}/cv5_s1_final_s85"
    split = os.path.basename(os.path.normpath(base_run))
    out_dir = x.out_dir or default_out_dir(x.exp_root, x.compound, split)
    build(base_run, gene_space_run, out_dir, x.morgan, x.compound)


if __name__ == "__main__":
    main()
