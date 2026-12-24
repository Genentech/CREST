"""Score TabICL's cross-cell-line predictions through the shared systema scorer.

TabICL is fit per arm -- one in-context regressor over gene-KO rows (``lincs_pca`` features),
another over compound rows (Morgan) -- so its predictions arrive as two parquets. This
concatenates them into one ``(perturbation, cell_line) x genes`` frame (asserting both arms share
the 10,174-gene axis and no key) and scores it once, so `combined` / `gene` / `compound` come off
the same pass with the same group masks as every other family.

The parquets are ~3 GB per seed. A compact equivalent (not in the public deposit) is one npz
per seed, :func:`compact_path` (``<exp-root>/tabicl_gradedv2_direct_s<seed>_lincspca/eval/pred/
tabicl_direct_lincspca.npz``), in the classical baselines' layout (``genes`` plus, per arm,
``<arm>_keys`` / ``<arm>_Yhat`` / ``<arm>_comp`` / ``<arm>_mean``). TabICL predicts 128
response-PCA components and inverts them, so ``Yhat`` is that float32 component matrix (recovered
exactly by projecting each parquet onto the refit response PCA) and ``comp`` / ``mean`` the affine
basis the parquet was inverted through (least-squares fit of the parquet on ``[Yhat, 1]``).
:func:`load_pred_frame` rebuilds the frame to within 1.5e-13 absolute of the parquets (not bitwise:
the summation order of the original matmul is not reproducible), and :func:`combined_frame` falls
back to it when the parquets are absent.

``--mode direct`` is the only mode; it is written as readout ``direct_lincspca`` under
``<exp-root>/tabicl_gradedv2_direct_s<seed>_lincspca/eval/systema/`` and stamped headline.
``--pert-repr`` is accepted for compatibility (``lincs_pca`` only, see
:mod:`crest.baselines.featurization`).

Usage (CPU, after the prediction jobs land; one call per fold K and seed)::

    $PY -m crest.baselines.tabicl.score_tabicl --mode direct --seed 42 \
        --exp-root $CREST_EXP_ROOT/_tabicl/cv5_sK --split-run $CREST_EXP_ROOT/_baselines/cv5_sK
"""
from __future__ import annotations

import argparse
import glob
import os

import numpy as np
import pandas as pd

from crest.baselines.featurization import PERT_REPR, REPR_TAG, add_pert_repr_arg
from crest.eval._paths import exp_root as _exp_root
from crest.eval.systema.score_predictions import (
    _CELL, _PERT, load_run_context, print_table, score_and_persist,
)

ARMS = ("gene", "compound")
# tfm_baseline names the parquet after the mode: "direct" -> tabicl.
METHOD_FILE = {"direct": "tabicl"}


def arm_dir(exp_root: str, arm: str, mode: str, seed) -> str:
    """Where a single arm's prediction job wrote its parquet.

    Only the gene arm carries the featurization tag; the compound arm is Morgan-fingerprinted and
    its run dir is untagged.
    """
    tag = REPR_TAG if arm == "gene" else ""
    return os.path.join(exp_root, f"tabicl_gradedv2_{arm}_{mode}_s{seed}{tag}")


def load_arm(exp_root: str, arm: str, mode: str, seed) -> pd.DataFrame:
    """The one prediction parquet a (arm, mode, seed) cell produced."""
    pat = os.path.join(arm_dir(exp_root, arm, mode, seed), "eval", "pred",
                       f"*_{METHOD_FILE[mode]}.parquet")
    hits = sorted(glob.glob(pat))
    if len(hits) != 1:
        raise SystemExit(f"expected exactly one prediction parquet at {pat}, found {len(hits)}")
    df = pd.read_parquet(hits[0])
    if list(df.index.names) != [_PERT, _CELL]:
        raise SystemExit(
            f"{hits[0]} has index names {df.index.names}, expected ({_PERT}, {_CELL}). This is the "
            "old positional index — re-run the prediction job with the current tfm_baseline.py.")
    print(f"[load] {arm:8} {df.shape}  {hits[0]}", flush=True)
    return df


def compact_path(exp_root: str, mode: str, seed) -> str:
    """The compact npz holding both arms of a (mode, seed)."""
    return os.path.join(exp_root, f"tabicl_gradedv2_{mode}_s{seed}{REPR_TAG}", "eval", "pred",
                        f"tabicl_{mode}{REPR_TAG}.npz")


def load_pred_frame(npz_path: str) -> pd.DataFrame:
    """Rebuild the combined prediction frame (gene rows, then compound rows) from a compact npz.

    No refitting: each arm's block is ``<arm>_Yhat @ <arm>_comp + <arm>_mean`` in float64, the
    product ``PCA.inverse_transform`` formed when tfm_baseline wrote the parquet. Mirrors
    :func:`crest.baselines.classical.classical_baselines.load_pred_frame`.
    """
    z = np.load(npz_path, allow_pickle=False)
    genes = [str(g) for g in z["genes"]]
    rows, blocks = [], []
    for arm in ARMS:
        if f"{arm}_keys" not in z.files:
            raise SystemExit(f"{npz_path} has no {arm} block")
        rows.extend((str(p), str(c)) for p, c in z[f"{arm}_keys"])
        blocks.append(z[f"{arm}_Yhat"].astype(np.float64) @ z[f"{arm}_comp"].astype(np.float64)
                      + z[f"{arm}_mean"].astype(np.float64))
    idx = pd.MultiIndex.from_tuples(rows, names=[_PERT, _CELL])
    if idx.duplicated().any():
        raise SystemExit(f"{npz_path}: duplicate (perturbation, cell_line) keys across arms")
    return pd.DataFrame(np.vstack(blocks), index=idx, columns=genes)


def _have_parquets(exp_root: str, mode: str, seed) -> bool:
    return all(glob.glob(os.path.join(arm_dir(exp_root, a, mode, seed), "eval", "pred",
                                      f"*_{METHOD_FILE[mode]}.parquet")) for a in ARMS)


def combined_frame(exp_root: str, mode: str, seed) -> pd.DataFrame:
    """Both arms' predictions concatenated into one frame: from the per-arm parquets when present,
    else from the compact npz at :func:`compact_path`."""
    npz = compact_path(exp_root, mode, seed)
    if not _have_parquets(exp_root, mode, seed) and os.path.isfile(npz):
        out = load_pred_frame(npz)
        print(f"[load] compact {out.shape}  {npz}", flush=True)
        return out
    frames = {a: load_arm(exp_root, a, mode, seed) for a in ARMS}
    g, c = frames["gene"], frames["compound"]
    if list(g.columns) != list(c.columns):
        raise SystemExit("gene and compound arms disagree on the gene axis; refusing to concatenate")
    out = pd.concat([g, c])
    dup = out.index.duplicated().sum()
    if dup:
        raise SystemExit(f"{dup} duplicate (perturbation, cell_line) keys across arms")
    print(f"[concat] {out.shape}  gene={len(g)} compound={len(c)}", flush=True)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--mode", choices=list(METHOD_FILE), required=True)
    ap.add_argument("--seed", required=True)
    ap.add_argument("--split-run", required=True,
                    help="dir carrying the split's config.yaml + splits.json "
                         "(e.g. $CREST_EXP_ROOT/_baselines/cv5_s1)")
    ap.add_argument("--exp-root", default=None, help="default: $CREST_EXP_ROOT")
    ap.add_argument("--out-run", default=None,
                    help="where to persist (default: <exp-root>/tabicl_gradedv2_<mode>_s<seed>_lincspca)")
    ap.add_argument("--top-k-de", type=int, default=20)
    add_pert_repr_arg(ap)
    x = ap.parse_args()

    exp_root = str(_exp_root(x.exp_root))
    split_run = x.split_run
    tag = REPR_TAG
    out_run = x.out_run or os.path.join(exp_root, f"tabicl_gradedv2_{x.mode}_s{x.seed}{tag}")

    pred = combined_frame(exp_root, x.mode, x.seed)
    ctx = load_run_context(split_run, genes=[str(g) for g in pred.columns])

    # The featurization tag goes into `readout` as well as `method`, so differently-featurized
    # artifacts are never averaged together. `headline` is stamped here at write time.
    res = score_and_persist(
        pred, ctx, method=f"tabicl_{x.mode}{tag}", readout=f"{x.mode}{tag}",
        headline=(x.mode == "direct"), seed=x.seed,
        out_root=os.path.join(out_run, "eval", "systema"), dir_name=f"{x.mode}{tag}",
        top_k_de=x.top_k_de,
        params={"model": "tabicl", "mode": x.mode, "pert_repr": PERT_REPR, "n_estimators": 8,
                "n_ctx": 0, "y_comps": 128, "arms_concatenated": list(ARMS),
                "split_run": split_run},
    )
    print_table(res, label=f"tabicl {x.mode}{tag} s{x.seed}")
    print(f"wrote {res['out_dir']}", flush=True)


if __name__ == "__main__":
    main()
