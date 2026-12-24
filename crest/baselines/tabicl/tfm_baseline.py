"""TabICL baseline for perturbation-response prediction, scored with systema PearsonΔ.

General task form this serves:

    Input  X = feature vector of a (context, perturbation) pair
    Output Y = the perturbation's expression profile (log-fold-change over genes)

TabICL / TabPFN are *single-output* in-context regressors, so a high-dimensional Y is
handled by fitting one estimator per response-PCA component and inverse-transforming
back to gene space. A single regressor instance is reused across all components with
``kv_cache=True`` (constructor arg, tabicl>=2.1), so the ~30k-row training context is
encoded once and reused for every component — the loop is not the bottleneck; raw scale
is. This module is TabICL-only by design: no TabPFN branch.

The reusable unit is :func:`fit_predict_tabicl`, which takes plain
``(X_train, Y_train, X_query)`` arrays and is therefore dataset-agnostic — feed it from
any instance of the task form. The ``__main__`` CLI is a thin wrapper over an ``.npz``
whose contract (``Zb``/``Sb``/``Zq``/``Pb``/``kept_conds``/``common_genes``/``kept_syms``/``seed``)
is written by :mod:`crest.baselines.tabicl.build_tabicl_arrays`.

**This script predicts; it does not score the cross-cell-line benchmark.** It writes one LFC
prediction parquet per method under ``--pred-dir``, indexed by ``(perturbation, cell_line)``, and
:mod:`crest.baselines.tabicl.score_tabicl` scores it afterwards in the main crest env — routing through
``crest.eval.systema.score_predictions``, the same scorer every other model family goes through, which is
what gives TabICL per-cell-line rows, all three gene-set families, and a ``combined`` arm.

Needs ``tabicl`` importable, which ``environment.yml`` pins (2.1.1); the same environment runs
the scorer. Export ``HF_HOME`` before import so the checkpoint downloads somewhere you can write.
Run it as a batch job on a GPU node: one call per arm, fold and seed.

Example (cross-cell-line: predict, then score, same interpreter)
----------------------------------------------------------------
    HF_HOME=$HOME/.cache/huggingface \\
    $PY -m crest.baselines.tabicl.tfm_baseline \\
        --arrays arrays/gene_seed42.npz --y-comps 128 --device cuda \\
        --pred-dir $RUN/eval/pred --out $RUN/eval/tabicl_timings.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

# TabICL constructor defaults used for the paper's TabICL baseline. kv_cache=True lives
# here (constructor arg in tabicl>=2.1). device / n_estimators / random_state are
# overridden per call.
TABICL_DEFAULTS = dict(
    n_estimators=8, norm_methods=None, feat_shuffle_method="latin",
    outlier_threshold=4.0, batch_size=8, kv_cache=True, model_path=None,
    allow_auto_download=True,
    checkpoint_version="tabicl-regressor-v2-20260212.ckpt", device=None,
    use_amp="auto", use_fa3="auto", offload_mode="auto", random_state=42,
    verbose=False,
)


def _make_tabicl(device: str, n_estimators: int, seed: int):
    """Instantiate one TabICL regressor with the paper's defaults (TABICL_DEFAULTS)."""
    from tabicl import TabICLRegressor
    kw = dict(TABICL_DEFAULTS)
    kw.update(device=device, n_estimators=n_estimators, random_state=seed)
    return TabICLRegressor(**kw)


def _ckpt_fingerprint(X_train, Y_train, X_query):
    """Cheap identity of a component loop, so a resume cannot cross-contaminate configs.

    Shapes alone are not enough: two cells with different ``n_ctx``/``y_comps`` at the same seed can
    still share every shape and differ only in the target values.
    """
    h = hashlib.sha1()
    for arr in (X_train, Y_train, X_query):
        a = np.ascontiguousarray(arr)
        h.update(str(a.shape).encode())
        h.update(np.asarray(a.reshape(-1)[:4096], dtype=np.float32).tobytes())
    return h.hexdigest()


def _fit_predict_components(model, X_train, Y_train, X_query, *, progress_every=16,
                            ckpt_path=None):
    """Fit one regressor per target column and predict the query set.

    The SAME ``model`` instance is reused across all columns; because ``X_train`` is
    constant, TabICL's cached training-context KV is reused for every component (this is
    what makes the per-component loop affordable).

    This loop is the ENTIRE runtime of a cell and the caller prints nothing until it returns,
    so it reports its own progress: without it a multi-hour job is indistinguishable from a
    hung one, and the walltime for the full grid is chosen by reading these ETAs.

    ``ckpt_path`` makes the loop RESUMABLE. Without it any kill — walltime, scancel,
    preemption, node failure — loses the whole cell no matter how far it got, which has
    already destroyed a completed multi-hour compound fit once. The checkpoint is the
    (n_query, n_comp) float32 coord matrix plus the next component index: ~19 MB for the
    compound arm, written atomically every ``progress_every`` components.

    Parameters
    ----------
    X_train, Y_train : (n_ctx, d), (n_ctx, n_comp)
    X_query : (n_query, d)
    progress_every : int
        Emit an elapsed/ETA line every this many components (0 disables).
    ckpt_path : str | Path | None
        Resume from / save to this npz. None disables checkpointing entirely.

    Returns
    -------
    (n_query, n_comp) predicted target components.
    """
    n_comp = Y_train.shape[1]
    out = np.zeros((X_query.shape[0], n_comp), dtype=np.float32)
    start = 0

    ckpt_path = Path(ckpt_path) if ckpt_path else None
    fp = _ckpt_fingerprint(X_train, Y_train, X_query) if ckpt_path else None
    if ckpt_path and ckpt_path.exists():
        try:
            ck = np.load(ckpt_path, allow_pickle=False)
            if str(ck["fingerprint"]) == fp and ck["out"].shape == out.shape:
                out = ck["out"].astype(np.float32)
                start = int(ck["next_j"])
                print(f"    [ckpt] resuming from {ckpt_path} at component {start}/{n_comp}",
                      flush=True)
            else:
                print(f"    [ckpt] ignoring {ckpt_path}: fingerprint/shape mismatch "
                      f"(different config), starting from 0", flush=True)
        except Exception as e:                      # a truncated write must not be fatal
            print(f"    [ckpt] unreadable checkpoint {ckpt_path} ({e}); starting from 0",
                  flush=True)

    def save(next_j):
        tmp = ckpt_path.with_suffix(ckpt_path.suffix + ".tmp")
        # Hand savez an open handle, not a path: given a path not ending in `.npz` it
        # silently appends one, and the rename below would then chase a file that isn't there.
        with open(tmp, "wb") as fh:
            np.savez(fh, out=out, next_j=np.int64(next_j), fingerprint=np.str_(fp))
        os.replace(tmp, ckpt_path)                  # atomic: never a half-written ckpt

    if start >= n_comp:
        return out

    t0 = time.time()
    for j in range(start, n_comp):
        model.fit(X_train, Y_train[:, j].astype(np.float32).ravel())
        out[:, j] = np.asarray(model.predict(X_query), dtype=np.float32).ravel()
        done = j + 1
        if progress_every and (done % progress_every == 0 or done == n_comp):
            el = time.time() - t0
            n_done = done - start
            print(f"    [comp] {done}/{n_comp}  elapsed={el / 60:.1f}m  "
                  f"eta={(el / n_done * (n_comp - done)) / 60:.1f}m", flush=True)
            if ckpt_path:
                save(done)
    return out


def fit_predict_tabicl(
    X_train, Y_train, X_query, *,
    y_pca=128, x_pca=None, n_ctx=None,
    n_estimators=8, device="cuda", seed=42, verbose=False, ckpt_path=None,
):
    """Predict expression profiles for query (context, perturbation) pairs with TabICL.

    Dataset-agnostic: pass the feature matrices and response profiles directly.

    PCA on Y_train -> TabICL per component -> inverse PCA.

    Parameters
    ----------
    X_train : (n_train, d)   train/bank features = [context_repr || perturbation_repr]
    Y_train : (n_train, n_genes)  train response profiles (LFC over genes)
    X_query : (n_query, d)   query features (held-out contexts/perturbations)
    y_pca : int              response-PCA components (the single-output loop length)
    x_pca : int | None       optional feature-count reduction (not needed for TabICL at
                             <=768-d; kept for generality / TabPFN-style ceilings)
    n_ctx : int | None       subsample the in-context train set to this many rows — the
                             primary COST lever (full scale can exceed a 4h walltime)
    n_estimators : int       TabICL ensemble size (8 default; drop to 4 to cut cost).
    device : str             "cuda" | "cpu".
    seed : int               controls the n_ctx subsample RNG, PCA, and TabICL random_state.
    ckpt_path : str | Path | None
        Resume/save file for the per-component loop. Cheap insurance: the loop is the whole
        runtime and is otherwise all-or-nothing on any kill.

    Returns
    -------
    (n_query, n_genes) predicted LFC profiles (float64).
    """
    X_train = np.asarray(X_train, np.float32)
    Y_train = np.asarray(Y_train, np.float32)
    X_query = np.asarray(X_query, np.float32)

    # z-score X on TRAIN, apply to both (leakage-free feature scaling).
    xs = StandardScaler().fit(X_train)
    Xb = xs.transform(X_train).astype(np.float32)
    Xq = xs.transform(X_query).astype(np.float32)
    if x_pca:
        xp = PCA(n_components=min(x_pca, Xb.shape[1], Xb.shape[0] - 1),
                 random_state=seed).fit(Xb)
        Xb = xp.transform(Xb).astype(np.float32)
        Xq = xp.transform(Xq).astype(np.float32)

    target = Y_train.astype(np.float64)

    # Cost lever: bound the in-context set (rows already span the training contexts).
    if n_ctx and Xb.shape[0] > n_ctx:
        rng = np.random.default_rng(seed)
        sel = rng.choice(Xb.shape[0], size=n_ctx, replace=False)
        Xb = Xb[sel]
        target = target[sel]

    # Response-PCA fit on TRAIN responses ONLY (never fit on test/all — leakage).
    py = PCA(n_components=min(y_pca, target.shape[1], target.shape[0] - 1),
             random_state=seed).fit(target)
    Yb = py.transform(target).astype(np.float32)

    reg = _make_tabicl(device, n_estimators, seed)          # ONE instance
    Yq = _fit_predict_components(reg, Xb, Yb, Xq,           # reused across components
                                 ckpt_path=ckpt_path)
    pred = py.inverse_transform(Yq).astype(np.float64)
    if verbose:
        print(f"  [tabicl:direct] ctx={Xb.shape} comps={Yb.shape[1]} "
              f"query={Xq.shape[0]}", flush=True)
    return pred


def pred_index(kept_conds):
    """Index for a prediction frame, from the array producer's `kept_conds` labels.

    Two label shapes are in the wild:

    - **Cross-cell-line LINCS arrays**: ``"<row-ordinal>+<pert>+<ACH-id>"``, one row per
      (perturbation, cell line). These become a **(perturbation, cell_line) MultiIndex**, which is
      what ``crest.eval.systema.score_predictions`` joins on. The middle field is re-joined rather
      than taken as ``p[1]``, because compound names may themselves contain ``+``.
    - **Single-cell-line perturb-seq arrays**: the GEARS condition ``"<GENE>+ctrl"``. These keep
      the ``p[0]`` index (the gene symbol).

    Getting the first case wrong is silent: on a 3-field label ``c.split("+")[0]`` returns the row
    ordinal ("0", "1", ...) and drops the cell line entirely. That still scores against a
    positionally-indexed truth frame and is meaningless to any scorer that joins on keys.
    """
    parts = [str(c).split("+") for c in kept_conds]
    if all(len(p) >= 3 for p in parts):
        return pd.MultiIndex.from_arrays(
            [["+".join(p[1:-1]) for p in parts], [p[-1] for p in parts]],
            names=["perturbation", "cell_line"],
        )
    return [p[0] for p in parts]


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arrays", required=True,
                    help="npz with Zb,Sb,Zq[,Pb,kept_conds,common_genes,kept_syms,"
                         "query,seed,run] -- written by crest.baselines.tabicl.build_tabicl_arrays)")
    ap.add_argument("--y-comps", type=int, default=128,
                    help="response-PCA components (the per-component loop length)")
    ap.add_argument("--x-pca", type=int, default=0,
                    help="optional feature-count reduction (0 = none)")
    ap.add_argument("--n-ctx", type=int, default=0,
                    help="subsample the in-context train set to N rows (0 = all) — "
                         "the primary cost/walltime lever")
    ap.add_argument("--n-estimators", type=int, default=8,
                    help="TabICL ensemble size (8 default; 4 cuts cost)")
    ap.add_argument("--device", default="cuda", help="cuda | cpu")
    ap.add_argument("--seed", type=int, default=None,
                    help="overrides any 'seed' baked into the npz (array builders write one, so "
                         "without this a seed sweep would silently run the same seed N times)")
    ap.add_argument("--out", required=True, help="results json path (timings + params)")
    ap.add_argument("--pred-dir", required=True,
                    help="write the LFC prediction parquet here; score it afterwards in the crest "
                         "env with crest.baselines.tabicl.score_tabicl")
    ap.add_argument("--ckpt-dir", default=None,
                    help="resume/save dir for the per-component loop (default: <pred-dir>/ckpt). "
                         "The loop is the whole runtime and is otherwise all-or-nothing on any "
                         "kill. Pass 'none' to disable.")
    a = ap.parse_args()

    z = np.load(a.arrays, allow_pickle=True)
    Zb = z["Zb"].astype(np.float32)
    Sb = z["Sb"].astype(np.float32)
    Zq = z["Zq"].astype(np.float32)
    common = [str(g) for g in z["common_genes"]]
    kept_conds = [str(c) for c in z["kept_conds"]]
    dataset = str(z["query"]) if "query" in z else "unknown"
    seed = a.seed if a.seed is not None else (int(z["seed"]) if "seed" in z else 42)
    run = str(z["run"]) if "run" in z else "unknown"
    print(f"[load] {a.arrays}: Zb={Zb.shape} Sb={Sb.shape} Zq={Zq.shape} "
          f"dataset={dataset} seed={seed} run={run}", flush=True)

    index = pred_index(kept_conds)

    def to_df(pred):
        return pd.DataFrame(pred, index=index, columns=common)

    results = {"run": run, "query": dataset, "seed": seed, "model": "tabicl",
               "n_bank": int(Sb.shape[0]), "n_query": int(len(kept_conds)),
               "bank_gene_space": int(Sb.shape[1]),
               "y_comps": a.y_comps, "x_pca": a.x_pca, "n_ctx": a.n_ctx,
               "n_estimators": a.n_estimators, "device": a.device,
               "score": "none", "methods": {}, "seconds": {}}

    pred_dir = Path(a.pred_dir)
    pred_dir.mkdir(parents=True, exist_ok=True)

    def record(name, pred_lfc, secs=None):
        df = to_df(pred_lfc)
        results["methods"][name] = {}
        if secs is not None:
            results["seconds"][name] = round(float(secs), 1)
        print(f"  {name:16} " + (f"  ({secs:.1f}s)" if secs is not None else ""), flush=True)
        dest = pred_dir / f"{dataset}_seed{seed}_{name}.parquet"
        df.to_parquet(dest)
        results.setdefault("pred", {})[name] = str(dest)
        print(f"    wrote {dest}  {df.shape}", flush=True)

    # Checkpoint dir: default alongside the predictions so a resubmitted cell finds its own
    # partial work without extra plumbing in the batch script.
    if a.ckpt_dir == "none":
        ckpt_dir = None
    elif a.ckpt_dir:
        ckpt_dir = Path(a.ckpt_dir)
    else:
        ckpt_dir = pred_dir / "ckpt"
    if ckpt_dir:
        ckpt_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    ckpt = (ckpt_dir / f"{dataset}_seed{seed}_direct_comps.npz") if ckpt_dir else None
    pred = fit_predict_tabicl(
        Zb, Sb, Zq, y_pca=a.y_comps, x_pca=(a.x_pca or None),
        n_ctx=(a.n_ctx or None), n_estimators=a.n_estimators, device=a.device,
        seed=seed, verbose=True, ckpt_path=ckpt)
    record("tabicl", pred, secs=time.time() - t0)
    # The parquet is now on disk, so the coord checkpoint is dead weight (~19 MB/cell).
    if ckpt is not None and ckpt.exists():
        ckpt.unlink()

    out = os.path.abspath(a.out)
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    json.dump(results, open(out, "w"), indent=2)
    print(f"\n[done] wrote {out}", flush=True)


if __name__ == "__main__":
    main()
