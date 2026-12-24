"""Classical ML baselines (ridge / random forest / XGBoost) for L1000 response prediction, per modality.

Features ``x = [pert_emb || CCLE-PCA]``:

* gene-KO perturbation -> the ``lincs_pca`` embedding (:func:`build_lincs_gene_embedding`: mean
  response over the TRAIN cell lines, then PCA of the 10,174-gene responses), used as-is;
* compound perturbation -> Morgan fingerprint (2048-d), reduced by PCA to ``--pert_pca``;
* cell line -> leakage-free CCLE PCA (512-d, val+test cell lines held out of the PCA fit);

z-scored on the train rows. One model per modality (gene-KO, compound); ``combined`` is their
union at evaluation. The target is the response PCA (``--pca_target`` components fit on that
modality's train responses); predictions are inverse-transformed to all 10,174 genes.

A fit writes, under ``<run>/eval/classical/``:

* ``<model>_s<seed>_lincspca.json`` -- an inline systema summary (``t20_*``/``all_*`` per gene set
  and modality; read by the scaling study's classical curve);
* ``pred/<model>_s<seed>_lincspca.npz`` -- the low-rank prediction factors, from which
  ``--from-pred`` rebuilds the full prediction frame without refitting;
* ``models/<model>_s<seed>_<modality>_lincspca.joblib`` (ridge/xgb only; RF forests are not saved).

``--from-pred`` re-scores a saved npz through ``crest.eval.systema.score_predictions`` (per cell line,
all gene sets, ``combined`` arm) into ``<run>/eval/systema/classical_<model>_s<seed>_lincspca/``;
that is the reported path.

Usage (CPU)::

    $PY -m crest.baselines.classical.classical_baselines --run <run> --model {ridge,rf,xgb} --seed 0
    $PY -m crest.baselines.classical.classical_baselines --run <run> --model rf --seed 0 --from-pred
"""
import argparse
import json
import os
import shutil
import tempfile

import numpy as np
import pandas as pd

from crest.baselines.featurization import PERT_REPR, REPR_TAG, add_pert_repr_arg
from crest.eval._paths import LANDMARK_FILE, shared_data

# Bulk inputs live under $CREST_SHARED_DATA (default <repo>/inputs), read at import time.
_SHARED = shared_data()
MORGAN = _SHARED / "lincs" / "compound_morgan_fp.parquet"

RF_N_ESTIMATORS = 300
# -1 resolves to os.cpu_count(), which counts the whole node rather than the cgroup, so a task
# holding part of a node would oversubscribe its cores.
N_JOBS = int(os.environ.get("SLURM_CPUS_PER_TASK", 0)) or -1

MODALITIES = ("gene", "compound")
GROUPS = ("combined", "gene", "compound")


def zfit(X):
    mu = X.mean(0); sd = X.std(0); sd[sd < 1e-8] = 1.0
    return mu, sd


def build_lincs_gene_embedding(Strain, Ptr, Mtr, dim):
    """The ``lincs_pca`` gene-KO embedding: mean over TRAIN cell lines, then PCA.

    For each gene KO, average its raw responses across the training cell lines (test/val cells are
    already excluded from ``Strain`` by the cell-line-holdout split), then fit one PCA on the
    resulting ``n_genes x G`` mean matrix (center-only; the caller z-scores the feature block).
    Averaging first denoises each gene and makes the principal axes the directions of
    between-gene variation. The test cell's own response never enters the average.

    Returns:
        ``(emb, d)`` -- ``emb`` maps gene name -> d-dim coords; ``d`` is the realised PCA rank. Test
        KOs absent from every train cell line have no entry and are dropped by the caller.
    """
    from sklearn.decomposition import PCA

    gmask = np.asarray(Mtr) == "gene"
    Sg = Strain[gmask]
    Pg = np.asarray(Ptr)[gmask].astype(str)
    uniq = sorted(set(Pg))
    M = np.stack([Sg[Pg == g].mean(0) for g in uniq]).astype(np.float32)   # [n_genes, G] gene-KO means
    d = int(min(dim, M.shape[0] - 1, M.shape[1]))
    pca = PCA(n_components=d, random_state=0).fit(M)                        # centre-only
    E = pca.transform(M).astype(np.float32)
    return {g: E[i] for i, g in enumerate(uniq)}, d


RIDGE_ALPHA = 10.0
XGB_MAX_DEPTH = 6


def make_model(name, seed, alpha=None, max_depth=None):
    """The baseline regressor. ``alpha`` (ridge) / ``max_depth`` (rf, xgb) override the shipped defaults
    (ridge alpha 10; rf unlimited depth; xgb depth 6) for the hyper-parameter sensitivity sweep; ``None`` keeps
    them, so default calls build exactly the published models."""
    from sklearn.linear_model import Ridge
    if alpha is not None and name != "ridge":
        raise ValueError("--alpha applies to ridge only")
    if max_depth is not None and name not in ("rf", "xgb"):
        raise ValueError("--max-depth applies to rf / xgb only")
    if name == "ridge":
        return Ridge(alpha=RIDGE_ALPHA if alpha is None else float(alpha))
    if name == "rf":
        from sklearn.ensemble import RandomForestRegressor
        return RandomForestRegressor(n_estimators=RF_N_ESTIMATORS, max_depth=max_depth, n_jobs=N_JOBS,
                                     random_state=seed)
    if name == "xgb":
        import xgboost as xgb
        return xgb.XGBRegressor(n_estimators=400, max_depth=XGB_MAX_DEPTH if max_depth is None else int(max_depth),
                                learning_rate=0.05, subsample=0.8,
                                colsample_bytree=0.8, tree_method="hist",
                                multi_strategy="multi_output_tree", random_state=seed, n_jobs=N_JOBS)
    raise ValueError(name)


def load_pred_frame(npz_path):
    """Reconstruct the full-gene prediction frame from a saved ``eval/classical/pred/*.npz``.

    No refitting: each modality block is ``<mod>_Yhat @ <mod>_comp + <mod>_mean``.

    Returns:
        ``(frame, target)`` -- frame is MultiIndex (perturbation, cell_line) x all genes;
        ``target`` is always ``"pca"``.
    """
    z = np.load(npz_path, allow_pickle=True)
    genes = [str(g) for g in z["genes"]]
    rows, blocks = [], []
    for mod in MODALITIES:
        if f"{mod}_keys" not in z.files:
            continue
        keys = z[f"{mod}_keys"]
        block = (z[f"{mod}_Yhat"].astype(np.float64) @ z[f"{mod}_comp"].astype(np.float64)
                 + z[f"{mod}_mean"].astype(np.float64))
        rows.extend((str(p), str(c)) for p, c in keys)
        blocks.append(block)
    if not blocks:
        raise ValueError(f"{npz_path} contains no gene/compound prediction block")
    idx = pd.MultiIndex.from_tuples(rows, names=["perturbation", "cell_line"])
    return pd.DataFrame(np.vstack(blocks), index=idx, columns=genes), "pca"


def rescore_from_pred(run, model, seed, *, out_root=None, top_k_de=20):
    """Re-score a fitted classical cell from its saved npz through the shared scorer.

    Writes ``classical_<model>_s<seed>_lincspca/`` (per-cell-line rows x both gene sets (lm, ag) x the
    ``combined`` arm), stamped headline for ``lm``/``ag``.
    """
    from crest.eval.systema.score_predictions import load_run_context, score_and_persist

    npz_path = f"{run}/eval/classical/pred/{model}_s{seed}{REPR_TAG}.npz"
    pred, _target = load_pred_frame(npz_path)
    ctx = load_run_context(run, genes=list(pred.columns))
    return score_and_persist(
        pred, ctx, method=f"classical_{model}{REPR_TAG}", readout=f"regression_pca{REPR_TAG}",
        headline=["lm", "ag"],
        seed=seed, families=ctx["families"], out_root=out_root, top_k_de=top_k_de,
        dir_name=f"classical_{model}_s{seed}{REPR_TAG}",
        params={"model": model, "target": "pca", "pert_repr": PERT_REPR, "pred": npz_path},
    )


# ------------------------------------------------------------------------------------------------
# fitting
# ------------------------------------------------------------------------------------------------
def load_inputs(run, pert_pca):
    """Everything a fit needs from the run dir and the bulk inputs, as one namespace-like dict."""
    from crest.eval.systema.evaluate import _load_experiment_config, load_predictions
    from crest.eval.systema.knn_response_predict import _load_raw_s
    from crest.eval.systema.eval_pipeline import build_or_load_gt
    from crest.data.cell_line_embeddings import CellLineEmbeddings
    from crest.data.cell_line_mapper import CellLineMapper

    cfg = _load_experiment_config(run); data = load_predictions(run); md = data["metadata"]
    cl_map = md.get("cell_line_map", {})
    genes = list(data["logfc"].columns)
    test_cls = [cl_map.get(c, c) for c in md.get("perturbseq_test_cell_lines", [])]
    mapper = CellLineMapper(cfg.data.get("depmap_model_csv_path"))
    GT, GTC, COMB = build_or_load_gt(run, genes, test_cls, cfg)
    splits = json.load(open(f"{run}/splits.json")); raw = _load_raw_s(run, genes, splits)

    # test_cls above are FRIENDLY names (via cl_map): fine for scoring, but CCLELoader's holdout is
    # matched against the CCLE file's ACH-id index, where friendly names silently exclude nothing
    # (val/test lines would leak into the PCA/scaler fit). splits.json is the ACH-id source of
    # truth, and the only record of val for compound rows, so the holdout set comes from it.
    holdout_ach = set()
    for k in ("perturbseq_val_cell_lines", "perturbseq_test_cell_lines",
              "compound_val_cell_lines", "compound_test_cell_lines"):
        holdout_ach.update(splits.get(k, []))
    emb = CellLineEmbeddings(cfg.data.get("ccle_expression_path"), pca_components=512,
                             standardize=bool(cfg.data.get("ccle_standardize", False)),
                             holdout_cell_lines=list(holdout_ach))
    Strain, Ptr, _Ctr, Mtr = raw["train"]
    lincs_emb, lincs_d = build_lincs_gene_embedding(Strain, Ptr, Mtr, pert_pca)
    return {"genes": genes, "test_cls": test_cls, "mapper": mapper,
            "gt": {"combined": COMB, "gene": GT, "compound": GTC}, "raw": raw, "emb": emb,
            "morgan": pd.read_parquet(MORGAN), "lincs_emb": lincs_emb, "lincs_d": lincs_d}


def fit_modality(inp, mod, x):
    """Fit one modality's model and predict its test rows.

    Returns ``None`` if the modality has no train or test rows, else a dict with the test keys,
    the per-row full-gene predictions, the train/test row counts, the low-rank factors saved to the
    npz, and the fitted objects saved to joblib.
    """
    from sklearn.decomposition import PCA

    Strain, Ptr, Ctr, Mtr = inp["raw"]["train"]; _Stest, Pte, Cte, Mte = inp["raw"]["test"]
    emb, morgan, lincs_emb = inp["emb"], inp["morgan"], inp["lincs_emb"]
    have_cell = set(emb.cell_lines); mgidx = set(morgan.index)

    def cellvec(c):
        return emb.get(c) if c in have_cell else None

    def pertmat(perts):
        if mod == "gene":
            keep = [i for i, p in enumerate(perts) if str(p) in lincs_emb]
            M = (np.stack([lincs_emb[str(perts[i])] for i in keep]).astype(np.float32)
                 if keep else np.zeros((0, inp["lincs_d"]), np.float32))
            return keep, M
        keep = [i for i, p in enumerate(perts) if str(p) in mgidx]
        return keep, morgan.loc[[str(perts[i]) for i in keep]].to_numpy(np.float32)

    tr = np.where(Mtr == mod)[0]; te = np.where(Mte == mod)[0]
    if len(tr) == 0 or len(te) == 0:
        return None
    ktr, Ptr_m = pertmat(Ptr[tr]); kte, Pte_m = pertmat(Pte[te])
    tr = tr[ktr]; te = te[kte]
    cv_tr = [cellvec(c) for c in Ctr[tr]]; cv_te = [cellvec(c) for c in Cte[te]]
    mtr = [i for i, v in enumerate(cv_tr) if v is not None]; mte = [i for i, v in enumerate(cv_te) if v is not None]
    tr = tr[mtr]; te = te[mte]; Ptr_m = Ptr_m[mtr]; Pte_m = Pte_m[mte]
    Ctr_v = np.stack([cv_tr[i] for i in mtr]); Cte_v = np.stack([cv_te[i] for i in mte])
    if mod == "gene":
        pp = None; Ptr_p, Pte_p = Ptr_m, Pte_m       # the embedding already is PCA coords
    else:
        pp = PCA(n_components=min(x.pert_pca, Ptr_m.shape[1], len(tr) - 1), random_state=0).fit(Ptr_m)
        Ptr_p, Pte_p = pp.transform(Ptr_m), pp.transform(Pte_m)
    Xtr = np.hstack([Ptr_p, Ctr_v]); Xte = np.hstack([Pte_p, Cte_v])
    mu, sd = zfit(Xtr); Xtr = (Xtr - mu) / sd; Xte = (Xte - mu) / sd
    model = make_model(x.model, x.seed, alpha=getattr(x, "alpha", None), max_depth=getattr(x, "max_depth", None))
    rp = PCA(n_components=min(x.pca_target, len(tr) - 1), random_state=0).fit(Strain[tr])
    model.fit(Xtr, rp.transform(Strain[tr]))
    Yhat = model.predict(Xte)
    Shat = rp.inverse_transform(Yhat).astype(np.float64)
    keys = [(str(Pte[i]), str(Cte[i])) for i in te]
    return {
        "keys": keys, "Shat": Shat,
        "coverage": {"train_rows": int(len(tr)), "test_rows": int(len(te))},
        "saved_pred": dict(keys=np.array(keys), Yhat=Yhat.astype(np.float32),
                           comp=rp.components_.astype(np.float32), mean=rp.mean_.astype(np.float32)),
        "blob": None if x.model == "rf" else {
            "model": model, "pert_pca": pp, "mu": mu, "sd": sd, "target": "pca",
            "resp_pca": rp, "pca_target": x.pca_target},
    }


def inline_systema(inp, pred_by_key, pred_mod, model_name):
    """Inline systema summary per group x gene set: ``{group: {t20_<gs>, all_<gs>}}``."""
    from crest.eval.systema.evaluate import run_systema_eval

    genes = inp["genes"]
    lm = set(l.strip() for l in open(LANDMARK_FILE) if l.strip())
    genesets = [("lm", np.array([i for i, g in enumerate(genes) if g in lm])),
                ("ag", np.arange(len(genes)))]

    def systema(want_mod, idx):
        # Predictions are keyed by ACH cell id; run_systema_eval's mapper reconciles them with the
        # GT, which is keyed by cell name.
        rows = [(p, c) for (p, c) in pred_by_key if want_mod == "combined" or pred_mod[(p, c)] == want_mod]
        if not rows:
            return (float("nan"), float("nan"))
        df = pd.DataFrame(np.stack([pred_by_key[k][idx] for k in rows]),
                          index=pd.MultiIndex.from_tuples(rows, names=["perturbation", "cell_line"]),
                          columns=[genes[i] for i in idx])
        gtl = {kk: np.asarray(v)[idx] for kk, v in inp["gt"][want_mod].items()}
        scr = tempfile.mkdtemp(prefix="cb_")
        try:
            run_systema_eval(df, gtl, {"top_k_de": 20}, inp["test_cls"], scr, mapper=inp["mapper"])
            a = json.load(open(f"{scr}/results.json")).get("_aggregate", {})
        finally:
            shutil.rmtree(scr, ignore_errors=True)
        return a.get("mean_corr_top_k_de_macro"), a.get("mean_corr_all_macro")

    out = {}
    for mod in GROUPS:
        rec = {}
        for tag, idx in genesets:
            t20, allg = systema(mod, idx); rec[f"t20_{tag}"] = t20; rec[f"all_{tag}"] = allg
        out[mod] = rec
        print(f"[{model_name}/pca {mod:8}] t20 lm {rec['t20_lm']:+.3f}"
              f" | all lm/ag {rec['all_lm']:+.3f}/{rec['all_ag']:+.3f}", flush=True)
    return out


def save_outputs(run, x, out, genes, saved_pred):
    """Write the inline-systema json and the low-rank prediction npz."""
    out["target"] = "pca"
    os.makedirs(f"{run}/eval/classical/pred", exist_ok=True)
    stem = f"{x.model}_s{x.seed}{REPR_TAG}"
    fp = f"{run}/eval/classical/{stem}.json"
    json.dump(out, open(fp, "w"), indent=2)
    npz = {"genes": np.array(genes)}
    for mod, s in saved_pred.items():
        npz[f"{mod}_keys"] = s["keys"]
        npz[f"{mod}_Yhat"] = s["Yhat"]; npz[f"{mod}_comp"] = s["comp"]; npz[f"{mod}_mean"] = s["mean"]
    np.savez_compressed(f"{run}/eval/classical/pred/{stem}.npz", **npz)
    print(f"wrote {fp}  (+ pred/{stem}.npz)", flush=True)


def fit_and_save(x):
    """Fit both modalities, write the joblib models, the inline systema json and the npz."""
    import joblib

    run = x.run
    inp = load_inputs(run, x.pert_pca)
    out = {"run": run, "model": x.model, "seed": x.seed, "pert_repr": PERT_REPR, "headline": True,
           "systema": {}, "coverage": {},
           "hyperparams": {"alpha": getattr(x, "alpha", None), "max_depth": getattr(x, "max_depth", None),
                           "pca_target": x.pca_target, "pert_pca": x.pert_pca}}
    pred_by_key, pred_mod, saved_pred = {}, {}, {}
    for mod in MODALITIES:
        fit = fit_modality(inp, mod, x)
        if fit is None:
            continue
        out["coverage"][mod] = fit["coverage"]
        for j, k in enumerate(fit["keys"]):
            pred_by_key[k] = fit["Shat"][j]; pred_mod[k] = mod
        if fit["blob"] is not None:
            mdir = f"{run}/eval/classical/models"
            os.makedirs(mdir, exist_ok=True)
            joblib.dump(fit["blob"], f"{mdir}/{x.model}_s{x.seed}_{mod}{REPR_TAG}.joblib", compress=3)
        saved_pred[mod] = fit["saved_pred"]
        del fit                             # else this modality's model stays alive through the next fit
    out["systema"] = inline_systema(inp, pred_by_key, pred_mod, x.model)
    save_outputs(run, x, out, inp["genes"], saved_pred)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run", required=True)
    ap.add_argument("--from-pred", action="store_true",
                    help="skip fitting: reconstruct predictions from crest.eval/classical/pred/*.npz and "
                         "re-score through crest.eval.systema.score_predictions (per-cell + combined).")
    ap.add_argument("--out-root", "--out-dir", dest="out_root", default=None,
                    help="--from-pred: override <run>/eval/systema")
    ap.add_argument("--model", choices=["ridge", "rf", "xgb"], required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--pca-target", "--pca_target", dest="pca_target", type=int, default=128)
    ap.add_argument("--pert-pca", "--pert_pca", dest="pert_pca", type=int, default=256)
    ap.add_argument("--alpha", type=float, default=None,
                    help="ridge only: override alpha (default 10). Outputs keep the default file names, so "
                         "use a separate --run dir per setting.")
    ap.add_argument("--max-depth", dest="max_depth", type=int, default=None,
                    help="rf / xgb only: override max_depth (defaults: rf unlimited, xgb 6); separate --run dir.")
    add_pert_repr_arg(ap)
    x = ap.parse_args()
    if x.from_pred:
        from crest.eval.systema.score_predictions import print_table
        res = rescore_from_pred(x.run, x.model, x.seed, out_root=x.out_root)
        print_table(res, label=f"{x.model}_s{x.seed}{REPR_TAG} (from saved predictions)")
        print(f"wrote {res['out_dir']}", flush=True)
        return
    fit_and_save(x)


if __name__ == "__main__":
    main()
