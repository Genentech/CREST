"""Inputs of ``tab:ood_compounds``: compound novelty strata and per-query compound-arm retrieval ranks.

Two steps, both CPU::

    python -m crest.eval.ood_compounds strata --out <runs-root>/ood_compounds/strata.csv
    python -m crest.eval.ood_compounds ranks --runs-root R --split K --out <runs-root>/ood_compounds/ranks_v3

``strata`` -- per CV split (``crest/configs/splits/cv5_s{k}.yaml``) and test compound (measured in >= 1 test line;
the compound arm of the lines listed in ``crest/configs/data/lincs_crispr_compound_graded_v2.yaml``):

* ``unseen``: measured in no training line of the split (training = every compound line except test and val);
* ``max_tanimoto`` (unseen compounds only): maximum generalized Tanimoto similarity ``sum(min) / sum(max)`` to any
  training compound on the fingerprints CREST's compound encoder reads
  (``$CREST_SHARED_DATA/lincs/compound_morgan_fp.parquet``: Morgan count fingerprints, radius 3, 2,048 bits);
* ``ood``: unseen and ``max_tanimoto <= 0.4``.

``ranks`` -- for each method of :data:`SOURCES` on split ``k``, the rank of every compound test query's own
prediction among the 1,000 candidate conditions of the compound arm's condition-retrieval pool (query = measured
response, 999 sampled negatives, seed 42), i.e. the per-query values behind ``by_modality["compound"]`` of
:func:`crest.eval.retrieval.retrieval_k.score_retrieval_k`. Before anything is written the replayed Hits@1 / Hits@10
must equal the ones stored in that method's ``results.json`` (:data:`SOURCES`), so the strata are scored on exactly
the negatives of the published compound-arm numbers. Writes ``<out>/S<k>.parquet``
(``method, perturbation, cell_line, rank_cond, pool``). One split takes ~10 min and ~23 GB peak RSS (each method's
scoring context and prediction frame are loaded in turn): run it as a batch job.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

SPLITS = (1, 2, 3, 4, 5)
CUTOFF = 0.4
NEG_SIZE, SEED, KS = 999, 42, (1, 10)
CONFIGS = Path(__file__).resolve().parents[1] / "configs"
DATA_CONFIG = CONFIGS / "data" / "lincs_crispr_compound_graded_v2.yaml"


# ------------------------------------------------------------------------------------------------- strata
def split_lines(k: int) -> tuple[list[str], list[str]]:
    """(test, val) compound cell lines of CV split ``k``."""
    from omegaconf import OmegaConf
    d = OmegaConf.load(CONFIGS / "splits" / f"cv5_s{k}.yaml").data
    return list(d.compound_test_cell_lines), list(d.compound_val_cell_lines)


def compound_h5ads(shared_data: Path, data_config: Path = DATA_CONFIG) -> dict[str, Path]:
    """Cell line -> compound h5ad, as listed in the training data config (``LINCS2020cp.<LINE>_24h_...``)."""
    from omegaconf import OmegaConf
    paths = OmegaConf.to_container(OmegaConf.load(data_config), resolve=False)["compound_paths"]
    out = {}
    for p in paths:
        name = Path(p).name
        out[name.split(".")[1].split("_24h")[0]] = shared_data / "lincs" / "h5ad" / name
    return out


def measured_matrix(h5ads: dict[str, Path]) -> pd.DataFrame:
    """Boolean compounds x cell lines: compound measured in that line (``control`` excluded)."""
    import anndata
    perts = {}
    for line, p in h5ads.items():
        a = anndata.read_h5ad(p, backed="r")
        perts[line] = set(a.obs["perturbation"].astype(str)) - {"control"}
        a.file.close()
    names = sorted(set().union(*perts.values()))
    return pd.DataFrame({c: [n in perts[c] for n in names] for c in sorted(perts)},
                        index=pd.Index(names, name="compound"))


def count_tanimoto_max(A: np.ndarray, B: np.ndarray, chunk: int = 4) -> np.ndarray:
    """``max_j sum(min(a, b_j)) / sum(max(a, b_j))`` for each row ``a`` of ``A`` (count fingerprints)."""
    out = np.empty(len(A))
    sb = B.sum(1)
    for i in range(0, len(A), chunk):
        a = A[i:i + chunk]
        mn = np.minimum(a[:, None, :], B[None]).sum(2)
        out[i:i + chunk] = (mn / np.maximum(a.sum(1)[:, None] + sb[None] - mn, 1e-12)).max(1)
    return out


def strata(measured: pd.DataFrame, fingerprints: pd.DataFrame, splits: dict[str, tuple[list[str], list[str]]],
           cutoff: float = CUTOFF) -> pd.DataFrame:
    """One row per (split, test compound): ``n_test_lines, test_lines, unseen, max_tanimoto, ood``.

    Args:
        measured: :func:`measured_matrix`.
        fingerprints: compound -> count fingerprint (rows indexed by compound name).
        splits: split id -> (test lines, val lines).
    """
    fp = fingerprints.reindex(measured.index)
    if fp.isna().any().any():
        raise SystemExit(f"{int(fp.isna().any(axis=1).sum())} compounds have no fingerprint")
    X = fp.to_numpy(np.float64)   # float64: ratios such as 2/5 must compare exactly with the cutoff
    rows = []
    for sid, (test, val) in splits.items():
        held = set(test) | set(val)
        in_train = measured[[c for c in measured.columns if c not in held]].to_numpy().any(1)
        tm = measured[test].to_numpy()
        test_idx, train_idx = np.flatnonzero(tm.any(1)), np.flatnonzero(in_train)
        unseen_idx = test_idx[~in_train[test_idx]]
        mx = dict(zip(unseen_idx, count_tanimoto_max(X[unseen_idx], X[train_idx])))
        for i in test_idx:
            unseen = not in_train[i]
            rows.append({"split": sid, "compound": measured.index[i], "n_test_lines": int(tm[i].sum()),
                         "test_lines": ";".join(c for c, m in zip(test, tm[i]) if m), "unseen": unseen,
                         "max_tanimoto": float(mx[i]) if unseen else np.nan,
                         "ood": bool(unseen and mx[i] <= cutoff)})
    return pd.DataFrame(rows)


def build_strata(shared_data: str | Path | None = None) -> pd.DataFrame:
    """:func:`strata` for the five CV splits from ``$CREST_SHARED_DATA`` (or ``shared_data``)."""
    shared = Path(shared_data or os.environ.get("CREST_SHARED_DATA") or "")
    if not (shared / "lincs").is_dir():
        raise SystemExit("pass --shared-data or export CREST_SHARED_DATA (needs lincs/h5ad and the fingerprints)")
    measured = measured_matrix(compound_h5ads(shared))
    fps = pd.read_parquet(shared / "lincs" / "compound_morgan_fp.parquet")
    return strata(measured, fps, {f"S{k}": split_lines(k) for k in SPLITS})


# ------------------------------------------------------------------------------------------------- ranks
def fixed_set_ranks(q: pd.DataFrame, c: pd.DataFrame, *, neg_size: int, seed: int = SEED) -> np.ndarray:
    """Per-row rank of the true candidate in the pool of
    :func:`crest.metrics.contrastive_metrics.fixed_set_retrieval_at_k` (``within_cell_line=False``)."""
    from crest.metrics.contrastive_metrics import fixed_set_ranks as ranks

    return ranks(q, c, neg_size=neg_size, seed=seed)


def compound_arm(pred: pd.DataFrame, ctx: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(measured, predicted) restricted to the compound arm, aligned as ``score_retrieval_k`` aligns them."""
    from crest.eval.retrieval.retrieval_k import modality_series
    gt, genes = ctx["gt"], ctx["genes"]
    idx = gt.index.intersection(pred.index)
    q = pd.DataFrame(np.nan_to_num(gt.loc[idx].reindex(columns=genes).to_numpy(dtype=np.float32)),
                     index=idx, columns=genes)
    c = pd.DataFrame(np.nan_to_num(pred.loc[idx].reindex(columns=genes).to_numpy(dtype=np.float32)),
                     index=idx, columns=genes)
    mask = (modality_series(ctx).reindex(idx) == "compound").to_numpy()
    return q.loc[mask], c.loc[mask]


_CV5 = "cv5/experiments"


def _code(run: str, stored: str) -> Callable[[Path], tuple]:
    def f(root: Path) -> tuple:
        from crest.eval.retrieval.retrieval_k import contrastive_code_space
        from crest.eval.systema.score_predictions import load_run_context
        pred, ctx = contrastive_code_space(str(root / run), load_run_context(str(root / run)))
        return pred, ctx, root / stored
    return f


def _deep(run: str) -> Callable[[Path], tuple]:
    def f(root: Path) -> tuple:
        from crest.eval.retrieval.retrieval_rank import _deep_pred
        from crest.eval.systema.score_predictions import load_run_context
        ctx = load_run_context(str(root / run))
        return _deep_pred(str(root / run), ctx), ctx, root / run / "eval/retrieval_k/results.json"
    return f


def _classical(k: int, model: str) -> Callable[[Path], tuple]:
    def f(root: Path) -> tuple:
        from crest.eval.retrieval.retrieval_rank import _classical_pred
        from crest.eval.systema.score_predictions import load_run_context
        base = root / _CV5 / "_baselines" / f"cv5_s{k}"
        ctx = load_run_context(str(base))
        return (_classical_pred(str(base / "eval/classical/pred" / f"{model}_s0_lincspca.npz"), ctx), ctx,
                base / "eval/retrieval_k" / f"classical_{model}_s0_lincspca" / "results.json")
    return f


def _tabicl(k: int) -> Callable[[Path], tuple]:
    def f(root: Path) -> tuple:
        from crest.eval.retrieval.retrieval_rank import _tabicl_pred
        from crest.eval.systema.score_predictions import load_run_context
        ctx = load_run_context(str(root / _CV5 / "_baselines" / f"cv5_s{k}"))
        exp = root / _CV5 / "_tabicl" / f"cv5_s{k}"
        return (_tabicl_pred(str(exp), "direct", 42, ctx), ctx,
                exp / "tabicl_gradedv2_direct_s42_lincspca/eval/retrieval_k/results.json")
    return f


def _pcaknn(k: int) -> Callable[[Path], tuple]:
    def f(root: Path) -> tuple:
        from crest.eval.baselines_knn.reselect import tuned_predictions
        from crest.eval.systema.score_predictions import load_run_context
        cell = root / f"pca_knn/cv5_s{k}/baseline/input_knn"
        pred = tuned_predictions(str(cell))
        ctx = load_run_context(str(root / _CV5 / f"cv5_s{k}_final_s85"))
        return pred.reindex(columns=ctx["genes"]), ctx, cell / "retrieval_k/input_knn_tuned/results.json"
    return f


#: method label -> (split k -> loader(runs root) -> (prediction frame, scoring context, stored results.json)).
#: Paths are relative to the runs root and are the runs behind Tables 1-2 (seed 85; classical seed 0, TabICL 42):
#: CREST and the PertOmni-style encoder in their code space, every other family in expression space.
#: PCA-kNN's predictions are rebuilt from the Table 2 ``run_baseline`` cell (``neighbors_test.npz`` + the tuned choice,
#: :func:`crest.eval.baselines_knn.reselect.tuned_predictions`); nothing is re-run.
SOURCES: dict[str, Callable[[int], Callable[[Path], tuple]]] = {
    "CREST": lambda k: _code(f"{_CV5}/cv5_s{k}_final_s85",
                             f"{_CV5}/cv5_s{k}_final_s85/eval/retrieval_k_code/results.json"),
    "MSE": lambda k: _deep(f"{_CV5}/cv5_s{k}_mse_s85"),
    "WMSE": lambda k: _deep(f"{_CV5}/cv5_s{k}_wmse_s85"),
    "Ridge": lambda k: _classical(k, "ridge"),
    "RF": lambda k: _classical(k, "rf"),
    "XGBoost": lambda k: _classical(k, "xgb"),
    "TabICL": _tabicl,
    "PertOmni": lambda k: _code(f"knn_readouts/retrain/pertomni_cv5_s{k}_s85",
                                f"knn_readouts/cv5_rescore_v2/S{k}/PertOmni/results.json"),   # retrieval_k --out-dir
    "LA": lambda k: _deep(f"latent_additive/train/cv5_s{k}_la_op3_s85"),
    "PCAkNN": _pcaknn,
}


def check_parity(ranks: np.ndarray, stored: dict, method: str) -> dict[str, float]:
    """Replayed compound-arm condition Hits@k must equal the stored ones (else: not the same protocol)."""
    ref = stored["by_modality"]["compound"]
    got = {}
    for k in KS:
        mine, theirs = float((ranks <= k).mean()), float(ref[f"retrieval_top{k}_sampled"])
        if abs(mine - theirs) > 1e-12:
            raise SystemExit(f"{method}: condition Hits@{k} {mine} != stored {theirs}")
        got[f"cond_hits{k}"] = mine
    return got


def method_ranks(method: str, k: int, runs_root: Path) -> pd.DataFrame:
    """Per-query compound-arm condition ranks of one method on split ``k`` (parity-checked)."""
    pred, ctx, stored = SOURCES[method](k)(runs_root)
    q, c = compound_arm(pred, ctx)
    pool = min(NEG_SIZE, len(q) - 1)
    r = fixed_set_ranks(q, c, neg_size=pool)
    with open(stored) as f:
        parity = check_parity(r, json.load(f), method)
    print(f"S{k} {method}: n={len(q)} parity ok {parity}", flush=True)
    return pd.DataFrame({"method": method, "perturbation": q.index.get_level_values("perturbation"),
                         "cell_line": q.index.get_level_values("cell_line"), "rank_cond": r, "pool": pool})


# ------------------------------------------------------------------------------------------------- CLI
def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("strata", help="novelty strata of every split's test compounds -> CSV")
    s.add_argument("--shared-data", default=None, help="default $CREST_SHARED_DATA")
    s.add_argument("--out", required=True, help="output CSV")
    r = sub.add_parser("ranks", help="per-query compound-arm condition ranks of one split -> <out>/S<k>.parquet")
    r.add_argument("--runs-root", default=None, help="default $CREST_RUNS_ROOT")
    r.add_argument("--split", type=int, required=True, choices=SPLITS)
    r.add_argument("--methods", nargs="+", default=list(SOURCES), choices=list(SOURCES))
    r.add_argument("--out", required=True, help="output directory")
    a = ap.parse_args(argv)
    if a.cmd == "strata":
        df = build_strata(a.shared_data)
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(a.out, index=False)
        u = df[df.unseen]
        print(pd.DataFrame({"test": df.groupby("split").size(), "unseen": u.groupby("split").size(),
                            "ood": u.groupby("split").ood.sum()}).to_string())
        print("wrote", a.out)
        return
    root = Path(a.runs_root or os.environ.get("CREST_RUNS_ROOT") or "")
    if not root.is_dir():
        raise SystemExit("pass --runs-root or export CREST_RUNS_ROOT")
    frames = [method_ranks(m, a.split, root) for m in a.methods]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    pd.concat(frames, ignore_index=True).to_parquet(out / f"S{a.split}.parquet", index=False)
    print("wrote", out / f"S{a.split}.parquet")


if __name__ == "__main__":
    main()
