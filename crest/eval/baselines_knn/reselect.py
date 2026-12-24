"""Re-select (k, tau) for a finished kNN cell with the manuscript's rule over the DISTINCT grid (fig:scaling),
without recomputing neighbours.

    $PY -m crest.eval.baselines_knn.reselect --cell <OUT> [--rank] [--no-score] [--force]

``<OUT>`` is a ``run_baseline`` output dir (it holds ``tuning_grid.parquet``, ``neighbors_val.npz`` and
``neighbors_test.npz`` with at least ``max(K_GRID)`` stored neighbours). The selection grid is the
manuscript's, ``readout.K_GRID`` x ``readout.TAU_GRID`` with k = 1 entered ONCE (as uniform; every weighting
of one neighbour is identical), i.e. 21 points (``tune.grid_points(distinct=True)``; ``run_baseline`` itself
selects over the full product, see :mod:`crest.eval.baselines_knn.tune`). The scaling figure's ``tuned_both``
cells were selected this way.

Validation scores (``corr_all`` = validation Pearson Δ, ``rank`` = discrimination rank) are taken from the
cell's ``tuning_grid.parquet`` where it has the point, and computed from ``neighbors_val.npz`` and the rebuilt
atlas with the cell's own validation scorers otherwise. As a self-check one stored point is always recomputed
and must agree (else the run aborts). The rule is :func:`crest.eval.baselines_knn.tune.select_rule` (per arm).
Test predictions are rebuilt from ``neighbors_test.npz`` and scored as ``<method>_tuned_both``; the full
21-point table goes to ``tuning_grid_both.parquet``. The fixed readout and the product-grid ``tuned`` readout
are untouched.
"""
from __future__ import annotations

import argparse
import hashlib
import os
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from crest.eval.atlas.build import build_atlas
from crest.eval.atlas.spec import OWN, AtlasSpec
from crest.eval.baselines_knn import data as D
from crest.eval.baselines_knn import val_metrics as VM
from crest.eval.baselines_knn.readout import K_GRID, TAU_GRID, predict
from crest.eval.baselines_knn.run_baseline import (_predict_by_choice, _read_json, array_sha256, atomic_json,
                                                   check_writable_outputs, preflight_scoring, score_frame,
                                                   tuned_tags_on_disk)
from crest.eval.baselines_knn.tune import METRIC_OF, choice_for, edge_flags, grid_points, select_rule, tau_label

#: the readout tag and file suffix of the distinct-grid selection
TAG = "tuned_both"


def check_atlas_matches(npz, S_atlas: np.ndarray, P_atlas) -> None:
    """The rebuilt atlas must be exactly the one ``neighbors_test.npz`` indexes (row count and labels)."""
    Ptr = np.asarray(npz["Ptr"]).astype(str)
    if len(S_atlas) != len(Ptr):
        raise ValueError(f"rebuilt atlas has {len(S_atlas)} rows but neighbors_test.npz was built on {len(Ptr)}")
    if not np.array_equal(np.asarray(P_atlas).astype(str), Ptr):
        raise ValueError("rebuilt atlas perturbation labels differ from neighbors_test.npz (Ptr): "
                         "different atlas or data")
    if len(npz["idx"]) and int(np.max(npz["idx"])) >= len(S_atlas):
        raise ValueError("neighbors_test.npz indexes beyond the rebuilt atlas")


def rebuild_predictions(npz, coverage: pd.DataFrame, S_train: np.ndarray, genes, choice: dict,
                        fallback: dict) -> pd.DataFrame:
    """Test predictions (all rows of ``coverage``, in order) for a per-modality (k, tau) ``choice``.

    Covered rows use the neighbours in ``npz`` (indices into ``S_train``), uncovered rows ``fallback[modality]``.
    """
    covered = coverage["covered"].to_numpy(bool)
    mods = coverage["modality"].astype(str).to_numpy()
    tr = np.where(covered)[0]
    index = coverage.index
    if not (np.array_equal(np.asarray(index.get_level_values(0))[tr].astype(str), npz["q_pert"].astype(str))
            and np.array_equal(np.asarray(index.get_level_values(1))[tr].astype(str), npz["q_cell"].astype(str))):
        raise ValueError("covered rows of coverage.parquet do not match the queries in neighbors_test.npz")
    missing = sorted(set(mods[~covered]) - set(fallback))
    if missing:
        raise ValueError(f"no fallback prediction for uncovered test modality {missing}")
    pred = np.empty((len(coverage), S_train.shape[1]), np.float32)
    if len(tr):
        pred[tr] = _predict_by_choice(npz["idx"].astype(np.int64), npz["cos"].astype(np.float64), S_train,
                                      mods[tr], choice)
    for i in np.where(~covered)[0]:
        pred[i] = fallback[mods[i]]
    return pd.DataFrame(pred, index=index, columns=[str(g) for g in genes])


def tuned_predictions(cell: str) -> pd.DataFrame:
    """Test predictions of a finished cell's ``tuned`` readout (the product-grid choice in ``tuning.json``), rebuilt
    from ``neighbors_test.npz`` and the rebuilt atlas exactly as ``run_baseline`` computed them (uncovered rows get
    the fit split's modality fallback). ``run_baseline`` does not save predictions; this is how they are read back."""
    meta = _read_json(os.path.join(cell, "meta.json"))
    choice = _read_json(os.path.join(cell, "tuning.json")).get("choice")
    if not meta or not choice:
        raise SystemExit(f"{cell}: meta.json / tuning.json choice missing: not a finished run_baseline cell")
    c = load_cell(cell, meta, score=False)
    coverage = pd.read_parquet(os.path.join(cell, "coverage.parquet"))
    return rebuild_predictions(c["npz"], coverage, c["atlas"].S, c["genes"], choice,
                               D.modality_fallback(c["resp"]["train"]))


def load_cell(cell: str, meta: dict, *, score: bool = True) -> dict:
    """Validated context of a finished ``run_baseline`` cell: run, test neighbours, splits, genes, responses and
    the rebuilt atlas (checked against ``neighbors_test.npz`` and the checksum in ``meta.json``). ``score``: also
    refuse outputs inside the run dir or a read-only root."""
    method, run = meta["method"], meta["run"]
    if "splits" in meta and os.path.realpath(meta["splits"]) != os.path.realpath(os.path.join(run, "splits.json")):
        raise SystemExit(f"meta.json splits {meta['splits']} is not {run}/splits.json")
    if score:
        from crest.eval.systema.eval_pipeline import gt_cache_dir

        check_writable_outputs(run, cell, gt_cache_dir(), [os.environ.get("CREST_PROTECTED_ROOT", "")])

    npz = np.load(os.path.join(cell, "neighbors_test.npz"))
    splits = D.read_splits(run)
    with open(os.path.join(run, "splits.json"), "rb") as f:
        sha = hashlib.sha256(f.read()).hexdigest()
    if sha != str(npz["splits_sha256"]) or sha != meta.get("splits_sha256", sha):
        raise SystemExit("splits.json changed since this cell was computed (hash differs from the npz/meta)")
    genes = [str(g) for g in npz["genes"]]
    resp = D.load_responses(run, genes, splits)
    if "train" not in resp:
        raise SystemExit("this split has no train rows: there is no atlas")
    am = meta["atlas"]
    spec = AtlasSpec(am["name"], am.get("lines_from") if am["name"] != OWN else None)
    resolved = spec.resolve(splits)
    if resolved.atlas_id != am["atlas_id"]:
        raise SystemExit(f"atlas {am['name']!r}: lines resolve to {resolved.atlas_id}, "
                         f"but the cell was built on {am['atlas_id']}")
    atlas, _ = build_atlas(resolved, run, genes, splits, resp["train"])
    try:
        check_atlas_matches(npz, atlas.S, atlas.P)
    except ValueError as e:
        raise SystemExit(f"atlas mismatch: {e}")
    if meta.get("atlas_S_sha256") and array_sha256(atlas.S) != meta["atlas_S_sha256"]:
        raise SystemExit("atlas mismatch: the rebuilt atlas responses differ from the checksum recorded in meta.json")
    return {"method": method, "run": run, "npz": npz, "splits": splits, "genes": genes,
            "resp": resp, "atlas": atlas}


def write_tuned(cell: str, meta: dict, c: dict, coverage: pd.DataFrame, choice: dict, tag: str, entry: dict, *,
                score: bool, rank: bool) -> pd.DataFrame:
    """Rebuild the test predictions for ``choice`` from ``neighbors_test.npz``, score them as ``<method>_<tag>``
    and record ``entry`` under ``tuning.json`` ``choices[tag]`` (and ``tag`` in ``meta.json`` tuned_readouts)."""
    method, run, npz, genes, resp, atlas = (c[k] for k in ("method", "run", "npz", "genes", "resp", "atlas"))
    mods = coverage["modality"].astype(str).to_numpy()
    pred = rebuild_predictions(npz, coverage, atlas.S, genes, choice, D.modality_fallback(resp["train"]))
    tj_path = os.path.join(cell, "tuning.json")
    tj = _read_json(tj_path)
    tj["choices"] = {**(tj.get("choices") or {}), tag: entry}
    meta_new = {**meta, "tuned_readouts": sorted(set(meta.get("tuned_readouts") or tuned_tags_on_disk(cell, method))
                                                  | {tag})}
    if score:
        pf = preflight_scoring(run, coverage.index, mods)
        names = None
        if rank:
            from crest.eval.retrieval.retrieval_rank import _compound_names

            names = _compound_names(run)
        score_frame(pred, pf, f"{method}_{tag}", cell,
                    {"method": method, "choice": choice, "coverage": meta.get("coverage")},
                    compound_names=names, rank=rank)
    atomic_json(tj_path, tj)
    atomic_json(os.path.join(cell, "meta.json"), meta_new, default=float)
    return pred


SELF_CHECK = (50, 0.1)
TOL = {"corr_all": 1e-9, "rank": 1e-9}


def val_keep(val_index: pd.MultiIndex, npz_val) -> np.ndarray:
    """Bool mask over the validation conditions selecting the queries stored in ``neighbors_val.npz``, in order."""
    if "q_pert" not in npz_val.files:
        raise ValueError("neighbors_val.npz has no q_pert/q_cell: cannot align validation queries")
    pairs = list(zip(npz_val["q_pert"].astype(str), npz_val["q_cell"].astype(str)))
    keys = [(str(p), str(c)) for p, c in val_index]
    wanted = set(pairs)
    keep = np.fromiter((k in wanted for k in keys), bool, len(keys))
    if [keys[i] for i in np.where(keep)[0]] != pairs:
        raise ValueError("validation conditions do not match the queries of neighbors_val.npz (order or content)")
    return keep


def stored_lookup(table: pd.DataFrame) -> dict:
    """``{(k, tau_label, arm, metric): value}`` from a saved ``tuning_grid.parquet``."""
    return {(int(k), str(t), str(a), str(m)): float(v)
            for k, t, a, m, v in zip(table["k"], table["tau"], table["arm"], table["metric"], table["value"])}


def assemble_grid(points, stored: dict, compute, arms) -> pd.DataFrame:
    """Long table (k, tau, arm, metric, value, source) over ``points`` for corr_all and rank: stored values where
    present for every arm and metric, else ``compute(k, tau) -> {metric: {arm: value}}``."""
    rows = []
    for k, tau in points:
        lab = tau_label(tau)
        need = [(k, lab, a, m) for a in arms for m in METRIC_OF.values()]
        if all(n in stored for n in need):
            vals, src = {m: {a: stored[(k, lab, a, m)] for a in arms} for m in METRIC_OF.values()}, "stored"
        else:
            vals, src = compute(k, tau), "computed"
        for m in METRIC_OF.values():
            for a in arms:
                v = vals[m].get(a)
                rows.append({"k": k, "tau": lab, "arm": a, "metric": m,
                             "value": float("nan") if v is None else float(v), "source": src})
    return pd.DataFrame(rows)


def select_from_table(tab: pd.DataFrame) -> dict:
    """``{arm: {k, tau, score, pearson, rank}}`` by ``select_rule`` over each arm's rows of ``tab``."""
    best = {}
    for arm in sorted(tab["arm"].unique()):
        sub = tab[tab["arm"] == arm]
        piv = sub.pivot_table(index=["k", "tau"], columns="metric", values="value", sort=False).reset_index()
        rows = [{"k": int(r["k"]), "tau": None if r["tau"] == "uniform" else float(r["tau"]),
                 "pearson": r.get("corr_all"), "rank": r.get("rank")} for _, r in piv.iterrows()]
        b = select_rule(rows)
        if b is not None:
            best[str(arm)] = b
    return best


def reselect(cell: str, *, rank: bool = False, score: bool = True, force: bool = False) -> dict:
    """Re-select, rebuild and score one cell over the distinct grid (see the module docstring)."""
    cell = os.path.realpath(cell)
    tag = TAG
    meta = _read_json(os.path.join(cell, "meta.json"))
    if not meta:
        raise SystemExit(f"{cell}/meta.json is missing or empty: not a run_baseline output dir")
    if not force and tag in (meta.get("tuned_readouts") or []) and \
            os.path.isdir(os.path.join(cell, "systema", f"{meta['method']}_{tag}")):
        print(f"SKIP {cell}: {tag} already present (pass --force to redo)", flush=True)
        return {"tag": tag, "skipped": True}
    for f in ("tuning_grid.parquet", "neighbors_val.npz", "neighbors_test.npz", "coverage.parquet"):
        if not os.path.exists(os.path.join(cell, f)):
            raise SystemExit(f"{cell}/{f} not found: rerun run_baseline (it writes the validation grid and neighbours)")
    table = pd.read_parquet(os.path.join(cell, "tuning_grid.parquet"))
    if not set(METRIC_OF.values()) <= set(table["metric"]):
        raise SystemExit(f"tuning_grid.parquet has metrics {sorted(table['metric'].unique())}; need corr_all and rank")
    npz_val = np.load(os.path.join(cell, "neighbors_val.npz"))
    if npz_val["idx"].shape[1] < max(K_GRID):
        raise SystemExit(f"neighbors_val.npz stores {npz_val['idx'].shape[1]} neighbours; need {max(K_GRID)}")

    c = load_cell(cell, meta, score=score)
    val_index, _, _ = D.condition_means(c["resp"]["val"])
    try:
        keep = val_keep(val_index, npz_val)
    except ValueError as e:
        raise SystemExit(str(e))
    # the cell's own validation-rank convention: the run's compound names (run_baseline), or, for cells that do not
    # record it (the scaling-figure cells), the validation compounds only
    names = None
    if meta.get("val_rank_compound_names") == "run":
        from crest.eval.retrieval.retrieval_rank import _compound_names

        names = _compound_names(c["run"])
    fns = VM.build_metrics(c["resp"]["val"], c["genes"], keep, compound_names=names)
    idx_v = npz_val["idx"].astype(np.int64)
    cos_v = npz_val["cos"].astype(np.float64)
    S = c["atlas"].S
    if len(idx_v) and int(idx_v.max()) >= len(S):
        raise SystemExit("neighbors_val.npz indexes beyond the rebuilt atlas")

    def compute(k, tau):
        pred = predict(idx_v, cos_v, S, k, tau)
        return {m: fns[m](pred, k, tau) for m in METRIC_OF.values()}

    arms = sorted(table["arm"].unique())
    stored = stored_lookup(table)
    k0, t0 = SELF_CHECK
    chk = compute(k0, t0)
    for m in METRIC_OF.values():
        for a in arms:
            s = stored.get((k0, tau_label(t0), a, m))
            v = chk[m].get(a)
            if s is None or v is None or not abs(s - v) <= TOL[m]:
                raise SystemExit(f"self-check failed at (k={k0}, tau={t0}) {a} {m}: stored {s} vs recomputed {v}")
    print(f"self-check ok at (k={k0}, tau={t0})", flush=True)

    tab = assemble_grid(list(grid_points(distinct=True)), stored, compute, arms)
    tab.to_parquet(os.path.join(cell, "tuning_grid_both.parquet"), index=False)
    best = select_from_table(tab)

    coverage = pd.read_parquet(os.path.join(cell, "coverage.parquet"))
    covered = coverage["covered"].to_numpy(bool)
    mods = coverage["modality"].astype(str).to_numpy()
    choice = {g: choice_for(best, g, fallback="gene") for g in sorted(set(mods[covered]))}
    edge = edge_flags(best, K_GRID, TAU_GRID)
    entry = {"select_rule": "both", "reference": "tune.select_rule over tune.grid_points(distinct=True)",
             "k_grid": list(K_GRID), "tau_grid": [tau_label(t) for t in TAU_GRID],
             "n_grid_points": int(len(tab[["k", "tau"]].drop_duplicates())),
             "n_computed_points": int(len(tab[tab["source"] == "computed"][["k", "tau"]].drop_duplicates())),
             "choice": choice, "best": best, "edge": edge, "val_scorer": "fast",
             "retuned": True, "retuned_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    pred = write_tuned(cell, meta, c, coverage, choice, tag, entry, score=score, rank=rank)
    print(f"{cell}: {tag} choice {choice}", flush=True)
    return {"tag": tag, "choice": choice, "best": best, "grid": tab, "pred": pred}


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--cell", required=True, nargs="+", help="run_baseline output dir(s)")
    ap.add_argument("--rank", action="store_true", help="also score discrimination rank for the tuned frame")
    ap.add_argument("--no-score", action="store_true", help="select and write predictions only")
    ap.add_argument("--force", action="store_true", help="redo cells that already have the readout")
    a = ap.parse_args(argv)
    if a.rank and a.no_score:
        ap.error("--rank needs scoring (drop --no-score)")
    for cell in a.cell:
        reselect(cell, rank=a.rank, score=not a.no_score, force=a.force)


if __name__ == "__main__":
    main()
