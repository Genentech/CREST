"""Run one retrieval baseline on one run's split: neighbours -> select (k, tau) on val -> predict -> score.

    $PY -m crest.eval.baselines_knn.run_baseline --method code_resp --run <run_dir> --out <out_dir>
        [--device cuda] [--min-coverage 0.95] [--allow-partial] [--no-score]
        [--atlas-from <run_dir>] [--atlas-name NAME] [--rank] [--k-grid K ...] [--tau-grid T|uniform ...]

The manuscript's cells ran ``--rank`` on the default grid (``readout.K_GRID`` x ``readout.TAU_GRID``).

``--atlas-from R`` retrieves from the train lines of run R (minus this run's val/test lines) instead
of this run's own; ``neighbors_test.npz`` indices then point into that atlas.

The uncovered-row fallback always comes from the fit split (``resp["train"]``), regardless of
``--atlas-from``.

The split always comes from ``<run>/splits.json``: each split has its own trained runs, so there is
no override (it could leak test lines into the atlas or mismatch the encoder).

Every method is scored on the SAME population: all of the run's test conditions. Test queries a
method cannot represent get a declared fallback that is the same for every method: the
per-condition mean training response of the query's modality, averaged over that modality's
train conditions (all of ``resp["train"]``, not the provider's atlas rows). They are flagged in
``coverage.parquet``. The run aborts when coverage (overall or per modality, test or validation) is
below ``--min-coverage`` unless ``--allow-partial`` is given. Scoring is preflighted (context
loaded, per-arm alignment checked) before any prediction or score artifact is written.

``neighbors_test.npz`` indices (``idx``, ``atlas_rows``) point into the filtered
atlas order (``resp["train"]`` by default), whose perturbation labels are stored as ``Ptr``.

Selection: (k, tau) is chosen per arm on the covered validation conditions by
:func:`crest.eval.baselines_knn.tune.tune` (the manuscript's rule) over the PRODUCT k x tau grid
(``tune.grid_points(distinct=False)``; the Table 2 cells). Both validation metrics (``val_metrics``:
``corr_all`` by the vectorised scorer, ``rank`` by :mod:`crest.eval.fast_rank`) are evaluated at every grid
point; the grid (``tuning_grid.parquet``: k, tau, arm, metric, value) and the covered validation neighbours
(``neighbors_val.npz``) are saved so the selection can be redone over the distinct grid without recomputing
(:mod:`crest.eval.baselines_knn.reselect`).

Test predictions are not written: rebuild them from ``neighbors_test.npz`` plus the choice in ``tuning.json``
(:func:`crest.eval.baselines_knn.reselect.rebuild_predictions`).

Writes into ``--out`` only (the run dir is read-only): ``tuning.json``, ``tuning_grid.parquet``, ``meta.json``,
``coverage.parquet``, ``neighbors_{val,test}.npz``,
``systema/<method>_{fixed,tuned}/``, ``retrieval_k/<method>_{fixed,tuned}/results.json`` (and with ``--rank``
``retrieval_rank/<method>_{fixed,tuned}/``). Set ``CREST_EXP_ROOT`` to a writable root: the scorer's
ground-truth cache goes to ``$CREST_EXP_ROOT/_cache``.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os

import numpy as np
import pandas as pd

from crest.eval.atlas.build import build_atlas
from crest.eval.atlas.spec import OWN, AtlasSpec
from crest.eval.baselines_knn import data as D
from crest.eval.baselines_knn import val_metrics as VM
from crest.eval.baselines_knn.providers import PROVIDERS, Embeddings, Inputs
from crest.eval.baselines_knn.readout import (FIXED, K_GRID, K_MAX, TAU_GRID, neighbors, neighbors_by_group,
                                              predict)
from crest.eval.baselines_knn.tune import choice_for, edge_flags, grid_table, tune

FALLBACK = "per-condition train mean of the modality"

def array_sha256(a: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(a).reshape(-1).view(np.uint8)).hexdigest()


def atomic_json(path: str, obj, **kw) -> None:
    """``json.dump(obj, indent=2, **kw)`` to a temp file in the same dir, then ``os.replace`` (same bytes)."""
    tmp = f"{path}.tmp{os.getpid()}"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=2, **kw)
    os.replace(tmp, path)


def _nbrs(emb: Embeddings, Q, q_mods, k_max: int = K_MAX):
    if emb.key_groups is None:
        return neighbors(Q, emb.keys, k_max)
    return neighbors_by_group(Q, q_mods, emb.keys, emb.key_groups, k_max)


def parse_k_grid(values) -> tuple[int, ...]:
    """Validate ``--k-grid``: ints >= 1."""
    ks = tuple(int(v) for v in values)
    if not ks or min(ks) < 1:
        raise ValueError(f"--k-grid needs ints >= 1 (got {list(values)})")
    return ks


def parse_tau_grid(values) -> tuple[float | None, ...]:
    """Validate ``--tau-grid``: floats > 0 or the literal ``uniform`` (-> None)."""
    out = []
    for v in values:
        if v is None or str(v).lower() == "uniform":
            out.append(None)
            continue
        t = float(v)
        if not t > 0:
            raise ValueError(f"--tau-grid needs floats > 0 or 'uniform' (got {v!r})")
        out.append(t)
    if not out:
        raise ValueError("--tau-grid is empty")
    return tuple(out)


def _predict_by_choice(idx, cos, S_atlas, mods, choice: dict) -> np.ndarray:
    pred = np.zeros((idx.shape[0], S_atlas.shape[1]), np.float32)
    for g in np.unique(mods):
        r = np.where(mods == g)[0]
        pred[r] = predict(idx[r], cos[r], S_atlas, choice[g]["k"], choice[g]["tau"])
    return pred


def _read_json(path: str) -> dict:
    try:
        with open(path) as f:
            d = json.load(f)
        return d if isinstance(d, dict) else {}
    except (OSError, ValueError):
        return {}


def tuned_tags_on_disk(out_dir: str, method: str) -> list[str]:
    """Tuned readout names (``tuned``, ``tuned_both``) with a systema summary under ``out_dir``."""
    root, pre = os.path.join(out_dir, "systema"), f"{method}_"
    if not os.path.isdir(root):
        return []
    return sorted(d[len(pre):] for d in os.listdir(root)
                  if d.startswith(pre + "tuned") and os.path.exists(os.path.join(root, d, "summary.json")))


def coverage_report(emb: Embeddings, *, train_mods, val_mods, test_mods, fit_mods=None) -> dict:
    """Covered / total counts overall and per modality (test, validation, atlas, train rows).

    ``train_mods`` are the atlas rows' modalities (``atlas_n`` counts those kept by the provider);
    ``fit_mods`` (default: ``train_mods``) are the fit split's, counted in ``train_n``.
    """
    train_mods, val_mods, test_mods = (np.asarray(x).astype(str) for x in (train_mods, val_mods, test_mods))
    fit_mods = train_mods if fit_mods is None else np.asarray(fit_mods).astype(str)
    atlas_mods = train_mods[emb.atlas_rows]

    def block(t, v, a, tr):
        return {"test_ok": int(emb.q_test_ok[t].sum()), "test_n": int(t.sum()),
                "val_ok": int(emb.q_val_ok[v].sum()), "val_n": int(v.sum()),
                "atlas_n": int(a.sum()), "train_n": int(tr.sum())}

    out = block(np.ones(len(test_mods), bool), np.ones(len(val_mods), bool),
                np.ones(len(atlas_mods), bool), np.ones(len(fit_mods), bool))
    mods = sorted(set(test_mods) | set(val_mods) | set(train_mods) | set(fit_mods))
    out["by_modality"] = {m: block(test_mods == m, val_mods == m, atlas_mods == m, fit_mods == m) for m in mods}
    out["fallback"] = FALLBACK
    return out


def coverage_failures(cov: dict, min_coverage: float) -> list[str]:
    """Human-readable failures where test/val coverage (overall or per modality) < ``min_coverage``."""
    fails = []
    for label, c in [("overall", cov)] + sorted(cov.get("by_modality", {}).items()):
        for role in ("test", "val"):
            n, ok = c.get(f"{role}_n", 0), c.get(f"{role}_ok", 0)
            if n and ok / n < min_coverage:
                fails.append(f"{role} coverage {label}: {ok}/{n} = {ok / n:.3f} < {min_coverage}")
    return fails


def run_core(emb: Embeddings, S_train: np.ndarray, *, train_mods, train_perts, val_mods, test_index,
             test_mods, genes, score_fns: dict, out_dir: str, fallback: dict, splits_sha256: str = "",
             fit_mods=None, k_grid=K_GRID, tau_grid=TAU_GRID, val_index: pd.MultiIndex | None = None) -> dict:
    """Tune on the covered val rows, predict every test row (fallback for uncovered ones), write artifacts.

    ``score_fns`` (``{metric: score(pred, k, tau) -> {arm: value}}``, see ``val_metrics.build_metrics``)
    receive predictions for the covered validation rows only (``emb.q_val_ok``) and must hold ``corr_all`` and
    ``rank``. ``fallback`` maps a modality to the prediction used for uncovered test rows
    (``data.modality_fallback(train)``). ``S_train`` / ``train_mods`` / ``train_perts`` are the ATLAS rows
    (``resp["train"]`` by default, or the ``--atlas-from`` atlas), in atlas order; ``fit_mods`` (optional) are
    the fit split's modalities, for ``train_n``. The prediction frames are returned, not written; rebuild them
    from ``neighbors_test.npz`` plus the choice in ``tuning.json``. ``val_index`` (the validation condition index) labels ``neighbors_val.npz``.
    """
    os.makedirs(out_dir, exist_ok=True)
    train_mods, val_mods, test_mods = (np.asarray(x).astype(str) for x in (train_mods, val_mods, test_mods))
    if len(train_mods) != len(S_train):
        raise ValueError(f"len(train_mods)={len(train_mods)} != len(S_train)={len(S_train)}")
    if len(test_mods) != len(test_index) or len(emb.q_test) != len(test_index):
        raise ValueError("test queries, test modalities and test_index differ in length")
    k_grid, tau_grid = tuple(k_grid), tuple(tau_grid)
    k_max = max(set(k_grid) | {FIXED[0]})      # the fixed readout always has enough neighbours
    S_atlas = S_train[emb.atlas_rows]
    vr, tr = np.where(emb.q_val_ok)[0], np.where(emb.q_test_ok)[0]
    if not len(vr):
        raise ValueError("no covered validation queries: (k, tau) cannot be tuned")
    idx_v, cos_v = _nbrs(emb, emb.q_val[vr], val_mods[vr], k_max)
    tuned = tune(idx_v, cos_v, S_atlas, score_fns, k_grid=k_grid, tau_grid=tau_grid)

    groups = sorted(set(test_mods[tr]))
    choice = {g: choice_for(tuned["best"], g, fallback="gene") for g in groups}
    for g, c in choice.items():
        if "borrowed_from" in c:
            print(f"WARNING: no tuned (k, tau) for the {g} arm; borrowed from {c['borrowed_from']}", flush=True)
    fixed = {g: {"k": FIXED[0], "tau": FIXED[1]} for g in groups}
    if len(tr):
        idx_t, cos_t = _nbrs(emb, emb.q_test[tr], test_mods[tr], k_max)
    else:
        idx_t, cos_t = np.zeros((0, k_max), np.int64), np.zeros((0, k_max))

    uncovered = np.setdiff1d(np.arange(len(test_index)), tr)
    missing = sorted(set(test_mods[uncovered]) - set(fallback))
    if missing:
        raise ValueError(f"no fallback prediction for uncovered test modality {missing} (no train rows?)")

    frames = {}
    for name, ch in (("fixed", fixed), ("tuned", choice)):
        pred = np.empty((len(test_index), S_atlas.shape[1]), np.float32)
        pred[tr] = _predict_by_choice(idx_t, cos_t, S_atlas, test_mods[tr], ch)
        for i in uncovered:
            pred[i] = fallback[test_mods[i]]
        frames[name] = pd.DataFrame(pred, index=test_index, columns=list(genes))

    covered = np.zeros(len(test_index), bool); covered[tr] = True
    pd.DataFrame({"covered": covered, "modality": test_mods}, index=test_index).to_parquet(
        os.path.join(out_dir, "coverage.parquet"))
    edge = edge_flags(tuned["best"], k_grid, tau_grid)
    tj = {"grid": tuned["grid"], "best": tuned["best"], "skipped_k": tuned["skipped_k"],
          "choice": choice, "fixed": fixed, "edge": edge}
    atomic_json(os.path.join(out_dir, "tuning.json"), tj)
    grid_table(tuned["grid"]).to_parquet(os.path.join(out_dir, "tuning_grid.parquet"), index=False)
    extra = {} if val_index is None else {
        "q_pert": np.asarray(val_index.get_level_values(0))[vr].astype(str),
        "q_cell": np.asarray(val_index.get_level_values(1))[vr].astype(str)}
    np.savez_compressed(os.path.join(out_dir, "neighbors_val.npz"),
                        idx=emb.atlas_rows[idx_v].astype(np.int32), cos=cos_v.astype(np.float32),
                        atlas_rows=np.asarray(emb.atlas_rows), **extra)
    np.savez_compressed(os.path.join(out_dir, "neighbors_test.npz"),
                        idx=emb.atlas_rows[idx_t].astype(np.int32), cos=cos_t.astype(np.float32),
                        q_pert=np.asarray(test_index.get_level_values(0))[tr].astype(str),
                        q_cell=np.asarray(test_index.get_level_values(1))[tr].astype(str),
                        atlas_rows=np.asarray(emb.atlas_rows),
                        Ptr=np.asarray(train_perts).astype(str), genes=np.asarray(list(genes), dtype=str),
                        splits_sha256=np.asarray(splits_sha256))
    coverage = coverage_report(emb, train_mods=train_mods, val_mods=val_mods, test_mods=test_mods,
                               fit_mods=fit_mods)
    return {"frames": frames, "choice": choice, "fixed": fixed, "coverage": coverage, "tuned": tuned}


def _inside(path: str, root: str) -> bool:
    return os.path.commonpath([path, root]) == root


def check_writable_outputs(run: str, out: str, cache_dir: str | None, readonly_roots) -> None:
    """Refuse outputs (``out``, the scorer's GT ``cache_dir``) inside the run dir or a read-only root.

    All paths are resolved with ``realpath`` so a symlink into the run dir is caught too.
    """
    run, out = os.path.realpath(run), os.path.realpath(out)
    roots = [run] + [os.path.realpath(r) for r in readonly_roots if r]
    for root in roots:
        if _inside(out, root):
            raise SystemExit(f"--out {out} lies inside the read-only {root}")
        if cache_dir is not None and _inside(os.path.realpath(cache_dir), root):
            raise SystemExit(f"the scorer's GT cache {os.path.realpath(cache_dir)} lies inside the "
                             f"read-only {root}: set CREST_EXP_ROOT to a writable root")


def preflight_scoring(run: str, test_index: pd.MultiIndex, test_mods) -> dict:
    """Load the scoring context and decide how retrieval is split by arm, before anything is written.

    Both modalities in the test index -> ``groups = modality_series(ctx)`` (each needs >= 2 rows
    aligned with the GT, else ``SystemExit``). One modality -> ``groups=None`` and
    ``single_modality=<arm>``. Returns ``{"ctx", "groups", "single_modality", "aligned"}``.
    """
    from crest.eval.retrieval.retrieval_k import modality_series
    from crest.eval.systema.score_predictions import load_run_context

    ctx = load_run_context(run)
    ms = modality_series(ctx)
    aligned_ms = ms[ms.index.isin(test_index)]
    aligned = {m: int((aligned_ms == m).sum()) for m in ("gene", "compound")}
    present = sorted(set(np.asarray(test_mods).astype(str)))
    short = {m: aligned.get(m, 0) for m in present if aligned.get(m, 0) < 2}
    if short:
        raise SystemExit(f"retrieval needs >= 2 test rows aligned with the GT per arm; got {short} "
                         f"(aligned counts {aligned}). Wrong split dir or stale GT?")
    if len(present) == 1:
        return {"ctx": ctx, "groups": None, "single_modality": present[0], "aligned": aligned}
    return {"ctx": ctx, "groups": ms, "single_modality": None, "aligned": aligned}


def score_frame(pred: pd.DataFrame, pf: dict, tag: str, out_dir: str, params: dict, *,
                compound_names=None, rank: bool = False) -> None:
    """Score one prediction frame with the preflighted context ``pf`` (see :func:`preflight_scoring`).

    Writes ``<out_dir>/systema/<tag>/``, ``<out_dir>/retrieval_k/<tag>/results.json`` and, with
    ``rank``, ``<out_dir>/retrieval_rank/<tag>/`` (including the combined-modality pool).
    """
    from crest.eval.retrieval.retrieval_k import score_retrieval_k
    from crest.eval.systema.score_predictions import score_and_persist

    ctx = pf["ctx"]
    score_and_persist(pred, ctx, method=tag, readout=tag, headline=False, params=params,
                      out_root=os.path.join(out_dir, "systema"))
    res = score_retrieval_k(pred, ctx, groups=pf["groups"])
    if pf["single_modality"] is not None:
        res["by_modality"] = None
        res["single_modality"] = pf["single_modality"]
    res["space"] = "expression"
    res["coverage"] = params.get("coverage")
    rdir = os.path.join(out_dir, "retrieval_k", tag)
    os.makedirs(rdir, exist_ok=True)
    atomic_json(os.path.join(rdir, "results.json"), res, default=float)
    if rank:
        from crest.eval.retrieval.retrieval_rank import _score_and_write

        _score_and_write(pred, ctx, os.path.join(out_dir, "retrieval_rank", tag),
                         compound_names=compound_names, metric="cosine", include_combined=True,
                         provenance={"method": tag, "headline": False})


def _score(frames: dict, pf: dict, method: str, out_dir: str, params: dict, *, run: str | None = None,
           rank: bool = False) -> None:
    """Score each frame (tag ``<method>_<name>``) with :func:`score_frame`."""
    names = None
    if rank:
        from crest.eval.retrieval.retrieval_rank import _compound_names

        names = _compound_names(run)
    for name, pred in frames.items():
        score_frame(pred, pf, f"{method}_{name}", out_dir, params, compound_names=names, rank=rank)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--method", required=True, choices=sorted(PROVIDERS))
    ap.add_argument("--run", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--min-coverage", type=float, default=0.95,
                    help="minimum covered fraction of test and val queries, overall and per modality")
    ap.add_argument("--allow-partial", action="store_true", help="proceed below --min-coverage")
    ap.add_argument("--no-score", action="store_true")
    ap.add_argument("--atlas-from", default=None,
                    help="run dir whose train lines define the atlas (default: --run's own train lines)")
    ap.add_argument("--atlas-name", default=OWN, help="label of the atlas in meta.json / outputs")
    ap.add_argument("--rank", action="store_true", help="also score discrimination rank (retrieval_rank)")
    ap.add_argument("--k-grid", type=int, nargs="+", default=list(K_GRID), help="k values tuned on validation")
    ap.add_argument("--tau-grid", nargs="+", default=[("uniform" if t is None else t) for t in TAU_GRID],
                    help="tau values tuned on validation: floats > 0 or the literal 'uniform'")
    a = ap.parse_args(argv)
    try:
        k_grid, tau_grid = parse_k_grid(a.k_grid), parse_tau_grid(a.tau_grid)
    except ValueError as e:
        ap.error(str(e))
    if a.rank and a.no_score:
        ap.error("--rank needs scoring (drop --no-score)")
    if a.atlas_from and a.atlas_name == OWN:
        ap.error(f"--atlas-name {OWN} is reserved for the run's own lines; pick another name for --atlas-from")
    if a.atlas_from is None and a.atlas_name != OWN:
        ap.error("--atlas-name needs --atlas-from")
    run, out = os.path.realpath(a.run), os.path.realpath(a.out)
    cache_dir = None
    if not a.no_score:
        from crest.eval.systema.eval_pipeline import gt_cache_dir

        cache_dir = gt_cache_dir()
    check_writable_outputs(run, out, cache_dir, [os.environ.get("CREST_PROTECTED_ROOT", "")])

    splits_path = os.path.join(run, "splits.json")
    splits = D.read_splits(run)
    test_index, genes = D.test_queries(run)
    resp = D.load_responses(run, genes, splits)
    for role, why in (("train", "there is no atlas"), ("val", "(k, tau) cannot be tuned"),
                      ("test", "there is nothing to predict or score")):
        if role not in resp:
            raise SystemExit(f"this split has no {role} rows: {why}")
    val_index, _, val_mods = D.condition_means(resp["val"])
    test_mods = D.modality_of(test_index, resp["test"])
    spec = AtlasSpec(a.atlas_name, os.path.realpath(a.atlas_from) if a.atlas_from else None)
    atlas, atlas_report = build_atlas(spec.resolve(splits), run, genes, splits, resp["train"])
    inp = Inputs(run, splits, genes, resp, val_index, val_mods, test_index, test_mods,
                 device=a.device, seed=a.seed,
                 atlas=None if atlas_report["reused_fit"] else atlas)
    emb = PROVIDERS[a.method](inp)
    cov = coverage_report(emb, train_mods=atlas.M, val_mods=val_mods, test_mods=test_mods,
                          fit_mods=resp["train"].M)
    fails = coverage_failures(cov, a.min_coverage)
    if fails and not a.allow_partial:
        raise SystemExit("coverage below --min-coverage (pass --allow-partial to proceed):\n  "
                         + "\n  ".join(fails))
    pf = None if a.no_score else preflight_scoring(run, test_index, test_mods)
    with open(splits_path, "rb") as f:
        splits_sha = hashlib.sha256(f.read()).hexdigest()
    tr = resp["train"]
    # validation rank strata by the run's compound names, as the test scorer (retrieval_rank) does
    from crest.eval.retrieval.retrieval_rank import _compound_names

    score_fns = VM.build_metrics(resp["val"], genes, emb.q_val_ok, compound_names=_compound_names(run))
    res = run_core(emb, atlas.S, train_mods=atlas.M, train_perts=atlas.P, val_mods=val_mods, test_index=test_index,
                   test_mods=test_mods, genes=genes, score_fns=score_fns, out_dir=out,
                   fallback=D.modality_fallback(tr), splits_sha256=splits_sha, fit_mods=tr.M,
                   k_grid=k_grid, tau_grid=tau_grid, val_index=val_index)
    meta = {"method": a.method, "run": run, "splits": splits_path, "splits_sha256": splits_sha,
            "coverage": res["coverage"], "coverage_failures": fails, "min_coverage": a.min_coverage,
            "filter_report": getattr(resp, "filter_report", None),
            "encoder_check": emb.meta.get("encoder_check"),
            "retrieval_arms": None if pf is None else {"single_modality": pf["single_modality"],
                                                       "aligned": pf["aligned"]},
            "choice": res["choice"], "provider": emb.meta,
            "seed": a.seed,
            "atlas": atlas_report, "atlas_S_sha256": array_sha256(atlas.S),
            "val_rank_compound_names": "run",
            "k_grid": list(k_grid), "tau_grid": ["uniform" if t is None else t for t in tau_grid],
            "tuned_readouts": ["tuned"]}
    atomic_json(os.path.join(out, "meta.json"), meta, default=float)
    if not a.no_score:
        _score(res["frames"], pf, a.method, out,
               {"method": a.method, "choice": res["choice"], "coverage": res["coverage"]}, run=run, rank=a.rank)


if __name__ == "__main__":
    main()
