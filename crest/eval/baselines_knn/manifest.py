"""Split manifest -> (split [x seed] x model x method) tasks for the Slurm arrays.

Manifest (YAML), one run per model per split::

    splits:
      <split_id>:
        crest: <run dir>     # also provides the split / gene axis for the PCA-kNN baseline
        mse:   <run dir>
        wmse:  <run dir>

or several training seeds per split::

    splits:
      <split_id>:
        seeds:
          85: {crest: <run dir>, mse: <run dir>, wmse: <run dir>}
          86: {...}

Run paths must be absolute. Every run listed under one split (all seeds, all models) must carry a
byte-identical ``splits.json`` and the same test query index (``eval/logfc_predictions.pq`` index
columns). ``readouts`` tasks (the kNN readouts of the trained backbones) are expanded per seed
(``<root>/<split>/s<seed>/<model>/<method>``); ``pca_knn`` tasks once per split (their regressors do not depend on the encoder seed), using the lowest seed's CREST
run for the split and gene axis.

    $PY -m crest.eval.baselines_knn.manifest --manifest M --experiment readouts --runs-root R --list
    $PY -m crest.eval.baselines_knn.manifest --manifest M --experiment readouts --runs-root R --index 3
"""
from __future__ import annotations

import argparse
import hashlib
import os
import shlex

import yaml

from crest.eval.baselines_knn.providers import READOUT_METHODS, PCA_KNN_METHODS

MODELS = ("crest", "mse", "wmse")


def _sha(path: str) -> str:
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def seed_runs(entry: dict) -> dict:
    """``{seed or None: {model: run dir}}`` for one split entry (flat entries have one ``None`` seed)."""
    if "seeds" in entry:
        if set(entry) != {"seeds"}:
            raise ValueError(f"a split with 'seeds' must have no other keys, got {sorted(entry)}")
        return {int(k): dict(v) for k, v in sorted(entry["seeds"].items(), key=lambda kv: int(kv[0]))}
    return {None: dict(entry)}


def _all_runs(entry: dict) -> dict:
    return {(f"s{seed}/{model}" if seed is not None else model): run
            for seed, runs in seed_runs(entry).items() for model, run in runs.items()}


def load(path: str) -> dict:
    with open(path) as f:
        m = yaml.safe_load(f)
    for sid, entry in m["splits"].items():
        runs = _all_runs(entry)
        rel = {k: v for k, v in runs.items() if not os.path.isabs(str(v))}
        if rel:
            raise ValueError(f"split {sid}: run paths must be absolute, got {rel}")
        shas = {k: _sha(os.path.join(v, "splits.json")) for k, v in runs.items()}
        if len(set(shas.values())) != 1:
            raise ValueError(f"split {sid}: splits.json differs across runs {shas}")
        queries = {k: _test_queries(v) for k, v in runs.items()}
        ref_name, ref = next(iter(queries.items()))
        for k, q in queries.items():
            if q != ref:
                raise ValueError(f"split {sid}: test query index of {k!r} ({len(q)} rows) differs from "
                                 f"{ref_name!r} ({len(ref)} rows); {len(q ^ ref)} keys differ")
    return m


def _test_queries(run: str) -> frozenset:
    """The run's test (perturbation, cell_line) keys, read from the index columns only."""
    from crest.eval.systema.knn_cache import _query_index_and_genes

    q_pert, q_cell, _genes, _names = _query_index_and_genes(run)
    keys = list(zip(q_pert, q_cell))
    if len(set(keys)) != len(keys):
        raise ValueError(f"{run}: duplicate (perturbation, cell_line) keys in the test query index")
    return frozenset(keys)


def expand(m: dict, experiment: str, *, runs_root: str, models=None, methods=None) -> list[dict]:
    """Tasks for ``experiment``; ``models`` / ``methods`` (iterables) restrict the readouts' model and method axes."""
    if not os.path.isabs(runs_root):
        raise ValueError(f"runs_root must be an absolute path (got {runs_root!r})")
    tasks = []
    for sid, entry in m["splits"].items():
        by_seed = seed_runs(entry)
        if experiment == "readouts":
            for seed, runs in by_seed.items():
                base = f"{runs_root}/{sid}" + (f"/s{seed}" if seed is not None else "")
                for model in MODELS:
                    if model in runs and (models is None or model in models):
                        tasks += [{"split": sid, "seed": seed, "model": model, "method": meth,
                                   "run": runs[model], "out": f"{base}/{model}/{meth}"}
                                  for meth in READOUT_METHODS if methods is None or meth in methods]
        elif experiment == "pca_knn":
            crest = [runs["crest"] for runs in by_seed.values() if "crest" in runs]
            if not crest:
                raise ValueError(f"split {sid}: pca_knn needs a 'crest' run (it provides the split and gene "
                                 f"axis); found {sorted(_all_runs(entry))}")
            tasks += [{"split": sid, "seed": None, "model": "baseline", "method": meth, "run": crest[0],
                       "out": f"{runs_root}/{sid}/baseline/{meth}"} for meth in PCA_KNN_METHODS]
        else:
            raise ValueError(f"unknown experiment {experiment!r}")
    return tasks


def _subset(arg: str | None, allowed) -> list[str] | None:
    """Parse a comma-separated CLI filter; None = no filter; unknown values are an error."""
    if arg is None:
        return None
    vals = [v for v in arg.split(",") if v]
    bad = [v for v in vals if v not in allowed]
    if bad:
        raise SystemExit(f"unknown value(s) {bad}; choose from {list(allowed)}")
    return vals


def command(task: dict, *, device: str = "cpu", extra: list[str] | None = None) -> list[str]:
    return ["-m", "crest.eval.baselines_knn.run_baseline", "--method", task["method"],
            "--run", task["run"], "--out", task["out"], "--device", device, *(extra or [])]


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--experiment", required=True, choices=["readouts", "pca_knn"],
                    help="readouts: kNN readouts of the CREST / MSE / wMSE runs; pca_knn: the PCA-kNN baseline")
    ap.add_argument("--runs-root", required=True)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--models", default=None, help="readouts: comma-separated subset of crest,mse,wmse")
    ap.add_argument("--methods", default=None, help="readouts: comma-separated subset of code_resp,expr_resp")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--list", action="store_true")
    g.add_argument("--index", type=int)
    a, extra = ap.parse_known_args(argv)
    tasks = expand(load(a.manifest), a.experiment, runs_root=a.runs_root,
                   models=_subset(a.models, MODELS), methods=_subset(a.methods, READOUT_METHODS))
    if a.list:
        for i, t in enumerate(tasks):
            seed = "-" if t["seed"] is None else t["seed"]
            print(i, t["split"], seed, t["model"], t["method"], t["out"], sep="\t")
    else:
        print(shlex.join(command(tasks[a.index], device=a.device, extra=extra)))


if __name__ == "__main__":
    main()
