"""Pick one Latent Additive grid point per split with the combined validation rule.

For every trained grid point of a split, the decoded validation predictions (upstream ``predict`` on the
split's validation conditions; GT = condition means of the measured validation responses) are scored with the
same two validation metrics the (k, tau) tuner uses (``crest.eval.baselines_knn.val_metrics``): Pearson Δ
(``corr_all``; higher = better) and discrimination rank (``rank``, strata by the run's compound names; lower =
better), per arm.
The selection key is the rank-sum over both metrics and both arms (ties -> the rank metric, then the
smaller model). One model per split is required because the decode readout is a single network; the
per-arm (k, tau) of the kNN readouts is tuned separately afterwards.

    $PY -m crest.baselines.latent_additive.select --runs <run_cv5_sK_la_cfg1> <run_..._cfg2> ... --out selection.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def val_metrics(run: str) -> dict:
    from crest.eval.baselines_knn import data as D
    from crest.eval.baselines_knn import val_metrics as VM
    from crest.eval.retrieval.retrieval_rank import _compound_names

    from .embed import LAEncoder

    splits = D.read_splits(run)
    _, genes = D.test_queries(run)
    resp = D.load_responses(run, genes, splits)
    vidx, _, vmods = D.condition_means(resp["val"])
    enc = LAEncoder(run, "cuda" if __import__("torch").cuda.is_available() else "cpu")
    y, ok = enc.predict(vidx.get_level_values(0).to_numpy(), vidx.get_level_values(1).to_numpy(), vmods)
    pos = {g: i for i, g in enumerate(enc.genes)}
    y = y[ok][:, [pos[g] for g in genes]]
    fns = VM.build_metrics(resp["val"], genes, ok, compound_names=_compound_names(run))
    pear, rank = fns["corr_all"](y), fns["rank"](y)
    return {"run": run, "config": enc.metrics["config"]["name"], "n_params": enc.metrics.get("n_params"),
            "val_coverage": float(ok.mean()), "val_n": int(len(ok)),
            **{f"val_pearson_{a}": float(v) for a, v in pear.items()},
            **{f"val_rank_{a}": float(v) for a, v in rank.items()},
            "val_mse_upstream": enc.metrics.get("val_mse")}


def choose(df: pd.DataFrame) -> pd.Series:
    """Rank-sum over (Pearson Δ desc, rank asc) x arms; ties -> rank metric, then fewer parameters."""
    arms = [c[len("val_pearson_"):] for c in df.columns if c.startswith("val_pearson_")]
    key = sum(df[f"val_pearson_{a}"].rank(ascending=False) + df[f"val_rank_{a}"].rank(ascending=True) for a in arms)
    tie = sum(df[f"val_rank_{a}"].rank(ascending=True) for a in arms)
    df = df.assign(_key=key + 1e-6 * tie, _n=df["n_params"].fillna(np.inf))
    return df.sort_values(["_key", "_n"]).iloc[0]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    x = ap.parse_args()
    df = pd.DataFrame([val_metrics(r) for r in x.runs])
    best = choose(df)
    out = {"rule": "rank-sum of val Pearson Δ (desc) + val discrimination rank (asc), summed over arms",
           "selected": {"config": best["config"], "run": best["run"]}, "grid": df.to_dict(orient="records")}
    Path(x.out).write_text(json.dumps(out, indent=2, default=float))
    print(json.dumps(out["selected"]))
    print(df.drop(columns=["run"]).to_string(index=False))


if __name__ == "__main__":
    main()
