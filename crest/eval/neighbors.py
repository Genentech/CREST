"""Long-format export of a CREST run's top-50 atlas neighbours (input of ``tab:neighbor_same_pert``).

    python -m crest.eval.neighbors --run RUN --name cv5_s1 --out-dir <runs-root>/neighbors/neighbors

Reads ``<run>/eval/knn_neighbors_k50.npz`` -- the cache behind CREST's softmax-kNN readout
(:mod:`crest.eval.systema.knn_cache`: query = test ``z``, keys = training responses ``S_train @ W.T``, cosine,
top 50) -- and labels its rows. Atlas rows are reloaded in the cache's order with the readout's own loader
(:func:`crest.eval.systema.knn_response_predict._load_raw_s`); the reloaded perturbation labels must equal the
cache's ``Ptr`` exactly, so every neighbour index maps to the right atlas row. Query modality is taken from the
run's softmax-readout scores (``eval/systema/softmax_k50_t0.1/per_sample.parquet``, ``group``).

Writes ``<out-dir>/<name>_neighbors.parquet`` (``q, rank, t, cos``; one row per query x rank 1..50),
``<name>_queries.parquet`` (``q, q_pert, q_cell, q_mod``) and ``<name>_atlas.parquet`` (``t, t_pert, t_cell, t_mod``).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

K = 50
READOUT = "softmax_k50_t0.1"


def neighbor_tables(run: str | Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """(neighbours, queries, atlas) of one run; see the module docstring for the columns."""
    from crest.eval.systema.knn_response_predict import _load_raw_s

    run = Path(run)
    z = np.load(run / "eval" / f"knn_neighbors_k{K}.npz", allow_pickle=False)
    nbr, cos = z["nbr"], z["cos"].astype(np.float64)
    q_pert, q_cell, ptr = z["q_pert"].astype(str), z["q_cell"].astype(str), z["Ptr"].astype(str)
    with open(run / "splits.json") as f:
        splits = json.load(f)
    _, P, C, Mo = _load_raw_s(str(run), list(z["genes"]), splits)["train"]
    P = np.asarray([str(p) for p in P])
    if len(P) != len(ptr) or not np.array_equal(P, ptr):
        raise SystemExit(f"{run}: reloaded atlas order != cache Ptr ({len(P)} vs {len(ptr)})")
    atlas = pd.DataFrame({"t": np.arange(len(P)), "t_pert": P, "t_cell": np.asarray(C, dtype=str),
                          "t_mod": np.asarray(Mo, dtype=str)})
    nq = len(q_pert)
    neigh = pd.DataFrame({"q": np.repeat(np.arange(nq), K), "rank": np.tile(np.arange(1, K + 1), nq),
                          "t": nbr.reshape(-1).astype(np.int64), "cos": cos.reshape(-1)})
    ps = pd.read_parquet(run / "eval" / "systema" / READOUT / "per_sample.parquet",
                         columns=["perturbation", "cell_line", "gene_set", "group"])
    ps = ps[(ps.gene_set == "ag") & ps.group.isin(["gene", "compound"])]
    mod = pd.Series(ps.group.to_numpy(), index=pd.MultiIndex.from_frame(ps[["perturbation", "cell_line"]]))
    queries = pd.DataFrame({"q": np.arange(nq), "q_pert": q_pert, "q_cell": q_cell,
                            "q_mod": mod.reindex(pd.MultiIndex.from_arrays([q_pert, q_cell])).to_numpy()})
    if queries.q_mod.isna().any():
        raise SystemExit(f"{int(queries.q_mod.isna().sum())} queries have no modality in per_sample.parquet")
    return neigh, queries, atlas


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run", required=True, help="CREST run directory (with eval/knn_neighbors_k50.npz)")
    ap.add_argument("--name", required=True, help="file prefix, e.g. cv5_s1")
    ap.add_argument("--out-dir", required=True)
    a = ap.parse_args(argv)
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for kind, df in zip(("neighbors", "queries", "atlas"), neighbor_tables(a.run)):
        df.to_parquet(out / f"{a.name}_{kind}.parquet", index=False)
        print("wrote", out / f"{a.name}_{kind}.parquet")


if __name__ == "__main__":
    main()
