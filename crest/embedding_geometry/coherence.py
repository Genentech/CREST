"""Cross-cell-line coherence of perturbation groups (compound MoA classes) in each representation.

Input of panel (b) of ``tab:interpretability``; ``report.ipynb`` calls the same functions for its cache and figures.

    python -m crest.embedding_geometry.coherence --run-set cv5_s1_s85 --exp-root E \\
        --out <runs-root>/interpretability/coherence/crosscell_cv5_s1_s85.parquet

For one run set (:data:`crest.embedding_geometry.embed.RUN_SETS`): the measured responses of the split's three test
lines (gene KO and compound h5ads under ``$CREST_SHARED_DATA/lincs/h5ad``) are embedded by every model of the set
(:func:`crest.embedding_geometry.embed.compute_embedding`) and by the raw response itself (``RawResponse``, seed -1).
For every group (MoA class from LINCS ``compoundinfo_beta.txt`` with >= 10 compounds; members restricted to
perturbations measured in all three lines, >= 5 of them):

* ``cross`` / ``within`` = mean cosine over pairs of different members from different / the same cell line;
* null = 50,000 random member sets of the same size drawn from the annotated perturbations
  (``numpy.random.default_rng(42)``, restarted per representation);
* empirical one-sided p (+1 corrected), Benjamini-Hochberg q over groups, ``*_sig`` = q < 0.05.

Output: one row per (source, family, seed, group) with ``n_members, {cross,within}_{obs,null,z,p,p_normal,q,sig}``.
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd

from crest.embedding_geometry import embed, paths

MOA_MIN_COMPOUNDS = 10
SEED = 42
FDR_ALPHA = 0.05
CROSS_MIN_MEMBERS = 5
CROSS_N_NULL = 50_000
CROSS_CHUNK_BYTES = 256e6
#: representation keys in output order; ``RawResponse`` is the unprojected control
FAMILIES = ("CREST", "MSE", "WMSE", "RawResponse")
NO_SEED = -1


def runs(run_set: str) -> list[tuple[str, int | None]]:
    """(family, seed) of every representation of ``run_set``, the control last (seed ``None``)."""
    run_dir = embed.RUN_SETS[run_set]
    return [(f, s) for f in FAMILIES[:-1] for s in sorted(s for g, s in run_dir if g == f)] + [("RawResponse", None)]


def load_responses(test_files: Sequence[tuple[str, str, str]], h5ad_dir: Path) -> tuple[np.ndarray, pd.DataFrame]:
    """Stack the test h5ads ``(modality, DepMap id, file)``: ``(R [n, genes] float32, meta)``."""
    import anndata
    mats, metas, genes = [], [], None
    for modality, cell_id, fname in test_files:
        a = anndata.read_h5ad(Path(h5ad_dir) / fname)
        if genes is None:
            genes = list(a.var_names)
        assert list(a.var_names) == genes, f"gene order differs in {fname}"
        mats.append(np.asarray(a.X, dtype=np.float32))
        metas.append(pd.DataFrame({"perturbation": a.obs["perturbation"].astype(str).to_numpy(),
                                   "cell_line": cell_id, "modality": modality}))
    return np.vstack(mats), pd.concat(metas, ignore_index=True)


def load_groups(source: str, universe: set[str], shared_data: Path) -> list[tuple[str, set[str]]]:
    """Groups ``(name, members within universe)`` of ``source`` (only ``moa``: compound MoA classes of LINCS
    ``compoundinfo_beta.txt`` with >= :data:`MOA_MIN_COMPOUNDS` members), deduplicated by members."""
    if source != "moa":
        raise ValueError(f"unknown source: {source} (only 'moa')")
    ci = pd.read_csv(Path(shared_data) / "lincs" / "compoundinfo_beta.txt", sep="\t", low_memory=False)
    ci = ci.dropna(subset=["moa"])[["cmap_name", "moa"]].drop_duplicates()
    named = ci.groupby("moa")["cmap_name"].apply(set).items()
    out, seen = [], set()
    for name, members in named:
        members = frozenset(members) & universe
        if len(members) >= MOA_MIN_COMPOUNDS and members not in seen:
            seen.add(members)
            out.append((str(name), set(members)))
    return out


def cross_universe(meta: pd.DataFrame, groups: list[tuple[str, set[str]]], cells: Sequence[str]):
    """Groups restricted to all-three-line members, the annotated pool, its index and the profile row map."""
    cells = list(cells)
    in_all3 = {p for p, n in meta.groupby("perturbation")["cell_line"].nunique().items() if n == len(cells)}
    groups = [(n, g & in_all3) for n, g in groups]
    groups = [(n, g) for n, g in groups if len(g) >= CROSS_MIN_MEMBERS]
    annotated = sorted(set().union(*(g for _n, g in groups)))
    index = {p: i for i, p in enumerate(annotated)}
    pos = {(p, c): None for p in annotated for c in cells}
    for row, (p, c) in enumerate(zip(meta["perturbation"], meta["cell_line"])):
        if (p, c) in pos:
            pos[(p, c)] = row
    return groups, annotated, index, pos, cells


def cross_grams(X: np.ndarray, annotated: list[str], pos: dict, cells: list[str]):
    """Cross-line and within-line Gram matrices over the annotated pool, and the cross-line diagonal term."""
    X3 = np.stack([X[[pos[(p, c)] for p in annotated]] for c in cells], axis=1).astype(np.float32)
    H = X3[:, 0] @ X3[:, 1].T + X3[:, 0] @ X3[:, 2].T + X3[:, 1] @ X3[:, 2].T
    Wm = X3[:, 0] @ X3[:, 0].T + X3[:, 1] @ X3[:, 1].T + X3[:, 2] @ X3[:, 2].T
    diag = (X3[:, 0] * X3[:, 1]).sum(1) + (X3[:, 0] * X3[:, 2]).sum(1) + (X3[:, 1] * X3[:, 2]).sum(1)
    return H, Wm, diag.astype(np.float32)


def _stats(H, Wm, diag, idx, k):
    """Mean cross- and within-line cosine over different-member pairs of the set(s) ``idx`` ((k,) or (b, k))."""
    rows, cols = idx[..., :, None], idx[..., None, :]
    cross = (H[rows, cols].sum((-2, -1)) - diag[idx].sum(-1)) / (3 * k * (k - 1))
    within = (Wm[rows, cols].sum((-2, -1)) - 3 * k) / (3 * k * (k - 1))
    return cross, within


def sample_distinct(rng: np.random.Generator, P: int, k: int, b: int) -> np.ndarray:
    """``b`` draws of ``k`` distinct indices from ``range(P)`` (rejection of draws with duplicates)."""
    out, have = [], 0
    while have < b:
        cand = rng.integers(0, P, size=(int((b - have) * 1.4) + 32, k))
        cand = cand[(np.diff(np.sort(cand, axis=1), axis=1) > 0).all(axis=1)]
        out.append(cand)
        have += len(cand)
    return np.concatenate(out)[:b]


def null_draws(H, Wm, diag, k: int, n_null: int, rng: np.random.Generator):
    """Null cross / within statistics of ``n_null`` random size-``k`` sets (blocks bounded by CROSS_CHUNK_BYTES)."""
    P = H.shape[0]
    b_max = max(1, int(CROSS_CHUNK_BYTES / (2 * k * k * 4)))
    cross, within = [], []
    for start in range(0, n_null, b_max):
        b = min(b_max, n_null - start)
        c, w = _stats(H, Wm, diag, sample_distinct(rng, P, k, b), k)
        cross.append(c)
        within.append(w)
    return np.concatenate(cross), np.concatenate(within)


def cross_cell_table(X: np.ndarray, meta: pd.DataFrame, groups: list[tuple[str, set[str]]], cells: Sequence[str],
                     rng_seed: int = SEED, n_null: int = CROSS_N_NULL) -> pd.DataFrame:
    """Per-group coherence statistics of one representation ``X`` (rows aligned with ``meta``)."""
    from scipy.stats import false_discovery_control, norm
    groups, annotated, index, pos, cells = cross_universe(meta, groups, cells)
    H, Wm, diag = cross_grams(X, annotated, pos, cells)
    rng = np.random.default_rng(rng_seed)
    nulls, rows = {}, []
    for name, members in groups:
        idx = np.array(sorted(index[p] for p in members))   # fixed order: obs sums do not depend on set order
        k = idx.size
        if k not in nulls:
            nulls[k] = null_draws(H, Wm, diag, k, n_null, rng)
        nc, nw = nulls[k]
        obs_c, obs_w = _stats(H, Wm, diag, idx, k)
        row = {"group_name": name, "n_members": k}
        for tag, obs, null in (("cross", obs_c, nc), ("within", obs_w, nw)):
            sd = null.std(ddof=1)
            row[f"{tag}_obs"] = float(obs)
            row[f"{tag}_null"] = float(null.mean())
            row[f"{tag}_z"] = float((obs - null.mean()) / sd) if sd > 0 else np.nan
            row[f"{tag}_p"] = (1 + int((null >= obs).sum())) / (len(null) + 1)
            row[f"{tag}_p_normal"] = float(norm.sf(row[f"{tag}_z"]))
        rows.append(row)
    df = pd.DataFrame(rows)
    for tag in ("cross", "within"):
        df[f"{tag}_q"] = false_discovery_control(df[f"{tag}_p"].to_numpy(), method="bh")
        df[f"{tag}_sig"] = df[f"{tag}_q"] < FDR_ALPHA
    return df


def coherence_table(run_set: str, exp_root: str | Path | None = None,
                    shared_data: str | Path | None = None) -> pd.DataFrame:
    """All representations of ``run_set`` over the MoA classes (``source`` = ``moa``; the table report.ipynb caches
    as ``crosscell_all_*``)."""
    shared = Path(shared_data) if shared_data else paths.shared_data()
    lines = embed.test_lines(run_set)
    R, meta = load_responses(embed.test_files(lines), shared / "lincs" / "h5ad")
    cells = [embed.CELL_LINE_INFO[c][0] for c in lines]
    groups = load_groups("moa", set(meta["perturbation"]), shared)
    frames = []
    for family, seed in runs(run_set):
        X = embed.compute_embedding(R, family, seed, run_set=run_set, exp_root=exp_root)
        df = cross_cell_table(X, meta, groups, cells)
        df.insert(0, "seed", NO_SEED if seed is None else seed)
        df.insert(0, "family", family)
        df.insert(0, "source", "moa")
        frames.append(df)
        print(f"moa {family:12s} s{seed}: cross-line coherent {df.cross_sig.mean():5.1%} of {len(df)}", flush=True)
        del X
    return pd.concat(frames, ignore_index=True)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run-set", required=True, choices=sorted(embed.RUN_SETS))
    ap.add_argument("--exp-root", default=None, help="run directories (default $CREST_EXP_ROOT)")
    ap.add_argument("--shared-data", default=None, help="default $CREST_SHARED_DATA")
    ap.add_argument("--out", required=True, help="output parquet")
    a = ap.parse_args(argv)
    df = coherence_table(a.run_set, a.exp_root, a.shared_data)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(a.out, index=False)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
