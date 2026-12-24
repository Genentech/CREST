"""Raw observed responses per (perturbation, cell line), read from a run's h5ads.

:func:`_load_raw_s` is the one function left here (the kNN response-prediction scaffolding this
module was named after is not part of crest). It is how the reference lines, the kNN cache, the
classical baselines and the TabICL arrays get the train/test response matrices for a run's split.
"""
import numpy as np


def _load_raw_s(run_dir, output_genes, splits):
    """Load raw observed responses s per (pert, cell) from the run's h5ads, aligned to output_genes,
    split into train/test by cell line. Returns dict split -> (S [N,G], perts [N], cells [N], mods [N])."""
    import anndata as ad, pandas as pd
    from crest.data.cell_line_mapper import CellLineMapper
    from crest.eval.systema.evaluate import load_run_data_cfg
    cfg = load_run_data_cfg(run_dir)   # resolves the ${..shared_data} interpolations
    if cfg is None:
        raise FileNotFoundError(
            f"no data config for run {run_dir}: expected {run_dir}/config.yaml or "
            f"{run_dir}/.hydra/config.yaml (one of them names the h5ads this reads)"
        )
    mapper = CellLineMapper(cfg["depmap_model_csv_path"]) if cfg.get("depmap_model_csv_path") else None
    gpos = {g: i for i, g in enumerate(output_genes)}
    train_cl = set(splits.get("compound_train_cell_lines", []) + splits.get("perturbseq_train_cell_lines", []))
    test_cl = set(splits.get("compound_test_cell_lines", []) + splits.get("perturbseq_test_cell_lines", []))
    acc = {"train": [], "test": []}
    for mod, paths in [("compound", cfg.get("compound_paths", [])), ("gene", cfg.get("perturbseq_paths", []))]:
        for p in paths:
            try:
                a = ad.read_h5ad(p)
            except Exception as exc:
                raise RuntimeError(
                    f"cannot read {p} ({mod} h5ad listed in {run_dir}'s data config): {exc}. "
                    f"Every listed h5ad is needed; skipping one would silently shrink the response "
                    f"matrix. Check CREST_SHARED_DATA (see activate.sh) and REPRODUCE.md, Building the inputs."
                ) from exc
            X = a.X.toarray() if hasattr(a.X, "toarray") else np.asarray(a.X)
            cols = [gpos.get(str(g)) for g in a.var_names]
            keep_c = [j for j, c in enumerate(cols) if c is not None]
            colidx = np.array([cols[j] for j in keep_c])
            cl = a.obs["cell_line"].astype(str).to_numpy()
            ach = np.array([(mapper.map(c) or c) if mapper else c for c in cl])
            pert = a.obs["perturbation"].astype(str).to_numpy()
            for split, cls in (("train", train_cl), ("test", test_cl)):
                m = np.isin(ach, list(cls))
                if not m.any(): continue
                S = np.zeros((int(m.sum()), len(output_genes)), np.float32)
                S[:, colidx] = np.nan_to_num(X[m][:, keep_c])
                acc[split].append((S, pert[m], ach[m], np.array([mod] * int(m.sum()))))
    out = {}
    for split in ("train", "test"):
        if acc[split]:
            S = np.concatenate([x[0] for x in acc[split]]); P = np.concatenate([x[1] for x in acc[split]])
            C = np.concatenate([x[2] for x in acc[split]]); M = np.concatenate([x[3] for x in acc[split]])
            out[split] = (S, P, C, M)
    return out
