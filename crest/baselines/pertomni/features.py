"""Build the PertOmni-style feature files (CPU steps; the LLM step is ``llm_text``).

Step 1, ``inputs`` -- the text-side inputs, into --out-dir:
  cell_lines.tsv        one row per dataset cell line: lincs_name, model_id (DepMap ACH id, the key of
                        the cell-line context), cell_line_name (DepMap CellLineName, the string put in
                        the prompt), arms, prompt (PertOmni's exact CELL_LINE_PROMPT)
  gene_genept.npz       genes [V] (CREST's perturbation vocab, file order = pert_gene_names order),
                        matrix [V, 3072] float32 GenePT model_3_text (zero rows where missing),
                        missing [V] bool
  gene_genept_match.tsv gene, genept_key, how (exact | case_insensitive | missing)
  gene_pathway.tsv      gene, pathway (PertOmni's greedy GO:BP assignment over the vocab genes)
  pathways.tsv          pathway, description (MSigDB description_brief, citations stripped as upstream),
                        only the pathways assigned to at least one gene
  inputs_meta.json      sha256 of every input file, counts

Step 2 (GPU): ``llm_text summarize`` / ``llm_text embed`` -> cell_summaries.tsv, cell_text_emb.npz,
pathway_emb.npz.

Step 3, ``assemble`` -- the two files the encoder reads (``model.features_dir``):
  cell_text.npz         model_id [C], lincs_name [C], embedding [C, D_cell] float32
  gene_features.npz     genes [V], matrix [V, 3072 + D_path] float32 = [GenePT ‖ pathway-description
                        embedding], genept_missing [V] bool, pathway [V] str
  features_meta.json    shapes, sha256 of every input and output

GenePT lookup is by symbol, exact (as PertOmni's ``genept_embeddings``) or case-insensitive. No HGNC
renaming: symbol renames are ambiguous (LINCS "MPP6" = Entrez 51678 = PALS2, but HGNC lists "MPP6" as a
previous symbol of MPHOSPH6, which GenePT has), so a rename could give a KO another gene's embedding.
Genes without a GenePT row get a zero vector.

  python -m crest.baselines.pertomni.features inputs --data-config crest/configs/data/lincs_crispr_compound_graded_v2.yaml \\
      --model-csv <depmap>/Model.csv --vocab data/perturbation_vocab.tsv \\
      --genept <genept_v2>/GenePT_emebdding_v2/GenePT_gene_protein_embedding_model_3_text.pickle \\
      --gmt <msigdb>/c5.go.bp.v2025.1.Hs.symbols.gmt --msigdb-db <msigdb>/msigdb_v2025.1.Hs.db --out-dir <features>
  python -m crest.baselines.pertomni.features assemble --features-dir <features>
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from .model import sha256
from .pathways import assign_pathways, go_bp_descriptions, read_gmt

#: PertOmni's prompt, verbatim (pertomni/preprocessing/text_embeddings.py, CELL_LINE_PROMPT).
CELL_LINE_PROMPT = ("Please summarize the information of cell line: {} in one paragraph. "
                    "Use academic language and include pathway information.")


# --------------------------------------------------------------------------------------------------
# Step 1: inputs
# --------------------------------------------------------------------------------------------------


def dataset_cell_lines(data_cfg: dict) -> dict[str, set[str]]:
    """{LINCS cell-line name: {"gene", "compound"}} from the data config's h5ad path lists."""
    arms: dict[str, set[str]] = {}
    for key, pat, arm in (("perturbseq_paths", r"LINCS2020xpr\.([^_/]+)_", "gene"),
                          ("compound_paths", r"LINCS2020cp\.([^_/]+)_", "compound")):
        for p in data_cfg.get(key) or []:
            m = re.search(pat, str(p))
            if m is None:
                raise ValueError(f"cannot parse a cell line from {p!r}")
            arms.setdefault(m.group(1), set()).add(arm)
    return arms


def cell_line_table(data_cfg: dict, model_csv: Path) -> pd.DataFrame:
    """One row per dataset cell line, mapped to DepMap by StrippedCellLineName (case-insensitive)."""
    arms = dataset_cell_lines(data_cfg)
    m = pd.read_csv(model_csv, low_memory=False)
    m["_key"] = m["StrippedCellLineName"].astype(str).str.upper()
    m = m.drop_duplicates("_key").set_index("_key")
    rows = []
    for name in sorted(arms):
        if name.upper() not in m.index:
            raise KeyError(f"cell line {name} has no DepMap Model.csv row")
        r = m.loc[name.upper()]
        display = str(r["CellLineName"]) if pd.notna(r["CellLineName"]) else name
        rows.append({"lincs_name": name, "model_id": r["ModelID"], "cell_line_name": display,
                     "arms": ",".join(sorted(arms[name])), "prompt": CELL_LINE_PROMPT.format(display)})
    return pd.DataFrame(rows)


def match_genes(genes: list[str], genept: dict) -> list[tuple[str | None, str]]:
    """GenePT key and match type per vocab gene: exact, else case-insensitive, else missing."""
    upper: dict[str, str] = {}
    for k in genept:
        upper.setdefault(str(k).upper(), k)
    out = []
    for g in genes:
        if g in genept:
            out.append((g, "exact"))
        elif g.upper() in upper:
            out.append((upper[g.upper()], "case_insensitive"))
        else:
            out.append((None, "missing"))
    return out


def build_inputs(data_config: Path, model_csv: Path, vocab: Path, genept: Path, gmt: Path,
                 msigdb_db: Path, out: Path) -> dict:
    """Write the step-1 files into ``out``; returns the metadata written to inputs_meta.json."""
    import yaml

    out.mkdir(parents=True, exist_ok=True)
    data_cfg = yaml.safe_load(Path(data_config).read_text())
    cells = cell_line_table(data_cfg, model_csv)
    cells.to_csv(out / "cell_lines.tsv", sep="\t", index=False)

    voc = pd.read_csv(vocab, sep="\t")
    genes = voc["gene"].astype(str).tolist()
    if voc["index"].tolist() != list(range(len(genes))) or genes != sorted(genes):
        raise ValueError(f"{vocab}: expected index 0..V-1 and sorted genes (= pert_gene_names order)")
    table = pd.read_pickle(genept)
    dim = len(np.asarray(next(iter(table.values()))))
    matches = match_genes(genes, table)
    matrix = np.zeros((len(genes), dim), dtype=np.float32)
    for i, (key, _) in enumerate(matches):
        if key is not None:
            matrix[i] = np.asarray(table[key], dtype=np.float32)
    missing = np.array([k is None for k, _ in matches])
    np.savez(out / "gene_genept.npz", genes=np.array(genes), matrix=matrix, missing=missing)
    pd.DataFrame({"gene": genes, "genept_key": [k or "" for k, _ in matches],
                  "how": [h for _, h in matches]}).to_csv(out / "gene_genept_match.tsv", sep="\t", index=False)

    assignment = assign_pathways(genes, read_gmt(gmt))
    assignment.pop("non-targeting", None)  # upstream maps its control to itself; not a vocab gene here
    pd.DataFrame({"gene": genes, "pathway": [assignment[g] for g in genes]}).to_csv(
        out / "gene_pathway.tsv", sep="\t", index=False)
    desc = go_bp_descriptions(msigdb_db)
    used = sorted(set(assignment.values()))
    pd.DataFrame({"pathway": used, "description": [desc.get(p, "") for p in used]}).to_csv(
        out / "pathways.tsv", sep="\t", index=False)

    inputs = {"data-config": data_config, "model-csv": model_csv, "vocab": vocab, "genept": genept,
              "gmt": gmt, "msigdb-db": msigdb_db}
    meta = {
        "inputs": {k: {"path": str(v), "sha256": sha256(v)} for k, v in inputs.items()},
        "cell_line_prompt": CELL_LINE_PROMPT,
        "n_cell_lines": len(cells), "n_cell_lines_gene_arm": int(cells.arms.str.contains("gene").sum()),
        "n_cell_lines_compound_arm": int(cells.arms.str.contains("compound").sum()),
        "n_genes": len(genes), "genept_dim": dim,
        "genept_match": pd.Series([h for _, h in matches]).value_counts().to_dict(),
        "genept_missing": [g for g, (k, _) in zip(genes, matches) if k is None],
        "n_pathways_assigned": len(used), "pathways_without_description": [p for p in used if p not in desc],
    }
    (out / "inputs_meta.json").write_text(json.dumps(meta, indent=2))
    return meta


# --------------------------------------------------------------------------------------------------
# Step 3: assemble
# --------------------------------------------------------------------------------------------------


def _load_emb(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as z:
        return {str(k): v for k, v in zip(z["ids"], z["embedding"])}


def assemble(fd: Path) -> dict:
    """Write cell_text.npz, gene_features.npz and features_meta.json into ``fd``."""
    fd = Path(fd)
    cells = pd.read_csv(fd / "cell_lines.tsv", sep="\t", keep_default_na=False)
    cell_emb = _load_emb(fd / "cell_text_emb.npz")
    missing_cells = sorted(set(cells.model_id) - set(cell_emb))
    if missing_cells:
        raise KeyError(f"no cell-line text embedding for {missing_cells}")
    C = np.stack([cell_emb[m] for m in cells.model_id]).astype(np.float32)
    np.savez(fd / "cell_text.npz", model_id=cells.model_id.to_numpy(str),
             lincs_name=cells.lincs_name.to_numpy(str), embedding=C)

    with np.load(fd / "gene_genept.npz", allow_pickle=False) as z:
        genes, genept, missing = [str(g) for g in z["genes"]], z["matrix"], z["missing"]
    gp = pd.read_csv(fd / "gene_pathway.tsv", sep="\t", keep_default_na=False)
    if gp.gene.tolist() != genes:
        raise ValueError("gene_pathway.tsv is not in gene_genept.npz order")
    path_emb = _load_emb(fd / "pathway_emb.npz")
    dim_p = len(next(iter(path_emb.values())))
    P = np.stack([path_emb.get(p, np.zeros(dim_p, np.float32)) for p in gp.pathway]).astype(np.float32)
    M = np.concatenate([genept, P], axis=1).astype(np.float32)
    np.savez(fd / "gene_features.npz", genes=np.array(genes), matrix=M, genept_missing=missing,
             pathway=gp.pathway.to_numpy(str))

    meta = {
        "cell_text": {"n": int(C.shape[0]), "dim": int(C.shape[1])},
        "gene_features": {"n": int(M.shape[0]), "dim": int(M.shape[1]), "genept_dim": int(genept.shape[1]),
                          "pathway_dim": int(dim_p), "genept_missing": int(missing.sum()),
                          "genes_without_pathway_embedding": int(sum(p not in path_emb for p in gp.pathway)),
                          "n_pathways": int(gp.pathway.nunique())},
        "sha256": {f: sha256(fd / f) for f in ("cell_lines.tsv", "cell_text_emb.npz", "gene_genept.npz",
                                               "gene_pathway.tsv", "pathway_emb.npz", "cell_text.npz",
                                               "gene_features.npz")},
    }
    (fd / "features_meta.json").write_text(json.dumps(meta, indent=2))
    return meta


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("inputs")
    for a in ("data-config", "model-csv", "vocab", "genept", "gmt", "msigdb-db", "out-dir"):
        s.add_argument(f"--{a}", type=Path, required=True)
    a = sub.add_parser("assemble")
    a.add_argument("--features-dir", type=Path, required=True)
    args = ap.parse_args(argv)
    if args.cmd == "inputs":
        meta = build_inputs(args.data_config, args.model_csv, args.vocab, args.genept, args.gmt,
                            args.msigdb_db, args.out_dir)
        meta = {k: v for k, v in meta.items() if k != "inputs"}
    else:
        meta = assemble(args.features_dir)
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
