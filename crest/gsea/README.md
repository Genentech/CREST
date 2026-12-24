# Encoder GSEA

Panel (a) of `tab:interpretability`. `interpret_encoder_weights.py` ranks the 10,174 output genes by the
column norm of CREST's response projector `W` in each of the five CV splits (seed 85, runs
`cv5_s{k}_final_s85`), averages the five rankings and runs preranked GSEA on the consensus; per-split
enrichment gives `seeds_sig` (number of splits, of 5, in which a term is significant).

```bash
python -m crest.gsea.interpret_encoder_weights --exp-root <runs> --out-dir $CREST_RUNS_ROOT/interpretability/gsea_cv5_s85 [--gmt-cache <dir>]
```

`crest.paper.interpretability` reads `enrichment_prerank_GO_Biological_Process_2023.csv` from that directory and
selects the terms itself (no figure notebook).

Options: `--libraries` (default Hallmark, Reactome and GO-BP; GO-BP is reported), `--min-size` /
`--max-size`, `--seed` (default 42), `--no-per-seed`. Gene-set libraries are downloaded from Enrichr
(`gseapy.get_library`) on first use and cached as JSON under the gmt cache.
Outputs: `gene_importance.csv` and `enrichment_prerank_<library>.csv`.
