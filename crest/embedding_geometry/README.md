# Embedding geometry: compound MoA across cell lines

Panel (b) of `tab:interpretability` (MoA coherence) and `fig:moa_coherent_umap`.

- `embed.py` -- run sets (`cv5_s{k}_s85` = one per CV split, seed 85, for the table; `cv5_s1` = split 1 with three
  seeds, for the figure), their test lines, and the readout embedding `R @ W.T`.
- `coherence.py` -- the cross-cell-line coherence test (size-matched null, BH FDR) for one run set; the table's input.
- `report.ipynb` -- drives `coherence.py` (MoA classes) plus the per-modality UMAP, and caches
  them in `<repo>/embedding_geometry/cache_<set>/`; `final_figures.ipynb` draws the figures from that cache into
  `figures_<set>/` (`moa_coherent_umap_all.png` = Figure 2).

```bash
# table input: one parquet per split (MoA classes only)
for k in 1 2 3 4 5; do
  python -m crest.embedding_geometry.coherence --run-set cv5_s${k}_s85 --exp-root <dir with cv5_s{k}_{final,mse,wmse}_s85> \
      --out $CREST_RUNS_ROOT/interpretability/coherence/crosscell_cv5_s${k}_s85.parquet
done
# figure
export CREST_EXP_ROOT=<dir with cv5_s1_{final,mse,wmse}_s{85,86,87}/eval/W.npy>
CREST_EG_RUN_SET=cv5_s1 jupyter nbconvert --to notebook --execute --inplace crest/embedding_geometry/report.ipynb
CREST_EG_RUN_SET=cv5_s1 jupyter nbconvert --to notebook --execute --inplace crest/embedding_geometry/final_figures.ipynb
```

Inputs: the LINCS h5ads and `compoundinfo_beta.txt` under `$CREST_SHARED_DATA`, and `eval/W.npy` of each run (the nine
cv5_s1 runs; their checkpoints are not part of the release). The cache is not shipped either: `report.ipynb` rebuilds
it from those runs' embeddings, and `final_figures.ipynb` then draws the figures from it.
