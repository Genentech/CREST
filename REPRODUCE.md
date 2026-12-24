# Reproducing the manuscript

Every L1000 result is computed on the five cross-validation cell-line splits `cv5_s1..s5` (training seed 85;
`crest/configs/splits/`). The pipeline: build the inputs, train, score each run, run the baselines and analyses,
then build the tables and figures with `crest.paper`. To test a shipped checkpoint without retraining, see
"From a shipped checkpoint" below.

Roots (environment variables; `source activate.sh` sets defaults):

| Variable | Meaning |
|---|---|
| `CREST_SHARED_DATA` | bulk inputs (default `inputs/`); see "Building the inputs" |
| `CREST_CELL_LINE_CONTEXT` | the data archive's `cell_line_context/` (default `$CREST_SHARED_DATA/cell_line_context`) |
| `CREST_CCLE_ROOT` | optional DepMap CCLE expression matrix; only Figures S1-S2 need it |
| `CREST_EXP_ROOT` | run directories (default `experiments/`) |
| `CREST_RUNS_ROOT` | the scored outputs `crest.paper` reads, as produced by sections 2-3 (layout below) |
| `CREST_MODELS_ROOT` | the models archive's `models/` |

## 1. Train

```bash
for K in 1 2 3 4 5; do for R in final mse wmse; do
  ./scripts/launch_train.sh cv5_s${K}_${R}_s85 +recipes=$R +splits=cv5_s$K train.seed=85
done; done
```

`launch_train.sh` submits one Slurm job per run (set `SBATCH_PARTITION`, `SBATCH_ACCOUNT`, `SBATCH_QOS`). Without
Slurm, `scripts/run_experiment.sh` takes the same arguments and trains in the current shell. Each run is one GPU
(an NVIDIA B200, under 24 h) and is written to `$CREST_EXP_ROOT/<name>/`. The recipe group is plural
(`+recipes=mse`; `+recipe=mse` is silently ignored and trains CREST). Other runs: `+recipes=pertomni` (PertOmni-style
encoder); `data.train_cell_line_nested=true data.train_cell_line_n_gene=N data.train_cell_line_n_compound=M` (nested
scaling); `data.compound_paths=[] data.batch_size=512 data.train_gene_fixed_n=N data.train_gene_fixed_lines=L`
(KO diversity).

## 2. Score each run

```bash
R=$CREST_EXP_ROOT/cv5_s1_final_s85                       # CREST: softmax-kNN readout
python -m crest.eval.systema.score_contrastive_knn --run $R --seed 85
python -m crest.eval.systema.score_predictions     --run $R --seed 85
python -m crest.eval.retrieval.retrieval_rank --kind deep --run $R --readout softmax
python -m crest.eval.retrieval.retrieval_k    --kind contrastive --run $R
R=$CREST_EXP_ROOT/cv5_s1_mse_s85                         # MSE / wMSE: decode head
python -m crest.eval.systema.score_predictions --run $R --seed 85
python -m crest.eval.retrieval.retrieval_k    --kind deep --run $R
python -m crest.eval.retrieval.retrieval_rank --kind deep --run $R
```

### From a shipped checkpoint (no training)

Every L1000 run in the models archive can be tested without retraining: `train.test_ckpt` builds the training data
module and model, skips the fit, tests the given weights and writes the test-split exports to
`train.checkpoint_dir`; score that directory as above.

```bash
M=$(realpath ${CREST_MODELS_ROOT:-models})/lincs/cv5_s1_final_s85   # absolute: Hydra resolves --config-path from crest/
python -m crest.train --config-path $M --config-name config \
    ++train.test_ckpt=$M/best.ckpt train.checkpoint_dir=$CREST_EXP_ROOT/cv5_s1_final_s85
python -m crest.eval.retrieval.retrieval_k --kind contrastive --run $CREST_EXP_ROOT/cv5_s1_final_s85
```

This needs the LINCS inputs, the data archive's `cell_line_context/` and one GPU (minutes); the scores reproduce
the manuscript's numbers for that run.

## 3. Baselines and analyses

Each module's docstring gives its full usage.

| What | Module |
|---|---|
| Reference lines (pert mean, global mean) | `crest.eval.systema.reference_lines --run <split run>` |
| Ridge / RF / XGBoost | `crest.baselines.classical.classical_baselines --run <split run> --model {ridge,rf,xgb}` |
| TabICL (one GPU) | `crest.baselines.tabicl.build_tabicl_arrays`, `.tfm_baseline --seed 42`, `.score_tabicl --mode direct --seed 42` |
| Latent Additive (`pip install -e ".[latent-additive]"`) | `crest.baselines.latent_additive.{cache,train,select}` |
| kNN readouts, PCA-kNN, fixed-atlas readouts | `crest.eval.baselines_knn.{manifest,run_baseline,reselect}`, `crest.eval.atlas.{grid,score_decode}` |
| Encoder GSEA | `crest.gsea.interpret_encoder_weights --exp-root $CREST_EXP_ROOT --out-dir $CREST_RUNS_ROOT/interpretability/gsea_cv5_s85` |
| MoA coherence | `crest.embedding_geometry.coherence --run-set cv5_s{k}_s85 --exp-root $CREST_EXP_ROOT --out ...` (k = 1..5) |
| MoA UMAP (Figure 2) | notebooks `crest/embedding_geometry/{report,final_figures}.ipynb`, `CREST_EG_RUN_SET=cv5_s1` |
| Unseen-compound strata and ranks | `crest.eval.ood_compounds {strata,ranks}` (~23 GB, batch job) |
| Atlas neighbours | `crest.eval.neighbors --run <cv5_sK_final_s85> --name cv5_sK --out-dir ...` |
| Gene KO-compound matching | `crest.phenocopy {score,collate}` |
| Perturb-seq benchmark | `scripts/expert_fig2a/run.sh <stage>` (below) |

## 4. Tables & figures

```bash
python -m crest.paper --runs-root $CREST_RUNS_ROOT --out OUT [--compare <reference tables dir>]
```

builds every table and figure (`--compare` diffs every number against a reference `tables/` directory); each module
also runs on its own (`python -m crest.paper.<module>`; the module for each label is in the docstring of
`crest/paper/__init__.py`, and every module's docstring lists the files it reads). Outputs are named after the
manuscript object, `<Number>_<description>.<ext>` (`Table1_retrieval.tex`, `Fig3_scaling.pdf`; the map is
`crest/paper/numbering.py`).

Not generated: Figure 1 (drawing), Tables S1-S2 (configuration and feature descriptions). Figure 2 is drawn by the
notebooks above, not by `crest.paper`: `report.ipynb` (`CREST_EG_RUN_SET=cv5_s1`) builds the UMAP and coherence cache
in `<repo>/embedding_geometry/cache_cv5_s1/` from the nine `cv5_s1` runs' embeddings, and `final_figures.ipynb` draws
the image from that cache. The cache is not shipped, and those runs' checkpoints are not part of the release, so the
figure requires training `cv5_s1_{final,mse,wmse}_s{85,86,87}` first (section 1, with `train.seed` 85, 86 and 87).

## Runs-root layout

`$CREST_RUNS_ROOT` is the directory of scored outputs the sections above produce; `k` is the split 1..5. It holds
everything `crest.paper` reads, which is enough to rebuild every table and figure except Figure 2. Each
`crest.paper` module's docstring lists the exact files it reads.

| Directory | Holds | Produced by |
|---|---|---|
| `cv5/experiments/cv5_sK_{final,mse,wmse}_s85/` | the CV5 runs' `eval/` scores (retrieval_k, retrieval_rank, systema) | sections 1-2 |
| `cv5/experiments/_baselines/cv5_sK/`, `_tabicl/cv5_sK/` | reference lines, ridge / RF / XGBoost, TabICL scores | section 3 |
| `knn_readouts/`, `pca_knn/` | kNN-readout and PCA-kNN cells | `crest.eval.baselines_knn` |
| `latent_additive/`, `pertomni/` | those baselines' runs and scores | section 3, `+recipes=pertomni` |
| `ablations/`, `diversity/`, `scaling/` | dimension, hyperparameter, diversity and nested-scaling runs | section 1 overrides, then scoring |
| `interpretability/`, `phenocopy/`, `neighbors/`, `ood_compounds/` | analysis outputs | section 3 |
| `expert_fig2a/final/scored/{per_fold,per_view}.csv` | Perturb-seq benchmark scores | `scripts/expert_fig2a/run.sh fig2a` |

`crest.paper` reads only these scores. The intermediate files beside them (the runs' `eval/W.npy` and
`logfc_predictions.pq`, the kNN cells' `neighbors_*.npz`, `phenocopy/pairs/`, the classical baselines' `pred/*.npz`)
are read by the upstream steps only, so regenerating the unseen-compound ranks or the gene KO-compound pairs needs the
full runs (section 1, or the shipped checkpoints re-exported as in "From a shipped checkpoint").

## Single-cell Perturb-seq benchmark (ExPert Fig. 2a)

CREST is also evaluated on ExPert's single-cell inverse perturbation retrieval benchmark (1,157 perturbation classes,
12 folds of held-out datasets). It is driven by `scripts/expert_fig2a/run.sh`, configured by
`crest/configs/expert_bench/expert_fig2a.yaml`, and reuses ExPert's MIT-licensed QC, data and scoring code verbatim
(`crest/eval/expert_bench/_vendor/`, with their notices).

```bash
export EXPERT_BENCH_RAW=...      # downloaded single-cell files
export EXPERT_BENCH_WORK=...     # everything the pipeline writes
export EXPERT_BENCH_TABLES=...   # ExPert's benchmark tables (Zenodo 10.5281/zenodo.23742338, benchmark_tables.zip)
export EXPERT_BENCH_FIG2=...     # ExPert's Fig. 2 plotting data (Zenodo 10.5281/zenodo.23740198, figures/fig2/data/pbulk)
S=scripts/expert_fig2a/run.sh
$S units; $S fetch               # benchmark classes and query groups; single-cell files from their publishers
$S aggregate; $S testset         # per dataset: QC + per-class sums; query cells of every released group
$S fold; $S train                # per fold: build the fold; train CREST (recipe expert_fig2a) and score it
$S fig2a; $S check               # Fig. 2a tables (CREST + ExPert's released methods); leakage and parity checks
```

Each stage takes `--config CFG` and `--set key=value` (`run.sh --help`). Copy `$EXPERT_BENCH_WORK/scored/{per_fold,per_view}.csv`
to `$CREST_RUNS_ROOT/expert_fig2a/final/scored/` for `crest.paper.expert_fig2a`. Every dataset is downloaded from its
original publisher (URLs in `expert_fig2a.yaml`); X-Atlas HCT116 and HEK293T are excluded (CC BY-NC-SA 4.0); the
Zhuang2026 h5ad is built from its GEO files (GSE295214) outside the pipeline. One training seed (85) and one query
draw (0) per fold. The per-fold context is a PCA of control pseudobulks, shipped in the data archive's
`perturbseq_context/`.

## Building the inputs

The bulk inputs (~5.4 GB under `inputs/`, or `$CREST_SHARED_DATA`) are not redistributed. Two parts:

1. **LINCS** (the 100 h5ads, compound fingerprints, `compoundinfo_beta.txt`), built from the public CMap LINCS 2020
   release (<https://clue.io/data/CMap2020#LINCS2020>):
   ```bash
   bash crest/data_prep/fetch_inputs.sh raw/          # 53.7 GB, verified against the bucket's S3 ETags
   python -m crest.data_prep.build_inputs --raw raw/  # writes inputs/ and inputs/SHA256SUMS.txt
   (cd inputs && sha256sum -c SHA256SUMS.txt)
   ```
   The module docstring of `build_inputs` gives every processing step (RDKit is needed for the Morgan fingerprints).
   Download takes about 27 min and the build 8 min; the rebuilt files are byte-identical to the paper's, except two
   values stored as `-0.0` instead of `0.0`.
2. **The cell-line context** (`cell_line_context/`, from the data archive): the CCLE-PCA embeddings CREST and the
   baselines condition on, and a name-to-DepMap-ID table, for the paper's 91 cell lines and every paper split. Unpack
   it under `inputs/` (or set `CREST_CELL_LINE_CONTEXT`) and check it with
   `(cd inputs/cell_line_context && sha256sum -c SHA256SUMS.txt)`. It is derived from DepMap 24Q4 (consortium release)
   CCLE expression, so the raw DepMap files are not needed to train or score. Two settings ship: centred PCA for CREST,
   MSE and wMSE; per-gene z-scored PCA for the classical and TabICL baselines; each is fitted without its split's
   held-out lines (`settings.json` lists which file serves which split). To use other lines, point
   `data.ccle_expression_path` and `data.depmap_model_csv_path` (or `CREST_CCLE_ROOT` / `CREST_SHARED_DATA`) at DepMap
   files you have, or rebuild the directory with `python -m crest.data_prep.build_cell_line_context --ccle ... --model-csv ...`;
   another DepMap release gives different embeddings (a warning says so), so models and scores will not match the paper.
