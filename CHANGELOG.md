# Changelog

User-visible changes per release. Versions follow semantic versioning while below 1.0: a minor version changes
code behaviour, a patch version changes documentation or citation only. The data and model archives on
Zenodo carry the version of the code release they were built with.

## 0.4.0 (first public release)

Code accompanying the manuscript "CREST: Contrastive Metric Learning for Perturbation Modeling and Retrieval"
(the paper reference will be added on publication).

- **Method and training**: CREST (gene knockouts and compounds embedded in a shared code space conditioned on the
  cell line), the MSE / wMSE backbones, and the five cross-validation splits of the manuscript;
  `scripts/launch_train.sh` (Slurm) and `scripts/run_experiment.sh` (any GPU machine) train a run.
- **Inference**: `crest.api.CREST` loads a shipped checkpoint and embeds gene knockouts and compounds.
  `CREST.add_cell_line` embeds a cell line outside the paper's from its expression, using the CCLE-PCA projection
  stored with each model (`crest.data.context_projection`); `train.test_ckpt` re-tests a shipped checkpoint.
- **Evaluation**: retrieval and Pearson-delta scoring, the baselines (ridge / RF / XGBoost, TabICL, Latent
  Additive, PertOmni-style encoder, PCA-kNN and kNN readouts), the single-cell Perturb-seq benchmark (ExPert
  Fig. 2a) and the analyses behind the interpretability, scaling and diversity results.
- **Tables and figures**: `python -m crest.paper` builds every table and figure of the manuscript from the
  scored outputs.
- **Companion archives** (Zenodo, same version): `crest-models-lincs` (CREST on the five cross-validation splits) and
  `crest-models-perturbseq` (the 12 Perturb-seq checkpoints), with their context projections and without optimizer
  state, `crest-data` (the preprocessed cell-line and Perturb-seq context embeddings).
- Licence: Genentech Non-Commercial Software License Version 1.0 (`LICENSE.txt`), for the code and the released models
  and data.
