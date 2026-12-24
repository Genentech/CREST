# CREST: Contrastive Metric Learning for Perturbation Modeling and Retrieval

**CREST** (**C**ontrastive **R**etrieval of **E**xpression **S**tate **T**ransitions) is a contrastive metric learning framework that co-embeds context-conditioned perturbation queries and measured transcriptional responses into a shared representation space. By aligning matched perturbation–context pairs with their transcriptional outcomes, CREST learns a shared geometry that supports both candidate retrieval (identifying which perturbation induces a given response) and transcriptional response prediction in unseen cellular contexts via nearest-neighbor retrieval over a reference atlas of measured responses. This repository contains code for applying CREST to genetic and compound perturbations across diverse cell lines in both bulk (LINCS L1000) and single-cell (Perturb-seq) settings.

## Install

```bash
pip install -e .            # Python >= 3.11
```

(`environment.yml` pins the exact environment used for the paper: `conda env create -f environment.yml`.)

## Quick start: rank perturbations with a pre-trained model

**1. Download** release 0.4.0 from Zenodo (DOI [10.5281/zenodo.25362653](https://doi.org/10.5281/zenodo.25362653))
and unpack the archives next to, not inside, this checkout. The quick start uses the first two:

| Archive | What it holds |
|---|---|
| `crest-models-lincs-0.4.0.tar` | the trained CREST models (`models/lincs/<run>/`, one per cross-validation split) |
| `crest-data-0.4.0.tar` | the cell-line context the models take as input |
| `crest-models-perturbseq-0.4.0.tar` | the 12 single-cell Perturb-seq models (`models/expert_fig2a/`) |
| `crest-0.4.0.tar.gz` | this repository at tag `v0.4.0` |

```bash
tar xf crest-models-lincs-0.4.0.tar && tar xf crest-data-0.4.0.tar
export CREST_CELL_LINE_CONTEXT=$PWD/data/cell_line_context
```

**2. Load a model and embed perturbations.** Each (perturbation, cell line) maps to a 128-dimensional vector:

```python
from crest.api import CREST

model = CREST("models/lincs/cv5_s1_final_s85")

z = model.embed_geneko(["TP53", "KRAS"], "A375")                      # gene knockouts -> [2, 128]
z = model.embed_compound(["CC(=O)Oc1ccccc1C(=O)O"], "A375")           # compounds (SMILES) -> [1, 128]
```

Cell lines are given by name or DepMap ID (`model.cell_lines` lists the 91 with shipped context), either one for
all perturbations or one per perturbation. Unknown names raise a `ValueError`.

**3. Rank candidates for an observed response.** Embed the measured log fold-changes with the model's readout
matrix `model.W` ([128, 10174], genes in the order of `model.genes`), then sort the candidate perturbations by
cosine similarity:

```python
import numpy as np, pandas as pd

# signature: log fold-change per gene symbol (any subset of model.genes), measured in A375
signature = pd.read_csv("my_signature.csv", index_col=0).squeeze("columns")
x = signature.reindex(model.genes).fillna(0).to_numpy(np.float32)
q = x @ model.W.T
q /= np.linalg.norm(q)

candidates = model.perturbation_genes                                  # or your own SMILES list
Z = model.embed_geneko(candidates, "A375", normalize=True)            # embed_compound(smiles, ...) for compounds
ranking = pd.Series(Z @ q, index=candidates).sort_values(ascending=False)
print(ranking.head(10))                                                # best-matching knockouts first
```

`model.W` only encodes a measured response; it is not a predictor. To predict a response, use the softmax-kNN
readout below.

### Predict a response (softmax-kNN)

CREST predicts the response of a perturbation by looking up its nearest measured neighbours: embed the query and
a reference atlas of measured conditions, take the top-k atlas rows by cosine similarity, and average their
measured responses with weights `softmax(cosine / tau)`. The number of neighbours `k` and the temperature `tau`
are chosen by a sweep over a validation set; the values below are only illustrative.

```python
from crest.eval.baselines_knn.readout import neighbors, predict

# atlas_Z: [n, 128] normalized embeddings of measured conditions (embed_geneko / embed_compound, normalize=True)
# atlas_Y: [n, 10174] their measured log fold-changes, columns in the order of model.genes
Q = model.embed_geneko(["TP53"], "A375", normalize=True)
idx, cos = neighbors(Q, atlas_Z, k_max=50)
pred = predict(idx, cos, atlas_Y, k=50, tau=0.1)       # illustrative k, tau; [1, 10174] predicted log fold-change
```

The atlas is the measured data (for the paper, the LINCS L1000 training conditions, built with `crest/data_prep/`);
it is not part of the release archives.

### A cell line the model has not seen

Each model ships the projection that turns an expression profile into its context vector, so you can add your own
cell line from its expression (DepMap-style log2(TPM+1), columns named `"SYMBOL (EntrezID)"`):

```python
model.add_cell_line("my_line", expression)          # a pandas Series
z = model.embed_geneko(["TP53"], "my_line")
```

The Perturb-seq fold models are scored through `crest.eval.expert_bench`.

## Repository layout

| Path | What |
|---|---|
| `crest/api.py` | the inference interface above |
| `crest/train.py`, `crest/configs/`, `crest/models/`, `crest/data/`, `crest/losses/` | training |
| `crest/eval/`, `crest/baselines/` | scoring, and the baselines the paper compares against |
| `crest/paper/` | the manuscript's tables and figures |
| `crest/data_prep/` | building the inputs |
| `crest/phenocopy/`, `crest/gsea/`, `crest/embedding_geometry/` | downstream analyses |
| `evaluation/`, `crest/eval/expert_bench/_vendor/` | vendored scorers and benchmark code (own licences) |

## Citation

If you use CREST, please cite the paper ([arXiv:2612.38195](https://arxiv.org/abs/2612.38195); see also `CITATION.cff`).
Code, models and data of this release: [10.5281/zenodo.25362653](https://doi.org/10.5281/zenodo.25362653).

```bibtex
@misc{wang2026crest,
  title         = {CREST: Contrastive Metric Learning for Perturbation Modeling and Retrieval},
  author        = {Wang, An and Richmond, David and Subramanian, Meena and Wu, Alexander P.},
  year          = {2026},
  eprint        = {2612.38195},
  archivePrefix = {arXiv},
  primaryClass  = {q-bio.QM},
  url           = {https://arxiv.org/abs/2612.38195}
}
```
