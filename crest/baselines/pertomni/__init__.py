"""PertOmni-style encoder: CREST trained with PertOmni's (perturbation, context) featurization and
concat-MLP fusion (manuscript app:pertomni, tab:pertomni_features).

Training is CREST's own path with a config choice, no patching:

  ./scripts/launch_train.sh pertomni_cv5_s1_s85 +recipes=pertomni +splits=cv5_s1 train.seed=85
  # latent dimension d (tab:robustness):  ... train.code_dim=64 model.pathway_out_dim=64
  # nested scaling subsets (fig:scaling): ... data.train_cell_line_nested=true data.train_cell_line_n_gene=..

``+recipes=pertomni`` = ``model=pertomni`` (``crest/configs/model/pertomni.yaml``) + ``train.max_epochs=300``;
selection is CREST's (val Condition Retrieval@1, ``val/retrieval_top1``, patience 15). The run dir
additionally gets ``pertomni_meta.json`` (sha256 of the feature files).

Feature files (``model.features_dir``; default ``$CREST_PERTOMNI_FEATURES``, else
``${data.shared_data}/pertomni``):

  cell_text.npz      model_id [C] str (DepMap ACH id), lincs_name [C] str, embedding [C, 4096] float32:
                     Qwen3-Embedding-8B of a Qwen3-8B summary of PertOmni's cell-line prompt, one row per
                     dataset cell line (91 in the benchmark).
  gene_features.npz  genes [V] str (= data/perturbation_vocab.tsv order, 5,101), matrix [V, 7168] float32
                     = [GenePT model_3_text (3072; zero for the 23 genes GenePT lacks) ‖ Qwen3-Embedding-8B
                     of the gene's assigned MSigDB GO:BP description (4096)], genept_missing [V] bool,
                     pathway [V] str.

Compounds use CREST's Morgan fingerprints (``data.compound_fp_path``) plus a constant 10 µM dose.
Building the files: ``featurize.sh`` (``features inputs`` -> ``llm_text summarize/embed`` ->
``features assemble``). External inputs: GenePT v2 (Zenodo 10.5281/zenodo.10833191), MSigDB 2025.1
C5 GO:BP GMT + SQLite db, DepMap Model.csv; open weights Qwen/Qwen3-8B and Qwen/Qwen3-Embedding-8B.

A trained run as a frozen embedder (the ``crest.api.CREST`` interface the kNN runner uses):
``PertOmniEncoder(run_dir)``; ``is_pertomni_run(run_dir)`` tells the two run kinds apart.
"""

from .encoder import PertOmniEncoder, is_pertomni_run
from .model import PertOmniQueryModel, ProjectionHead, TextCellLineEmbeddings, is_pertomni

__all__ = ["PertOmniEncoder", "PertOmniQueryModel", "ProjectionHead", "TextCellLineEmbeddings",
           "is_pertomni", "is_pertomni_run"]
