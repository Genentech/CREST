"""Config helpers shared by training (``crest/train.py``) and the checkpoint loader (``crest.api.CREST``):
the shipped-option guard and the perturbation vocabulary.
"""

from __future__ import annotations

import csv
import logging
import os
from pathlib import Path

from omegaconf import DictConfig, OmegaConf

log = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parents[1]
PERTURBATION_VOCAB_FILE = "data/perturbation_vocab.tsv"
# What every shipped run's config.yaml records instead of `perturbation_vocab_file`: the upstream
# knowledge-source manifest, whose gene union filtered the knockouts down to the paper's vocab.
_LEGACY_KS_MANIFEST = "configs/knowledge_sources.txt"

#: Options with exactly one implemented value, mapped to that value. The shipped configs no longer
#: spell these keys out, but the 45 pinned run configs do, so a config may carry them -- with this
#: value only. Anything else raises instead of being silently ignored. A missing key is the shipped value.
SHIPPED_ONLY = {
    "data.source_type": "perturbseq",              # L1000Source (+ data.l1000_standardize)
    "data.perturbseq_path": None,                  # single-h5ad loading; perturbseq_paths ships
    "data.output_gene_selection": None,            # top-variance / landmark output-gene subsetting
    "data.compound_token_mode": "none",            # one-hot compound token inputs
    "data.residual_logfc": False,                  # per-perturbation residual targets
    "data.ccle_per_modality_pca": None,            # per-modality CCLE PCA blocks
    "data.ccle_pca_leakage_free": True,            # transductive CCLE PCA (fit incl. held-out lines)
    "data.split_type": "cell_line_holdout",        # held-out cell lines (the only split)
    "data.perturbation_grouped_sampler": False,    # grouped batch samplers
    "data.episodic_sampler": False,                # episodic batch sampler
    "data.perturbseq_max_samples_per_epoch": None,  # per-epoch subsampling of the gene arm
    "model.perturbation_encoder_type": "learned_token",
    "model.cell_line_encoder_type": "mlp",
    "model.compound_encoder_type": "mlp",
    "model.early_fusion": False,
    "model.mid_fusion": "cross_attn",
    "model.mid_cross_attn_ctx_norm": False,
    "model.mid_cross_attn_gate_mode": "add",
    "model.mid_cross_attn_variant": "default",
    "model.mid_cross_attn_post_mlp": [],
    "model.mid_cross_attn_anchor": True,
    "model.mid_fusion_per_modality": False,
    "model.late_fusion": "none",
    "model.randomize_cell_line_context": False,
    "model.cell_line_context_dropout_p": 0.0,
    "model.pert_emb_prenorm": "l2",                # L2 pre-norm of the perturbation embedding
    "train.phase": "contrastive",                  # supervised pre-train / fine-tune phases
    "train.mode": "contrastive",
    "train.optimizer": "Adam",
    "train.lfc_projector": "orthogonal",           # linear / MLP response projectors
    "train.freeze_W": False,
    "train.pca_init_W": True,                      # W initialised from the training responses' PCA
    "train.pca_init_W_space": "logfc",             # PCA init on training residuals
    "train.orthogonal_map": "householder",         # parametrization of the orthonormal W
    "train.save_top_k": 1,                         # one best.ckpt per run
    "train.precision": "32",
    "train.eval_only": False,                      # evaluate a checkpoint without training
    "train.pretrained_checkpoint": None,           # warm start from another run
    "train.compound_backbone_lr": None,            # discriminative LR for a ChemBERTa backbone
    "train.contrastive.loss": "infonce",           # SigLIP / soft-InfoNCE
    "train.contrastive.pred_space": "logfc",       # code-space regression term
    "train.contrastive.pred_weight_mode": "vsrest_specificity",  # legacy meanabs_minmax weights
    "train.contrastive.log_loss_magnitudes": True,
    "eval.validation_logfc_metrics": True,
    "eval.topk_de_genes": 20,
}


def check_shipped_options(cfg: DictConfig) -> None:
    """Raise if ``cfg`` selects any option in ``SHIPPED_ONLY`` other than the shipped value."""
    bad = []
    for key, shipped in SHIPPED_ONLY.items():
        got = OmegaConf.select(cfg, key, default=shipped)
        if OmegaConf.is_config(got):
            got = OmegaConf.to_container(got, resolve=True)
        if got != shipped:
            bad.append(f"{key}={got!r} (only {shipped!r} ships)")
    if bad:
        raise ValueError(
            "this config selects code paths that are not part of crest -- no shipped run "
            "used them: " + "; ".join(bad)
        )


def load_perturbation_vocab(cfg: DictConfig) -> set[str]:
    """The paper's perturbation vocabulary (data/perturbation_vocab.tsv; data/README.md).

    ``CRESTDataModule.setup`` keeps ``sorted(knockout targets & vocab)``; on the paper's data
    that is the file itself, row ``index`` = the checkpoints' embedding row. ``cfg.model.
    perturbation_vocab_file`` names it (repo-relative unless absolute); a stored run config, which
    has the legacy ``knowledge_file`` key instead, maps to the same file. Set the key to ``null``
    to keep every knocked-out gene (no filter) -- which no paper run did.
    """
    m = cfg.model
    if "perturbation_vocab_file" in m:
        name = m.perturbation_vocab_file
    elif m.get("knowledge_file") == _LEGACY_KS_MANIFEST:
        name = PERTURBATION_VOCAB_FILE
    else:
        name = None
    if name is None:
        return set()

    path = Path(name) if os.path.isabs(name) else REPO_ROOT / name
    with open(path, newline="") as f:
        genes = [row["gene"] for row in csv.DictReader(f, delimiter="\t")]
    log.info(f"Perturbation vocab: {len(genes)} genes ({path.name})")
    return set(genes)
