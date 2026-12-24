"""
Joint model: cell-line-conditioned perturbation embedding for cross-cell-line prediction.

  cl_ctx   = CellLineEncoder(CCLE context)
  pert_emb = L2norm(LearnedTokenEncoder(gene KO)  or  CompoundEncoder(Morgan fingerprint))
  joint    = CrossAttnConditioner(pert_emb, cl_ctx)   -- the embedding z the contrastive harness trains

Exactly the configuration the shipped checkpoints record; crest.config.SHIPPED_ONLY refuses a
config that asks for anything else.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .cell_line_encoder import CellLineEncoder
from .perturbation_encoder import CompoundEncoder, LearnedTokenEncoder


def _mlp(dims: list[int], dropout: float = 0.0) -> nn.Sequential:
    layers: list[nn.Module] = []
    for i in range(len(dims) - 1):
        layers.append(nn.Linear(dims[i], dims[i + 1]))
        if i < len(dims) - 2:
            layers += [nn.BatchNorm1d(dims[i + 1]), nn.LeakyReLU()]
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
    return nn.Sequential(*layers)


# --------------------------------------------------------------------------
# Mid-fusion conditioner
# --------------------------------------------------------------------------


class CrossAttnConditioner(nn.Module):
    """Cross-attention of the perturbation embedding (query) over TOKENIZED cell-line context.

    The 1-D context vector is split into `n_tokens` chunks, each projected to a token, and pert_emb
    attends over them (PaccMann/DeepCE-style: let the perturbation read specific cell-context features
    rather than a single global modulation). The result is added back to the perturbation embedding
    through a zero-initialized scalar gate, so the conditioner starts at identity:
    ``joint = pert_emb + gate * attn(q_norm(pert_emb), tok_proj(ctx chunks))``.
    """

    def __init__(self, context_dim: int, pert_dim: int, n_tokens: int = 8, n_heads: int = 4):
        super().__init__()
        self.n_tokens = n_tokens
        # context split into n_tokens chunks -> each projected to pert_dim
        chunk = max(1, context_dim // n_tokens)
        self.chunk = chunk
        self.tok_proj = nn.Linear(chunk, pert_dim)
        self.q_norm = nn.LayerNorm(pert_dim)
        self.attn = nn.MultiheadAttention(pert_dim, n_heads, batch_first=True)
        self.gate = nn.Parameter(torch.zeros(1))  # zero-init -> identity start

    def forward(self, pert_emb: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        B = pert_emb.shape[0]
        usable = self.chunk * self.n_tokens
        tokens = self.tok_proj(context[:, :usable].reshape(B, self.n_tokens, self.chunk))  # [B, n_tokens, pert_dim]
        q = self.q_norm(pert_emb).unsqueeze(1)             # [B, 1, pert_dim]
        out, _ = self.attn(q, tokens, tokens)              # [B, 1, pert_dim]
        return pert_emb + self.gate * out.squeeze(1)


# --------------------------------------------------------------------------
# Main model
# --------------------------------------------------------------------------


class CRESTModel(nn.Module):
    """
    Cell-line-conditioned perturbation embedding model.

    Forward pass:
      1. cl_ctx     = CellLineEncoder(cell_line_context)
      2. pert_emb   = L2norm(LearnedTokenEncoder(pert_indicator))
         (or CompoundEncoder(compound_features) for the small-molecule branch)
      3. joint_emb  = CrossAttnConditioner(pert_emb, cl_ctx)   -> "embedding"
      4. logfc      = LogFCHead(joint_emb)
      5. viability  = ViabilityHead(joint_emb)

    The contrastive harness reads only ``embedding``. The two heads are nevertheless built and run:
    both are in every pinned checkpoint's state_dict, and both are constructed (and, with
    ``head_dropout > 0``, draw dropout masks in training) in the order the shipped runs used, so
    removing either would change parameter initialization and the training RNG stream.
    """

    def __init__(
        self,
        n_output_genes: int,
        ccle_input_dim: int,
        n_pert_genes: int,
        pathway_out_dim: int = 512,       # width of the perturbation embedding (== pert_dim)
        # Cell line encoder
        cell_line_hidden_dims: tuple[int, ...] = (256, 128),
        cell_line_output_dim: int = 128,
        cell_line_dropout: float = 0.1,
        # Mid-fusion (cross-attention conditioner)
        mid_cross_attn_tokens: int = 8,     # number of cell-context tokens
        mid_cross_attn_heads: int = 4,      # attention heads
        # Prediction heads
        logfc_hidden_dims: tuple[int, ...] = (512,),
        viability_hidden_dims: tuple[int, ...] = (128, 64),
        head_dropout: float = 0.0,
        # Compound encoder (parallel input encoder for small-molecule perturbations)
        compound_feature_dim: int | None = None,  # e.g. 2048 (Morgan fp); None disables
        compound_hidden_dims: tuple[int, ...] = (1024, 512),
        # Gaussian noise added to the CCLE context in training (OOD augmentation)
        cell_line_context_noise_std: float = 0.0,
    ):
        super().__init__()
        self.cell_line_context_noise_std = cell_line_context_noise_std

        # Construction order is load-bearing: it fixes the parameter-initialization RNG stream, and
        # the 45 pinned checkpoints were trained from exactly this sequence.
        self.cl_encoder = CellLineEncoder(
            input_dim=ccle_input_dim,
            hidden_dims=list(cell_line_hidden_dims),
            output_dim=cell_line_output_dim,
            dropout=cell_line_dropout,
        )

        # Perturbation encoder: a learnable per-gene token (simple lookup; every gene must appear
        # in training).
        self.pert_encoder = LearnedTokenEncoder(
            n_pert_genes=n_pert_genes,
            out_dim=pathway_out_dim,
        )
        pert_dim = pathway_out_dim

        self.conditioner = CrossAttnConditioner(
            context_dim=cell_line_output_dim,
            pert_dim=pert_dim,
            n_tokens=mid_cross_attn_tokens,
            n_heads=mid_cross_attn_heads,
        )

        # logFC head
        logfc_dims = [pert_dim] + list(logfc_hidden_dims) + [n_output_genes]
        self.logfc_head = _mlp(logfc_dims, dropout=head_dropout)

        # Viability head
        vb_dims = [pert_dim] + list(viability_hidden_dims) + [1]
        self.viability_head = _mlp(vb_dims, dropout=head_dropout)

        # Compound encoder (optional): maps a Morgan fingerprint into the shared pert_dim space,
        # so compound perturbations flow through the same conditioner + heads as genes.
        self.compound_encoder: CompoundEncoder | None = None
        if compound_feature_dim:
            self.compound_encoder = CompoundEncoder(
                feature_dim=compound_feature_dim,
                out_dim=pert_dim,
                hidden_dims=tuple(compound_hidden_dims),
                dropout=head_dropout,
            )

    def forward(
        self,
        pert_indicator: torch.Tensor | None = None,  # [batch, n_genes] (gene perturbations)
        cell_line_context: torch.Tensor | None = None,  # [batch, ccle_input_dim]
        compound_features: torch.Tensor | None = None,  # [batch, feature_dim] (compound perturbations)
    ) -> dict[str, torch.Tensor]:

        # --- Cell line context ---
        if self.training and self.cell_line_context_noise_std > 0.0:
            # OOD augmentation: jitter the CCLE context so the conditioner can't memorize exact
            # train cell-state vectors and must generalize to nearby (held-out) cell states.
            cell_line_context = cell_line_context + self.cell_line_context_noise_std * torch.randn_like(cell_line_context)

        cl_ctx = self.cl_encoder(cell_line_context)  # [batch, cl_out_dim]

        # --- Perturbation encoding ---
        if compound_features is not None:
            if self.compound_encoder is None:
                raise RuntimeError("compound_features given but model has no compound_encoder "
                                   "(set compound_feature_dim at construction).")
            pert_emb = self.compound_encoder(compound_features)
        else:
            pert_emb = self.pert_encoder(pert_indicator)

        # Magnitude balance before mid-fusion: the compound encoder emits huge-norm embeddings
        # (~17.8) vs the gene token (~0.3), so without it the conditioner's residual drowns the
        # cell-line term for compounds (stored run configs record this as pert_emb_prenorm: l2).
        pert_emb = F.normalize(pert_emb, dim=-1)

        # --- Mid fusion: cross-attention conditioning on the cell-line context ---
        joint = self.conditioner(pert_emb, cl_ctx)  # [batch, pert_dim]

        # --- Prediction heads ---
        logfc = self.logfc_head(joint)  # [batch, n_output_genes]
        viability = self.viability_head(joint).squeeze(-1)  # [batch]

        return {"logfc": logfc, "viability": viability, "embedding": joint}


def build_model(
    model_cfg,
    *,
    n_output_genes: int,
    ccle_input_dim: int,
    n_pert_genes: int,
    compound_feature_dim: int | None,
) -> CRESTModel:
    """Build the model from a ``cfg.model`` node, as training and the frozen embedder both do.

    The data dimensions come from the caller (the data module, or the checkpoint for
    ``compound_feature_dim``).
    """
    m = model_cfg
    return CRESTModel(
        n_output_genes=n_output_genes,
        ccle_input_dim=ccle_input_dim,
        n_pert_genes=n_pert_genes,
        pathway_out_dim=m.get("pathway_out_dim", 512),
        cell_line_hidden_dims=list(m.cell_line_hidden_dims),
        cell_line_output_dim=m.cell_line_output_dim,
        cell_line_dropout=m.cell_line_dropout,
        mid_cross_attn_tokens=m.get("mid_cross_attn_tokens", 8),
        mid_cross_attn_heads=m.get("mid_cross_attn_heads", 4),
        logfc_hidden_dims=list(m.logfc_hidden_dims),
        viability_hidden_dims=list(m.viability_hidden_dims),
        head_dropout=m.get("head_dropout", 0.0),
        compound_feature_dim=compound_feature_dim,
        compound_hidden_dims=tuple(m.get("compound_hidden_dims", (1024, 512))),
        cell_line_context_noise_std=m.get("cell_line_context_noise_std", 0.0),
    )
