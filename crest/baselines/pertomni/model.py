"""The PertOmni-style (perturbation, context) encoder (manuscript app:pertomni).

Only the query encoder z(p, c) differs from CREST; the response side, objective, data, splits,
training loop, checkpoint selection and test export are CREST's own (``crest.train``). Select it with
``model=pertomni`` (the encoder alone) or ``+recipes=pertomni`` (the reported recipe).

Encoder (PertOmni, github.com/VivLon/PertOmni_codes @ 024acfc, MIT; ``models/heads.py``,
``models/multi_clip.py``): per arm, z = ProjectionHead([cell ‖ perturbation (‖ dose)]); the gene and
compound heads share their second Linear (PertOmni's ``shared_fc``). Inputs:

  cell      Qwen3-Embedding-8B embedding of a Qwen3-8B summary of PertOmni's cell-line prompt
  gene KO   [GenePT model_3_text ‖ embedding of the gene's assigned GO:BP pathway description]
  compound  CREST's Morgan count fingerprint (2048 bits, r = 3)
  dose      constant 10.0 (µM) appended to the compound arm (every LINCS profile here is 10 µM / 24 h)

Inputs are fed raw, as PertOmni does. Not used relative to CREST: CCLE-PCA context and its MLP,
context noise, learned gene token, compound MLP, L2 prenorm, gated cross-attention, logFC/viability heads.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

#: LINCS compound dose of every profile in the benchmark data (µM).
DOSE_UM = 10.0
#: Feature files read from ``model.features_dir`` (see ``crest/baselines/pertomni/__init__.py``).
FEATURE_FILES = {"cell_text": "cell_text.npz", "gene_features": "gene_features.npz"}


class ProjectionHead(nn.Module):
    """PertOmni's ProjectionHead, verbatim: Linear -> GELU -> Linear, residual to the first
    projection, LayerNorm. Child order fixes the parameter-initialization RNG stream."""

    def __init__(self, embedding_dim: int, projection_dim: int = 128, dropout: float = 0.0):
        super().__init__()
        self.gelu = nn.GELU()
        self.dropout = nn.Dropout(dropout)
        self.layer_norm = nn.LayerNorm(projection_dim)
        self.fc = nn.Linear(projection_dim, projection_dim)
        self.projection = nn.Linear(embedding_dim, projection_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        projected = self.projection(x)
        x = self.gelu(projected)
        x = self.fc(x)
        x = self.dropout(x)
        x = x + projected
        return self.layer_norm(x)


class PertOmniQueryModel(nn.Module):
    """Concat-MLP (perturbation, context) encoder with CRESTModel's forward interface.

    ``forward(pert_indicator, cell_line_context, compound_features) -> {"embedding": z}`` -- the only
    output the contrastive harness reads. Gene features are a frozen, non-persistent buffer: they are
    re-read from the feature files when a run is rebuilt, so checkpoints stay small.
    """

    def __init__(self, gene_features: np.ndarray, cell_dim: int, compound_feature_dim: int | None,
                 proj_dim: int = 128, dose: float = DOSE_UM):
        super().__init__()
        gene_features = np.asarray(gene_features, dtype=np.float32)
        self.register_buffer("gene_features", torch.from_numpy(gene_features), persistent=False)
        self.dose = float(dose)
        gene_dim = gene_features.shape[1]
        # PertOmni MultiCLIPModel: one text encoder per dataset, sharing the second Linear.
        self.gene_head = ProjectionHead(cell_dim + gene_dim, proj_dim)
        self.compound_head = (ProjectionHead(cell_dim + compound_feature_dim + 1, proj_dim)
                              if compound_feature_dim else None)
        self.shared_fc = nn.Linear(proj_dim, proj_dim)
        self.gene_head.fc = self.shared_fc
        if self.compound_head is not None:
            self.compound_head.fc = self.shared_fc

    def forward(self, pert_indicator: torch.Tensor | None = None,
                cell_line_context: torch.Tensor | None = None,
                compound_features: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
        if cell_line_context is None:
            raise ValueError("cell_line_context is required")
        if compound_features is not None:
            if self.compound_head is None:
                raise RuntimeError("compound_features given but the model has no compound head")
            dose = torch.full((compound_features.shape[0], 1), self.dose,
                              dtype=compound_features.dtype, device=compound_features.device)
            z = self.compound_head(torch.cat([cell_line_context, compound_features, dose], dim=1))
        else:
            # Same reduction as CREST's LearnedTokenEncoder: uniform average over knocked-out genes.
            w = pert_indicator / pert_indicator.sum(dim=1, keepdim=True).clamp(min=1)
            z = self.gene_head(torch.cat([cell_line_context, w @ self.gene_features], dim=1))
        return {"embedding": z}


class TextCellLineEmbeddings:
    """Cell-line context = LLM-text embedding, keyed by DepMap ModelID.

    The drop-in for ``crest.data.cell_line_embeddings.CellLineEmbeddings`` (same ``get`` / ``dim`` /
    ``cell_lines`` / ``as_dict``). An unknown cell line raises instead of returning zeros, so a
    missing summary cannot pass silently.
    """

    def __init__(self, path: str | os.PathLike):
        self.path = str(path)
        with np.load(self.path, allow_pickle=False) as z:
            ids = [str(x) for x in z["model_id"]]
            emb = z["embedding"].astype(np.float32)
        self.source = "pertomni_text"
        self._cell_lines = ids
        self._embeddings = {cl: emb[i].copy() for i, cl in enumerate(ids)}
        self._dim = int(emb.shape[1])

    def get(self, cell_line_id: str) -> np.ndarray:
        try:
            return self._embeddings[cell_line_id]
        except KeyError:
            raise KeyError(f"no text embedding for cell line {cell_line_id!r} in {self.path}") from None

    @property
    def dim(self) -> int:
        return self._dim

    @property
    def cell_lines(self) -> list[str]:
        return list(self._cell_lines)

    @property
    def as_dict(self) -> dict[str, np.ndarray]:
        return self._embeddings


# --------------------------------------------------------------------------------------------------
# Config helpers (used by crest.train and the frozen encoder)
# --------------------------------------------------------------------------------------------------


def is_pertomni(cfg) -> bool:
    """True for a PertOmni-style config: ``model.condition_encoder=pertomni``, or a run config
    written by the earlier standalone entry point (top-level ``pertomni.features_dir``)."""
    model = cfg.get("model") or {}
    return model.get("condition_encoder", "crest") == "pertomni" or bool(
        (cfg.get("pertomni") or {}).get("features_dir"))


def features_dir(cfg) -> Path:
    """The feature directory: ``model.features_dir``, else the legacy ``pertomni.features_dir``."""
    d = (cfg.get("model") or {}).get("features_dir") or (cfg.get("pertomni") or {}).get("features_dir")
    if not d:
        raise ValueError("set model.features_dir (or CREST_PERTOMNI_FEATURES) to the PertOmni feature dir")
    return Path(str(d))


def feature_paths(fdir: str | os.PathLike, check: bool = True) -> dict[str, Path]:
    """``{"cell_text": <dir>/cell_text.npz, "gene_features": <dir>/gene_features.npz}``."""
    paths = {k: Path(fdir) / v for k, v in FEATURE_FILES.items()}
    if check:
        for p in paths.values():
            if not p.is_file():
                raise FileNotFoundError(f"PertOmni feature file missing: {p}")
    return paths


def dose_um(cfg) -> float:
    """The constant compound dose (µM) appended to the compound arm."""
    return float((cfg.get("model") or {}).get("dose_um", (cfg.get("pertomni") or {}).get("dose", DOSE_UM)))


def load_gene_features(path: str | os.PathLike) -> tuple[list[str], np.ndarray]:
    """``(genes, matrix [V, D] float32)`` from ``gene_features.npz`` (rows in vocab order)."""
    with np.load(path, allow_pickle=False) as z:
        return [str(g) for g in z["genes"]], z["matrix"].astype(np.float32)


def sha256(path: str | os.PathLike) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(1 << 23):
            h.update(block)
    return h.hexdigest()


def build_model(cfg, datamodule, compound_feature_dim: int | None) -> PertOmniQueryModel:
    """The encoder sized to the data module; projection size = ``train.code_dim``."""
    genes, matrix = load_gene_features(feature_paths(features_dir(cfg))["gene_features"])
    if list(datamodule.pert_gene_names) != genes:
        raise ValueError("gene_features.npz is not row-aligned to the data module's pert_gene_names")
    return PertOmniQueryModel(matrix, cell_dim=datamodule.ccle_dim,
                              compound_feature_dim=compound_feature_dim,
                              proj_dim=int(cfg.train.code_dim), dose=dose_um(cfg))


def write_meta(cfg, run_dir: str | os.PathLike) -> None:
    """``pertomni_meta.json``: encoder, projection size, dose and the sha256 of both feature files."""
    paths = feature_paths(features_dir(cfg))
    meta = {"encoder": "pertomni_concat_mlp", "proj_dim": int(cfg.train.code_dim), "dose_um": dose_um(cfg),
            "features": {k: {"path": str(v), "sha256": sha256(v)} for k, v in paths.items()}}
    with open(os.path.join(run_dir, "pertomni_meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
