"""Frozen PertOmni-style encoder for a trained run: the ``crest.api.CREST`` embedding interface.

``PertOmniEncoder(run_dir)`` rebuilds the encoder from the run's ``best.ckpt`` and feature files and
exposes what the softmax-kNN runner (``crest.eval.baselines_knn``) reads from an encoder:
``embed_geneko`` / ``embed_compound`` / ``cell_lines`` / ``perturbation_genes`` / ``genes`` / ``W`` /
``config``. Feature directory: the ``features_dir`` argument, else ``$CREST_PERTOMNI_FEATURES``, else
the one the run config records. When the run has ``pertomni_meta.json``, the feature files must
match its sha256.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from .model import (PertOmniQueryModel, TextCellLineEmbeddings, dose_um, feature_paths,
                    features_dir as _cfg_features_dir, is_pertomni, load_gene_features, sha256)


def _run_config(run: Path):
    from omegaconf import OmegaConf

    p = run / "config.yaml"
    return OmegaConf.load(p if p.exists() else run / ".hydra" / "config.yaml")


def is_pertomni_run(run: str | os.PathLike) -> bool:
    """True if ``run``'s config selects the PertOmni-style encoder."""
    return is_pertomni(_run_config(Path(run)))


class PertOmniEncoder:
    """A trained PertOmni-style run as a frozen (perturbation, cell line) -> z embedder."""

    def __init__(self, run: str | os.PathLike, device: str = "cpu",
                 features_dir: str | os.PathLike | None = None):
        import torch

        from crest.eval._paths import GENE_ORDER_FILE
        from crest.models.logfc_projector import OrthogonalLogFCProjector

        run = Path(run)
        self.run_dir = run
        self.config = _run_config(run)
        fdir = features_dir or os.environ.get("CREST_PERTOMNI_FEATURES") or _cfg_features_dir(self.config)
        paths = feature_paths(fdir)
        meta_p = run / "pertomni_meta.json"
        if meta_p.exists():
            meta = json.loads(meta_p.read_text())
            for k, p in paths.items():
                want = meta["features"][k]["sha256"]
                if sha256(p) != want:
                    raise ValueError(f"{p} does not match the sha256 the run trained on ({want})")

        self.perturbation_genes, matrix = load_gene_features(paths["gene_features"])
        self._pert_index = {g: i for i, g in enumerate(self.perturbation_genes)}
        self._ctx = TextCellLineEmbeddings(paths["cell_text"])
        self.cell_lines = self._ctx.cell_lines
        self.genes = [g.strip() for g in GENE_ORDER_FILE.read_text().splitlines() if g.strip()]

        sd = torch.load(str(run / "best.ckpt"), map_location="cpu", weights_only=False)["state_dict"]
        msd = {k[len("model."):]: v for k, v in sd.items() if k.startswith("model.")}
        psd = {k[len("projector."):]: v for k, v in sd.items() if k.startswith("projector.")}
        cell_dim = self._ctx.dim
        comp_w = msd.get("compound_head.projection.weight")
        fp_dim = int(comp_w.shape[1]) - cell_dim - 1 if comp_w is not None else None
        self.model = PertOmniQueryModel(matrix, cell_dim=cell_dim, compound_feature_dim=fp_dim,
                                        proj_dim=int(msd["shared_fc.weight"].shape[0]),
                                        dose=dose_um(self.config))
        missing, unexpected = self.model.load_state_dict(msd, strict=False)
        if unexpected or set(missing) - {"gene_features"}:
            raise ValueError(f"checkpoint/model mismatch: missing={missing} unexpected={unexpected}")
        self.device = torch.device(device)
        self.model.to(self.device).eval()
        proj = OrthogonalLogFCProjector(len(self.genes), int(psd["W.parametrizations.weight.original"].shape[0]))
        proj.load_state_dict(psd, strict=True)
        with torch.no_grad():
            self.W = proj.W.weight.detach().cpu().numpy().astype(np.float32)
        self._fp: pd.DataFrame | None = None

    def _run(self, make, cells, n: int, batch: int, kind: str) -> np.ndarray:
        import torch

        ctx = np.stack([self._ctx.get(c) for c in cells]).astype(np.float32)
        out = []
        for a in range(0, n, batch):
            b = min(a + batch, n)
            with torch.no_grad():
                c = torch.from_numpy(ctx[a:b]).to(self.device)
                x = make(a, b).to(self.device)
                z = (self.model(x, c) if kind == "gene"
                     else self.model(None, c, compound_features=x))["embedding"]
            out.append(z.cpu().numpy())
        return np.concatenate(out)

    def embed_geneko(self, genes, cell_lines, *, normalize: bool = False, batch: int = 1024) -> np.ndarray:
        """``[n, d]`` z for (knocked-out gene, cell line) pairs. ``normalize`` L2-normalizes rows."""
        import torch

        genes, cells = list(genes), list(cell_lines)

        def make(a: int, b: int):
            x = torch.zeros(b - a, len(self.perturbation_genes))
            for j, g in enumerate(genes[a:b]):
                x[j, self._pert_index[g]] = 1.0
            return x

        return _maybe_l2(self._run(make, cells, len(genes), batch, "gene"), normalize)

    def embed_compound(self, compounds, cell_lines, *, lincs_names: bool = True, normalize: bool = False,
                       batch: int = 1024) -> np.ndarray:
        """``[n, d]`` z for (compound, cell line) pairs; compounds named as in ``data.compound_fp_path``."""
        import torch

        if self._fp is None:
            self._fp = pd.read_parquet(self.config.data.compound_fp_path)
        X = np.ascontiguousarray(self._fp.loc[list(compounds)].to_numpy(np.float32))
        return _maybe_l2(self._run(lambda a, b: torch.from_numpy(X[a:b]), list(cell_lines), len(X), batch,
                                   "compound"), normalize)


def _maybe_l2(Z: np.ndarray, normalize: bool) -> np.ndarray:
    if not normalize:
        return Z
    return Z / np.clip(np.linalg.norm(Z, axis=1, keepdims=True), 1e-12, None)
