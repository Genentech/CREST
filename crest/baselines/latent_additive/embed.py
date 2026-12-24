"""Query a trained Latent Additive run on arbitrary (perturbation, cell line) conditions.

The counterpart of ``crest.eval.baselines_knn.embed`` for a Latent Additive run dir
(``crest.baselines.latent_additive.train``): rebuilds upstream's ``LatentAdditive`` from ``la_metrics.json``
(grid point) and ``best.ckpt``, and featurizes conditions with the run's cache tables (CREST's KO vocab,
Morgan fingerprints and per-split CCLE PCA context). Coverage follows CREST's encoder
(``baselines_knn.embed.embed_conditions``): a gene KO is embeddable iff it is in the KO vocabulary, a compound
iff it has a fingerprint, and the cell line iff it has a context vector; other rows are masked, not raised.

Two outputs per condition:

* ``predict`` -- upstream ``LatentAdditive.predict`` (the decoded response; the "decode" readout);
* ``latent``  -- ``gene_encoder(control) + pert_encoder(perturbation)``, the additive latent upstream's
  ``forward`` feeds its decoder (computed with upstream's own submodules).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from .configs import load_config
from .upstream import import_upstream


class LAEncoder:
    def __init__(self, run: str | Path, device: str = "cpu"):
        from .train import build_model

        run = Path(run)
        with open(run / "la_metrics.json") as f:
            self.metrics = json.load(f)
        cache = Path(self.metrics["cache"])
        with open(cache / "meta.json") as f:
            meta = json.load(f)
        self.genes = list(meta["genes"])
        self.vocab = {g: i for i, g in enumerate(meta["ko_vocab"])}
        self.comp = {c: i for i, c in enumerate(meta["compounds"])}
        self.cells = {c: i for i, c in enumerate(meta["context_cell_lines"])}
        self.comp_fp = np.load(cache / "comp_fp.npy")
        self.ctx = np.load(cache / "ctx.npy")
        self.n_ko = len(self.vocab)
        cfg = load_config(self.metrics["config"]["name"])
        self.model = build_model(cfg, n_genes=len(self.genes), pert_dim=self.n_ko + self.comp_fp.shape[1],
                                 ctx_dim=self.ctx.shape[1])
        state = torch.load(run / "best.ckpt", map_location="cpu", weights_only=False)["state_dict"]
        self.model.load_state_dict(state)
        self.device = torch.device(device)
        self.model.to(self.device).eval()
        _, self.Batch, _, _ = import_upstream()

    def featurize(self, perts, cells, mods):
        """``(P [n, n_ko+bits], C [n, ctx], ok [n])`` float32 features; unembeddable rows are zero and not ok."""
        perts, cells, mods = (np.asarray(x).astype(str) for x in (perts, cells, mods))
        n = len(perts)
        P = np.zeros((n, self.n_ko + self.comp_fp.shape[1]), np.float32)
        C = np.zeros((n, self.ctx.shape[1]), np.float32)
        ok = np.zeros(n, bool)
        for i, (p, c, m) in enumerate(zip(perts, cells, mods)):
            if c not in self.cells:
                continue
            if m == "gene":
                if p not in self.vocab:
                    continue
                P[i, self.vocab[p]] = 1.0
            elif m == "compound":
                if p not in self.comp:
                    continue
                P[i, self.n_ko:] = self.comp_fp[self.comp[p]]
            else:
                raise ValueError(f"unknown modality {m!r}")
            C[i] = self.ctx[self.cells[c]]
            ok[i] = True
        return P, C, ok

    @torch.no_grad()
    def _run(self, perts, cells, mods, what: str, batch: int = 4096):
        P, C, ok = self.featurize(perts, cells, mods)
        out = None
        rows = np.where(ok)[0]
        for s in range(0, len(rows), batch):
            r = rows[s:s + batch]
            p = torch.from_numpy(P[r]).to(self.device)
            c = torch.from_numpy(C[r]).to(self.device)
            if what == "predict":
                y = self.model.predict(self.Batch(gene_expression=None, perturbations=p, covariates={},
                                                  embeddings=c, control_embeddings=c))
            else:
                y = self.model.gene_encoder(c) + self.model.pert_encoder(p)
            y = y.float().cpu().numpy()
            if out is None:
                out = np.full((len(P), y.shape[1]), np.nan, np.float32)
            out[r] = y
        if out is None:
            raise ValueError("no embeddable conditions")
        return out, ok

    def predict(self, perts, cells, mods):
        return self._run(perts, cells, mods, "predict")

    def latent(self, perts, cells, mods):
        return self._run(perts, cells, mods, "latent")
