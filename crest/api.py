"""Embed (perturbation, cell line) conditions with a trained CREST run: :class:`CREST`.

``CREST(run_dir)`` loads ``best.ckpt``, rebuilds the response projector ``W`` and refits the CCLE-PCA
cell-line context with the run's own holdout (``ccle_pca_meta.json``), exactly as at training time. It
embeds gene knockouts and small molecules into the shared code space; the kNN readouts
(:mod:`crest.eval.baselines_knn.embed`) use it to embed validation queries.

It is the one checkpoint loader: the kNN readouts and user code go through it. It does not open the L1000
h5ads: the perturbation genes are ``sorted(data/perturbation_vocab.tsv)`` and the 10,174 output genes
are ``data/lincs_gene_order_10174.txt`` (the same token and gene spaces training builds from the data). Unknown genes, compounds or cell lines
raise ``ValueError``; a cell line outside the shipped context is added with :meth:`CREST.add_cell_line` (its
expression projected with the run's stored CCLE-PCA, ``ccle_pca.npz``). ``W`` is rebuilt from the checkpoint's Householder parametrization; on CPU it
differs from the ``eval/W.npy`` written on the training GPU by at most ~3e-7 (rounding only).
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd

_MORGAN_BITS = 2048


def _l2(X: np.ndarray) -> np.ndarray:
    """Row L2-normalisation, zero-norm rows left as zeros (as contrastive_metrics._normalize)."""
    n = np.linalg.norm(X, axis=-1, keepdims=True)
    return X / np.where(n < 1e-12, 1.0, n)


def resolve_checkpoint(run_dir: str | os.PathLike) -> str:
    """Where a run's ``best.ckpt`` is loaded from: ``<run_dir>/best.ckpt``, else the shipped
    ``models/lincs/<run_dir basename>/best.ckpt`` (``CREST_MODELS_ROOT``; see ``models/README.md``).

    Raises ``FileNotFoundError`` naming both paths if neither exists.
    """
    own = os.path.join(str(run_dir), "best.ckpt")
    if os.path.exists(own):
        return own
    from crest.eval._paths import models_root

    run_name = os.path.basename(os.path.normpath(str(run_dir)))
    fallback = os.path.join(str(models_root()), "lincs", run_name, "best.ckpt")
    if os.path.exists(fallback):
        return fallback
    raise FileNotFoundError(
        f"no checkpoint for run {str(run_dir)!r}: tried {own} (run dir) and {fallback} "
        "(models/lincs fallback). Unpack the crest-models archive "
        "(models/lincs/<run>/best.ckpt) and set CREST_MODELS_ROOT to its models/ directory.")


def _resolve(path: str | os.PathLike) -> tuple[str, Path, Path | None]:
    """(display name, run dir, explicit checkpoint or None) for a run directory or a ``.ckpt`` file."""
    from crest.eval._paths import exp_root

    p = Path(path)
    if p.is_file() and p.suffix == ".ckpt":
        # <models>/lincs/<run>/best.ckpt -> <exp_root>/<run> holds the config sidecars
        return p.parent.name, exp_root(must_exist=False) / p.parent.name, p
    if p.is_dir():
        return p.name, p, None
    raise FileNotFoundError(f"{path!r} is neither a run directory nor a .ckpt file")


class CREST:
    """A loaded CREST run: embeds gene knockouts and compounds in cell lines.

    Attributes
    ----------
    name, run_dir, config
        Display name, run directory and the run's OmegaConf config.
    genes
        The 10,174 output genes, in the order of the columns of :attr:`W`.
    perturbation_genes
        The 5,101 gene-knockout vocabulary, in embedding-row order.
    cell_lines
        DepMap IDs that have a cell-line context: the paper's cell lines from the shipped
        ``data/cell_line_context/``, or every CCLE line when ``data.ccle_expression_path`` names
        a CCLE file that exists (triggers the one-off PCA fit).
    W
        ``[128, 10174]`` float32 semi-orthogonal logFC projection (``W @ W.T = I``).
    """

    def __init__(self, name_or_path: str | os.PathLike, device: str = "cpu"):
        import torch
        from omegaconf import OmegaConf

        from crest.config import check_shipped_options, load_perturbation_vocab
        from crest.eval._paths import GENE_ORDER_FILE
        from crest.models.joint_model import build_model
        from crest.models.logfc_projector import OrthogonalLogFCProjector

        self.name, self.run_dir, ckpt = _resolve(name_or_path)
        cfgp = self.run_dir / "config.yaml"
        if not cfgp.exists():
            cfgp = self.run_dir / ".hydra" / "config.yaml"
        if not cfgp.exists():
            raise FileNotFoundError(
                f"no config.yaml in {self.run_dir}: pass a run directory such as "
                f"models/lincs/<run>/ from the crest-models archive")
        self.config = OmegaConf.load(cfgp)
        check_shipped_options(self.config)
        self.device = torch.device(device)

        self.perturbation_genes: list[str] = sorted(load_perturbation_vocab(self.config))
        self.genes: list[str] = [g.strip() for g in GENE_ORDER_FILE.read_text().splitlines()
                                 if g.strip()]
        self._pert_index = {g: i for i, g in enumerate(self.perturbation_genes)}

        ck = torch.load(str(ckpt or resolve_checkpoint(str(self.run_dir))), map_location="cpu",
                        weights_only=False, mmap=True)
        sd = ck["state_dict"]
        msd = {k[len("model."):]: v for k, v in sd.items() if k.startswith("model.")}
        psd = {k[len("projector."):]: v for k, v in sd.items() if k.startswith("projector.")}
        fp_dim = next((int(v.shape[1]) for k, v in msd.items()
                       if "compound" in k and k.endswith("weight") and v.ndim == 2
                       and v.shape[1] == _MORGAN_BITS), None)
        self.model = build_model(
            self.config.model, n_output_genes=len(self.genes),
            ccle_input_dim=int(self.config.data.ccle_pca_components),
            n_pert_genes=len(self.perturbation_genes), compound_feature_dim=fp_dim)
        self.model.load_state_dict(msd, strict=True)
        self.model.to(self.device).eval()

        # W = Householder(original, base): build the projector and let torch evaluate the map.
        code_dim = int(psd["W.parametrizations.weight.original"].shape[0])
        proj = OrthogonalLogFCProjector(len(self.genes), code_dim)
        proj.load_state_dict(psd, strict=True)
        with torch.no_grad():
            self.W: np.ndarray = proj.W.weight.detach().cpu().numpy().astype(np.float32)
        del ck, sd, msd, psd, proj

        self._cl_emb = None
        self._mapper = None
        self._added: dict[str, np.ndarray] = {}     # cell lines registered with add_cell_line
        self._projection = None
        self._fp_table: pd.DataFrame | None = None

    def __repr__(self) -> str:
        return (f"CREST({self.name!r}, run_dir={str(self.run_dir)!r}, "
                f"{len(self.perturbation_genes)} perturbation genes, {len(self.genes)} output genes)")

    # ------------------------------------------------------------------ lazy inputs
    @property
    def _context(self):
        """CCLE-PCA context with the training-time holdout: shipped, or refit from a CCLE file."""
        if self._cl_emb is None:
            from crest.data.cell_line_embeddings import CellLineEmbeddings

            d = self.config.data
            with open(self.run_dir / "ccle_pca_meta.json") as f:
                meta = json.load(f)
            self._cl_emb = CellLineEmbeddings(
                d.ccle_expression_path, pca_components=d.ccle_pca_components,
                standardize=d.get("ccle_standardize", False),
                holdout_cell_lines=meta.get("holdout_cell_lines", []))
        return self._cl_emb

    @property
    def cell_lines(self) -> list[str]:
        return list(self._context.cell_lines)

    @property
    def context_projection(self):
        """The run's CCLE-PCA projection (:class:`crest.data.context_projection.ContextProjection`), from the
        ``ccle_pca.npz`` stored next to the checkpoint."""
        if self._projection is None:
            from crest.data.context_projection import load_run_projection

            self._projection = load_run_projection(self.run_dir)
            if self._projection.dim != int(self.config.data.ccle_pca_components):
                raise ValueError(f"{self.run_dir}/ccle_pca.npz has {self._projection.dim} components, the run "
                                 f"{self.config.data.ccle_pca_components}")
        return self._projection

    def add_cell_line(self, name: str, expression: pd.Series | pd.DataFrame | None = None, *,
                      context: np.ndarray | None = None, missing: str = "error") -> np.ndarray:
        """Register a cell line the shipped context does not cover; returns its context vector.

        Parameters
        ----------
        name
            The name to pass as ``cell_lines`` afterwards (it takes precedence over a known line of the same name).
        expression
            Its baseline expression as one row (Series, or a one-row DataFrame) on DepMap's
            ``OmicsExpressionProteinCodingGenesTPMLogp1BatchCorrected`` scale, columns named as in that file
            (``"TP53 (7157)"``). Projected with the run's training-time CCLE-PCA (:attr:`context_projection`).
            Expression from another pipeline lands in the same space only approximately.
        context
            Instead of ``expression``: a ready context vector of the run's dimension.
        missing
            ``"error"`` (default) or ``"mean"``: fill genes absent from ``expression`` with the training mean.
        """
        if (expression is None) == (context is None):
            raise ValueError("give exactly one of expression or context")
        if context is None:
            ctx = self.context_projection.project(expression, missing=missing)
            if ctx.shape[0] != 1:
                raise ValueError(f"expression has {ctx.shape[0]} rows; add one cell line at a time")
            vec = ctx[0]
        else:
            vec = np.asarray(context, np.float32).reshape(-1)
            if vec.shape[0] != int(self.config.data.ccle_pca_components):
                raise ValueError(f"context has {vec.shape[0]} values, the run expects "
                                 f"{self.config.data.ccle_pca_components}")
        self._added[str(name)] = vec
        return vec

    def _context_vector(self, cell_line: str) -> np.ndarray:
        """CCLE context for an added cell line, a DepMap ID or a common name (A375, A-375); ValueError if unknown."""
        if cell_line in self._added:
            return self._added[cell_line]
        known = self._context.as_dict
        if cell_line in known:
            return np.asarray(known[cell_line], np.float32)
        if self._mapper is None:
            from crest.data.cell_line_mapper import CellLineMapper

            self._mapper = CellLineMapper(self.config.data.depmap_model_csv_path)
        ach = self._mapper.map(str(cell_line))
        if ach is None or ach not in known:
            if self._context.source == "shipped":
                raise ValueError(
                    f"unknown cell line {cell_line!r}: the shipped cell-line context covers only "
                    f"the paper's {len(known)} cell lines (see .cell_lines; data/cell_line_context/). "
                    "For another line, set data.ccle_expression_path and data.depmap_model_csv_path "
                    "(or CREST_CCLE_ROOT / CREST_SHARED_DATA) to a DepMap "
                    "OmicsExpressionProteinCodingGenesTPMLogp1BatchCorrected.csv and Model.csv; a "
                    "release other than the paper's (DepMap 24Q4) changes every embedding. Or add it "
                    "from its expression with .add_cell_line(name, expression)")
            raise ValueError(
                f"unknown cell line {cell_line!r}: give a DepMap ID (ACH-...) or a cell-line name "
                f"in Model.csv that has CCLE expression ({len(known)} cell lines; see .cell_lines)")
        return np.asarray(known[ach], np.float32)

    # ------------------------------------------------------------------ helpers
    @staticmethod
    def _as_list(x, what: str) -> list[str]:
        if isinstance(x, str):
            return [x]
        x = list(x)
        if not x:
            raise ValueError(f"no {what} given")
        return [str(v) for v in x]

    def _contexts(self, cell_lines, n: int) -> np.ndarray:
        """``[n, ctx_dim]`` context rows: one cell line per perturbation (a single string is
        applied to all n)."""
        cls = [cell_lines] * n if isinstance(cell_lines, str) else self._as_list(cell_lines,
                                                                                 "cell lines")
        if len(cls) != n:
            raise ValueError(f"{n} perturbations but {len(cls)} cell lines: give one cell line "
                             "per perturbation (or a single cell line for all)")
        cache: dict[str, np.ndarray] = {}
        for c in cls:
            if c not in cache:
                cache[c] = self._context_vector(c)
        return np.stack([cache[c] for c in cls])

    @staticmethod
    def _reject_unknown(items: list[str], valid, what: str) -> None:
        bad = [x for x in items if x not in valid]
        if bad:
            shown = ", ".join(bad[:10]) + (" ..." if len(bad) > 10 else "")
            raise ValueError(f"{len(bad)} unknown {what}: {shown}")

    def _embed(self, kind: str, n: int, make, ctx: np.ndarray, batch: int,
               normalize: bool) -> np.ndarray:
        """Batched ``model(...)["embedding"]`` under no_grad; ``make(a, b)`` builds rows a:b."""
        import torch

        c = torch.from_numpy(ctx)
        out = []
        for a in range(0, n, batch):
            b = min(a + batch, n)
            x = make(a, b).to(self.device)
            ctxb = c[a:b].to(self.device)
            with torch.no_grad():
                z = (self.model(x, ctxb) if kind == "gene"
                     else self.model(None, ctxb, compound_features=x))["embedding"]
            out.append(z.cpu().numpy())
        Z = np.concatenate(out)
        return _l2(Z) if normalize else Z

    # ------------------------------------------------------------------ embeddings
    def embed_geneko(self, genes: str | Sequence[str], cell_lines: str | Sequence[str], *,
                     normalize: bool = False, batch: int = 256) -> np.ndarray:
        """Embed gene knockouts, each in its own cell line.

        Parameters
        ----------
        genes
            Symbols from :attr:`perturbation_genes`; unknown symbols raise ``ValueError``.
        cell_lines
            One DepMap ID or cell-line name per gene (``genes[i]`` is knocked out in
            ``cell_lines[i]``), or a single cell line for all.
        normalize
            Return L2-normalised rows (what retrieval compares by cosine).

        Returns
        -------
        numpy.ndarray
            ``[n, 128]`` float32, row i for ``(genes[i], cell_lines[i])``.
        """
        import torch

        genes = self._as_list(genes, "genes")
        self._reject_unknown(genes, self._pert_index, "perturbation genes")
        ctx = self._contexts(cell_lines, len(genes))

        def make(a: int, b: int):
            x = torch.zeros(b - a, len(self.perturbation_genes), dtype=torch.float32)
            for j, g in enumerate(genes[a:b]):
                x[j, self._pert_index[g]] = 1.0
            return x

        return self._embed("gene", len(genes), make, ctx, batch, normalize)

    def embed_compound(self, compounds, cell_lines: str | Sequence[str], *,
                       lincs_names: bool = False, normalize: bool = False,
                       batch: int = 256) -> np.ndarray:
        """Embed small molecules, each in its own cell line.

        Parameters
        ----------
        compounds
            SMILES strings, featurized with the training recipe
            (:func:`crest.chem.morgan_fingerprints`; needs RDKit). With ``lincs_names=True``:
            LINCS ``cmap_name`` values, looked up in the shipped ``compound_morgan_fp.parquet``
            (the training fingerprints, which that featurizer reproduces exactly). Precomputed
            fingerprints are deliberately not accepted, so every compound is featurized the way
            the model was trained.
        cell_lines
            One DepMap ID or cell-line name per compound (``compounds[i]`` in ``cell_lines[i]``),
            or a single cell line for all.
        lincs_names
            Read string ``compounds`` as LINCS compound names instead of SMILES.
        normalize
            Return L2-normalised rows.

        Returns
        -------
        numpy.ndarray
            ``[n, 128]`` float32, row i for ``(compounds[i], cell_lines[i])``.
        """
        import torch

        if self.model.compound_encoder is None:
            raise RuntimeError("this checkpoint has no compound encoder")
        if not (isinstance(compounds, str) or (not isinstance(compounds, np.ndarray)
                                               and all(isinstance(c, str) for c in compounds))):
            raise TypeError("compounds must be SMILES strings (or LINCS names with "
                            "lincs_names=True); fingerprints are computed by crest.chem")
        names = self._as_list(compounds, "compounds")
        if lincs_names:
            if self._fp_table is None:
                self._fp_table = pd.read_parquet(self.config.data.compound_fp_path)
            self._reject_unknown(names, set(self._fp_table.index), "compound names")
            X = self._fp_table.loc[names].to_numpy(np.float32)
        else:
            from crest.chem import morgan_fingerprints

            X = morgan_fingerprints(names)
        # One memory layout for every input path (parquet rows come back column-major): BLAS may
        # round differently by layout, and SMILES and LINCS names must agree bitwise.
        X = np.ascontiguousarray(X)
        ctx = self._contexts(cell_lines, len(X))
        return self._embed("compound", len(X), lambda a, b: torch.from_numpy(X[a:b]), ctx, batch,
                           normalize)
