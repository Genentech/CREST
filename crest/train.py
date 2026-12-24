"""Train CREST: the contrastive (perturbation, cell-line context) <-> logFC co-embedding.

The bare composition is the final recipe; ``+recipes=mse`` / ``+recipes=wmse`` select the two
matched-backbone regression baselines and ``+recipes=pertomni`` the PertOmni-style encoder
(``crest.baselines.pertomni``). Runs on one GPU or on CPU, from any directory:

  python -m crest.train train.seed=85 train.checkpoint_dir=runs/final_s85
  python -m crest.train +recipes=mse  train.seed=85 train.checkpoint_dir=runs/mse_s85
  python -m crest.train +recipes=wmse train.seed=85 train.checkpoint_dir=runs/wmse_s85
  python -m crest.train +recipes=pertomni train.seed=85 train.checkpoint_dir=runs/pertomni_s85

(``python crest/train.py ...`` from the checkout root is equivalent.)

``+recipes=final`` composes the same config as no recipe. The group is ``recipes`` (plural):
``+recipe=mse`` only adds an unused key and trains the final model. On Slurm,
``scripts/launch_train.sh <name> [overrides...]`` wraps this and writes to experiments/<name>/.

The run directory (``train.checkpoint_dir``, also Hydra's run dir) receives .hydra/ (the composed
config), splits.json, ccle_pca_meta.json, best.ckpt, csv_logs/ and the test-split exports under
eval/ (PertOmni-style runs also pertomni_meta.json). run_experiment.sh additionally writes config.yaml,
the composed config with every path resolved.
"""

import json
import logging
import os
import sys
from pathlib import Path

import hydra
import pytorch_lightning as pl
import torch
from omegaconf import DictConfig, OmegaConf
from pytorch_lightning.callbacks import EarlyStopping, ModelCheckpoint
from pytorch_lightning.loggers import CSVLogger

if __name__ == "__main__" and not __package__:
    # Run by path (`python crest/train.py`): Python put crest/ itself first on sys.path. Put the
    # checkout root there instead, so `crest` imports as the package and its subpackages are not
    # importable under bare top-level names.
    sys.path[0] = str(Path(__file__).resolve().parents[1])

# The config helpers live in crest.config.
from crest.config import check_shipped_options as _check_shipped_options  # noqa: E402
from crest.config import load_perturbation_vocab as _load_perturbation_vocab  # noqa: E402
from crest.baselines.pertomni import model as pertomni  # noqa: E402
from crest.data.datamodule import CRESTDataModule  # noqa: E402
from crest.models.joint_model import build_model  # noqa: E402

log = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parents[1]


@hydra.main(config_path="configs", config_name="config", version_base="1.3")
def main(cfg: DictConfig) -> None:
    """Hydra entrypoint: seed, log the composed config, train."""
    pl.seed_everything(int(cfg.train.get("seed", 42)))
    log.info(f"\n{OmegaConf.to_yaml(cfg)}")
    train_contrastive(cfg)


def build_regression_weights(datamodule, chunk: int = 4096) -> dict:
    """Signal-dilution DEG weights per perturbation for the weighted-MSE regression term.

    The Needles-in-the-Haystack envelope over a vs-rest specificity score: per perturbation, take
    a per-gene score, |.| -> min-max to [0,1] -> square. Weights are always computed from TRAIN
    (p, cell-line) examples only (leakage-safe) and returned as {perturbation_name ->
    1-D torch.FloatTensor} of length G (logFC space).

    The score is the faithful pseudobulk analog of the paper's `rank_genes_groups(reference='rest')`
    weight. The training target here (LINCS MODZ z-scores) is already a per-condition DE
    statistic, so we do NOT recompute a t-test -- which is anyway ill-posed with a single
    pseudobulk sample per (perturbation, cell-line) pair. Instead we recover the piece the legacy
    weight was missing: the *vs-rest specificity* contrast. For perturbation p, gene g:

        score_{p,g} = ( mean_c s_{p,c,g} - mu_rest,g ) / (sd_rest,g + eps)

    where mu_rest,g / sd_rest,g are the mean/SD of gene g over ALL OTHER perturbations'
    (leave-one-perturbation-out) train samples. This down-weights broadly-responsive
    "haystack" genes (large pooled spread) and up-weights perturbation-specific "needle"
    genes, exactly as the paper's vs-rest t-test intends -- but the variance comes from the
    large rest population, so it is well defined even when p appears in a single cell line.
    """
    import numpy as np

    eps = 1e-8
    # Streaming accumulators (O(P*D) memory, one pass over the train rows). Signed sums drive the
    # vs-rest contrast.
    g_sum = g_sumsq = None                                       # global signed sum / sumsq, [D]
    g_count = 0
    acc: dict = {}   # pert -> [sum_signed (D,), sumsq_signed (D,), count]
    for ds in (getattr(datamodule, "train_perturbseq", None), getattr(datamodule, "train_compound", None)):
        if ds is None:
            continue
        L = np.nan_to_num(np.asarray(ds.logfc, dtype=np.float32), nan=0.0)      # [N, G]
        perts = np.asarray(ds.perturbations).astype(str)
        for i in range(0, len(L), chunk):
            block = L[i:i + chunk].astype(np.float64)                           # stable accumulation
            pblock = perts[i:i + chunk]
            if g_sum is None:
                D = block.shape[1]
                g_sum = np.zeros(D, dtype=np.float64)
                g_sumsq = np.zeros(D, dtype=np.float64)
            g_sum += block.sum(0)
            g_sumsq += (block * block).sum(0)
            g_count += block.shape[0]
            for p in np.unique(pblock):
                sel = block[pblock == p]
                s_sum, s_sq = sel.sum(0), (sel * sel).sum(0)
                if p in acc:
                    acc[p][0] += s_sum; acc[p][1] += s_sq; acc[p][2] += sel.shape[0]
                else:
                    acc[p] = [s_sum, s_sq, sel.shape[0]]

    if g_sum is None:
        return {}

    def _minmax_square(score: np.ndarray) -> torch.Tensor:
        """|score| -> min-max [0,1] -> square (the Needles-in-the-Haystack envelope)."""
        a = np.abs(np.nan_to_num(score, nan=0.0))
        lo, hi = float(a.min()), float(a.max())
        if hi == lo:
            mm = np.zeros_like(a) if hi == 0.0 else np.ones_like(a)            # all-zero -> off; all-equal -> uniform
        else:
            mm = (a - lo) / (hi - lo)
        return torch.from_numpy((mm ** 2).astype(np.float32))

    weights = {}
    for p, (s_sum, s_sq, c) in acc.items():
        # Standardize the perturbation's signed mean response against the leave-one-perturbation-out
        # pooled null for each gene.
        rest_n = g_count - c
        if rest_n <= 1:                                                        # no rest -> can't form a null
            weights[p] = torch.ones(len(s_sum), dtype=torch.float32)          # uniform == plain MSE
            continue
        mu_rest = (g_sum - s_sum) / rest_n
        var_rest = (g_sumsq - s_sq) / rest_n - mu_rest ** 2
        sd_rest = np.sqrt(np.clip(var_rest, 0.0, None))
        # Scale-adaptive variance floor (cf. the paper's `t-test_overestim_var`): stops a gene that
        # is near-constant across the rest population from amplifying residual noise into a huge
        # score. Added in quadrature, so it is inert wherever sd_rest >> a fraction of the typical
        # per-gene spread and only bites in the pathological small-variance regime.
        sd_floor = 0.1 * float(np.median(sd_rest))
        sd_eff = np.sqrt(sd_rest ** 2 + sd_floor ** 2)
        s_mean = s_sum / max(c, 1)                                             # signed mean over the pert's lines
        weights[p] = _minmax_square((s_mean - mu_rest) / (sd_eff + eps))
    return weights


def _build_datamodule(cfg: DictConfig):
    """Cell-line context, data sources and the set-up data module.

    The context is the CCLE PCA, or the LLM-text embedding for the PertOmni-style encoder.
    Returns ``(datamodule, holdout_ach, compound_feature_dim)``. ``holdout_ach`` are the gene-arm
    val+test cell lines (ACH ids), which the CCLE scaler/PCA fit excludes.
    """
    from crest.data.cell_line_embeddings import CellLineEmbeddings
    from crest.data.cell_line_mapper import CellLineMapper
    from crest.data.sources import CompoundSource, GeneKOSource

    pert_vocab = _load_perturbation_vocab(cfg)
    mapper = CellLineMapper(cfg.data.depmap_model_csv_path) if cfg.data.get("depmap_model_csv_path") else None
    holdout_names = list(cfg.data.get("perturbseq_val_cell_lines", []) or []) \
        + list(cfg.data.get("perturbseq_test_cell_lines", []) or [])
    holdout_ach = [(mapper.map(n) or n) if mapper else n for n in holdout_names]
    if pertomni.is_pertomni(cfg):
        paths = pertomni.feature_paths(pertomni.features_dir(cfg))
        cl_embeddings = pertomni.TextCellLineEmbeddings(paths["cell_text"])
    else:
        cl_embeddings = CellLineEmbeddings(
            cfg.data.ccle_expression_path,
            pca_components=cfg.data.ccle_pca_components,
            standardize=cfg.data.get("ccle_standardize", False),
            holdout_cell_lines=holdout_ach,
        )
    sources = []
    if cfg.data.get("perturbseq_paths"):
        sources.append(GeneKOSource(cfg.data, cell_line_mapper=mapper))
    if cfg.data.get("compound_paths"):
        sources.append(CompoundSource(cfg.data, cell_line_mapper=mapper))
    compound_src = next((s for s in sources if isinstance(s, CompoundSource)), None)
    compound_feature_dim = compound_src.feature_dim if (compound_src and compound_src.feature_dim) else None
    datamodule = CRESTDataModule(cfg.data, sources, cl_embeddings, pert_vocab)
    datamodule.setup()
    log.info(f"Perturbation gene universe: {len(datamodule.pert_gene_names)} genes")
    log.info(f"Output gene universe: {len(datamodule.output_gene_names)} genes")
    return datamodule, holdout_ach, compound_feature_dim


def _write_split_sidecars(checkpoint_dir: str, datamodule, holdout_ach: list[str]) -> None:
    """splits.json, and ccle_pca_meta.json (the CCLE PCA holdout, so evaluation and
    build_embedder rebuild the context basis the model trained on)."""
    splits_path = os.path.join(checkpoint_dir, "splits.json")
    with open(splits_path, "w") as f:
        json.dump(datamodule.split_manifest, f, indent=2)
    log.info(f"Saved split manifest: {splits_path}")
    rep = getattr(datamodule, "fixed_n_report", None)
    if rep:                                  # context-diversity fixed-N subset: which perturbations/lines were trained on
        with open(os.path.join(checkpoint_dir, "fixed_n.json"), "w") as f:
            json.dump(rep, f, indent=2)
    with open(os.path.join(checkpoint_dir, "ccle_pca_meta.json"), "w") as f:
        json.dump({"holdout_cell_lines": sorted(set(holdout_ach)),
                   "leakage_free": len(holdout_ach) > 0}, f, indent=2)


def _build_model(cfg: DictConfig, datamodule, compound_feature_dim):
    """The query encoder z(p, c) sized to the data module: ``CRESTModel``, or the PertOmni-style
    encoder when ``model.condition_encoder=pertomni``."""
    pathway_out_dim = cfg.model.get("pathway_out_dim", 512)
    if pathway_out_dim != cfg.train.code_dim:
        raise ValueError(
            f"cfg.model.pathway_out_dim must equal cfg.train.code_dim, "
            f"got {pathway_out_dim} and {cfg.train.code_dim}."
        )
    if pertomni.is_pertomni(cfg):
        return pertomni.build_model(cfg, datamodule, compound_feature_dim)
    return build_model(
        cfg.model,
        n_output_genes=len(datamodule.output_gene_names),
        ccle_input_dim=datamodule.ccle_dim,
        n_pert_genes=len(datamodule.pert_gene_names),
        compound_feature_dim=compound_feature_dim,
    )


def _pca_init_basis(cfg: DictConfig, datamodule):
    """The ``[code_dim, G]`` PCA basis of the training logFC (orthonormal rows) that initializes W.

    Fit on the gene-arm training set, or on the compound arm in a compound-only run.
    """
    import numpy as np
    from sklearn.decomposition import PCA

    ds = datamodule.train_perturbseq or datamodule.train_compound
    if ds is None:
        raise ValueError("the PCA init of W requires a training perturbation dataset (perturbseq or compound).")
    L = np.nan_to_num(ds.logfc, nan=0.0)  # [N, G]
    r = cfg.train.code_dim
    if L.shape[0] < r:
        raise ValueError(f"the PCA init of W needs >= code_dim training rows; got {L.shape[0]} < {r}")
    log.info(f"PCA-init W: fitting PCA(n_components={r}) on training logfc {L.shape}")
    pca = PCA(n_components=r, random_state=0).fit(L)
    log.info(f"PCA-init W: top-{r} components capture "
             f"{float(pca.explained_variance_ratio_.sum()):.3f} of training logfc variance")
    return torch.from_numpy(pca.components_.astype(np.float32))  # [r, G]


def _build_harness(cfg: DictConfig, model, datamodule):
    """Orthogonal projector (PCA-initialized), InfoNCE loss and the Lightning harness.

    With the weighted regression term (wmse), the per-perturbation DEG weights are computed from
    the training rows and attached to the harness.
    """
    from crest.losses.contrastive import build_contrastive_loss
    from crest.models.contrastive_harness import ContrastiveHarness
    from crest.models.logfc_projector import OrthogonalLogFCProjector

    output_gene_names = datamodule.output_gene_names
    projector = OrthogonalLogFCProjector(
        n_genes=len(output_gene_names),
        code_dim=cfg.train.code_dim,
        init_basis=_pca_init_basis(cfg, datamodule),
    )
    loss = build_contrastive_loss(cfg)
    harness = ContrastiveHarness(
        model=model,
        projector=projector,
        loss=loss,
        cfg=cfg,
        output_gene_names=output_gene_names,
    )
    c = cfg.train.contrastive
    if c.get("pred_weighted", False) and float(c.get("lambda_pred", 0.0)) > 0:
        harness.pred_weights = build_regression_weights(datamodule)
        log.info(f"pred_weighted: built DEG weights for {len(harness.pred_weights)} perturbations")
    return harness


def _build_trainer(cfg: DictConfig):
    """Trainer with a CSV logger, best-checkpoint saving and early stopping on one monitor.

    The monitor is maximized unless its name contains "loss". Returns ``(trainer, checkpoint_cb)``.
    """
    monitor = cfg.train.early_stopping_monitor
    mode = "min" if "loss" in monitor else "max"
    checkpoint_cb = ModelCheckpoint(
        dirpath=cfg.train.checkpoint_dir,
        filename="best",
        monitor=monitor,
        mode=mode,
        save_top_k=1,
    )
    early_stop_cb = EarlyStopping(
        monitor=monitor,
        patience=cfg.train.early_stopping_patience,
        mode=mode,
    )
    # Sensitivity checkpoints: best-by-<metric> for each extra monitor, saved as
    # best_<metric with '/' -> '_'>.ckpt. They do not affect early stopping or `best.ckpt`.
    extra_cbs = [
        ModelCheckpoint(
            dirpath=cfg.train.checkpoint_dir,
            filename="best_" + m.replace("/", "_"),
            monitor=m,
            mode="min" if "loss" in m else "max",
            save_top_k=1,
            auto_insert_metric_name=False,
        )
        for m in (cfg.train.get("extra_checkpoint_monitors") or [])
        if m != monitor
    ]
    trainer = pl.Trainer(
        max_epochs=cfg.train.max_epochs,
        gradient_clip_val=cfg.train.gradient_clip_val,
        precision="32",
        callbacks=[checkpoint_cb, early_stop_cb, *extra_cbs],
        logger=[CSVLogger(save_dir=cfg.train.checkpoint_dir, name="csv_logs", version="")],
        log_every_n_steps=10,
    )
    return trainer, checkpoint_cb


def train_contrastive(cfg: DictConfig) -> None:
    """Train, then test the best checkpoint and export the test split.

    The caller seeds (``main`` calls ``pl.seed_everything``). Construction order fixes the RNG
    stream: data module -> model -> PCA basis -> projector -> loss -> harness -> trainer.
    """
    _check_shipped_options(cfg)
    if not cfg.data.get("perturbseq_paths") and not cfg.data.get("compound_paths"):
        raise ValueError("set at least one of cfg.data.perturbseq_paths and cfg.data.compound_paths.")

    datamodule, holdout_ach, compound_feature_dim = _build_datamodule(cfg)
    checkpoint_dir = cfg.train.checkpoint_dir
    os.makedirs(checkpoint_dir, exist_ok=True)
    _write_split_sidecars(checkpoint_dir, datamodule, holdout_ach)
    if pertomni.is_pertomni(cfg):
        pertomni.write_meta(cfg, checkpoint_dir)
    model = _build_model(cfg, datamodule, compound_feature_dim)
    harness = _build_harness(cfg, model, datamodule)
    trainer, checkpoint_cb = _build_trainer(cfg)

    # weights_only=False: the checkpoints store the OmegaConf run config in their hyperparameters.
    test_ckpt = cfg.train.get("test_ckpt")
    if test_ckpt:
        # Test only: the same data module, model and harness as training, no fit; the given checkpoint's weights
        # are tested and the test split exported to <checkpoint_dir>/eval/ exactly as at the end of training.
        if not os.path.isfile(test_ckpt):
            raise FileNotFoundError(f"train.test_ckpt: no checkpoint at {test_ckpt}")
        # the scorers (crest.eval.*) read the run's config.yaml next to splits.json and eval/
        with open(os.path.join(checkpoint_dir, "config.yaml"), "w") as fh:
            fh.write(OmegaConf.to_yaml(cfg))
        trainer.test(harness, datamodule=datamodule, ckpt_path=test_ckpt, weights_only=False)
        log.info(f"Tested checkpoint: {test_ckpt}; exports in {os.path.join(checkpoint_dir, 'eval')}")
        return
    trainer.fit(harness, datamodule=datamodule)
    trainer.test(harness, datamodule=datamodule, ckpt_path="best", weights_only=False)
    log.info(f"Best checkpoint: {checkpoint_cb.best_model_path}")


if __name__ == "__main__":
    # The data config's default input roots sit under $CREST_ROOT; default it to this checkout.
    os.environ.setdefault("CREST_ROOT", str(REPO_ROOT))
    main()
