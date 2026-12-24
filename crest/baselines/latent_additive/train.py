"""Train PerturBench's Latent Additive on a cached CREST split and export CREST-format predictions.

Everything model-side is upstream (``upstream.import_upstream``): ``LatentAdditive`` with its own
``training_step`` / ``validation_step`` / ``configure_optimizers`` / ``predict``, trained by a
``lightning.Trainer`` with upstream's callbacks (``EarlyStopping`` and ``ModelCheckpoint`` on
``val_loss``) and trainer settings (precision, validation every epoch). What is ours:

* the inputs, through upstream's own embedding paths -- ``control_embeddings`` (and ``embeddings`` at
  prediction) = CREST's 512-d CCLE PCA context, ``embedding_width=512``; ``perturbations`` = the dense
  ``[KO multi-hot over CREST's vocab | Morgan count fp]`` vector, ``perturbation_embedding_width=n_ko+n_bits``.
  The first ``Linear`` of upstream's ``pert_encoder`` over the multi-hot block is a learnable KO
  embedding table; compounds are described by the fingerprint, so unseen compounds are embeddable;
* the batching (a plain shuffled loader over cached rows, mixed gene/compound batches);
* the export: ``<run>/eval/logfc_predictions.pq`` etc., the files the CV5 scorers read.

Usage (one GPU)::

    $PY -m crest.baselines.latent_additive.train --cache <cache dir> --config mcfaline23 --seed 85 --out <run dir>
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .configs import LAConfig, load_config
from .upstream import PERTURBENCH_COMMIT, PERTURBENCH_URL, import_upstream

log = logging.getLogger(__name__)


class CachedSplit:
    """One split of a cache directory (``crest.baselines.latent_additive.cache``)."""

    def __init__(self, cache: str | Path, split: str, mmap: bool = True):
        cache = Path(cache)
        mode = "r" if mmap else None
        self.X = np.load(cache / f"{split}_X.npy", mmap_mode=mode)
        self.arm = np.load(cache / f"{split}_arm.npy")
        self.comp = np.load(cache / f"{split}_comp.npy")
        self.ctx_idx = np.load(cache / f"{split}_ctx.npy")
        self.ko_indptr = np.load(cache / f"{split}_ko_indptr.npy")
        self.ko_indices = np.load(cache / f"{split}_ko_indices.npy")
        self.keys = pd.read_parquet(cache / f"{split}_keys.parquet")
        self.comp_fp = np.load(cache / "comp_fp.npy")
        self.ctx = np.load(cache / "ctx.npy")
        with open(cache / "meta.json") as f:
            self.meta = json.load(f)
        self.n_ko = len(self.meta["ko_vocab"])
        self.n_bits = int(self.comp_fp.shape[1])

    def __len__(self) -> int:
        return len(self.arm)

    @property
    def pert_dim(self) -> int:
        return self.n_ko + self.n_bits

    def features(self, rows: np.ndarray):
        """``(target, perturbation features, context)`` float32 arrays for ``rows``."""
        rows = np.asarray(rows)
        n = len(rows)
        P = np.zeros((n, self.pert_dim), dtype=np.float32)
        for i, r in enumerate(rows):
            if self.arm[r] == 0:
                P[i, self.ko_indices[self.ko_indptr[r]:self.ko_indptr[r + 1]]] = 1.0
            elif self.comp[r] >= 0:
                P[i, self.n_ko:] = self.comp_fp[self.comp[r]]
        C = np.zeros((n, self.ctx.shape[1]), dtype=np.float32)
        has = self.ctx_idx[rows] >= 0
        C[has] = self.ctx[self.ctx_idx[rows][has]]
        X = np.asarray(self.X[rows], dtype=np.float32)
        return X, P, C


class _Rows(torch.utils.data.Dataset):
    def __init__(self, n):
        self.n = n

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        return i


def make_collate(split: CachedSplit, Batch):
    def collate(idx):
        X, P, C = split.features(np.asarray(idx))
        X, P, C = torch.from_numpy(X), torch.from_numpy(P), torch.from_numpy(C)
        # Upstream reads control_embeddings in training/validation and embeddings in predict().
        return Batch(gene_expression=X, perturbations=P, covariates={}, embeddings=C, control_embeddings=C)
    return collate


def make_loader(split: CachedSplit, Batch, batch_size: int, shuffle: bool, seed: int, num_workers: int = 4):
    g = torch.Generator()
    g.manual_seed(seed)
    return torch.utils.data.DataLoader(
        _Rows(len(split)), batch_size=batch_size, shuffle=shuffle, generator=g if shuffle else None,
        collate_fn=make_collate(split, Batch), num_workers=num_workers, persistent_workers=num_workers > 0)


def build_model(cfg: LAConfig, n_genes: int, pert_dim: int, ctx_dim: int):
    LatentAdditive, _, _, _ = import_upstream()
    return LatentAdditive(
        n_genes=n_genes, n_perts=pert_dim, transform=None, context={"covariate_uniques": {}},
        evaluation=None, embedding_width=ctx_dim, perturbation_embedding_width=pert_dim,
        **cfg.model_kwargs())


@torch.no_grad()
def predict(model, split: CachedSplit, Batch, batch_size: int = 4096) -> np.ndarray:
    """Upstream ``LatentAdditive.predict`` over every row of ``split``, in row order (fp32)."""
    model.eval()
    device = next(model.parameters()).device
    out = []
    collate = make_collate(split, Batch)
    for start in range(0, len(split), batch_size):
        b = collate(np.arange(start, min(start + batch_size, len(split))))
        b = b._replace(gene_expression=b.gene_expression.to(device), perturbations=b.perturbations.to(device),
                       embeddings=b.embeddings.to(device), control_embeddings=b.control_embeddings.to(device))
        out.append(model.predict(b).float().cpu().numpy())
    return np.concatenate(out).reshape(len(split), -1)


def val_mse(pred: np.ndarray, target: np.ndarray) -> float:
    """Upstream's IsotropicGaussian loss (sum over genes, mean over rows): the cross-config selection metric."""
    return float(((pred - target) ** 2).sum(axis=1).mean())


def mean_row_pearson(pred: np.ndarray, target: np.ndarray) -> float:
    p = pred - pred.mean(1, keepdims=True)
    t = target - target.mean(1, keepdims=True)
    r = (p * t).sum(1) / np.sqrt((p ** 2).sum(1) * (t ** 2).sum(1) + 1e-12)
    return float(np.nanmean(r))


def to_frame(pred: np.ndarray, keys: pd.DataFrame, genes: list[str]) -> pd.DataFrame:
    """CREST's prediction frame: (perturbation, cell_line) MultiIndex, duplicates averaged, first-seen order."""
    df = pd.DataFrame(pred, columns=genes)
    df["perturbation"] = keys["perturbation"].to_numpy()
    df["cell_line"] = keys["cell_line"].to_numpy()
    out = df.groupby(["perturbation", "cell_line"], sort=False).mean()
    return out


def write_test_metadata(eval_dir: Path, test_cls: list[str], model_csv: str | None) -> None:
    from crest.data.cell_line_context import cell_line_names
    names = cell_line_names("CellLineName", model_csv)   # Model.csv if present, else the shipped cell_lines.csv
    cell_line_map = {c: names.get(c, c) for c in test_cls} if names else {}
    with open(eval_dir / "test_metadata.json", "w") as f:
        json.dump({"perturbseq_test_cell_lines": test_cls, "depmap_test_cell_lines": [],
                   "cell_line_map": cell_line_map}, f, indent=2)


def run(cache: str | Path, config: str, seed: int, out: str | Path, max_epochs: int | None = None,
        num_workers: int = 4, accelerator: str = "auto", precision: str | None = None) -> dict:
    """Fit, select the best ``val_loss`` checkpoint (upstream callbacks), export. ``precision`` overrides
    upstream's trainer precision (CPU tests only: 16-bit mixed precision needs a GPU)."""
    import lightning as L
    from lightning.pytorch.callbacks import EarlyStopping, ModelCheckpoint
    from lightning.pytorch.loggers import CSVLogger
    from omegaconf import OmegaConf

    _, Batch, _, _ = import_upstream()
    cfg = load_config(config)
    cache, out = Path(cache), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "eval").mkdir(exist_ok=True)
    for f in ("config.yaml", "splits.json", "ccle_pca_meta.json"):
        shutil.copyfile(cache / f, out / f)

    L.seed_everything(seed, workers=True)
    train, val, test = (CachedSplit(cache, s) for s in ("train", "val", "test"))
    genes = train.meta["genes"]
    model = build_model(cfg, n_genes=len(genes), pert_dim=train.pert_dim, ctx_dim=train.ctx.shape[1])

    ckpt = ModelCheckpoint(dirpath=str(out), filename="best", monitor="val_loss", mode="min", save_top_k=1)
    trainer = L.Trainer(
        max_epochs=max_epochs or cfg.max_epochs, min_epochs=min(cfg.min_epochs, max_epochs or cfg.max_epochs),
        accelerator=accelerator, devices=1, precision=precision or cfg.precision, check_val_every_n_epoch=1,
        log_every_n_steps=10, deterministic=False, enable_progress_bar=False,
        callbacks=[EarlyStopping(monitor="val_loss", mode="min", patience=cfg.early_stopping_patience), ckpt],
        logger=CSVLogger(save_dir=str(out), name="csv_logs", version=""),
    )
    t0 = time.time()
    trainer.fit(model,
                train_dataloaders=make_loader(train, Batch, cfg.batch_size, True, seed, num_workers),
                val_dataloaders=make_loader(val, Batch, cfg.batch_size, False, seed, num_workers))
    train_s = time.time() - t0

    state = torch.load(ckpt.best_model_path, map_location="cpu", weights_only=False)["state_dict"]
    model.load_state_dict(state)
    model.to("cuda" if torch.cuda.is_available() and accelerator != "cpu" else "cpu")

    val_pred = predict(model, val, Batch)
    val_X = np.asarray(val.X, dtype=np.float32)
    test_pred = predict(model, test, Batch)
    to_frame(test_pred, test.keys, genes).to_parquet(out / "eval" / "logfc_predictions.pq")
    to_frame(val_pred, val.keys, genes).to_parquet(out / "val_predictions.pq")
    run_cfg = OmegaConf.load(cache / "config.yaml")
    write_test_metadata(out / "eval", sorted(test.keys["cell_line"].unique().tolist()),
                        run_cfg.data.get("depmap_model_csv_path", None))

    metrics = {
        "config": cfg.to_dict(), "seed": seed, "perturbench_commit": PERTURBENCH_COMMIT,
        "perturbench_url": PERTURBENCH_URL, "cache": str(cache),
        "best_epoch_ckpt": os.path.basename(ckpt.best_model_path), "best_val_loss_upstream": float(ckpt.best_model_score),
        "epochs_run": int(trainer.current_epoch), "train_seconds": round(train_s, 1),
        "val_mse": val_mse(val_pred, val_X), "val_mean_row_pearson": mean_row_pearson(val_pred, val_X),
        "frac_negative_test_pred": float((test_pred < 0).mean()),
        "n_params": int(sum(p.numel() for p in model.parameters())),
    }
    with open(out / "la_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    log.info(json.dumps(metrics, indent=1))
    return metrics


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--cache", required=True)
    ap.add_argument("--config", required=True, help="grid point (crest.baselines.latent_additive.configs)")
    ap.add_argument("--seed", type=int, default=85)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-epochs", type=int, default=None, help="override (smoke tests only)")
    ap.add_argument("--num-workers", type=int, default=4)
    x = ap.parse_args()
    run(x.cache, x.config, x.seed, x.out, max_epochs=x.max_epochs, num_workers=x.num_workers)


if __name__ == "__main__":
    main()
