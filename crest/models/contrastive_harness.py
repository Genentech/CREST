"""PyTorch Lightning harness for contrastive (z, z_lfc) co-embedding training."""

from __future__ import annotations

import os

import numpy as np
import pandas as pd
import pytorch_lightning as pl
import torch
import torch.nn.functional as F
from omegaconf import DictConfig

from ._atomic_export import atomic_json_dump, atomic_np_save, atomic_to_parquet
from ..metrics.contrastive_metrics import fixed_set_retrieval_at_k
from ..metrics.evaluator import evaluate_logfc
from ..metrics.val_pearson_delta import macro_pearson_delta
from ..losses.contrastive import InfoNCELoss
from .logfc_projector import OrthogonalLogFCProjector

#: k of val/logfc_pearson_top_k (top-|logFC| genes per perturbation).
TOPK_DE_GENES = 20


def _weighted_mse_nan(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """MSE over the non-NaN targets (unweighted)."""
    mask = ~torch.isnan(target)
    if mask.sum() == 0:
        return pred.new_zeros(())
    return F.mse_loss(pred[mask], target[mask])


def _signal_diluted_wmse(pred: torch.Tensor, target: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """Per-example weighted MSE, NaN-masked (signal-dilution weighting; Needles-in-the-Haystack).

    pred/target: [B, D]; w: [B, D] non-negative per-target weights (renormalized to sum 1 per row here,
    so the result is a per-example weighted AVERAGE of squared errors -> same numeric range as plain MSE).
    NaN targets get zero weight. Returns mean over the batch.
    """
    mask = ~torch.isnan(target)
    t = torch.nan_to_num(target, nan=0.0)
    w = w * mask                                        # drop NaN targets
    denom = w.sum(dim=1, keepdim=True).clamp_min(1e-8)
    per_ex = (w * (pred - t) ** 2).sum(dim=1, keepdim=True) / denom   # [B,1]
    return per_ex.mean()


class ContrastiveHarness(pl.LightningModule):
    """Trains (z, z_lfc) co-embedding via contrastive loss.

    z = model(...)["embedding"]   shape [B, r]   (CRESTModel, or the PertOmni-style encoder)
    z_lfc = OrthogonalLogFCProjector.encode(logfc)   shape [B, r]

    r = cfg.train.code_dim (== cfg.model.pathway_out_dim): 128 in every shipped run.

    NaN handling: NaNs in batch["logfc"] are zero-filled inside _forward
    (immediately before projector.encode). The original NaN-bearing tensor
    is retained for evaluation, where evaluate_logfc applies its own
    gene-level masking.
    """

    def __init__(
        self,
        model: torch.nn.Module,
        projector: OrthogonalLogFCProjector,
        loss: InfoNCELoss,
        cfg: DictConfig,
        output_gene_names: list[str] | None = None,
    ):
        super().__init__()
        self.model = model
        self.projector = projector
        self.loss_fn = loss
        self.cfg = cfg
        self.output_gene_names = output_gene_names or []

        # The objective: lambda_con * InfoNCE + lambda_pred * regression. The final model uses
        # con=1/pred=0; the mse and wmse baselines con=0/pred=1.
        c = cfg.train.contrastive
        self.lambda_con = float(c.lambda_con)
        self.lambda_pred = float(c.lambda_pred)
        # Regression term (lambda_pred > 0): NaN-masked MSE(W^T z, ell) in logFC space. With
        # pred_weighted, a per-perturbation, per-gene DEG weight (Needles-in-the-Haystack) replaces
        # the uniform weight; train.py fills self.pred_weights {perturbation -> [G] weights}.
        self.pred_weighted = bool(c.get("pred_weighted", False))
        self.pred_weights: dict | None = None

        self.save_hyperparameters(ignore=["model", "projector", "loss"])

    # ------------------------------------------------------------------
    # Forward / loss
    # ------------------------------------------------------------------

    @staticmethod
    def _unpack(batch: dict) -> list[dict]:
        """Split a CombinedLoader batch into per-source sub-batches.

        Returns [batch[k] for present source keys], or [batch] for a single flat batch
        (single-source loaders are not wrapped in a CombinedLoader).
        """
        subs = [batch[k] for k in ("perturbseq", "compound") if k in batch]
        return subs or [batch]

    def _encode(self, sub: dict):
        """Encode one homogeneous sub-batch to (z, z_lfc). Routes compound vs gene."""
        if sub.get("compound_features") is not None:
            out = self.model(
                cell_line_context=sub["cell_line_context"],
                compound_features=sub["compound_features"],
            )
        else:
            out = self.model(sub["pert_indicator"], sub["cell_line_context"])
        z_lfc = self.projector.encode(torch.nan_to_num(sub["logfc"], nan=0.0))
        return out["embedding"], z_lfc

    def _forward(self, batch: dict) -> dict:
        """Pooled forward: encode each source sub-batch and concatenate into one batch.

        Returns unified tensors/lists so the contrastive loss sees cross-modal negatives and the
        downstream loss / diagnostics / export logic operates on the union unchanged.
        """
        subs = self._unpack(batch)
        zs, z_lfcs, logfcs, perts, cls, mods = [], [], [], [], [], []
        for sub in subs:
            z, z_lfc = self._encode(sub)
            zs.append(z); z_lfcs.append(z_lfc); logfcs.append(sub["logfc"])
            perts.extend(sub["perturbation"]); cls.extend(sub["cell_line"])
            mod = "compound" if sub.get("compound_features") is not None else "gene"
            mods.extend([mod] * len(sub["perturbation"]))
        return {
            "z": torch.cat(zs, dim=0),
            "z_lfc": torch.cat(z_lfcs, dim=0),
            "logfc": torch.cat(logfcs, dim=0),
            "perturbation": perts,
            "cell_line": cls,
            "modality": mods,
        }

    def _gather_pred_weights(self, perts, D: int, device) -> torch.Tensor:
        """Build the [B, D] per-example weight matrix from self.pred_weights (perturbation -> weight vec).
        Perturbations with no precomputed weight (or wrong length) fall back to uniform weights."""
        ones = torch.ones(D)
        rows = []
        for p in perts:
            w = self.pred_weights.get(str(p)) if self.pred_weights else None
            rows.append(w if (w is not None and w.numel() == D) else ones)
        return torch.stack(rows).to(device)

    def _step(self, batch: dict, split: str) -> tuple[torch.Tensor, dict]:
        fwd = self._forward(batch)
        z, z_lfc, logfc = fwd["z"], fwd["z_lfc"], fwd["logfc"]

        l_con = self.loss_fn(z, z_lfc)
        total = self.lambda_con * l_con
        components = {"contrastive_loss": l_con}

        # Raw (unweighted) magnitudes of both regression-term candidates, logged regardless of
        # which (if any) is active. `logfc` is the pooled one from _forward: with a multi-source
        # CombinedLoader, `batch` has no top-level "logfc" key.
        with torch.no_grad():
            components["pred_mag_logfc"] = _weighted_mse_nan(self.projector.decode(z), logfc)
            components["pred_mag_code"] = F.mse_loss(z, z_lfc)

        if self.lambda_pred > 0:
            pred, target = self.projector.decode(z), logfc       # predB: MSE(W^T z, ell), logFC space (G, NaN-masked)
            if self.pred_weighted and self.pred_weights is not None:
                w = self._gather_pred_weights(fwd["perturbation"], target.shape[1], target.device)
                l_pred = _signal_diluted_wmse(pred, target, w)
            else:
                l_pred = _weighted_mse_nan(pred, target)          # unweighted
            total = total + self.lambda_pred * l_pred
            components["pred_loss"] = l_pred

        components["total_loss"] = total

        for name, val in components.items():
            self.log(
                f"{split}/{name}",
                val,
                on_step=(split == "train"),
                on_epoch=True,
                prog_bar=(name == "total_loss"),
                sync_dist=True,
                add_dataloader_idx=False,
            )
        return total, {
            "z": z, "z_lfc": z_lfc, "components": components,
            "logfc": logfc, "perturbation": fwd["perturbation"], "cell_line": fwd["cell_line"],
            "modality": fwd["modality"],
        }

    def training_step(self, batch: dict, batch_idx: int) -> torch.Tensor:
        loss, _ = self._step(batch, "train")
        return loss

    # ------------------------------------------------------------------
    # Validation
    # ------------------------------------------------------------------

    def on_validation_epoch_start(self) -> None:
        self._val_alignment: list[float] = []
        self._val_norm_z: list[float] = []
        self._val_norm_z_lfc: list[float] = []
        # per-(pert,cell) embeddings accumulated across val batches for the epoch-end,
        # shared-1000-background retrieval@{1,5,10} monitor (see on_validation_epoch_end).
        self._val_z: dict[tuple[str, str], list[np.ndarray]] = {}
        self._val_z_lfc: dict[tuple[str, str], list[np.ndarray]] = {}
        # accumulators for evaluate_logfc
        self._val_logfc_pred: dict[tuple[str, str], list[np.ndarray]] = {}
        self._val_logfc_target: dict[tuple[str, str], list[np.ndarray]] = {}
        self._val_modality: dict[tuple[str, str], str] = {}

    def validation_step(self, batch: dict, batch_idx: int, dataloader_idx: int = 0) -> None:
        # Loss + per-step components are logged via _step.
        _, info = self._step(batch, "val")
        z, z_lfc = info["z"], info["z_lfc"]

        # Alignment: mean cosine similarity between (z, z_lfc) per row.
        zn = F.normalize(z, dim=-1)
        zlfn = F.normalize(z_lfc, dim=-1)
        self._val_alignment.append(float((zn * zlfn).sum(dim=-1).mean().detach().cpu()))
        self._val_norm_z.append(float(z.norm(dim=-1).mean().detach().cpu()))
        self._val_norm_z_lfc.append(float(z_lfc.norm(dim=-1).mean().detach().cpu()))

        # Accumulate per-(pert,cell) embeddings for the epoch-end retrieval@k monitor
        # (shared-1000-background, response-anchored), mirroring on_test_epoch accumulation.
        # Runs unconditionally: val/retrieval_top1 is the default checkpoint monitor
        # (train.early_stopping_monitor).
        z_np = z.detach().cpu().numpy()
        z_lfc_np = z_lfc.detach().cpu().numpy()
        for i, (pert, cl) in enumerate(zip(info["perturbation"], info["cell_line"])):
            key = (pert, cl)
            self._val_z.setdefault(key, []).append(z_np[i])
            self._val_z_lfc.setdefault(key, []).append(z_lfc_np[i])

        # logFC predictions for evaluate_logfc.
        ell_hat = self.projector.decode(z).detach().cpu().numpy()
        ell_raw = info["logfc"].detach().cpu().numpy()  # unified, may contain NaN
        for i, (pert, cl) in enumerate(zip(info["perturbation"], info["cell_line"])):
            key = (pert, cl)
            self._val_logfc_pred.setdefault(key, []).append(ell_hat[i])
            self._val_logfc_target.setdefault(key, []).append(ell_raw[i])
            self._val_modality[key] = info["modality"][i]

    def on_validation_epoch_end(self) -> None:
        if self._val_alignment:
            self.log("val/code_space_alignment", float(np.mean(self._val_alignment)))
        if self._val_norm_z:
            self.log("val/code_norm_z", float(np.mean(self._val_norm_z)))
        if self._val_norm_z_lfc:
            self.log("val/code_norm_z_lfc", float(np.mean(self._val_norm_z_lfc)))
        # Full-val, per-query-random 1000-background retrieval@k over the whole validation set.
        # Each query (response) draws its OWN fresh 999 negatives from all other val rows (global,
        # not within-cell-line), as crest.metrics.contrastive_metrics.fixed_set_retrieval_at_k
        # (min-rank ties). Response-anchored (query = z_lfc, candidates = z), matching the
        # eval-time `retrieval`. val/retrieval_top1 is the default checkpoint / early-stopping
        # monitor (train.early_stopping_monitor); the other k are logged alongside it.
        # Identity-anchored kept under *_id_anchored.
        if self._val_z:
            z_avg = {k: np.mean(np.stack(v), axis=0) for k, v in self._val_z.items()}
            zl_avg = {k: np.mean(np.stack(v), axis=0) for k, v in self._val_z_lfc.items()}
            idx = pd.MultiIndex.from_tuples(list(z_avg.keys()), names=["perturbation", "cell_line"])
            z_df = pd.DataFrame(np.stack(list(z_avg.values())), index=idx)
            zl_df = pd.DataFrame(np.stack(list(zl_avg.values())), index=idx)
            resp = fixed_set_retrieval_at_k(
                zl_df, z_df, ks=(1, 5, 10), neg_size=999, within_cell_line=False, seed=42
            )
            for k in (1, 5, 10):
                key = f"retrieval_top{k}_sampled"
                if key in resp:
                    self.log(f"val/retrieval_top{k}", resp[key])
            idc = fixed_set_retrieval_at_k(
                z_df, zl_df, ks=(1, 10), neg_size=999, within_cell_line=False, seed=42
            )
            for k in (1, 10):
                key = f"retrieval_top{k}_sampled"
                if key in idc:
                    self.log(f"val/retrieval_top{k}_id_anchored", idc[key])

        if self._val_logfc_pred:
            preds_by_pert: dict[str, list[np.ndarray]] = {}
            targets_by_pert: dict[str, list[np.ndarray]] = {}
            for (pert, _cl), vecs in self._val_logfc_pred.items():
                preds_by_pert.setdefault(pert, []).append(np.mean(np.stack(vecs), axis=0))
            for (pert, _cl), vecs in self._val_logfc_target.items():
                targets_by_pert.setdefault(pert, []).append(np.nanmean(np.stack(vecs), axis=0))
            preds_flat = {p: np.mean(np.stack(v), axis=0) for p, v in preds_by_pert.items()}
            targets_flat = {p: np.nanmean(np.stack(v), axis=0) for p, v in targets_by_pert.items()}

            metrics = evaluate_logfc(preds_flat, targets_flat, top_k=TOPK_DE_GENES)
            # Log only the magnitude-invariant metrics.
            for k in ("logfc_pearson_mean", "logfc_pearson_top_k"):
                if k in metrics and not np.isnan(metrics[k]):
                    self.log(f"val/{k}", metrics[k])
            # PearsonΔ (eval corr_all) on the per-(pert, cell line) decoded predictions, with the
            # reference = mean GT centroid within each (cell line, modality). Logged always; the
            # the retrained MSE / wMSE backbones select on it (train.early_stopping_monitor).
            pd_preds = {k: np.mean(np.stack(v), axis=0) for k, v in self._val_logfc_pred.items()}
            pd_targets = {
                k: np.nanmean(np.stack(v), axis=0) for k, v in self._val_logfc_target.items()
            }
            pd_groups = {k: (k[1], self._val_modality.get(k, "gene")) for k in pd_preds}
            r_delta = macro_pearson_delta(pd_preds, pd_targets, pd_groups)
            if not np.isnan(r_delta):
                self.log("val/logfc_pearson_delta", r_delta)
            # If lambda_pred > 0, also surface MSE and cross-pert pearson.
            if self.lambda_pred > 0:
                for k in ("logfc_mse", "logfc_pearson_cross_pert"):
                    if k in metrics and not np.isnan(metrics[k]):
                        self.log(f"val/{k}", metrics[k])

    # ------------------------------------------------------------------
    # Test (mirrors validation, exports predictions)
    # ------------------------------------------------------------------

    def on_test_epoch_start(self) -> None:
        self._test_logfc_pred: dict[tuple[str, str], list[np.ndarray]] = {}
        self._test_z: dict[tuple[str, str], list[np.ndarray]] = {}
        self._test_z_lfc: dict[tuple[str, str], list[np.ndarray]] = {}

    def test_step(self, batch: dict, batch_idx: int, dataloader_idx: int = 0) -> None:
        fwd = self._forward(batch)
        z, z_lfc = fwd["z"], fwd["z_lfc"]
        ell_hat = self.projector.decode(z).detach().cpu().numpy()
        z_np = z.detach().cpu().numpy()
        z_lfc_np = z_lfc.detach().cpu().numpy()
        for i, (pert, cl) in enumerate(zip(fwd["perturbation"], fwd["cell_line"])):
            key = (pert, cl)
            self._test_logfc_pred.setdefault(key, []).append(ell_hat[i])
            self._test_z.setdefault(key, []).append(z_np[i])
            self._test_z_lfc.setdefault(key, []).append(z_lfc_np[i])

    def on_test_epoch_end(self) -> None:
        if not self._test_logfc_pred:
            return
        eval_dir = os.path.join(self.cfg.train.checkpoint_dir, "eval")
        os.makedirs(eval_dir, exist_ok=True)

        # logFC predictions (W^T z): a (perturbation, cell_line) MultiIndex against the output
        # genes, the frame crest.eval.systema and crest.gsea read.
        avg = {k: np.mean(np.stack(v), axis=0) for k, v in self._test_logfc_pred.items()}
        index = pd.MultiIndex.from_tuples(list(avg.keys()), names=["perturbation", "cell_line"])
        df = pd.DataFrame(np.stack(list(avg.values())), index=index, columns=self.output_gene_names or None)
        atomic_to_parquet(df, os.path.join(eval_dir, "logfc_predictions.pq"))

        # Embedding parquets: z = (pert, ctx) fused code; z_lfc = W @ logfc.
        # Both are r-dim by design, r = cfg.train.code_dim == cfg.model.pathway_out_dim (128 in
        # all shipped runs).
        z_avg = {k: np.mean(np.stack(v), axis=0) for k, v in self._test_z.items()}
        z_lfc_avg = {k: np.mean(np.stack(v), axis=0) for k, v in self._test_z_lfc.items()}
        z_index = pd.MultiIndex.from_tuples(list(z_avg.keys()), names=["perturbation", "cell_line"])
        z_lfc_index = pd.MultiIndex.from_tuples(list(z_lfc_avg.keys()), names=["perturbation", "cell_line"])
        z_dim = next(iter(z_avg.values())).shape[0]
        z_lfc_dim = next(iter(z_lfc_avg.values())).shape[0]
        atomic_to_parquet(pd.DataFrame(
            np.stack(list(z_avg.values())), index=z_index,
            columns=[f"z_{i}" for i in range(z_dim)],
        ), os.path.join(eval_dir, "z_embeddings.pq"))
        atomic_to_parquet(pd.DataFrame(
            np.stack(list(z_lfc_avg.values())), index=z_lfc_index,
            columns=[f"z_lfc_{i}" for i in range(z_lfc_dim)],
        ), os.path.join(eval_dir, "z_lfc_embeddings.pq"))

        # Orthogonal basis W (rows are gene programs in logFC space). Saved once.
        W = self.projector.W.weight.detach().cpu().numpy()  # [r, G]
        atomic_np_save(os.path.join(eval_dir, "W.npy"), W)

        # Test metadata in the schema crest/eval/systema/evaluate.py reads.
        test_logfc_cls = sorted({cl for (_, cl) in self._test_logfc_pred})
        # DepMap CellLineName per test line: Model.csv if present, else the shipped cell_lines.csv
        from crest.data.cell_line_context import cell_line_names
        ach_to_name = cell_line_names("CellLineName", self.cfg.data.get("depmap_model_csv_path", None))
        cell_line_map = {cl: ach_to_name.get(cl, cl) for cl in test_logfc_cls} if ach_to_name else {}
        metadata = {
            "perturbseq_test_cell_lines": test_logfc_cls,
            "depmap_test_cell_lines": [],
            "cell_line_map": cell_line_map,
        }
        atomic_json_dump(metadata, os.path.join(eval_dir, "test_metadata.json"), indent=2)

    # ------------------------------------------------------------------
    # Optimizer
    # ------------------------------------------------------------------

    def configure_optimizers(self):
        t = self.cfg.train
        opt = torch.optim.Adam(self.parameters(), lr=t.lr, weight_decay=t.weight_decay)
        # LR plateau schedule on the early-stopping monitor; patience = train.lr_plateau_patience, or
        # early_stopping_patience // 3 when that is null (the default; the Perturb-seq recipe sets 5).
        patience = t.get("lr_plateau_patience", None)
        if patience is None:
            patience = max(1, t.early_stopping_patience // 3)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            opt,
            mode="min" if "loss" in t.early_stopping_monitor else "max",
            patience=patience,
            factor=t.get("lr_plateau_factor", 0.5),
        )
        return {
            "optimizer": opt,
            "lr_scheduler": {"scheduler": scheduler, "monitor": self.cfg.train.early_stopping_monitor},
        }
