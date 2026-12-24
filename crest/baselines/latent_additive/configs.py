"""The hyper-parameter grid: PerturBench's own published Latent Additive configs, read from its yaml files.

No configuration is invented here. Each grid point is one file shipped in the pinned PerturBench
checkout (``upstream.PERTURBENCH_COMMIT``): the model default ``configs/model/latent_additive.yaml`` and
the ``neurips2025`` best-params experiment configs for four datasets. Their model hyper-parameters, epoch
limits and loader batch size are taken as shipped.

Three settings are forced, identically for every grid point, because the task requires them:

* ``inject_covariates_encoder/decoder = False`` -- upstream's covariates are one-hot cell types; a
  held-out cell line has no column. Cellular context enters through the control input instead
  (CREST's CCLE PCA context via upstream's ``control_embeddings`` path).
* ``softplus_output = False`` -- LINCS level-5 z-scores are signed; a softplus would make
  down-regulation unrepresentable.
* ``decoder_distribution = IsotropicGaussian`` (the upstream default; count likelihoods do not apply).

``use_legacy_mse`` is kept as shipped (``True`` only for op3): it rescales the loss (mean instead of sum
over genes) and so changes the effective learning rate, which is part of that published config. Because
it makes ``val_loss`` scales incomparable across grid points, selection uses
:func:`crest.baselines.latent_additive.train.val_mse` (sum over genes, mean over rows) for every point.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import yaml

from .upstream import upstream_configs_dir

MODEL_KEYS = ("n_layers", "encoder_width", "latent_dim", "lr", "wd", "dropout", "use_legacy_mse")

#: grid name -> (experiment yaml relative to configs/, or None for the model default; data yaml for the
#: loader batch size, or None)
GRID_SOURCES: dict[str, tuple[str | None, str | None]] = {
    "default": (None, None),
    "sciplex3": ("experiment/neurips2025/sciplex3/latent_best_params_sciplex3.yaml", "data/sciplex3.yaml"),
    "mcfaline23": ("experiment/neurips2025/mcfaline23/latent_additive_best_params_mcfaline23_full.yaml",
                   "data/mcfaline23.yaml"),
    "op3": ("experiment/neurips2025/op3/latent_best_params_op3.yaml", "data/op3.yaml"),
    "frangieh21": ("experiment/neurips2025/frangieh21/latent_best_params_frangieh21.yaml",
                   "data/frangieh21.yaml"),
}

#: Used where a source names no loader batch size (the model default): upstream's most common value.
DEFAULT_BATCH_SIZE = 8000
#: Upstream's trainer default is max_epochs=10 (a placeholder every neurips2025 config overrides);
#: the model-default grid point uses the neurips2025 setting instead.
DEFAULT_MIN_EPOCHS, DEFAULT_MAX_EPOCHS = 5, 500


@dataclass(frozen=True)
class LAConfig:
    name: str
    source: str
    n_layers: int
    encoder_width: int
    latent_dim: int
    lr: float
    wd: float
    dropout: float | None
    use_legacy_mse: bool
    batch_size: int
    min_epochs: int
    max_epochs: int
    early_stopping_patience: int
    precision: str

    def model_kwargs(self) -> dict:
        return {
            "n_layers": self.n_layers, "encoder_width": self.encoder_width, "latent_dim": self.latent_dim,
            "lr": self.lr, "wd": self.wd, "dropout": self.dropout, "use_legacy_mse": self.use_legacy_mse,
            "decoder_distribution": "IsotropicGaussian", "softplus_output": False,
            "inject_covariates_encoder": False, "inject_covariates_decoder": False,
        }

    def to_dict(self) -> dict:
        return asdict(self)


def _load(path):
    with open(path) as f:
        return yaml.safe_load(f) or {}


def load_config(name: str) -> LAConfig:
    if name not in GRID_SOURCES:
        raise KeyError(f"unknown grid point {name!r}; choose from {sorted(GRID_SOURCES)}")
    root = upstream_configs_dir()
    model = _load(root / "model" / "latent_additive.yaml")
    trainer = {"min_epochs": DEFAULT_MIN_EPOCHS, "max_epochs": DEFAULT_MAX_EPOCHS}
    batch_size = DEFAULT_BATCH_SIZE
    exp_rel, data_rel = GRID_SOURCES[name]
    source = "configs/model/latent_additive.yaml"
    if exp_rel is not None:
        exp = _load(root / exp_rel)
        model.update(exp.get("model", {}) or {})
        trainer.update(exp.get("trainer", {}) or {})
        source = f"configs/{exp_rel}"
        if data_rel is not None:
            batch_size = int(_load(root / data_rel).get("loader", {}).get("batch_size", batch_size))
        batch_size = int((exp.get("data", {}) or {}).get("loader", {}).get("batch_size", batch_size))
    es = _load(root / "callbacks" / "early_stopping.yaml")["early_stopping"]
    tr = _load(root / "trainer" / "default.yaml")
    precision = {16: "16-mixed", "16": "16-mixed"}.get(tr.get("precision", 32), str(tr.get("precision")))
    return LAConfig(
        name=name, source=source,
        n_layers=int(model["n_layers"]), encoder_width=int(model["encoder_width"]),
        latent_dim=int(model["latent_dim"]), lr=float(model["lr"]), wd=float(model["wd"]),
        dropout=None if model.get("dropout") is None else float(model["dropout"]),
        use_legacy_mse=bool(model.get("use_legacy_mse", False)),
        batch_size=batch_size, min_epochs=int(trainer["min_epochs"]), max_epochs=int(trainer["max_epochs"]),
        early_stopping_patience=int(es["patience"]), precision=precision,
    )


def grid() -> list[LAConfig]:
    return [load_config(n) for n in GRID_SOURCES]
