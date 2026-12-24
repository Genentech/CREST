"""Result dataclass for systema-eval."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd


@dataclass
class SystemaEvalResult:
    """Container for systema metric outputs.

    Attributes:
        pearson_delta: DataFrame indexed by perturbation with columns
            ``corr_all``, ``corr_top_k_de``, ``mse_all``, ``mse_top_k_de``,
            ``jaccard_top_k``.
        summary: aggregate scalars across perturbations.

    The upstream class also held centroid-accuracy and phenotype-ROC outputs and a ``load``
    classmethod. crest never enabled those metrics -- so ``save`` never wrote their files --
    and never called ``load``; all three were removed (see ``evaluation/README.md``).
    """

    pearson_delta: pd.DataFrame = field(default_factory=pd.DataFrame)
    summary: dict = field(default_factory=dict)

    def save(self, output_dir: str | Path) -> None:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        if not self.pearson_delta.empty:
            self.pearson_delta.to_parquet(output_dir / "pearson_delta.pq")

        with open(output_dir / "summary.json", "w") as f:
            json.dump(
                {k: float(v) if hasattr(v, "item") else v for k, v in self.summary.items()},
                f,
                indent=2,
            )
