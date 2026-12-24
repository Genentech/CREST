"""systema-eval: beyond-systematic-variation metrics for perturbation predictions."""

from systema_eval.config import SystemaEvalConfig
from systema_eval.evaluate import run_systema_evaluation
from systema_eval.headline import reference_baselines, score_headline
from systema_eval.results import SystemaEvalResult

__all__ = [
    "SystemaEvalConfig",
    "SystemaEvalResult",
    "run_systema_evaluation",
    "score_headline",
    "reference_baselines",
]
