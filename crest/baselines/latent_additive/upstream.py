"""Import PerturBench's own ``LatentAdditive`` from a pinned upstream checkout -- no vendored copy.

PerturBench (BSD-3-Clause, Copyright Altos Labs; Wu et al., NeurIPS 2025 Datasets & Benchmarks) is not
installed into the environment (its pins conflict with ours); its ``src/`` tree is put on ``sys.path``
instead. The model class, its MLPs, decoder, loss, ``training_step`` / ``validation_step`` /
``configure_optimizers`` and ``predict`` therefore run exactly as released at :data:`PERTURBENCH_COMMIT`.

The checkout is ``$PERTURBENCH_SRC`` (the repository root, containing ``src/perturbench``). Its git HEAD
must equal :data:`PERTURBENCH_COMMIT`; a different commit raises rather than silently training another
model. Importing upstream needs ``lightning``, ``geomloss`` and ``adjustText`` in the environment.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

#: The PerturBench commit every reported Latent Additive number was trained with.
PERTURBENCH_COMMIT = "c84038bc1ea409aa54f3832cfa6f34f5059adf0c"
PERTURBENCH_URL = "https://github.com/altoslabs/perturbench"
ENV_VAR = "PERTURBENCH_SRC"


def checkout_root() -> Path:
    root = os.environ.get(ENV_VAR)
    if not root:
        raise RuntimeError(
            f"${ENV_VAR} is not set: point it at a clone of {PERTURBENCH_URL} checked out at "
            f"{PERTURBENCH_COMMIT[:7]} (the directory that contains src/perturbench)")
    return Path(root).resolve()


def _git_head(root: Path) -> str:
    """HEAD commit of ``root`` read from .git directly (no subprocess)."""
    git = root / ".git"
    if git.is_file():  # worktree / submodule: "gitdir: <path>"
        git = (root / git.read_text().split(":", 1)[1].strip()).resolve()
    head = (git / "HEAD").read_text().strip()
    if not head.startswith("ref:"):
        return head
    ref = head.split(" ", 1)[1]
    loose = git / ref
    if loose.is_file():
        return loose.read_text().strip()
    packed = git / "packed-refs"
    if packed.is_file():
        for line in packed.read_text().splitlines():
            if line.endswith(" " + ref):
                return line.split(" ", 1)[0]
    raise RuntimeError(f"cannot resolve {ref} in {git}")


def verify_checkout(root: Path | None = None) -> Path:
    """Return the checkout root after asserting its HEAD is the pinned commit."""
    root = root or checkout_root()
    if not (root / "src" / "perturbench").is_dir():
        raise RuntimeError(f"{root} has no src/perturbench; ${ENV_VAR} must be the repository root")
    head = _git_head(root)
    if head != PERTURBENCH_COMMIT:
        raise RuntimeError(
            f"PerturBench checkout {root} is at {head[:12]}, expected {PERTURBENCH_COMMIT[:12]}. "
            "Results are only comparable when trained with the pinned commit.")
    return root


def import_upstream():
    """``(LatentAdditive, Batch, MLP, DeepIsotropicGaussian)`` from the verified checkout."""
    root = verify_checkout()
    src = str(root / "src")
    if src not in sys.path:
        sys.path.insert(0, src)
    from perturbench.data.types import Batch
    from perturbench.modelcore.models.latent_additive import LatentAdditive
    from perturbench.modelcore.nn.decoders import DeepIsotropicGaussian
    from perturbench.modelcore.nn.mlp import MLP
    return LatentAdditive, Batch, MLP, DeepIsotropicGaussian


def upstream_configs_dir() -> Path:
    """``src/perturbench/configs`` of the verified checkout (the grid reads its yaml files)."""
    return verify_checkout() / "src" / "perturbench" / "configs"
