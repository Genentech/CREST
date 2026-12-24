"""Refuse to score with a ``systema_eval`` / ``perturbench_eval`` that is not crest's own copy.

crest vendors both scorers under ``evaluation/`` (see ``evaluation/README.md``). Any environment
that ALSO has an upstream copy installed has a second, different copy of each under
the same import name -- and which one wins depends on how the two were put on the path, not on
anything crest controls:

- ``source activate.sh`` puts ``evaluation/`` on ``PYTHONPATH``, which precedes everything: crest's
  copy wins.
- ``pip install -e .`` maps them through setuptools' editable finder, which runs AFTER the normal
  path search: a path-installed upstream copy wins, silently. Measured, not hypothetical -- on the
  authors' cluster an editable install resolved ``systema_eval`` to an upstream checkout.

Nothing downstream would notice: the upstream copy has the same entry points and produces numbers
of the same shape. So this checks where the modules resolve, using ``find_spec`` (which locates
without executing), and raises before any scoring code runs. Called from ``crest/eval/__init__.py``, the package every importer of
the vendored scorers lives in.
"""
from __future__ import annotations

import importlib.util
from pathlib import Path

#: evaluation/ in this checkout: _vendored.py -> crest/eval -> crest -> repository root.
VENDORED_ROOT = Path(__file__).resolve().parents[2] / "evaluation"

VENDORED = ("systema_eval", "perturbench_eval")


def check_vendored_scorers() -> None:
    """Raise ImportError if a vendored scorer resolves anywhere but ``evaluation/``.

    A scorer that does not resolve at all is left alone: the import that needs it will fail on its
    own, with a clearer message than this one.
    """
    wrong = {}
    for name in VENDORED:
        spec = importlib.util.find_spec(name)
        if spec is None or spec.origin is None:
            continue
        origin = Path(spec.origin).resolve()
        if VENDORED_ROOT not in origin.parents:
            wrong[name] = str(origin)
    if wrong:
        found = "\n".join(f"  {n} -> {p}" for n, p in wrong.items())
        raise ImportError(
            "crest's vendored scorers are shadowed by another installed copy:\n"
            f"{found}\n"
            f"crest's numbers are defined by the copies under {VENDORED_ROOT}. Either "
            "`source activate.sh` (its PYTHONPATH takes precedence), or uninstall the other copy "
            "(`pip uninstall systema-eval perturbench-eval`). See evaluation/README.md."
        )
