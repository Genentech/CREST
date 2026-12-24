"""Statistics used in the CREST manuscript.

Exactly the variants the manuscript reports, nothing more:

* :func:`wilcoxon_paired` -- two-sided Wilcoxon signed-rank test of a paired comparison over units
  (Appendix "Splits and evaluation protocol": the 15 split x held-out line units; also the 5 splits).
* :func:`holm` -- Holm step-down correction within one family of comparisons.
* :func:`paired_t` -- paired t-test over splits (MoA coherence, Appendix "MoA coherence").
* :func:`mcnemar_exact` -- exact McNemar test (two-sided binomial on discordant pairs; MoA coherence,
  pooled over split x class units).
* :func:`mean_sd` / :func:`fmt_mean_sd` -- mean and sample SD (ddof = 1) over replicate units, and their
  LaTeX rendering ``$0.582_{\\pm0.035}$`` used by every manuscript table.
"""
from __future__ import annotations

import math
from typing import Sequence

import numpy as np
from scipy.stats import PermutationMethod, binomtest, ttest_rel, wilcoxon


def wilcoxon_method(d: np.ndarray):
    """The p-value method of :func:`wilcoxon_paired` for the differences ``d``, fixed here rather than left to
    ``scipy.stats.wilcoxon(method="auto")`` (whose rule it spells out, as of SciPy 1.17):

    * no zero and no tied ``|d|``: ``"exact"`` (the exact null distribution of the signed-rank statistic);
    * otherwise, ``len(d) <= 13``: an exhaustive sign-flip permutation test (``PermutationMethod()``; 2**n <= 9999
      resamples, so deterministic);
    * otherwise: ``"asymptotic"`` (normal approximation with tie correction, no continuity correction).
    """
    nz = np.abs(d[d != 0])
    if len(nz) == len(d) and len(np.unique(nz)) == len(nz):
        return "exact"
    return PermutationMethod() if len(d) <= 13 else "asymptotic"


def wilcoxon_paired(ref: Sequence[float], other: Sequence[float], *, higher_is_better: bool = True,
                    alternative: str = "two-sided") -> dict:
    """Wilcoxon signed-rank test of ``ref`` vs ``other`` on paired units.

    ``alternative``: ``"two-sided"`` (default), ``"greater"`` (H1: ``ref`` better) or ``"less"`` (H1: ``ref`` worse).

    Differences are oriented so that a positive value means ``ref`` is better. Zero differences are dropped
    (``zero_method="wilcox"``), no continuity correction; the p-value method is :func:`wilcoxon_method`. If every
    difference is zero the test is undefined and ``p = 1``.

    Returns:
        ``{"n", "wins", "median_diff", "statistic", "p"}``; ``wins`` = units where ``ref`` is better,
        ``median_diff`` = median of ``ref - other`` (raw orientation).
    """
    a, b = np.asarray(ref, float), np.asarray(other, float)
    if a.shape != b.shape:
        raise ValueError(f"unpaired inputs: {a.shape} vs {b.shape}")
    sign = 1.0 if higher_is_better else -1.0
    d = sign * (a - b)
    if (d != 0).any():
        res = wilcoxon(d, zero_method="wilcox", correction=False, alternative=alternative,
                       method=wilcoxon_method(d))
        stat, p = float(res.statistic), float(res.pvalue)
    else:
        stat, p = float("nan"), 1.0
    return {"n": int(len(d)), "wins": int((d > 0).sum()), "median_diff": float(np.median(d) * sign),
            "statistic": stat, "p": p}


def holm(p: Sequence[float]) -> np.ndarray:
    """Holm-adjusted p-values (step-down, monotone, capped at 1), in the input order."""
    p = np.asarray(p, float)
    order = np.argsort(p, kind="stable")
    m, running, out = len(p), 0.0, np.empty(len(p))
    for i, j in enumerate(order):
        running = max(running, min(1.0, (m - i) * p[j]))
        out[j] = running
    return out


def paired_t(a: Sequence[float], b: Sequence[float]) -> dict:
    """Two-sided paired t-test of ``a`` vs ``b``: ``{"n", "mean_diff", "sd_diff", "statistic", "p"}``."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    res = ttest_rel(a, b)
    d = a - b
    return {"n": int(len(d)), "mean_diff": float(d.mean()), "sd_diff": float(d.std(ddof=1)),
            "statistic": float(res.statistic), "p": float(res.pvalue)}


def mcnemar_exact(x: Sequence[bool], y: Sequence[bool]) -> dict:
    """Exact two-sided McNemar test on paired binary outcomes.

    Returns ``{"x_only", "y_only", "p"}``: discordant counts and the two-sided binomial p-value of
    ``max(x_only, y_only)`` successes in ``x_only + y_only`` trials at 0.5 (``p = 1`` with no discordant pair).
    """
    x, y = np.asarray(x, bool), np.asarray(y, bool)
    b, c = int((x & ~y).sum()), int((~x & y).sum())
    return {"x_only": b, "y_only": c, "p": float(binomtest(max(b, c), b + c, 0.5).pvalue) if b + c else 1.0}


def mcnemar_counts(x_only: int, y_only: int) -> float:
    """Exact McNemar p-value from discordant counts (e.g. summed over splits)."""
    n = int(x_only) + int(y_only)
    return float(binomtest(max(int(x_only), int(y_only)), n, 0.5).pvalue) if n else 1.0


def mean_sd(values: Sequence[float]) -> tuple[float, float]:
    """Mean and sample SD (ddof = 1) over replicate units; SD is NaN for a single value."""
    v = np.asarray(values, float)
    return float(v.mean()), (float(v.std(ddof=1)) if len(v) > 1 else float("nan"))


def fmt_mean_sd(mean: float | None, sd: float | None = None, *, bold: bool = False, digits: int = 3) -> str:
    """LaTeX cell ``$m_{\\pm s}$`` (``$\\mathbf{m}_{\\pm s}$`` if ``bold``); ``--`` for a missing mean."""
    if mean is None or (isinstance(mean, float) and math.isnan(mean)):
        return "--"
    m = f"{mean:.{digits}f}"
    if bold:
        m = rf"\mathbf{{{m}}}"
    s = "" if sd is None or (isinstance(sd, float) and math.isnan(sd)) else rf"_{{\pm{sd:.{digits}f}}}"
    return f"${m}{s}$"
