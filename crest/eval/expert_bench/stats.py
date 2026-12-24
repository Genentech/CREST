"""Statistics for the ExPert Fig. 2a benchmark (one implementation for the scorer, summaries and writeups).

The unit of every test is the FOLD: a fold's value is the mean over its matched views (``per_fold.csv`` written by
the ``fig2a`` stage), so n = number of folds.

* :func:`holm` -- Holm step-down adjustment.
* :func:`fold_mean_sd` -- mean +- SD (ddof = 1) over folds per method (the reported table values).
* :func:`paired_test` / :func:`compare_all` -- paired one-sided Wilcoxon signed-rank test over folds per metric, Holm
  across the tested metrics of one comparison (default R10, MRR, F1, AUROC). Default hypotheses: CREST better than
  each baseline; ExPert better than CREST (the direction of its mean advantage). A comparison whose fold differences
  are all zero gets p = 1.
* :func:`wilcoxon_tables` -- ExPert's own headline test, mirrored (two-sided Wilcoxon of the reference vs the per-fold
  next-best method, over all methods and over published methods only), plus one-sided reference > each method;
  written by ``fig2a`` as ``wilcoxon.csv``.
"""
from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

TEST_METRICS = ("R10", "MRR", "F1", "AUROC")
HEADLINE = ("F1", "R10", "MRR")          # ExPert's Fig. 2a headline metrics


def holm(ps: Sequence[float]) -> np.ndarray:
    """Holm-adjusted p-values (monotone step-down, capped at 1), in the input order."""
    ps = np.asarray(ps, float)
    order = np.argsort(ps, kind="stable")
    m = len(ps)
    adj = np.empty(m)
    run = 0.0
    for r, i in enumerate(order):
        run = max(run, min(1.0, (m - r) * ps[i]))
        adj[i] = run
    return adj


def fold_mean_sd(per_fold: pd.DataFrame, regime: str, metrics: Sequence[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Mean and SD (ddof = 1) over folds per method; rows = methods, columns = ``metrics``."""
    g = per_fold[per_fold["regime"] == regime].groupby("method")[list(metrics)]
    return g.mean(), g.std(ddof=1)


def default_alternative(ref: str, other: str, better: str = "ExPert") -> str:
    """H1 for ``ref`` vs ``other``: ``ref`` greater, except vs ``better`` (ExPert), where ``ref`` is less."""
    return "less" if other == better else "greater"


def paired_test(per_fold: pd.DataFrame, regime: str, ref: str, other: str,
                metrics: Sequence[str] = TEST_METRICS, alternative: str | None = None) -> dict:
    """Paired Wilcoxon signed-rank test of ``ref`` vs ``other`` over their common folds, per metric; Holm over metrics.

    ``alternative`` is from ``ref``'s side ('greater' = ``ref`` better); default :func:`default_alternative`.
    Returns folds, per-metric differences (``ref - other``, Series indexed by fold), raw and Holm p, folds won / lost.
    """
    alt = alternative or default_alternative(ref, other)
    x = per_fold[per_fold["regime"] == regime]
    a = x[x["method"] == ref].set_index("fold")
    b = x[x["method"] == other].set_index("fold")
    folds = a.index.intersection(b.index)
    diffs = [a.loc[folds, m] - b.loc[folds, m] for m in metrics]
    raw = [wilcoxon(a.loc[folds, m], b.loc[folds, m], alternative=alt).pvalue if (d != 0).any() else 1.0
           for m, d in zip(metrics, diffs)]
    return dict(ref=ref, other=other, regime=regime, alternative=alt, metrics=list(metrics), folds=list(folds),
                n=len(folds), diffs=diffs, p_raw=np.asarray(raw, float), p_holm=holm(raw),
                won=[int((d > 0).sum()) for d in diffs], lost=[int((d < 0).sum()) for d in diffs])


def compare_all(per_fold: pd.DataFrame, regime: str, ref: str = "CREST", metrics: Sequence[str] = TEST_METRICS,
                alternative: str | None = None) -> pd.DataFrame:
    """Long table of :func:`paired_test` of ``ref`` vs every other method: one row per (method, metric)."""
    rows = []
    for other in sorted(set(per_fold.loc[per_fold["regime"] == regime, "method"]) - {ref}):
        r = paired_test(per_fold, regime, ref, other, metrics, alternative)
        for j, m in enumerate(r["metrics"]):
            d = r["diffs"][j]
            rows.append(dict(ref=ref, method=other, regime=regime, metric=m, alternative=r["alternative"], n_folds=r["n"],
                             diff_mean=d.mean(), diff_sd=d.std(ddof=1), won=r["won"][j], lost=r["lost"][j],
                             p=r["p_raw"][j], p_holm=r["p_holm"][j]))
    return pd.DataFrame(rows)


def wilcoxon_tables(t: pd.DataFrame, ref: str, metrics: Sequence[str] = HEADLINE) -> pd.DataFrame:
    """Across folds (n = folds), per regime and headline metric, from matched per-view rows ``t``.

    paper: two-sided Wilcoxon of ``ref`` vs the per-fold next-best method (all methods / published only), each fold =
    mean over that fold's matched views (ExPert's headline test). extra: one-sided (``ref`` > other) vs each method.
    """
    f = t.groupby(["regime", "fold", "method"])[list(metrics)].mean().reset_index()
    out = []
    for reg in sorted(f["regime"].unique()):
        for met in metrics:
            p = f[f["regime"] == reg].pivot(index="fold", columns="method", values=met).dropna(subset=[ref])
            others = [c for c in p.columns if c != ref]
            for pool, cand in (("paper_next_best_all", others),
                               ("paper_next_best_published", [c for c in others if not c.startswith("baseline")])):
                nb = p[cand].max(axis=1)
                ok = nb.notna()
                pv = wilcoxon(p.loc[ok, ref], nb[ok]).pvalue if ok.sum() >= 5 else np.nan
                ratio = p.loc[ok, ref] / nb[ok]
                out.append(dict(test="two_sided_vs_per_fold_next_best", comparator=pool, regime=reg, metric=met,
                                n_folds=int(ok.sum()), median_ratio=ratio.median(), folds_won=int((ratio > 1).sum()),
                                p=pv))
            for c in others:
                d = p[[ref, c]].dropna()
                pv = np.nan
                if len(d) >= 5 and (d[ref] - d[c]).abs().sum() > 0:
                    pv = wilcoxon(d[ref], d[c], alternative="greater").pvalue
                out.append(dict(test="one_sided_greater", comparator=c, regime=reg, metric=met, n_folds=len(d),
                                median_ratio=(d[ref] / d[c]).median(), folds_won=int((d[ref] > d[c]).sum()), p=pv))
    return pd.DataFrame(out)
