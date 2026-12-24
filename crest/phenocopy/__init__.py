"""Gene KO-compound matching (Table 2c, Appendix "Gene KO--Compound Matching", phenocopy panel of Figure 3).

Protocol. A query is the measured L1000 consensus signature ``s_KO`` of the knockout of gene g in a held-out line c,
for g expressed in c (CCLE log2(TPM+1) >= 1) and a dependency of c (DepMap CRISPR gene effect <= -0.5). It is
ranked against 1,000 compounds measured in c: one positive annotated to g (CMap / Drug Repurposing Hub ``target``
column) with at most three targets, and 999 negatives drawn without replacement from c's annotated compounds not
annotated to g (seeded per (line, gene, compound) with seed 42, so every method sees the same pools). A decoy per
query (at most three targets, none g, one an expressed dependency of c) is ranked against the same negatives.
Scores are cosines; rank = 1 + #negatives scoring >= the candidate. Labels are ``<family>:<mode>``:

* ``CREST:resp2code`` (Table 2c row), ``PertOmni:resp2code``, ``MSE:resp2code``, ``WMSE:resp2code``:
  cos(W s_KO, z(cpd, c)) with the run's own W and condition codes.
* ``pcaknn:resp2pred``, ``LA:resp2pred``, ``ridge|rf|xgb|tabicl:resp2pred``: cos(s_KO, predicted compound response).
* measured setting: ``CREST:resp2resp`` = cos(W s_KO, W s_cpd); ``L1000:landmark`` = cos(s_KO, s_cpd) on the 978
  landmark genes.

Aggregation: queries -> anchor (split, line, gene) mean -> split mean (lines pooled) -> mean +- sd over splits
(:func:`summarize`); Table 2c reports ``hit100_mean`` / ``rr_mean`` of each label, chance =
:data:`CHANCE_HIT` / :data:`CHANCE_MRR`. Paired tests (Wilcoxon over anchors, Holm) are run on the anchor CSV.

Run (one job per split and method; all jobs of a split share ``--split-run``, the split's CREST run)::

    python -m crest.phenocopy score --split S1 --split-run RUN --family CREST --source RUN --out S1_CREST.parquet
    python -m crest.phenocopy collate --pairs 'pairs/*.parquet' --out phenocopy_anchors.csv

External inputs (CLI flags, defaults from the environment): ``$CREST_SHARED_DATA/lincs/compoundinfo_beta.txt``,
``$CREST_SHARED_DATA/depmap/CRISPRGeneEffect.csv`` and
``$CREST_CCLE_ROOT/OmicsExpressionProteinCodingGenesTPMLogp1BatchCorrected.csv`` (DepMap 24Q4).

Query-level parquet (``score``), one row per query and label:
    split, cell_line (ACH id), gene (KO anchor), compound (positive), decoy (compound or None), label,
    rank (int, 1..1000), rank_decoy (float, NaN without decoy).

Per-unit CSV (``collate``; unit = anchor), one row per (split, cell_line, gene, label):
    split, cell_line, gene, label, n_queries,
    hit100 (mean over the anchor's queries of rank <= 100), rr (mean 1/rank),
    hit100_decoy, rr_decoy (same for the decoy ranks).
For the scaling figure, ``split`` carries the training-size point (e.g. ``f28_s3``) and :func:`split_means` gives
the per-run values.
"""
from .core import CHANCE_HIT, CHANCE_MRR
from .score import FAMILIES, Resources, anchor_table, score, split_means, summarize

__all__ = ["CHANCE_HIT", "CHANCE_MRR", "FAMILIES", "Resources", "anchor_table", "score", "split_means", "summarize"]
