"""CREST on the ExPert Fig. 2a benchmark (single-cell inverse perturbation retrieval: 1,157 classes, 12 folds).

Every stage is ``python -m crest.eval.expert_bench.<module> --config CFG [--set key=value ...]``; all paths come from
:class:`~crest.eval.expert_bench.config.Bench` (``crest/configs/expert_bench/expert_fig2a.yaml``, roots from the
``EXPERT_BENCH_{RAW,WORK,TABLES,FIG2}`` environment variables). Stages in pipeline order:

fetch      [--dataset NAME ...] [--md5] [--offline]   download each dataset from its original publisher into roots.raw
units      [--only classes|units]                     stages ``classes`` (classes_1157.txt) and ``units`` (released
                                                      query groups, units_fig2a.csv) from ExPert's benchmark tables
aggregate  --dataset NAME                             ExPert-data QC + per-class sums of one dataset (aggregates/)
testset    --dataset NAME                             query cells of every released group of one dataset (testset/)
fold       --fold F [--draw D]                        fold build: training profiles with the fold's query cells
                                                      subtracted, validation cells, control-PCA contexts (folds/)
train      --fold F [--seed S] [-- HYDRA_OVERRIDES]   train CREST on a fold build, then score it (runs/)
score      --fold F [--run DIR]                       rank the 1,157 classes for every query group of a fold
fig2a      [--exclude-folds ...] [--subdir NAME]      gather CREST ranks of all folds and score them with the released
                                                      methods on matched views (scored/: fig2a_table, per_fold,
                                                      per_view, per_dataset, units, wilcoxon)
checks     [--what leakage,qcgate,trainstats,parity]  stage ``check``: artifact checks, PASS/FAIL lines, non-zero exit
                                                      on FAIL

Library modules:

config     the YAML loader and canonical work layout (:class:`Bench`, ``--config`` / ``--set`` arguments)
qc         ExPert-data label cleaning and cell QC used by ``aggregate`` (vendored code in ``_vendor/expert_data``)
collector  group ranking with ExPert-benchmarks' conventions (true rank with ties, seed-0 tie-break order, top-1 by
           ``argpartition``) and the released ``pbulk_groups`` schema
stats      Holm; paired one-sided Wilcoxon over folds per metric with Holm across metrics; fold mean +- SD;
           ExPert's headline test (two-sided Wilcoxon vs the per-fold next-best method)
_vendor    verbatim third-party code with MIT notices: ``expert_paper`` (ExPert paper Fig. 2 scorer) and
           ``expert_data`` (ExPert-data QC, streaming, download helpers)
"""
