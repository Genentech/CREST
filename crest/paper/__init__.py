"""Builders for every table and figure of the CREST manuscript, from run and evaluation outputs.

``python -m crest.paper --runs-root R --out DIR`` builds all of them; each module also runs on its
own (``python -m crest.paper.<module> --runs-root R --out DIR``). Shared pieces: :mod:`crest.paper.collate` (CV5
scorer outputs -> one long table), :mod:`crest.paper.common` (roots, LaTeX assembly, output),
:mod:`crest.paper.compare` (number-level diff against a reference ``tables/`` directory), :mod:`crest.stats`.

Output files are named after the manuscript object, ``<Number>_<description>.<ext>``
(:mod:`crest.paper.numbering`):

============ ================================================ =================================
manuscript   output (``<out>/...``; + ``.csv`` of the values) module
============ ================================================ =================================
Fig. 2       Fig2_moa_coherent_umap.tex (+ the notebook PNG)  :mod:`crest.paper.moa_umap`
Fig. 3       Fig3_scaling.{pdf,png,tex}                       :mod:`crest.paper.scaling`
Fig. S1      FigS1_cellline_ood_retrieval.{pdf,png,tex}       :mod:`crest.paper.cellline_ood`
Fig. S2      FigS2_cellline_ood_pearson.{pdf,png,tex}         :mod:`crest.paper.cellline_ood`
Fig. S3      FigS3_scaling_genesets.{pdf,png,tex}             :mod:`crest.paper.scaling`
Fig. 3, S3   Fig3_FigS3_scaling.csv, Fig3_FigS3_scaling_tests.csv  :mod:`crest.paper.scaling`
Fig. S1, S2  FigS1_FigS2_cellline_ood.csv                     :mod:`crest.paper.cellline_ood`
Table 1      Table1_retrieval.tex (+ Table1_retrieval_tests.csv)  :mod:`crest.paper.retrieval`
Table 2      Table2_interpretability.tex (interpretability + phenocopy)  :mod:`crest.paper.interpretability`
Table 3      Table3_systema_main.tex (+ _tests, _tests_one_sided)  :mod:`crest.paper.prediction`
Table 4      Table4_expert_fig2a.tex                          :mod:`crest.paper.expert_fig2a`
Table S3     TableS3_retrieval_appendix.tex                   :mod:`crest.paper.retrieval`
Table S4     TableS4_robustness.tex                           :mod:`crest.paper.robustness`
Table S5     TableS5_ood_compounds.tex                        :mod:`crest.paper.ood_compounds`
Table S6     TableS6_systema_landmark.tex                     :mod:`crest.paper.prediction`
Table S7     TableS7_systema_percell.tex                      :mod:`crest.paper.prediction`
Table S8     TableS8_knn_readouts.tex                         :mod:`crest.paper.prediction`
Table S9     TableS9_neighbor_same_pert.tex                   :mod:`crest.paper.neighbor_same_pert`
Table S10    TableS10_diversity.tex                           :mod:`crest.paper.diversity`
Table S11    TableS11_expert_fig2a_perfold.tex                :mod:`crest.paper.expert_fig2a`
============ ================================================ =================================

Not generated (no data behind them): Fig. 1 (overview drawing), Table S1 (written in the
manuscript from ``crest/configs``), Table S2 (hand-written description of the PertOmni-style encoder inputs).
"""
