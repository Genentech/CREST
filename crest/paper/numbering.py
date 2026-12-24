"""Manuscript figure / table numbers in output file names.

Every file ``crest.paper`` writes is named ``<Number>_<description>.<ext>`` after the manuscript object it belongs to,
e.g. ``Table1_retrieval.tex``, ``Fig3_scaling.pdf``, ``TableS11_expert_fig2a_perfold.csv``. Builders pass their
internal name (the manuscript's own ``tables/`` file stem, e.g. ``retrieval``) through :func:`numbered`; derived files
keep their suffix (``retrieval_tests`` -> ``Table1_retrieval_tests``). :func:`unnumbered` maps a numbered stem back to
the internal name, which is how ``crest.paper.compare`` pairs outputs with a manuscript ``tables/`` directory.

Numbers follow the revised manuscript (``\\label`` -> printed number). Files with no manuscript object keep their name.
"""
from __future__ import annotations

#: internal stem -> (number prefix, description); the longest matching stem wins.
STEMS: dict[str, tuple[str, str]] = {
    # main text
    "fig_moa_coherent_umap": ("Fig2", "moa_coherent_umap"),
    "Fig_2_moa_coherent_umap_cv5_s1": ("Fig2", "moa_coherent_umap_cv5_s1"),
    "fig_scaling": ("Fig3", "scaling"),
    "fig3_scaling": ("Fig3", "scaling"),
    "scaling": ("Fig3_FigS3", "scaling"),                 # plotted values and tests of Fig 3 and Fig S3
    "retrieval": ("Table1", "retrieval"),
    "interpretability": ("Table2", "interpretability"),   # tab:interpretability = tab:phenocopy
    "systema_main": ("Table3", "systema_main"),
    "expert_fig2a_main": ("Table4", "expert_fig2a"),
    # appendix
    "fig_cellline_ood_retrieval": ("FigS1", "cellline_ood_retrieval"),
    "cellline_ood_retrieval": ("FigS1", "cellline_ood_retrieval"),
    "fig_cellline_ood_pearson": ("FigS2", "cellline_ood_pearson"),
    "cellline_ood_pearson": ("FigS2", "cellline_ood_pearson"),
    "cellline_ood": ("FigS1_FigS2", "cellline_ood"),       # values behind both cell-line similarity figures
    "fig_scaling_appendix": ("FigS3", "scaling_genesets"),
    "figS6_scaling": ("FigS3", "scaling_genesets"),
    "retrieval_appendix": ("TableS3", "retrieval_appendix"),
    "robustness": ("TableS4", "robustness"),
    "ood_compounds": ("TableS5", "ood_compounds"),
    "systema_landmark": ("TableS6", "systema_landmark"),
    "systema_percell": ("TableS7", "systema_percell"),
    "knn_readouts": ("TableS8", "knn_readouts"),
    "neighbor_same_pert": ("TableS9", "neighbor_same_pert"),
    "diversity": ("TableS10", "diversity"),
    "expert_fig2a_perfold": ("TableS11", "expert_fig2a_perfold"),
}
_ORDER = sorted(STEMS, key=len, reverse=True)


def numbered(name: str) -> str:
    """``retrieval`` -> ``Table1_retrieval``; ``retrieval_tests`` -> ``Table1_retrieval_tests``; unknown -> ``name``."""
    for stem in _ORDER:
        if name == stem or name.startswith(stem + "_"):
            prefix, desc = STEMS[stem]
            return f"{prefix}_{desc}{name[len(stem):]}"
    return name


def unnumbered(name: str) -> str:
    """Inverse of :func:`numbered` for the stems it produces (``Table1_retrieval`` -> ``retrieval``)."""
    best = None
    for stem, (prefix, desc) in STEMS.items():
        head = f"{prefix}_{desc}"
        if (name == head or name.startswith(head + "_")) and (best is None or len(head) > len(best[1])):
            best = (stem, head)
    if best is None:
        return name
    stem, head = best
    # several internal stems share a numbered head (fig_scaling / fig3_scaling); prefer the manuscript table stem
    candidates = [s for s, v in STEMS.items() if f"{v[0]}_{v[1]}" == head]
    stem = min(candidates, key=lambda s: (s.startswith("fig"), len(s)))
    return stem + name[len(head):]
