"""Figure 2 (``fig:moa_coherent_umap``): UMAP of compound response embeddings, one CV split.

The image is drawn by ``crest/embedding_geometry/final_figures.ipynb`` (``moa_coherent_umap_all.png``) after
``report.ipynb`` with ``CREST_EG_RUN_SET=cv5_s1`` (split holding out A375, A549, MCF7). It needs the notebook's
per-modality UMAP fit, its three-seed coherence cache (:mod:`crest.embedding_geometry.coherence`) and its plotting
configuration, so it is not redrawn here. This builder writes the float wrapper and, with
``--png``, copies that image to ``<out>/Fig2_moa_coherent_umap_cv5_s1.png``. Neither the rendered image nor the
notebook's cache is part of the release; ``report.ipynb`` rebuilds the cache from the ``cv5_s1`` runs' embeddings.

    python -m crest.paper.moa_umap --out DIR [--png .../moa_coherent_umap_all.png]
"""
from __future__ import annotations

import argparse
import shutil
from pathlib import Path

from crest.paper import common
from crest.paper.numbering import numbered

NAME = "fig_moa_coherent_umap"
PNG = numbered("Fig_2_moa_coherent_umap_cv5_s1") + ".png"     # Fig2_moa_coherent_umap_cv5_s1.png
CAPTION = ("\\textbf{UMAP visualization of compound response embeddings.} UMAP projections of test set compound "
           "responses across representations. Colored points highlight a representative set of MoAs.")


def render() -> str:
    return "\n".join([r"\begin{figure}[t]", r"\centering", rf"\includegraphics[width=\linewidth]{{figures/{PNG}}}",
                      rf"\caption{{{CAPTION}}}", r"\label{fig:moa_coherent_umap}", r"\end{figure}", ""])


def build(runs_root: str | Path | None, out: str | Path, *,
          png: str | Path | None = None) -> list[Path]:
    """Write the wrapper (and copy the notebook's PNG if given); the roots are unused."""
    paths = common.write_artifact(out, NAME, render(), source="moa_umap")
    if png:
        dst = Path(out) / PNG
        shutil.copy2(png, dst)
        paths.append(dst)
    return paths


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", required=True)
    ap.add_argument("--png", default=None, help="moa_coherent_umap_all.png from final_figures.ipynb")
    a = ap.parse_args(argv)
    for p in build(None, a.out, png=a.png):
        print("wrote", p)


if __name__ == "__main__":
    main()
