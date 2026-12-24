# Vendored evaluation packages

Two small scoring packages, reduced to the code CREST's results use. They install under their own
names, `systema_eval` and `perturbench_eval` (`pip install -e .`, or `evaluation/` on `PYTHONPATH`
via `activate.sh`). Both are pure numpy/pandas/scipy and read no data.

| Package | Used for | Derived from | License |
|---|---|---|---|
| `systema_eval` | Pearson Δ per perturbation (`score_headline`) and the global-mean / pert-mean / oracle reference lines (`reference_baselines`) | [Systema](https://github.com/mlbio-epfl/systema), Viñas Torné *et al.*, *Nature Biotechnology* (2025) | see below |
| `perturbench_eval` | the discrimination rank (`compute_retrieval_rank`) | [PerturBench](https://github.com/altoslabs/perturbench), Wu *et al.*, NeurIPS Datasets & Benchmarks (2025) | BSD-3-Clause, © 2024 Altos Labs (`perturbench_eval/LICENSE`) |

Cite the Systema and PerturBench papers when you use these metrics.

**Systema.** What `systema_eval` keeps from Systema is the published Pearson Δ definition:
correlate `pred − ref` with `true − ref`, where `ref` is the mean of the ground-truth perturbation
centroids, over all genes and over the top-k genes by `|true − ref|`. It is implemented in
`systema_eval/metrics/pearson_delta.py` with two helpers in `systema_eval/eval_utils.py`; the
remaining modules (`headline.py`, `evaluate.py`, `config.py`, `results.py`) are orchestration
written for CREST. At the time of vendoring the Systema repository carried no LICENSE file, and the
port is distributed with the attribution above. If your use requires an explicit licence, contact
the Systema authors, or replace `pearson_delta.py` and its two helpers with an independent
implementation of the published definition.

**PerturBench.** `perturbench_eval/retrieval_rank.py` is distributed under PerturBench's BSD-3-Clause
licence, which `pyproject.toml` lists as a licence file of this package.

**Scope.** Only Pearson Δ is computed: centroid accuracy, phenotype ROC and the AnnData input path
of the original packages are not included, because no CREST result uses them.

**If another copy is installed.** If the upstream `systema-eval` or `perturbench-eval` is also
installed in the environment, two packages share each import name. `activate.sh` puts `evaluation/`
first on `PYTHONPATH`, which wins; an editable install alone does not, because setuptools' editable
finder runs after the normal path search. `crest/eval/_vendored.py` checks where both packages
resolve whenever `crest.eval` is imported, and raises with the foreign path
if they do not come from this directory.

## Vendored ExPert code (ExPert Fig. 2a benchmark)

The ExPert Fig. 2a benchmark pipeline (`crest/eval/expert_bench`) reuses code of the ExPert paper and
of its data pipeline wherever our step is behaviourally identical. The copies live in
`crest/eval/expert_bench/_vendor/`, each with the upstream MIT licence copied verbatim and a README
listing exactly which definitions were taken; definitions are unmodified (only imports were trimmed
or made relative).

| Directory | Used for | Derived from | License |
|---|---|---|---|
| `_vendor/expert_paper` | the Fig. 2a pseudobulk scorer (`load_pbulk`, `pbulk_views`, `matched`, `regime`, `HIDE`, `ALIAS`), called by stage `fig2a` | [ExPert](https://github.com/GoyalLab/ExPert) `paper/scripts/fig2/`, commit `26c4d08c9303c2959f803cd50483af33475164f2` | MIT, © 2024-2026 Leon Schwartz (`_vendor/expert_paper/LICENSE`) |
| `_vendor/expert_data` | per-dataset label cleaning, cell QC, streaming CSR rewrite and download helpers, used by stages `fetch` and `aggregate` | [ExPert-data](https://github.com/GoyalLab/ExPert-data), commit `0b74f5609dbfb2e4a0a758b82c4cdc785258dda9` | MIT (`_vendor/expert_data/LICENSE`) |

Cite the ExPert paper when you use the benchmark. The released per-group ranks and Fig. 2a table the
stage `fig2a` scores against are ExPert's Zenodo releases (benchmark tables 10.5281/zenodo.23742338,
figure data 10.5281/zenodo.23740198); they are downloaded, not redistributed. `python -m
crest.eval.expert_bench.checks --what parity` verifies that the vendored scorer reproduces the
released `fig2a_radar_ext.csv` exactly.
