# Vendored: ExPert paper Fig. 2 scoring code

Source: **ExPert** (https://github.com/GoyalLab/ExPert), MIT licence (`LICENSE`, copied verbatim), at commit
`26c4d08c9303c2959f803cd50483af33475164f2`.

These are the definitions ExPert's `paper/scripts/fig2/fig2_data.py::pbulk_pick` / `pbulk_panels` use to build the
released pseudobulk Fig. 2a table (`fig2a_radar_ext.csv`); `crest/eval/expert_bench/fig2a.py` calls them so that CREST
and the released methods are scored by the paper's own code.

| file | source | taken |
|---|---|---|
| `fig2_common.py` | `paper/scripts/fig2/fig2_common.py` | `HIDE`, `ALIAS`, `regime`, `matched` |
| `fig2_data.py` | `paper/scripts/fig2/fig2_data.py` | `PB_KS`, `load_pbulk`, `pbulk_views` |

Definitions are verbatim (including their comments). Changes: the module docstrings were replaced by a note naming the
excerpt, imports were trimmed to what the copied definitions need, and `fig2_data.py` imports its sibling with
`from . import fig2_common as F` instead of extending `sys.path` and running `import fig2_common as F`.

Not vendored: `pbulk_pick`. It scores both poolings of one directory and matches views before any restriction;
`fig2a.py` applies the same selection explicitly (`agg == 'mean'`, the pooling recorded in the release's
`fig2_meta.json`; `thr` = NaN, i.e. all groups) and can restrict folds, datasets or units before scoring.
