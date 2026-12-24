# Vendored: ExPert-data

This directory holds functions copied from **ExPert-data** (https://github.com/GoyalLab/ExPert-data), MIT licence
(`LICENSE`, copied verbatim), at commit `0b74f5609dbfb2e4a0a758b82c4cdc785258dda9`.

Function bodies are verbatim; only module imports were trimmed to what the copied functions need, and the
`src.statics` import in `canonical.py` became a relative import.

| file | source | taken |
|---|---|---|
| `utils.py` | `src/utils.py` | `remote_size`, `download_file` (resumable, size-checked download) |
| `streaming.py` | `src/streaming.py` | `DEFAULT_ROW_CHUNK`, `DEFAULT_ELEM_CHUNK`, `get_encoding`, `_copy_elem`, `stream_to_csr`, `_make_out_datasets`, `_dense_to_csr`, `_csc_to_csr` (CSC/dense -> CSR rewrite) |
| `canonical.py` | `src/canonical.py` | `QC_NMADS`, `QC_MT_NMADS`, `QC_PERCENT_TOP`, `detect_p_col`, `clean_labels`, `is_ctrl`, `is_valid`, `single_perturbation_mask`, `_outlier`, `qc_mask_from_metrics` |
| `statics.py` | `src/statics.py` | `_SETTINGS`, `_perturbation_cols`, `_ctrl_keys`, `_misc_labels_keys` and the constants `SETTINGS`, `P_COLS`, `CTRL_KEYS`, `MISC_LABELS_KEYS` |

Where the benchmark pipeline deliberately differs from ExPert-data (per-cell QC metric arithmetic, mitochondrial
gene definition), the difference lives in `crest/eval/expert_bench/qc.py` and is documented there; nothing in this
directory is modified.
