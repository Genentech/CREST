# data/ — small tracked inputs

Bulk inputs (LINCS screens, compound fingerprints) are built into `inputs/` from their public sources,
and the cell-line context (`cell_line_context/`, derived from DepMap CCLE) comes with the data
release (REPRODUCE.md, "Building the inputs"); this
directory holds the small files the code reads directly.

| File | What it is |
|---|---|
| `lincs_gene_order_10174.txt` | the 10,174 output genes, in prediction-column order (used by `crest/gsea/`) |
| `lincs_landmark_978.txt` | the 978 L1000 landmark genes (the `lm` gene set) |
| `perturbation_vocab.tsv` | the 5,101-gene perturbation vocabulary (below) |
| `perturbation_vocab_excluded.tsv` | the 39 knockout targets left out of it, with a reason each |

## Perturbation vocabulary

`perturbation_vocab.tsv` (`index`, `gene`) is the set of knocked-out genes every paper model was
trained on. Row `index` is the row of the learned-token perturbation embedding
(`model.pert_encoder.embedding.weight`, 5101 rows) in every shipped checkpoint; genes are
in sorted order, which is how `CRESTDataModule.setup` assigns rows
(`sorted(knockout targets ∩ vocab)`).

**How it was derived.** The LINCS CRISPR-KO training screens knock out 5,140 distinct targets. The
vocabulary keeps the targets that also appear in at least one of ~40 gene-embedding / pathway
sources (BioGPT, GenePT, ESM2, STRING-DB, MSigDB, CellProfiler morphology, cross-system
Perturb-seq, CCLE co-expression), a filter inherited from an earlier, embedding-based perturbation
encoder. CREST's encoder is a learned token per gene and uses none of these sources, but every
paper run applied the filter, so the vocabulary is fixed here as the 5,101 genes it produced
rather than re-derived from the third-party sources, which are not distributed. The final model's
training log records the same numbers: 5,140 knockout targets, of which 5,101 are kept.

**The 39 exclusions** (`perturbation_vocab_excluded.tsv`): 27 are genes whose symbol in the
screen metadata was mangled (case, date conversion) and matched no source; the other 12 are
controls, multi-gene or isoform-specific targets, or nonstandard symbols:

| reason | n | examples |
|---|---|---|
| `orf_symbol_uppercased` | 25 | `C10ORF55` — the sources spell it `C10orf55` |
| `readthrough_orf_symbol_uppercased` | 1 | `C8ORF44-SGK3` |
| `spreadsheet_date_conversion` | 1 | `Sep-11` (SEPT11) |
| `control_or_nongenic_target` | 5 | `TSAI_VEGFA`, `WANG_K562_22_NONGENIC`, `CHR2` |
| `multi_gene_target` | 2 | `CDK4_CYP27B1-2F`, `MAP4K1_ACTN4` |
| `isoform_specific_target` | 2 | `KRAS-2A`, `KRAS-2B` |
| `nonstandard_symbol` | 3 | `ATP50` (ATP5O with a zero), `XBP` (`XBP1` is in the vocab), `RIEG2` |

To train on every knocked-out gene instead, set `model.perturbation_vocab_file=null`; that model
has a different vocabulary from the paper's and cannot load its checkpoints.
