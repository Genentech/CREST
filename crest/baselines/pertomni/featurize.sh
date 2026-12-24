#!/bin/bash
# Build the PertOmni-style feature files into $CREST_PERTOMNI_FEATURES (the encoder's model.features_dir).
# Step 1 (CPU) needs the external inputs below; steps 2-3 run the open-weight LLMs on one GPU
# (about one GPU-hour on a recent data-centre GPU) and need `transformers` + `accelerate` and the Qwen3-8B / Qwen3-Embedding-8B
# weights in the local Hugging Face cache ($HF_HOME; read offline).
#
#   CREST_PERTOMNI_FEATURES=<out dir> GENEPT=<GenePT model_3_text .pickle> GMT=<c5.go.bp.v2025.1.Hs.symbols.gmt> \
#   MSIGDB_DB=<msigdb_v2025.1.Hs.db> MODEL_CSV=<DepMap Model.csv> bash crest/baselines/pertomni/featurize.sh
#
# Run it as a batch job on a node with one GPU.
set -euo pipefail
export PYTHONNOUSERSITE=1
ROOT="${CREST_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)}"
PY="${PY:-python}"
FD="${CREST_PERTOMNI_FEATURES:?set CREST_PERTOMNI_FEATURES to the output directory}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
cd "$ROOT"
mkdir -p "$FD"
if [ ! -s "$FD/cell_lines.tsv" ] || [ ! -s "$FD/pathways.tsv" ] || [ ! -s "$FD/gene_genept.npz" ]; then
  "$PY" -m crest.baselines.pertomni.features inputs \
      --data-config "$ROOT/crest/configs/data/lincs_crispr_compound_graded_v2.yaml" \
      --model-csv "${MODEL_CSV:?}" --vocab "$ROOT/data/perturbation_vocab.tsv" --genept "${GENEPT:?}" \
      --gmt "${GMT:?}" --msigdb-db "${MSIGDB_DB:?}" --out-dir "$FD"
fi
"$PY" -m crest.baselines.pertomni.llm_text summarize --cells "$FD/cell_lines.tsv" --out "$FD/cell_summaries.tsv"
"$PY" -m crest.baselines.pertomni.llm_text embed --table "$FD/cell_summaries.tsv" --id-col model_id \
    --text-col summary --out "$FD/cell_text_emb.npz"
"$PY" -m crest.baselines.pertomni.llm_text embed --table "$FD/pathways.tsv" --id-col pathway \
    --text-col description --out "$FD/pathway_emb.npz"
"$PY" -m crest.baselines.pertomni.features assemble --features-dir "$FD"
for f in cell_text.npz gene_features.npz features_meta.json; do
  [ -s "$FD/$f" ] || { echo "FATAL: missing $FD/$f" >&2; exit 4; }
done
echo "featurized -> $FD"
