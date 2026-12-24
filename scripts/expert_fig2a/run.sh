#!/bin/bash
# CREST on the ExPert Fig. 2a benchmark (single-cell inverse perturbation retrieval): pipeline driver.
#
#   scripts/expert_fig2a/run.sh [--config CFG] [--set k=v ...] <stage> [targets...]
#
# Stages, in order (each is `python -m crest.eval.expert_bench.<stage>`; all paths come from the config):
#   units                  benchmark classes (1,157) and released query groups, from ExPert's Zenodo tables
#   fetch     [DATASET..]  download single-cell files from the original publishers (+ Mali CSC->CSR)
#   aggregate [DATASET..]  QC (ExPert's rules) and per-class sums per dataset
#   testset   [DATASET..]  query cells for every released group (5 draws; draw 0 is evaluated)
#   fold      [FOLD..]     fold build: held-out datasets dropped, query cells subtracted, validation cells held back,
#                          control-PCA contexts fitted on training datasets
#   train     [FOLD..]     train CREST (recipe expert_fig2a) and score the fold's query groups
#   score     [FOLD..]     re-score an existing run's checkpoint (no training)
#   fig2a                  Fig. 2a tables over matched views (CREST + ExPert's released methods)
#   check                  leakage, QC-gate and Fig. 2a-parity checks
# Targets default to every dataset / fold in the config. Completed targets are skipped (delete the output to redo).
# Roots: export EXPERT_BENCH_RAW, EXPERT_BENCH_WORK, EXPERT_BENCH_TABLES, EXPERT_BENCH_FIG2 (or pass --set roots.*=...).
# On a cluster, wrap single targets of a stage in array jobs; this script runs them sequentially.
set -euo pipefail

CFG=""
SETS=()
while [ $# -gt 0 ]; do
  case "$1" in
    --config) CFG="$2"; shift 2 ;;
    --set) shift; while [ $# -gt 0 ] && [[ "$1" == *=* ]]; do SETS+=("$1"); shift; done ;;
    -h|--help) sed -n '2,21p' "$0"; exit 0 ;;
    *) break ;;
  esac
done
[ $# -ge 1 ] || { sed -n '2,21p' "$0"; exit 1; }
STAGE="$1"; shift
PY="${PY:-python}"   # the interpreter activate.sh exports, as in the other scripts
ARGS=()
[ -n "$CFG" ] && ARGS+=(--config "$CFG")
[ ${#SETS[@]} -gt 0 ] && ARGS+=(--set "${SETS[@]}")

# list datasets / folds / output paths from the config (single source of truth)
bench() { "$PY" -c "import sys; from crest.eval.expert_bench import config as C
b = C.load(sys.argv[1] or None, sys.argv[2:])
$1" "$CFG" "${SETS[@]}"; }
targets() {  # $1 = datasets|folds, remaining = explicit targets
  local kind=$1; shift
  if [ $# -gt 0 ]; then printf '%s\n' "$@"; return; fi
  if [ "$kind" = datasets ]; then bench "print('\n'.join(b.datasets()))"; else bench "print('\n'.join(b.cfg.benchmark.folds))"; fi
}
done_file() {  # $1 = stage, $2 = target -> path whose existence marks the target as complete
  bench "s, t = '$1', '$2'
print({'aggregate': lambda: b.aggregate_dir(t) / 'aggregate.npz', 'testset': lambda: b.testset_dir(t) / 'groups.parquet',
       'fold': lambda: b.fold_dir(t) / 'manifest.json', 'train': lambda: b.run_dir(t) / 'best.ckpt'}[s]())"
}

case "$STAGE" in
  units|fig2a)
    "$PY" -m crest.eval.expert_bench."$STAGE" "${ARGS[@]}" "$@" ;;
  check)
    "$PY" -m crest.eval.expert_bench.checks "${ARGS[@]}" "$@" ;;
  fetch)
    if [ $# -gt 0 ]; then "$PY" -m crest.eval.expert_bench.fetch "${ARGS[@]}" --dataset "$@"
    else "$PY" -m crest.eval.expert_bench.fetch "${ARGS[@]}"; fi ;;
  aggregate|testset)
    for d in $(targets datasets "$@"); do
      if [ -e "$(done_file "$STAGE" "$d")" ]; then echo "[skip] $STAGE $d"; continue; fi
      "$PY" -m crest.eval.expert_bench."$STAGE" "${ARGS[@]}" --dataset "$d"
    done ;;
  fold|train)
    for f in $(targets folds "$@"); do
      if [ -e "$(done_file "$STAGE" "$f")" ]; then echo "[skip] $STAGE $f"; continue; fi
      "$PY" -m crest.eval.expert_bench."$STAGE" "${ARGS[@]}" --fold "$f"
    done ;;
  score)
    for f in $(targets folds "$@"); do "$PY" -m crest.eval.expert_bench.score "${ARGS[@]}" --fold "$f"; done ;;
  *) echo "unknown stage: $STAGE" >&2; exit 2 ;;
esac
