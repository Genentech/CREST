#!/bin/bash
# Slurm job: one crest training run on one GPU, then a check that it produced its test predictions.
#
# Submit through the launcher (it names the job and runs the pre-flight checks):
#   ./scripts/launch_train.sh final_s85 train.seed=85
# or directly, from the crest root:
#   sbatch --job-name=crest_<name> scripts/submit_train.sh <name> [overrides...]
#
# It sources activate.sh, runs run_experiment.sh <name> <overrides...> unchanged, and judges the
# run by $CREST_EXP_ROOT/<name>/eval/logfc_predictions.pq (verify by this artifact, not sacct):
# exit 3 if it is missing, 4 if unreadable or empty, else run_experiment.sh's exit code.
#
# Scoring is a separate CPU step (REPRODUCE.md, section 2), e.g.:
#   final        $PY -m crest.eval.systema.score_contrastive_knn --run <run_dir> --seed 85
#                $PY -m crest.eval.systema.score_predictions     --run <run_dir> --seed 85
#   mse / wmse   $PY -m crest.eval.systema.score_predictions     --run <run_dir> --seed 85
# plus the retrieval scorers listed there.
#
# Resources: the paper's runs used one B200, 8 CPUs, 128G, under 24h. Partition, account and QOS
# are placeholders: set them for your cluster (or SBATCH_PARTITION / SBATCH_ACCOUNT / SBATCH_QOS).
# The log paths are relative to the job's working directory: the crest root.
#SBATCH --job-name=crest_train
#SBATCH --partition=YOUR_GPU_PARTITION
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=YOUR_QOS
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=24:00:00
# Slurm opens these before the job starts: scripts/launch_train.sh creates logs/; with a direct sbatch, mkdir -p logs first.
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

# No -e: the training exit code is captured and reported together with the artifact check.
set -uo pipefail

H="$PWD"   # the crest root: submit from it, or pass sbatch --chdir=<crest root>
if [ ! -f "$H/activate.sh" ]; then
    echo "FATAL: the job's working directory $H is not a crest checkout (no activate.sh there)." >&2
    echo "       Submit from the crest root, or pass sbatch --chdir=<crest root>." >&2
    exit 6
fi
export PYTHONNOUSERSITE=1
source "$H/activate.sh" || {     # exports PY, PYTHONPATH, CREST_SHARED_DATA, CREST_EXP_ROOT
    echo "FATAL: could not source $H/activate.sh; refusing to train under an unknown interpreter." >&2
    exit 5; }
cd "$H"

if [ $# -lt 1 ]; then
    echo "FATAL: no experiment name. Usage: sbatch $0 <name> [hydra overrides...]" >&2
    exit 2
fi
NAME="$1"; shift
ARGS=("$@")

echo "job=${SLURM_JOB_ID:-local} host=$(hostname) start=$(date -Is)"
echo "code_commit=$(git -C "$H" rev-parse HEAD)"
echo "dirty=$(git -C "$H" status --porcelain | wc -l) files"
echo "name=$NAME overrides=${ARGS[*]}"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true

# Where run_experiment.sh writes ($CREST_EXP_ROOT, inherited from the submitting shell; activate.sh
# defaults it to <crest root>/experiments), and the file the harness exports at the end of trainer.test().
EXP_DIR="${CREST_EXP_ROOT:-$H/experiments}/$NAME"
PRED="$EXP_DIR/eval/logfc_predictions.pq"

"$H/scripts/run_experiment.sh" "$NAME" "${ARGS[@]}"
rc=$?
echo "TRAIN_EXIT=$rc name=$NAME end=$(date -Is)"

if [ ! -f "$PRED" ]; then
    echo "FATAL: training produced no prediction artifact at" >&2
    echo "       $PRED" >&2
    echo "       The run did not finish; do not score $EXP_DIR." >&2
    if [ "$rc" -eq 0 ]; then rc=3; fi
# Written atomically, so a present file is normally complete; reading it guards the rest.
elif ! "${PY:-python}" -c 'import sys, pandas as pd; sys.exit(0 if len(pd.read_parquet(sys.argv[1])) else 9)' "$PRED"; then
    echo "FATAL: the prediction artifact exists but is unreadable or empty:" >&2
    echo "       $PRED" >&2
    echo "       Do not score $EXP_DIR; re-run." >&2
    if [ "$rc" -eq 0 ]; then rc=4; fi
else
    echo "OK: $PRED ($(stat -c%s "$PRED") bytes)"
fi
exit "$rc"
