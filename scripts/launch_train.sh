#!/bin/bash
# Submit one crest training run to Slurm (scripts/submit_train.sh, from this checkout).
#
#   ./scripts/launch_train.sh <experiment_name> [hydra overrides...]
#
#   ./scripts/launch_train.sh final_s85 train.seed=85
#   ./scripts/launch_train.sh mse_s85      +recipes=mse  train.seed=85
#   ./scripts/launch_train.sh wmse_s85     +recipes=wmse train.seed=85
#
# The run is written to $CREST_EXP_ROOT/<name>/ (default <checkout>/experiments/<name>/; a relative
# CREST_EXP_ROOT is taken from the current directory). The job inherits the submitting environment,
# including CREST_EXP_ROOT. Partition, account and QOS: export SBATCH_PARTITION, SBATCH_ACCOUNT and
# SBATCH_QOS (or edit the placeholders in scripts/submit_train.sh). Without Slurm, run
# scripts/run_experiment.sh with the same arguments.
#
# Names the job crest_<name> (so logs/%x_%j.* name the run) and refuses, before queueing:
#   1 usage; 2 CREST_EXP_ROOT cannot be created; 3 the run directory already exists;
#   4 no executable job script; 5 a name that cannot be a job name and a directory
#   ([A-Za-z0-9_.-], not starting with - or .).
# Overrides are passed through verbatim. This script only submits; it never trains.

set -euo pipefail

if [ $# -lt 1 ] || [ "$1" = "--help" ] || [ "$1" = "-h" ]; then
    echo "Usage: $0 <experiment_name> [hydra overrides...]"
    echo ""
    echo "Example: $0 final_s85 train.seed=85"
    echo ""
    echo "Overrides are passed through verbatim; see the script header."
    if [ $# -lt 1 ]; then
        exit 1
    fi
    exit 0
fi

NAME="$1"; shift

if ! [[ "$NAME" =~ ^[A-Za-z0-9_][A-Za-z0-9_.-]*$ ]]; then
    echo "Error: '${NAME}' is not a usable experiment name." >&2
    echo "Use [A-Za-z0-9_.-] only, starting with a letter, digit or underscore (e.g. final_s85)." >&2
    exit 5
fi

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_DIR="${CREST_ROOT:-$(cd "${SCRIPT_DIR}/.." && pwd)}"
SUBMIT="${PROJECT_DIR}/scripts/submit_train.sh"

case "$NAME" in
    crest_*) JOB_NAME="$NAME" ;;
    *)       JOB_NAME="crest_${NAME}" ;;
esac

# The run root, made absolute and exported so the job (run_experiment.sh, via submit_train.sh)
# writes where this check looks and where the scorers read.
EXP_ROOT="${CREST_EXP_ROOT:-${PROJECT_DIR}/experiments}"
if ! mkdir -p "$EXP_ROOT" || ! EXP_ROOT="$(cd "$EXP_ROOT" && pwd)"; then
    echo "Error: cannot create the run root CREST_EXP_ROOT=${EXP_ROOT}" >&2
    exit 2
fi
export CREST_EXP_ROOT="$EXP_ROOT"
EXP_DIR="${EXP_ROOT}/${NAME}"

if [ -d "$EXP_DIR" ]; then
    echo "Error: experiment '${NAME}' already exists at ${EXP_DIR}" >&2
    echo "Choose a different name or remove the existing directory." >&2
    exit 3
fi

if [ ! -x "$SUBMIT" ]; then
    echo "Error: no executable job script at ${SUBMIT}" >&2
    exit 4
fi

mkdir -p "${PROJECT_DIR}/logs"   # Slurm opens the log files before the job starts

echo "Submitting: ${NAME}"
echo "  job name:   ${JOB_NAME}"
echo "  job script: ${SUBMIT}"
echo "  output dir: ${EXP_DIR}"
echo "  overrides:  $*"
echo "  logs:       ${PROJECT_DIR}/logs/${JOB_NAME}_<jobid>.{out,err}"
# --chdir: the job's root (and its relative log paths) is this checkout.
exec sbatch --chdir="${PROJECT_DIR}" --job-name="${JOB_NAME}" "$SUBMIT" "$NAME" "$@"
