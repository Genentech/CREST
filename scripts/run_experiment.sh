#!/bin/bash
# Train one run into $CREST_EXP_ROOT/<name>/ (default <checkout>/experiments/<name>/), in the
# current shell (a GPU node you hold, or CPU). No Slurm needed.
#
#   ./scripts/run_experiment.sh <name> [hydra overrides...]
#
# On Slurm use ./scripts/launch_train.sh, which takes the same arguments. Without a recipe
# you train the final model; +recipes=mse / +recipes=wmse select the regression baselines (plural
# `recipes`: `+recipe=mse` silently trains the final model). Seeds are train.seed=<int>.
#
#   ./scripts/run_experiment.sh final_s85 train.seed=85
#   ./scripts/run_experiment.sh mse_s85 +recipes=mse train.seed=85
#
# The run directory holds run.sh (the command, re-runnable), config.yaml (the composed config
# with every path resolved), .hydra/, train.log, splits.json, ccle_pca_meta.json, best.ckpt,
# csv_logs/ and eval/ (test-split exports). An existing directory is refused.

set -euo pipefail

if [ $# -lt 1 ]; then
    echo "Usage: $0 <experiment_name> [hydra overrides...]   (--help for more)"
    exit 1
fi
if [ "$1" = "--help" ] || [ "$1" = "-h" ]; then
    # The header comment above, up to the first line of code.
    awk 'NR > 1 && /^#/ { sub(/^# ?/, ""); print; next }
         NR > 1 && /^[[:space:]]*$/ { print; next }
         NR > 1 { exit }' "$0"
    exit 0
fi

NAME="$1"; shift
ARGS=("$@")
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_DIR="${CREST_ROOT:-$(cd "${SCRIPT_DIR}/.." && pwd)}"
# The run root: $CREST_EXP_ROOT (activate.sh's default is the same), made absolute.
EXPERIMENTS_DIR="${CREST_EXP_ROOT:-${PROJECT_DIR}/experiments}"
mkdir -p "$EXPERIMENTS_DIR"
EXPERIMENTS_DIR="$(cd "$EXPERIMENTS_DIR" && pwd)"
EXP_DIR="${EXPERIMENTS_DIR}/${NAME}"

if [ -d "$EXP_DIR" ]; then
    echo "Error: experiment '${NAME}' already exists at ${EXP_DIR}"
    echo "Choose a different name or remove the existing directory."
    exit 1
fi
mkdir -p "$EXP_DIR"

# run.sh: this exact command, every argument shell-quoted so it re-runs as one argv.
REPRO_ARGS=""
if [ "${#ARGS[@]}" -gt 0 ]; then
    REPRO_ARGS="$(printf ' \\\n    %s' "${ARGS[@]@Q}")"
fi
cat > "${EXP_DIR}/run.sh" <<EOF
#!/bin/bash
# Reproduce experiment: ${NAME}
# Generated: $(date -u +%Y-%m-%dT%H:%M:%SZ)
cd ${PROJECT_DIR@Q}
export CREST_EXP_ROOT=${EXPERIMENTS_DIR@Q}
source ./activate.sh
${SCRIPT_DIR@Q}/run_experiment.sh ${NAME@Q}${REPRO_ARGS}
EOF
chmod +x "${EXP_DIR}/run.sh"
echo "$(date -u +%Y-%m-%dT%H:%M:%SZ)  ${NAME}  ${ARGS[*]}" >> "${EXPERIMENTS_DIR}/log.txt"

echo "=== Experiment: ${NAME} ==="
echo "Output dir: ${EXP_DIR}"
echo "Overrides: ${ARGS[*]}"
echo ""

"${PY:-python}" "${SCRIPT_DIR}/../crest/train.py" \
    --config-name config \
    "${ARGS[@]}" \
    "train.checkpoint_dir=${EXP_DIR}" \
    "hydra.run.dir=${EXP_DIR}"

# config.yaml: Hydra's .hydra/config.yaml with every interpolation resolved, so the run records the
# paths it read. If resolving fails the unresolved copy is kept but stamped, and the readers
# (crest.eval.systema.evaluate.load_run_data_cfg) refuse it. Re-run this block alone
# with EXP_DIR set to repair a run.
# >>> resolve-config
if [ -f "${EXP_DIR}/.hydra/config.yaml" ]; then
    if ! "${PY:-python}" -c '
import sys
from omegaconf import OmegaConf
cfg = OmegaConf.load(sys.argv[1])
OmegaConf.resolve(cfg)
OmegaConf.save(cfg, sys.argv[2])
' "${EXP_DIR}/.hydra/config.yaml" "${EXP_DIR}/config.yaml"; then
        echo "WARNING: could not resolve .hydra/config.yaml (is activate.sh sourced?)." >&2
        echo "         Falling back to an unresolved copy -- ${EXP_DIR}/config.yaml will" >&2
        echo "         record interpolation strings, not the paths this run actually read." >&2
        echo "         Stamping it _crest_config_unresolved: true; readers will refuse it." >&2
        cp "${EXP_DIR}/.hydra/config.yaml" "${EXP_DIR}/config.yaml"
        cat >> "${EXP_DIR}/config.yaml" <<'STAMP'

# Appended by run_experiment.sh: the resolve step FAILED and this is an unresolved copy of
# .hydra/config.yaml. The interpolations above record how to COMPUTE the paths, not which paths
# were read. crest.eval.systema.evaluate.load_run_data_cfg refuses this file rather than resolving it
# against some later reader's environment. To clear it: source activate.sh in an environment
# matching the run's, re-run the `resolve-config` marked block of scripts/run_experiment.sh
# with EXP_DIR set to this directory (it rewrites config.yaml, stamp and all), or -- only once you
# have confirmed the two environments agree -- delete the line below by hand.
_crest_config_unresolved: true
STAMP
    fi
fi
# <<< resolve-config

echo ""
echo "=== Done: ${NAME} ==="
echo "Results: ${EXP_DIR}"
ls -lh "${EXP_DIR}"/*.ckpt 2>/dev/null || echo "(no checkpoint saved)"
