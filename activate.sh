#!/bin/bash
# Optional environment for crest:  source activate.sh   (from anywhere; it locates the checkout)
#
# After `pip install -e ".[all]"` the Python code needs none of this: imports resolve through the
# install (one package, `crest`, plus the vendored `systema_eval` / `perturbench_eval`), and every
# root below has the same default in the code. What sourcing adds:
#   - PY, the interpreter the shell scripts run as "$PY" (default: python3/python on PATH);
#   - PYTHONPATH=evaluation/:<repo root> -- the uninstalled equivalent of the install, and the one
#     way to make the vendored scorers win over an upstream copy installed in the same environment
#     (evaluation/README.md);
#   - CREST_ROOT, CREST_SHARED_DATA and CREST_EXP_ROOT exported, which the Slurm job scripts
#     (e.g. scripts/launch_train.sh) read directly.
#
# Set before sourcing to override (Slurm jobs inherit the submitting environment):
#   CREST_SHARED_DATA   bulk inputs (LINCS h5ads, fingerprints, cell_line_context/); default $CREST_ROOT/inputs
#   CREST_CCLE_ROOT     optional DepMap CCLE matrix (else cell_line_context/); default $CREST_ROOT/inputs/ccle
#   CREST_EXP_ROOT      run directories (the training scripts write here); default $CREST_ROOT/experiments
#   PY                  interpreter
# The bulk inputs are built into inputs/ (REPRODUCE.md, "Building the inputs").

CREST_ROOT="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
export CREST_ROOT

export PY="${PY:-$(command -v python3 || command -v python)}"
export PYTHONNOUSERSITE=1

# The vendored scorers (evaluation/) and the repo root (the crest package). Re-sourcing does not
# grow the variable: entries about to be re-added are dropped first.
_crest_pythonpath="$CREST_ROOT/evaluation:$CREST_ROOT"
if [ -n "${PYTHONPATH:-}" ]; then
    # `|| true`: when PYTHONPATH holds only these two entries (a job submitted from an activated shell
    # inherits exactly that) grep selects nothing and exits 1, which under a caller's `set -euo pipefail`
    # silently killed every such job before its first line of output.
    _crest_rest=$(printf '%s' "$PYTHONPATH" | tr ':' '\n' \
        | grep -vxF -e "$CREST_ROOT/evaluation" -e "$CREST_ROOT" \
        | grep -v '^$' | paste -sd: - || true)
    [ -n "$_crest_rest" ] && _crest_pythonpath="$_crest_pythonpath:$_crest_rest"
fi
export PYTHONPATH="$_crest_pythonpath"
unset _crest_pythonpath _crest_rest

# Needed to build inputs and train, not to rebuild tables from a runs root.
# Python and the Hydra data config use the same default.
export CREST_SHARED_DATA="${CREST_SHARED_DATA:-$CREST_ROOT/inputs}"

# CREST_DATA is a different, optional root: it relocates the small TRACKED inputs in data/
# (crest/eval/_paths.py). Left unset here; an inherited value without those files is dropped.
if [ -n "${CREST_DATA:-}" ] && [ ! -f "$CREST_DATA/lincs_landmark_978.txt" ]; then
    echo "crest: ignoring CREST_DATA=$CREST_DATA -- no lincs_landmark_978.txt there." >&2
    unset CREST_DATA
fi

export CREST_EXP_ROOT="${CREST_EXP_ROOT:-$CREST_ROOT/experiments}"

# CREST_OUT_DIR is deliberately not defaulted: it is a per-invocation sandbox
# (`CREST_OUT_DIR=$(mktemp -d) $PY -m ...`).

echo "crest activated"
echo "  CREST_ROOT=$CREST_ROOT"
echo "  CREST_SHARED_DATA=$CREST_SHARED_DATA"
if [ ! -d "$CREST_SHARED_DATA" ]; then
    echo "    (absent: fine for rebuilding tables and figures from a runs root; to train, build"
    echo "     the inputs here or export CREST_SHARED_DATA -- see REPRODUCE.md, Building the inputs)"
fi
echo "  CREST_EXP_ROOT=$CREST_EXP_ROOT"
echo "  PY=$PY"
