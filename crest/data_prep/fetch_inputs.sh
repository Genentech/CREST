#!/bin/bash
# crest/data_prep/fetch_inputs.sh
#
# Step 1 of "Building the inputs" (REPRODUCE.md): downloads the public CMap LINCS 2020 files CREST's
# inputs are built from, straight from the publisher's bucket (https://clue.io/data/CMap2020):
#
#   level5_beta_all_n1201944x12328.gctx  53.7 GB  Level-5 MODZ signatures, every perturbation type
#   siginfo_beta.txt                      465 MB  signature metadata (pert_type, cell, dose, time)
#   geneinfo_beta.txt                     1.1 MB  gene annotation (Entrez id, symbol, feature_space)
#   compoundinfo_beta.txt                 4.6 MB  compound annotation (cmap_name, SMILES, MoA)
#
# The bucket publishes no checksum file; each download is verified against the byte count and S3
# ETag the bucket serves (pinned below; crest/data_prep/s3_etag.py recomputes it). The DepMap files
# are not fetched here -- see REPRODUCE.md, "Building the inputs".
#
# Usage, from anywhere:
#     bash crest/data_prep/fetch_inputs.sh [RAW_DIR]     # default: ${CREST_SHARED_DATA:-<repo>/inputs}/raw
# then
#     python -m crest.data_prep.build_inputs --raw RAW_DIR
#
# Resumable and idempotent: a partial download continues from <name>.part; a file already present
# with the expected size and ETag is not downloaded again. Needs curl and python (for the ETag).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DEFAULT="$(cd "$SCRIPT_DIR/../.." && pwd)"
CREST_ROOT="${CREST_ROOT:-$ROOT_DEFAULT}"
RAW="${1:-${CREST_SHARED_DATA:-$CREST_ROOT/inputs}/raw}"
PY="${PY:-$(command -v python3 || command -v python)}"

BUCKET="https://s3.amazonaws.com/macchiato.clue.io/builds/LINCS2020"

_size_of() { stat -c%s "$1" 2>/dev/null || stat -f%z "$1"; }

_etag_ok() {    # <path> <etag>
    PYTHONPATH="$CREST_ROOT${PYTHONPATH:+:$PYTHONPATH}" "$PY" -m crest.data_prep.s3_etag "$1" "$2"
}

_fetch() {      # <path in bucket> <bytes> <S3 ETag>
    local key="$1" size="$2" etag="$3"
    local dest="$RAW/$(basename "$key")" url="$BUCKET/$key"
    if [ -f "$dest" ] && [ "$(_size_of "$dest")" = "$size" ]; then
        echo "fetch_inputs: $dest already present ($size bytes); re-verifying."
    else
        mkdir -p "$RAW"
        echo "fetch_inputs: fetching $url ($size bytes) -> $dest"
        curl -fL --retry 10 --retry-delay 30 -C - -o "$dest.part" "$url"
        if [ "$(_size_of "$dest.part")" != "$size" ]; then
            echo "fetch_inputs: $dest.part has $(_size_of "$dest.part") bytes, expected $size;" \
                 "re-run to resume." >&2
            exit 1
        fi
        mv "$dest.part" "$dest"
    fi
    if ! _etag_ok "$dest" "$etag"; then
        echo "fetch_inputs: $dest does not match the ETag the bucket serves; refusing to use it." >&2
        exit 1
    fi
}

# path in bucket                                  bytes        S3 ETag (multipart parts: 16 MiB)
_fetch geneinfo_beta.txt                           1141389      45c725d17ce6c377f1e7de07b821a5f0
_fetch compoundinfo_beta.txt                       4631014      bf8e3a15ad026b47903c98d625195d24
_fetch siginfo_beta.txt                            465242319    f1f854d7675f5dfd0a3ae3664640f70e-28
_fetch level5/level5_beta_all_n1201944x12328.gctx  53711813315  92c3900992288fe760c3e01b57763c45-3202

echo "fetch_inputs: all LINCS 2020 files verified in $RAW"
