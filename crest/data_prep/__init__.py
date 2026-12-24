"""Rebuild CREST's bulk inputs from their public publishers (REPRODUCE.md, "Building the inputs").

``fetch_inputs.sh`` downloads the CMap LINCS 2020 files and verifies them; ``build_inputs`` turns
them into the h5ads, fingerprints and checksums the data config reads.
"""
