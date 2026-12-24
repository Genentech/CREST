"""CREST: contrastive co-embedding of perturbations and responses (code for the manuscript's analyses)."""
import os
from pathlib import Path

# Shipped run configs and the data config root their input paths at ${oc.env:CREST_ROOT,...};
# default it to this checkout (crest/ -> repository root) so no entry point needs activate.sh.
os.environ.setdefault("CREST_ROOT", str(Path(__file__).resolve().parents[1]))
