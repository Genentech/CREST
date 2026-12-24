"""File hashes and git lookups for the manifests and caches crest writes."""
from __future__ import annotations

import hashlib
import os
import subprocess


def sha256_file(path: str | os.PathLike, chunk: int = 1 << 20) -> str:
    """Hex sha256 of a file's bytes, read in ``chunk``-byte blocks."""
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def git(*args: str, cwd: str | os.PathLike) -> str:
    """``git <args>`` run in ``cwd``, stripped stdout -- or ``""`` if git fails or is absent.

    ``""`` (falsy) is what a ``git archive`` extraction with no ``.git`` gets; promoters that must
    pin a commit check for it and refuse.
    """
    try:
        return subprocess.run(("git", *args), cwd=cwd, check=True, capture_output=True,
                              text=True).stdout.strip()
    except Exception:
        return ""


def git_head(cwd: str | os.PathLike) -> str:
    """The commit checked out at ``cwd``, or ``""`` if there is none."""
    return git("rev-parse", "HEAD", cwd=cwd)
