"""Verify a downloaded file against the ETag its S3 bucket served (``fetch_inputs.sh`` step 2).

The CLUE LINCS 2020 bucket publishes no checksum file, but S3 returns an ETag with every object:
the plain MD5 of the bytes for a single-part upload, or ``md5(part_md5_1 || ... || part_md5_N)-N``
for an N-part multipart upload. ``fetch_inputs.sh`` pins each file's ETag and part size, so this
recomputes exactly that value in one streaming pass.

Usage::

    python -m crest.data_prep.s3_etag FILE ETAG [PART_MIB]

Prints ``ok`` or ``MISMATCH`` with both values; exit code 0 only on a match.
"""
from __future__ import annotations

import hashlib
import sys

MIB = 1 << 20


def s3_etag(path: str, n_parts: int, part_mib: int = 16) -> str:
    """The S3 ETag of ``path``: plain MD5 if ``n_parts == 1``, else the multipart form."""
    if n_parts == 1:
        h = hashlib.md5()
        with open(path, "rb") as f:
            while block := f.read(8 * MIB):
                h.update(block)
        return h.hexdigest()
    part = part_mib * MIB
    digests = []
    with open(path, "rb") as f:
        while chunk := f.read(part):
            digests.append(hashlib.md5(chunk).digest())
    return f"{hashlib.md5(b''.join(digests)).hexdigest()}-{len(digests)}"


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if len(args) not in (2, 3):
        sys.exit(__doc__)
    path, expected = args[0], args[1].strip('"').lower()
    n_parts = int(expected.split("-")[1]) if "-" in expected else 1
    got = s3_etag(path, n_parts, int(args[2]) if len(args) == 3 else 16)
    print(f"{'ok' if got == expected else 'MISMATCH'} {path}: etag {got} (expected {expected})")
    return 0 if got == expected else 1


if __name__ == "__main__":
    sys.exit(main())
