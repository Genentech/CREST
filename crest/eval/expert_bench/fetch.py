#!/usr/bin/env python
"""Stage ``fetch``: download every dataset's single-cell file from its original publisher into ``roots.raw``.

For each dataset in the config (or ``--dataset``), ``url`` is downloaded to ``roots.raw/<source_file>`` when the
entry has a ``source_file``, else to ``roots.raw/<file>``, with ExPert-data's resumable, size-checked downloader
(vendored ``download_file``: bytes go to ``<target>.part`` and are moved into place only when the size matches the
server's Content-Length; a file already present with the remote size is skipped). Then:

* ``source_file`` present (Mali2026, shipped as CSC): rewrite it to CSR at ``file`` with ExPert-data's vendored
  ``stream_to_csr`` (8 row bands, 5e7-element chunks, uncompressed, layers dropped -- the duplicate
  ``layers['counts']`` is a byte-identical copy of ``X``), unless ``file`` already exists;
* ``--md5``: MD5 of the downloaded file; checked against the config's ``md5`` when set, else printed so it can be
  pasted into the config.

Datasets whose ``url`` is an archive that is not the file itself (Zhuang2026: the GEO RAW tar of per-sample .h5
files; the combined h5ad is built outside this pipeline) are not downloaded; they are reported as manual, and the
stage exits non-zero if their ``file`` is missing. ``--offline`` makes no network requests and only reports what is
present. Exit status 1 if any requested dataset's ``file`` is missing at the end or an MD5 does not match.

Usage::

    python -m crest.eval.expert_bench.fetch --config CFG [--set k=v ...] [--dataset NAME ...] [--md5] [--offline]
"""
from __future__ import annotations

import argparse
import hashlib
import logging
import sys
from pathlib import Path
from urllib.parse import unquote, urlparse

from crest.eval.expert_bench import config as C

ARCHIVE_SUFFIXES = (".tar", ".tar.gz", ".tgz", ".zip")
CSR_KW = dict(n_buckets=8, elem_chunk=50_000_000, compression=None, drop_layers=True)


def md5sum(path: Path, chunk: int = 64 << 20) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def is_archive_source(url: str, target: Path) -> bool:
    """True when ``url`` names an archive but the target is not one (the file must be built from its contents)."""
    name = unquote(urlparse(url).path).lower()
    return name.endswith(ARCHIVE_SUFFIXES) and not str(target).lower().endswith(ARCHIVE_SUFFIXES)


def fetch_one(b: C.Bench, name: str, md5: bool = False, offline: bool = False) -> tuple[str, bool]:
    """Fetch / convert / check one dataset; returns (status line, ok)."""
    d = b.dataset(name)
    final = b.raw / d.file
    src = b.raw / d.source_file if d.get("source_file") else final
    url = str(d.url)
    if is_archive_source(url, src):
        if final.exists():
            return f"{name}: present {final} (built from archive {url}; build not part of this pipeline)", True
        return (f"{name}: MANUAL -- {final} is missing; its source {url} is an archive whose contents must be "
                f"assembled into that h5ad outside this pipeline"), False
    if offline:
        if not src.exists() and not final.exists():
            return f"{name}: missing {src}", False
    elif not (src != final and final.exists()):
        from crest.eval.expert_bench._vendor.expert_data.utils import download_file, remote_size
        src.parent.mkdir(parents=True, exist_ok=True)
        logging.info(f"{name}: {url} -> {src} (remote bytes {remote_size(url)})")
        logging.info(download_file(url, str(src), cache=True))
    if src != final and not final.exists() and src.exists():
        if offline:
            return f"{name}: {src} present, CSR copy {final} missing (run without --offline to convert)", False
        from crest.eval.expert_bench._vendor.expert_data.streaming import stream_to_csr
        logging.info(f"{name}: converting {src} -> {final} (CSR)")
        stream_to_csr(src, final, verbose=True, **CSR_KW)
    if not final.exists():
        return f"{name}: missing {final}", False
    msg, ok = f"{name}: present {final} ({final.stat().st_size:,} B)", True
    if md5:
        if not src.exists():
            return msg + f"; md5 not checked ({src} no longer present)", True
        got, want = md5sum(src), d.get("md5")
        if want is not None:
            ok = got == str(want)
            msg += f"; md5 {got} {'OK' if ok else 'MISMATCH vs ' + str(want)}"
        else:
            msg += f"; md5 {got} (not in config; paste as datasets.{name}.md5)"
    return msg, ok


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    C.add_config_args(ap)
    ap.add_argument("--dataset", nargs="*", help="datasets to fetch (default: all in the config)")
    ap.add_argument("--md5", action="store_true", help="compute MD5 of each downloaded file; verify against config md5")
    ap.add_argument("--offline", action="store_true", help="no network: only report present / missing files")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    b = C.from_args(a)
    names = a.dataset or b.datasets()
    results = []
    for n in names:
        try:
            results.append(fetch_one(b, n, md5=a.md5, offline=a.offline))
        except Exception as e:  # report every dataset, then fail
            results.append((f"{n}: ERROR {type(e).__name__}: {e}", False))
        print(results[-1][0], flush=True)
    bad = [m for m, ok in results if not ok]
    print(f"fetch: {len(results) - len(bad)}/{len(results)} datasets OK", flush=True)
    for m in bad:
        print(f"  NOT OK  {m}", flush=True)
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
