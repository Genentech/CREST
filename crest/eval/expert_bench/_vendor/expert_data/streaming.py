# Vendored from ExPert-data (github.com/GoyalLab/ExPert-data, MIT; see LICENSE and README.md in this directory).
# Source file: src/streaming.py. Function bodies are verbatim; only imports were trimmed.
from __future__ import annotations

import logging
from pathlib import Path

import numpy as np

DEFAULT_ROW_CHUNK = 20_000
DEFAULT_ELEM_CHUNK = 50_000_000


# ---------------------------------------------------------------------------
# encoding normalisation
# ---------------------------------------------------------------------------

def get_encoding(path: str | Path) -> str:
    """Return the h5ad X encoding-type ('csr_matrix', 'csc_matrix', or 'dense')."""
    import h5py

    with h5py.File(str(path), 'r') as f:
        x = f['X']
        enc = dict(x.attrs).get('encoding-type')
        if enc is None:
            # legacy (anndata < 0.8) files carry no encoding-type attribute
            return 'dense' if isinstance(x, h5py.Dataset) else 'unknown'
        # anndata >= 0.8 writes 'array' for dense X; normalise it so the dense path is
        # actually reachable rather than raising "unsupported encoding".
        return 'dense' if enc == 'array' else str(enc)


def _copy_elem(f_in, f_out, name) -> None:
    """Copy an h5ad element group/dataset verbatim."""
    if name in f_in:
        f_in.copy(name, f_out, name=name)


def stream_to_csr(
    src: str | Path,
    out: str | Path,
    n_buckets: int = 8,
    elem_chunk: int = DEFAULT_ELEM_CHUNK,
    compression: str | None = None,
    drop_layers: bool = True,
    verbose: bool = True,
) -> str:
    """Rewrite an h5ad with a non-CSR X into CSR, keeping raw counts only.

    Handles ``csc_matrix`` and dense X.  A CSR source is returned untouched.

    The CSC path makes ``n_buckets`` passes over the source, each extracting one
    contiguous band of rows, and uses no temporary files.  Trading passes for memory is
    the right call here: reads run at ~560 MB/s on this filesystem, so a pass over even
    the largest file is a few minutes.

    Measured peak memory is

        ~53 bytes per band element   (nnz / n_buckets * 53)
      + ~30-35 bytes per elem_chunk  (a floor n_buckets cannot reduce)

    The per-element constant is 53 rather than the naive 12 because the band
    accumulator holds int64 rows, then concatenates, then lexsort allocates an int64
    order array, then the three fancy-index copies coexist with their originals.  The
    floor comes from the ``np.arange(a, b)`` + searchsorted pair at the column lookup,
    which is sized by ``elem_chunk`` on every pass.  At the default 50M elem_chunk that
    floor is ~1.5-1.7 GB.

    ``drop_layers`` discards everything except X -- Mali2026 ships a ``layers['counts']``
    that is a byte-identical CSC duplicate of X and doubles the file size.
    """
    import h5py
    from tqdm import tqdm

    src, out = str(src), str(out)
    if n_buckets < 1:
        raise ValueError(f'n_buckets must be >= 1, got {n_buckets}. With 0 the band '
                         f'loop never runs and the output is silently all-zero.')
    enc = get_encoding(src)
    if enc == 'csr_matrix':
        logging.info(f'{src} is already CSR; nothing to do.')
        return src
    if enc not in ('csc_matrix', 'dense'):
        raise ValueError(f'Unsupported X encoding {enc!r} in {src}')

    # Write to a temp path and rename only on success.  A direct write leaves a large,
    # plausible-looking but structurally truncated file at the destination if the job
    # is killed (OOM / walltime), where downstream consumers cannot distinguish it from
    # a finished one.
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    tmp = f'{out}.partial'
    with h5py.File(src, 'r') as f_in, h5py.File(tmp, 'w') as f_out:
        X = f_in['X']
        if enc == 'dense':
            n_obs, n_var = X.shape
        else:
            n_obs, n_var = (int(v) for v in X.attrs['shape'])
        logging.info(f'Converting {enc} -> csr_matrix: {n_obs:,} x {n_var:,}')

        for elem in ('obs', 'var', 'uns', 'obsm', 'varm', 'obsp', 'varp'):
            _copy_elem(f_in, f_out, elem)
        if not drop_layers:
            _copy_elem(f_in, f_out, 'layers')
        else:
            f_out.create_group('layers')
            if 'layers' in f_in and list(f_in['layers'].keys()):
                logging.info(f'Dropping layers: {list(f_in["layers"].keys())} '
                             f'(raw counts in X only)')

        xg = f_out.create_group('X')
        if enc == 'dense':
            out_indptr, data_dt = _dense_to_csr(
                X, xg, n_obs, n_var, compression, verbose)
        else:
            out_indptr, data_dt = _csc_to_csr(
                X, xg, n_obs, n_var, n_buckets, elem_chunk, compression, verbose)

        xg.create_dataset('indptr', data=out_indptr, compression=compression)
        xg.attrs['encoding-type'] = 'csr_matrix'
        xg.attrs['encoding-version'] = '0.1.0'
        xg.attrs['shape'] = [n_obs, n_var]
        f_out.attrs['encoding-type'] = 'anndata'
        f_out.attrs['encoding-version'] = '0.1.0'

    Path(tmp).replace(out)   # atomic within a filesystem
    logging.info(f'Wrote CSR: {out} ({Path(out).stat().st_size / 1024**3:.2f} GB)')
    return out


def _make_out_datasets(xg, dtype, idx_dtype, compression):
    data = xg.create_dataset('data', shape=(0,), maxshape=(None,), dtype=dtype,
                             chunks=(1_000_000,), compression=compression)
    ind = xg.create_dataset('indices', shape=(0,), maxshape=(None,), dtype=idx_dtype,
                            chunks=(1_000_000,), compression=compression)
    return data, ind


def _dense_to_csr(X, xg, n_obs, n_var, compression, verbose):
    from tqdm import tqdm

    dtype = X.dtype
    data_ds, ind_ds = _make_out_datasets(xg, dtype, np.int32, compression)
    out_indptr = np.zeros(n_obs + 1, dtype=np.int64)
    write = 0
    it = range(0, n_obs, DEFAULT_ROW_CHUNK)
    for s in (tqdm(it, desc='dense->csr') if verbose else it):
        e = min(s + DEFAULT_ROW_CHUNK, n_obs)
        blk = np.asarray(X[s:e])
        rows, cols = np.nonzero(blk)
        vals = blk[rows, cols]
        counts = np.bincount(rows, minlength=e - s)
        out_indptr[s + 1:e + 1] = out_indptr[s] + np.cumsum(counts)
        if vals.size:
            data_ds.resize(write + vals.size, axis=0)
            ind_ds.resize(write + vals.size, axis=0)
            data_ds[write:write + vals.size] = vals
            ind_ds[write:write + vals.size] = cols.astype(np.int32)
            write += vals.size
    return out_indptr, dtype


def _csc_to_csr(X, xg, n_obs, n_var, n_buckets, elem_chunk, compression, verbose):
    """Multi-pass row-banded CSC -> CSR. Bounded memory, no temp files."""
    from tqdm import tqdm

    src_indptr = X['indptr'][:]          # length n_var + 1, indexes COLUMNS
    src_indices = X['indices']           # ROW index per element
    src_data = X['data']
    nnz = int(src_indices.shape[0])
    dtype = src_data.dtype

    # --- pass 1: per-row nnz, to build the output indptr ---
    row_nnz = np.zeros(n_obs, dtype=np.int64)
    it = range(0, nnz, elem_chunk)
    for a in (tqdm(it, desc='csc->csr scan') if verbose else it):
        b = min(a + elem_chunk, nnz)
        row_nnz += np.bincount(src_indices[a:b], minlength=n_obs)
    out_indptr = np.zeros(n_obs + 1, dtype=np.int64)
    np.cumsum(row_nnz, out=out_indptr[1:])
    assert out_indptr[-1] == nnz, f'row nnz total {out_indptr[-1]} != nnz {nnz}'

    data_ds, ind_ds = _make_out_datasets(xg, dtype, np.int32, compression)
    data_ds.resize(nnz, axis=0)
    ind_ds.resize(nnz, axis=0)

    # --- pass 2..k: one contiguous band of rows per pass ---
    bounds = np.linspace(0, n_obs, n_buckets + 1).astype(np.int64)
    for k in range(n_buckets):
        lo, hi = int(bounds[k]), int(bounds[k + 1])
        if hi <= lo:
            continue
        take_rows, take_cols, take_vals = [], [], []
        it = range(0, nnz, elem_chunk)
        desc = f'csc->csr band {k + 1}/{n_buckets} (rows {lo:,}-{hi:,})'
        for a in (tqdm(it, desc=desc) if verbose else it):
            b = min(a + elem_chunk, nnz)
            rows = src_indices[a:b]
            sel = (rows >= lo) & (rows < hi)
            if not sel.any():
                continue
            # column of each element from the CSC column pointer
            cols = np.searchsorted(src_indptr, np.arange(a, b), side='right') - 1
            take_rows.append(rows[sel].astype(np.int64))
            take_cols.append(cols[sel].astype(np.int32))
            take_vals.append(src_data[a:b][sel])
        if not take_rows:
            continue
        r = np.concatenate(take_rows); del take_rows
        c = np.concatenate(take_cols); del take_cols
        v = np.concatenate(take_vals); del take_vals
        order = np.lexsort((c, r))       # row-major, columns ascending within a row
        r, c, v = r[order], c[order], v[order]
        start, end = int(out_indptr[lo]), int(out_indptr[hi])
        assert end - start == r.size, (
            f'band {k}: expected {end - start} elements, collected {r.size}')
        ind_ds[start:end] = c
        data_ds[start:end] = v
    return out_indptr, dtype
