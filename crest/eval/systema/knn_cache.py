"""Cached top-K nearest-neighbour search behind CREST's softmax-kNN readout.

The neighbour search (query = test ``z``, keys = ``S_train @ W.T``, cosine similarity, top-K) is the
expensive part of the readout. Once the top-``k_max`` (default 50) neighbours of every test query
are known, the softmax-weighted Nadaraya-Watson prediction for any ``k <= k_max`` and any ``tau`` is
a cheap weighted gather over the cached indices. This module builds that search once per run,
caches it, and exposes the predictor (:func:`predict_from_cache`). It is a library;
``crest.eval.systema.score_contrastive_knn`` and ``crest.eval.retrieval.retrieval_rank`` drive it.

Cache file: ``<run>/eval/knn_neighbors_k{k_max}.npz`` (small: stores INDICES + cosines, not values).

Contents
  nbr          int32   [Nq, k_max]  indices into the deterministic ``_load_raw_s`` train order
  cos          float32 [Nq, k_max]  cosine similarity of each neighbour to the query
  q_pert       str     [Nq]         query perturbation  (level 0 of logfc_predictions.pq index)
  q_cell       str     [Nq]         query cell_line     (level 1 of logfc_predictions.pq index)
  Ptr          str     [Ntrain]     train perturbation labels (checked against the reloaded train order)
  genes        str     [G]          output gene order (so S_train can be re-loaded identically)
  index_names  str     [2]          MultiIndex level names
  meta         json    provenance   builder_version, metric, k_max, n_train, n_query,
                                     and size/mtime/sha256 of W.npy + splits.json +
                                     z_embeddings.pq + config.yaml (stale-cache detection)

The gathered values ([Nq, k, G]) are never stored; :func:`gather_train_responses` reloads S_train
in the same deterministic order the indices point into.

Reproducibility
  * Idempotent: ``build_or_load_neighbors`` returns the cache if present and provenance matches.
  * ``rebuild=True`` forces a fresh build.
  * Deterministic: fixed train/query order, no RNG in the neighbour search.
  * Stale-cache detection via file size/mtime (fast path) with sha256 fallback.
"""
import json
import os
from types import SimpleNamespace

import numpy as np
import pandas as pd

from crest.eval._provenance import sha256_file as _sha256

BUILDER_VERSION = 1
METRIC = "cosine"

#: The shared neighbour-cache width. ``cache_path`` embeds ``k_max`` in the file name, so every
#: caller that means "the shared cache" must use this value.
DEFAULT_K_MAX = 50


# ----------------------------- primitives -----------------------------
# The softmax-weighted kNN readout of the manuscript (eq:knn), the ONE implementation: the CREST
# headline readout (:func:`predict_from_cache`), every atlas-retrieval baseline
# (``crest.eval.baselines_knn``) all call
# :func:`topk_neighbors` + :func:`knn_predict` (pinned against hand-computed values in the
# development test suite).


def softmax(x, axis=1):
    x = x - x.max(axis=axis, keepdims=True); e = np.exp(x); return e / e.sum(axis=axis, keepdims=True)


def topk_neighbors(query, keys, K, batch=512):
    """Top-``K`` cosine neighbours of each query row among ``keys``: ``(idx [N, K], cos [N, K])``,
    sorted by descending cosine (float64; zero-norm rows clipped at 1e-12)."""
    qn = query / np.clip(np.linalg.norm(query, axis=1, keepdims=True), 1e-12, None)
    kn = keys / np.clip(np.linalg.norm(keys, axis=1, keepdims=True), 1e-12, None)
    N = query.shape[0]; idx = np.zeros((N, K), np.int64); cos = np.zeros((N, K), np.float64)
    for i in range(0, N, batch):
        s = qn[i:i + batch] @ kn.T
        top = np.argpartition(-s, K - 1, axis=1)[:, :K]; rows = np.arange(top.shape[0])[:, None]
        order = np.argsort(-s[rows, top], axis=1); top = top[rows, order]
        idx[i:i + batch] = top; cos[i:i + batch] = s[rows, top]
    return idx, cos


def knn_weights(cos: np.ndarray, k: int, tau: "float | None") -> np.ndarray:
    """``softmax(cos / tau)`` over the first ``k`` neighbours (float32 [N, k]); ``tau=None``: uniform 1/k.

    ``tau`` must be > 0: ``tau == 0`` divides by zero into an all-NaN prediction that downstream scoring
    tolerates without error, and ``tau < 0`` inverts the kernel to favour the least similar neighbours.
    """
    k = int(k)
    if k < 1:
        raise ValueError(f"k must be >= 1 (got {k})")
    if k > cos.shape[1]:
        raise ValueError(f"k={k} exceeds the {cos.shape[1]} stored neighbours (k_max); rebuild the "
                         "neighbour lists with a larger k_max")
    if tau is None:
        return np.full((cos.shape[0], k), 1.0 / k, np.float32)
    if not tau > 0:
        raise ValueError(f"tau must be > 0 or None (got {tau!r}): tau<=0 either divides by zero (an all-NaN "
                         "prediction) or inverts the softmax kernel to favour the LEAST similar neighbours")
    return softmax(cos[:, :k].astype(np.float64) / tau).astype(np.float32)


def knn_predict(idx: np.ndarray, cos: np.ndarray, values: np.ndarray, k: int,
                tau: "float | None") -> np.ndarray:
    """Nadaraya-Watson prediction ``sum_j w_j values[idx_j]`` over the first ``k`` neighbours (float32 [N, G]).

    Accumulates one neighbour at a time in float32 (never materialises ``[N, k, G]``)."""
    w = knn_weights(cos, k, tau)
    pred = np.zeros((idx.shape[0], values.shape[1]), np.float32)
    for j in range(int(k)):
        pred += w[:, j:j + 1] * values[idx[:, j]]
    return pred


# ----------------------------- paths / provenance -----------------------------
def cache_path(run_dir, k_max):
    return os.path.join(run_dir, "eval", f"knn_neighbors_k{k_max}.npz")


def _provenance_sources(run_dir):
    """Files whose change should invalidate the neighbour cache (existing ones only)."""
    cands = [
        os.path.join(run_dir, "eval", "W.npy"),
        os.path.join(run_dir, "splits.json"),
        os.path.join(run_dir, "eval", "z_embeddings.pq"),
        os.path.join(run_dir, "config.yaml"),
    ]
    return [p for p in cands if os.path.exists(p)]


def _file_prov(path):
    st = os.stat(path)
    return {"size": st.st_size, "mtime_ns": st.st_mtime_ns, "sha256": _sha256(path)}


def _prov_matches(stored, path):
    """Fast path on (size, mtime); fall back to sha256 when mtime alone disagrees."""
    if not os.path.exists(path):
        return False
    st = os.stat(path)
    if st.st_size != stored.get("size"):
        return False
    if st.st_mtime_ns == stored.get("mtime_ns"):
        return True
    return _sha256(path) == stored.get("sha256")


# ----------------------------- run inputs -----------------------------
def _query_index_and_genes(run_dir):
    """(q_pert, q_cell, genes, index_names) from logfc_predictions.pq WITHOUT loading the (large)
    value matrix -- reads the pandas metadata for gene order + only the index columns for the rows.
    Matches ``list(pred.columns)`` and ``pred.index`` used by the in-line predictors exactly."""
    import pyarrow.parquet as pq

    path = os.path.join(run_dir, "eval", "logfc_predictions.pq")
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"no predictions for run {run_dir}: expected {path}, written at end-of-run by "
            "crest.models._atomic_export (see that module if a run dir is missing it)"
        )
    pf = pq.ParquetFile(path)
    schema = pf.schema_arrow
    pandas_meta = json.loads(schema.metadata[b"pandas"])
    index_cols = [c for c in pandas_meta["index_columns"] if isinstance(c, str)]
    genes = [c["name"] for c in pandas_meta["columns"]
             if c["field_name"] not in index_cols and c["name"] not in index_cols]
    tbl = pf.read(columns=index_cols)
    cols = {name: tbl.column(name).to_pylist() for name in index_cols}
    # perturbation / cell_line by convention (level 0 / level 1)
    names = index_cols
    q_pert = [str(v) for v in cols[names[0]]]
    q_cell = [str(v) for v in cols[names[1]]]
    return q_pert, q_cell, genes, names


def _load_splits(run_dir):
    """splits.json for `run_dir`, with a named-path error instead of a bare traceback."""
    path = os.path.join(run_dir, "splits.json")
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"no split manifest for run {run_dir}: expected {path}, written by the training run "
            "(crest/train.py) that produced this run dir"
        )
    return json.load(open(path))


# ----------------------------- build / load -----------------------------
def _load_npz(path):
    z = np.load(path, allow_pickle=False)
    meta = json.loads(str(z["meta"]))
    return SimpleNamespace(
        nbr=z["nbr"], cos=z["cos"],
        q_pert=z["q_pert"].tolist(), q_cell=z["q_cell"].tolist(),
        Ptr=z["Ptr"].tolist(), genes=z["genes"].tolist(),
        index_names=z["index_names"].tolist(), meta=meta, path=path,
    )


def _cache_valid(run_dir, cache, k_max):
    m = cache.meta
    if m.get("builder_version") != BUILDER_VERSION or m.get("k_max") != k_max:
        return False
    if m.get("metric") != METRIC:
        return False
    stored = m.get("sources", {})
    for path in _provenance_sources(run_dir):
        key = os.path.relpath(path, run_dir)
        if key not in stored or not _prov_matches(stored[key], path):
            return False
    # a source recorded at build time that no longer exists => stale
    for key in stored:
        if not os.path.exists(os.path.join(run_dir, key)):
            return False
    return True


def _build(run_dir, k_max, path):
    from crest.eval.systema.knn_response_predict import _load_raw_s

    q_pert, q_cell, genes, index_names = _query_index_and_genes(run_dir)
    q_index = pd.MultiIndex.from_arrays([q_pert, q_cell], names=index_names)

    splits = _load_splits(run_dir)
    raw = _load_raw_s(run_dir, genes, splits)
    Strain = raw["train"][0].astype(np.float32)
    Ptr = [str(p) for p in raw["train"][1]]

    W = np.load(os.path.join(run_dir, "eval", "W.npy")).astype(np.float64)   # [d, G]
    z = pd.read_parquet(os.path.join(run_dir, "eval", "z_embeddings.pq")).reindex(q_index)
    query = z.values.astype(np.float64)                                      # [Nq, d]
    keys = Strain.astype(np.float64) @ W.T                                   # [Ntrain, d]

    K = min(int(k_max), keys.shape[0])
    nbr, cos = topk_neighbors(query, keys, K)                               # [Nq, K] each

    prov = {
        "builder_version": BUILDER_VERSION,
        "metric": METRIC,
        # "k_max" is the REQUESTED width, kept pre-clamp on purpose: `cache_path()` embeds this
        # same requested value in the filename, and `_cache_valid` compares it against the
        # `k_max` a later `build_or_load_neighbors` call is asked for -- storing the clamped width
        # here instead would make a cache built with `n_train < k_max` permanently fail that
        # comparison and rebuild on every single load. The actual stored width (<= k_max, per
        # `nbr.shape[1]`) is recorded separately so reporting can be accurate without breaking
        # validity matching.
        "k_max": int(k_max),
        "n_neighbors_stored": int(K),
        "n_train": int(Strain.shape[0]),
        "n_query": int(query.shape[0]),
        "n_genes": int(len(genes)),
        "sources": {os.path.relpath(p, run_dir): _file_prov(p) for p in _provenance_sources(run_dir)},
    }
    os.makedirs(os.path.dirname(path), exist_ok=True)
    # Atomic write-then-rename: several scoring jobs on one run dir may build the cache at once.
    # Written through an open handle because np.savez_compressed appends ".npz" to a bare filename
    # that lacks it, which would break the os.replace below. The finally only removes debris.
    tmp = f"{path}.tmp.{os.getpid()}"
    wrote = False
    try:
        with open(tmp, "wb") as f:
            np.savez_compressed(
                f,
                nbr=nbr.astype(np.int32), cos=cos.astype(np.float32),
                q_pert=np.asarray(q_pert), q_cell=np.asarray(q_cell),
                Ptr=np.asarray(Ptr), genes=np.asarray(genes),
                index_names=np.asarray(index_names), meta=np.asarray(json.dumps(prov)),
            )
        os.replace(tmp, path)
        wrote = True
    finally:
        # Best-effort: a failing cleanup must not replace the write error that triggered it.
        if not wrote:
            try:
                os.remove(tmp)
            except OSError:
                pass
    return _load_npz(path)


def build_or_load_neighbors(run_dir, k_max=DEFAULT_K_MAX, rebuild=False):
    """Return the top-`k_max` cosine-neighbour cache for `run_dir`, building it if absent/stale.

    Idempotent: an existing cache whose provenance (W.npy + splits.json + z_embeddings.pq +
    config.yaml size/mtime/sha256, plus k_max / builder version / metric) matches is loaded as-is.
    Returns a SimpleNamespace with fields nbr, cos, q_pert, q_cell, Ptr, genes, index_names, meta.
    """
    path = cache_path(run_dir, k_max)
    if not rebuild and os.path.exists(path):
        try:
            cache = _load_npz(path)
            if _cache_valid(run_dir, cache, k_max):
                return cache
        except Exception:
            pass  # corrupt/old-format cache -> rebuild
    return _build(run_dir, k_max, path)


# ----------------------------- cached predictors -----------------------------
def gather_train_responses(run_dir, cache):
    """Re-load the raw train responses S_train (float32) aligned to the cache's gene order and train
    order. Asserts the train order still matches the cached indices (a strong staleness guard)."""
    from crest.eval.systema.knn_response_predict import _load_raw_s

    splits = _load_splits(run_dir)
    raw = _load_raw_s(run_dir, list(cache.genes), splits)
    Strain = raw["train"][0].astype(np.float32)
    Ptr = [str(p) for p in raw["train"][1]]
    if Strain.shape[0] != len(cache.Ptr) or Ptr != list(cache.Ptr):
        raise ValueError(
            f"train responses no longer match cached neighbour indices for {run_dir} "
            f"(got {Strain.shape[0]} rows, cache has {len(cache.Ptr)}); rebuild with rebuild=True"
        )
    return Strain


def cache_query_index(cache):
    return pd.MultiIndex.from_arrays([cache.q_pert, cache.q_cell], names=list(cache.index_names))


def predict_from_cache(run_dir, k, tau=0.1, *, k_max=DEFAULT_K_MAX, rebuild=False,
                       cache=None, strain=None):
    """Softmax-kNN prediction off the neighbour cache (Nadaraya-Watson over the top ``k``).

    Each query's prediction is the ``softmax(cos / tau)``-weighted mean of its top-``k`` cached
    neighbours' training responses. Slicing ``k < k_max`` never re-runs the neighbour search.

    Args:
        k: number of neighbours. Must be <= the cache's width; a larger ``k`` raises rather than
           silently using fewer neighbours.
        tau: softmax temperature. Must be > 0: ``tau == 0`` divides by zero into an all-NaN
           prediction that downstream scoring tolerates without error, and ``tau < 0`` inverts
           the kernel to favour the least similar neighbours.
        cache / strain: optional pre-loaded cache and S_train to avoid re-loading in a loop.

    Returns a DataFrame indexed by (perturbation, cell_line), columns = genes.
    """
    if tau is None or not tau > 0:      # checked before any (expensive) cache load
        raise ValueError(f"tau must be > 0 (got {tau!r}): the headline readout is softmax-weighted")
    if cache is None:
        cache = build_or_load_neighbors(run_dir, k_max=k_max, rebuild=rebuild)
    if strain is None:
        strain = gather_train_responses(run_dir, cache)
    pred = knn_predict(cache.nbr, cache.cos, strain, k, tau)
    return pd.DataFrame(pred, index=cache_query_index(cache), columns=list(cache.genes))
