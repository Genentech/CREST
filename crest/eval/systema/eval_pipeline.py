"""Consensus ground truth for systema scoring, cached per (gene axis, test cell set, compound paths).

:func:`build_or_load_gt` builds every systema GT (``crest.eval.systema.score_predictions.load_run_context``
and ``crest.baselines.classical.classical_baselines`` call it). The GT is cached as
``<experiments root>/_cache/evalpipe_gt_<ngenes>_<key>.pkl`` (``crest.eval._paths.exp_root``) and reused by
every run that shares the split and data.
"""
import hashlib
import os
import pickle

import numpy as np

from crest.eval._paths import exp_root


def gt_cache_dir() -> str:
    """Where :func:`build_or_load_gt` keeps its cache: ``<experiments root>/_cache``."""
    return os.path.join(exp_root(must_exist=False), "_cache")


def build_or_load_gt(run, genes, test_cls, cfg):
    """Consensus GT ``(gene, compound, combined)`` dicts of ``{(pert, cell): vector}``.

    The cache is keyed by the gene list, the TEST cell set and ``compound_paths`` (md5), and the
    key fields are re-checked on load, so runs with different splits or data never share a GT.
    """
    cpaths = [str(p) for p in (cfg.data.get("compound_paths") or [])]
    tkey = sorted(str(c) for c in test_cls)
    sig = "|".join(tkey) + "##" + "|".join(cpaths) + "##" + str(len(genes))
    h = hashlib.md5(sig.encode()).hexdigest()[:12]
    cache_dir = gt_cache_dir()
    cache = os.path.join(cache_dir, f"evalpipe_gt_{len(genes)}_{h}.pkl")
    if os.path.exists(cache):
        with open(cache, "rb") as f:
            b = pickle.load(f)
        if b.get("genes") == genes and b.get("test_cls") == tkey and b.get("cpaths") == cpaths:
            print(f"[gt] loaded cache {cache}", flush=True)
            return b["GT"], b["GTC"], b["COMB"]
    from crest.eval.systema.evaluate import _load_logfc_ground_truth, _h5ad_to_pert_vectors, load_predictions
    md = load_predictions(run)["metadata"]
    cl_map = md.get("cell_line_map", {})
    _n2a = {v: k for k, v in cl_map.items()}
    tset = (set(test_cls) | {_n2a.get(c, "") for c in test_cls}) - {""}
    print("[gt] building gene GT ...", flush=True)
    GT = _load_logfc_ground_truth(cfg, run, test_cls, genes)
    print("[gt] building compound GT ...", flush=True)
    pv = _h5ad_to_pert_vectors(list(cfg.data.get("compound_paths") or []), genes, tset, cfg)
    GTC = {k: np.nanmean(v, axis=0) for k, v in pv.items()}
    COMB = {**GT, **GTC}
    os.makedirs(cache_dir, exist_ok=True)
    # Atomic write-then-rename: concurrent scoring jobs share one GT key. The finally only removes
    # debris from a failed write.
    tmp = f"{cache}.tmp.{os.getpid()}"
    wrote = False
    try:
        with open(tmp, "wb") as f:
            pickle.dump(dict(genes=genes, test_cls=tkey, cpaths=cpaths, GT=GT, GTC=GTC, COMB=COMB), f)
        os.replace(tmp, cache)
        wrote = True
    finally:
        # Best-effort, and OSError only: a failing cleanup must not replace the write error.
        if not wrote:
            try:
                os.remove(tmp)
            except OSError:
                pass
    print(f"[gt] cached {cache}  (gene {len(GT)}, compound {len(GTC)}, test cells {len(tkey)})", flush=True)
    return GT, GTC, COMB
