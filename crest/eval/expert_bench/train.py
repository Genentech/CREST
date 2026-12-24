#!/usr/bin/env python
"""Stage ``train``: train CREST on one fold build and score the fold's Fig. 2a groups.

    python -m crest.eval.expert_bench.train --config CFG --fold fold_4 [--seed 85] [--set k=v ...] [-- HYDRA_OVERRIDES]

Launches ``python -m crest.train_pseq +recipes=<train.recipe>`` (``crest/configs/recipes/expert_fig2a.yaml``) with the
fold inputs from ``Bench.fold_dir(fold)`` (train.h5ad, contexts.npz, vocab.tsv; validation/test cell lines from its
manifest.json) and the run directory ``Bench.run_dir(fold, seed)``. After training, ``crest.train_pseq`` scores the
best checkpoint (``fig2a_<fold>_d<draw>.parquet`` in the run directory). ``--dry-run`` prints the command.
"""
from __future__ import annotations

import argparse
import json
import shlex
import subprocess
import sys

from crest.eval.expert_bench.config import Bench, add_config_args, from_args


def _hydra_list(xs: list[str]) -> str:
    return "[" + ",".join(xs) + "]"


def hydra_command(bench: Bench, fold: str, seed: int | None = None, draw: int | None = None,
                  extra: list[str] | None = None, bench_set: list[str] | None = None) -> list[str]:
    """The ``crest.train_pseq`` command line for one fold/seed (``bench_set``: the pipeline-config overrides, passed
    on so the post-training scorer resolves the same paths)."""
    seed = int(bench.cfg.train.seed if seed is None else seed)
    draw = int(bench.cfg.benchmark.draw if draw is None else draw)
    fd, run = bench.fold_dir(fold, draw), bench.run_dir(fold, seed)
    man = json.loads((fd / "manifest.json").read_text())
    cmd = [sys.executable, "-m", "crest.train_pseq", f"+recipes={bench.cfg.train.recipe}",
           f"train.seed={seed}", f"train.checkpoint_dir={run}",
           f"data.perturbseq_paths={_hydra_list([str(fd / 'train.h5ad')])}",
           f"data.pseq_context_path={fd / 'contexts.npz'}",
           f"model.perturbation_vocab_file={fd / 'vocab.tsv'}",
           f"data.perturbseq_val_cell_lines={_hydra_list(man['val_cell_lines'])}",
           f"data.perturbseq_test_cell_lines={_hydra_list(man['test_cell_lines'])}",
           f"pseq.bench_config={bench.config_path}", f"pseq.fold={fold}", f"pseq.draw={draw}",
           f"pseq.label=crest_s{seed}"]
    if bench_set:
        cmd.append("pseq.bench_set=[" + ",".join(f"'{s}'" for s in bench_set) + "]")
    return cmd + list(extra or [])


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_config_args(ap)
    ap.add_argument("--fold", required=True)
    ap.add_argument("--seed", type=int, default=None, help="default: train.seed")
    ap.add_argument("--draw", type=int, default=None, help="default: benchmark.draw")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("hydra", nargs="*", help="extra Hydra overrides for crest.train_pseq (after --)")
    a = ap.parse_args(argv)
    bench = from_args(a)
    cmd = hydra_command(bench, a.fold, a.seed, a.draw, a.hydra, a.set)
    print(" ".join(shlex.quote(c) for c in cmd), flush=True)
    if not a.dry_run:
        subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
