"""Fixed-atlas grid: manifest -> (split, family, fraction, atlas) cells -> ``run_baseline`` commands.

Manifest (YAML)::

    name: cv5                    # label of the collated output
    method: code_resp            # retrieval-baseline provider used for every cell
    nested: true                 # assert per-family train lines grow by inclusion with fraction
    decode: true                 # optional (default true): false omits the atlas-free decode cells
    k_grid: [5, 20, 50, 100]     # optional: --k-grid for kNN commands
    tau_grid: [0.03, 0.1, uniform]   # optional: --tau-grid for kNN commands
    splits:
      <split_id>:
        atlases: {full: <run dir>, small: <run dir>}    # "own" (the scored run's lines) is implicit
        runs:
          crest: {0.08: <run dir>, 0.28: ..., 1.0: <run dir>}
          mse:   {...}
          wmse:  {...}

All paths absolute. Within a split every run and atlas run must share the val/test lines (both arms)
and every run the same test query index. A cell whose atlas lines equal the scored run's own lines
is not recomputed: it points at the ``own`` cell's output (``compute=False``).

Outputs: ``<runs_root>/<split>/<family>/<basename(run)>/<method>/<atlas>`` for kNN cells, and once per
run an atlas-free decode cell (``kind="decode"``) at ``<runs_root>/<split>/<family>/<basename(run)>/decode``
(scored by ``crest.eval.atlas.score_decode``).

    $PY -m crest.eval.atlas.grid --manifest M --runs-root R --list            # validates (at submission)
    $PY -m crest.eval.atlas.grid --manifest M --runs-root R --index 3 [--device cuda] [--no-validate]
    $PY -m crest.eval.atlas.grid --manifest M --runs-root R --only decode --list   # knn (default) | decode | all
"""
from __future__ import annotations

import argparse
import functools
import os
import shlex
from dataclasses import dataclass

import yaml

from crest.eval.atlas.spec import OWN, AtlasSpec, train_lines
from crest.eval.baselines_knn import data as D
from crest.eval.baselines_knn.manifest import _test_queries

HELD_KEYS = tuple(f"{p}_{r}_cell_lines" for p in D.MODALITY_PREFIX.values() for r in ("val", "test"))


@dataclass
class Cell:
    split: str
    family: str
    fraction: float          # manifest label; the realized fraction is read from splits.json at collation
    run: str
    atlas: str
    atlas_from: str | None
    atlas_id: str
    atlas_fraction: float
    out: str
    compute: bool
    kind: str = "knn"        # "knn" (run_baseline) | "decode" (atlas-free decode reference, score_decode)


@functools.lru_cache(maxsize=None)
def _splits(path: str) -> dict:
    return D.read_splits(path)


def _held(splits: dict) -> dict:
    return {k: sorted(splits.get(k, []) or []) for k in HELD_KEYS}


def _lineset(splits: dict) -> set:
    return {(m, c) for m, v in train_lines(splits).items() for c in v}


def _check_scoring_options(m: dict) -> None:
    """Validate the optional manifest keys ``k_grid``, ``tau_grid``, ``decode``."""
    if "decode" in m and not isinstance(m["decode"], bool):
        raise ValueError(f"manifest decode must be a bool (got {m['decode']!r})")
    if "k_grid" in m:
        ks = m["k_grid"]
        if (not isinstance(ks, list) or not ks
                or any(isinstance(k, bool) or not isinstance(k, int) or k < 1 for k in ks)):
            raise ValueError(f"manifest k_grid must be a non-empty list of ints >= 1 (got {ks!r})")
        if len(set(ks)) != len(ks):
            raise ValueError(f"manifest k_grid has duplicates: {ks!r}")
    if "tau_grid" in m:
        ts = m["tau_grid"]
        if not isinstance(ts, list) or not ts:
            raise ValueError(f"manifest tau_grid must be a non-empty list (got {ts!r})")
        norm = []
        for t in ts:
            if t is None or t == "uniform":
                norm.append(None)
            elif isinstance(t, (int, float)) and not isinstance(t, bool) and t > 0:
                norm.append(float(t))
            else:
                raise ValueError(f"manifest tau_grid entries must be positive numbers or 'uniform'/null "
                                 f"(got {t!r} in {ts!r})")
        if len(set(norm)) != len(norm):
            raise ValueError(f"manifest tau_grid has duplicates: {ts!r}")


def load(path: str, validate: bool = True) -> dict:
    with open(path) as f:
        m = yaml.safe_load(f)
    for sid, sp in m["splits"].items():
        for fam, by_frac in sp["runs"].items():
            norm = {float(k): v for k, v in by_frac.items()}
            if len(norm) != len(by_frac):
                raise ValueError(f"split {sid} {fam}: duplicate fraction keys after float normalization")
            sp["runs"][fam] = norm
    _check_scoring_options(m)
    if not validate:
        return m
    for sid, sp in m["splits"].items():
        atlases = sp.get("atlases") or {}
        if OWN in atlases:
            raise ValueError(f"split {sid}: atlas name '{OWN}' is reserved (implicit)")
        paths = [r for fam in sp["runs"].values() for r in fam.values()] + list(atlases.values())
        rel = [p for p in paths if not os.path.isabs(str(p))]
        if rel:
            raise ValueError(f"split {sid}: run paths must be absolute, got {rel}")
        helds = {p: _held(_splits(p)) for p in paths}
        ref = next(iter(helds.values()))
        bad = [p for p, h in helds.items() if h != ref]
        if bad:
            raise ValueError(f"split {sid}: val/test lines differ across runs: {bad}")
        runs = [r for fam in sp["runs"].values() for r in fam.values()]
        queries = {r: _test_queries(r) for r in runs}
        q0 = next(iter(queries.values()))
        diff = [r for r, q in queries.items() if q != q0]
        if diff:
            raise ValueError(f"split {sid}: test query index differs across runs: {diff}")
        if m.get("nested"):
            for fam, by_frac in sp["runs"].items():
                fracs = sorted(by_frac)
                sets = [_lineset(_splits(by_frac[f])) for f in fracs]
                for f_lo, lo, hi in zip(fracs, sets, sets[1:]):
                    if not lo <= hi:
                        raise ValueError(f"split {sid} {fam}: train lines at fraction {f_lo} are not nested "
                                         f"in the next fraction's ({sorted(lo - hi)} missing)")
    return m


def cells(m: dict, *, runs_root: str) -> list[Cell]:
    if not os.path.isabs(runs_root):
        raise ValueError(f"runs_root must be absolute (got {runs_root!r})")
    method = m["method"]
    out: list[Cell] = []
    for sid, sp in m["splits"].items():
        for fam, by_frac in sp["runs"].items():
            for frac in sorted(by_frac):
                run = by_frac[frac]
                splits = _splits(run)
                base = f"{runs_root}/{sid}/{fam}/{os.path.basename(os.path.normpath(run))}/{method}"
                own = AtlasSpec(OWN).resolve(splits)
                out.append(Cell(sid, fam, float(frac), run, OWN, None, own.atlas_id, own.fraction(),
                                f"{base}/{OWN}", True))
                for name, arun in (sp.get("atlases") or {}).items():
                    r = AtlasSpec(name, arun).resolve(splits)
                    same = r.is_own(splits)
                    out.append(Cell(sid, fam, float(frac), run, name, arun, r.atlas_id, r.fraction(),
                                    f"{base}/{OWN}" if same else f"{base}/{name}", not same))
                if m.get("decode", True):
                    out.append(Cell(sid, fam, float(frac), run, "none", None, "", None,
                                    f"{runs_root}/{sid}/{fam}/{os.path.basename(os.path.normpath(run))}/decode",
                                    True, "decode"))
    computed: dict[str, Cell] = {}
    for c in out:
        if c.compute:
            if c.out in computed:
                o = computed[c.out]
                raise ValueError(f"two computed cells share out {c.out}: "
                                 f"({o.split},{o.family},{o.fraction},{o.atlas}) and "
                                 f"({c.split},{c.family},{c.fraction},{c.atlas})")
            computed[c.out] = c
    for c in out:
        if not c.compute and c.out not in computed:
            raise ValueError(f"non-computed cell points at missing out {c.out}")
    return out


def _tau_str(t) -> str:
    return "uniform" if t is None or str(t).lower() == "uniform" else str(t)


def command(cell: Cell, *, method: str, device: str = "cpu", extra: list[str] | None = None,
            k_grid=None, tau_grid=None) -> list[str]:
    if cell.kind == "decode":
        return ["-m", "crest.eval.atlas.score_decode", "--run", cell.run, "--out", cell.out] + list(extra or [])
    cmd = ["-m", "crest.eval.baselines_knn.run_baseline", "--method", method, "--run", cell.run,
           "--out", cell.out, "--device", device, "--rank"]
    if cell.atlas_from is not None:
        cmd += ["--atlas-from", cell.atlas_from, "--atlas-name", cell.atlas]
    if k_grid:
        cmd += ["--k-grid"] + [str(int(k)) for k in k_grid]
    if tau_grid:
        cmd += ["--tau-grid"] + [_tau_str(t) for t in tau_grid]
    return cmd + list(extra or [])


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--runs-root", required=True)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--no-validate", action="store_true", help="skip cross-run checks (Slurm array tasks)")
    ap.add_argument("--only", choices=["knn", "decode", "all"], default="knn",
                    help="which computed cells --list/--index range over (default knn)")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--list", action="store_true")
    g.add_argument("--index", type=int)
    a, extra = ap.parse_known_args(argv)
    m = load(a.manifest, validate=not a.no_validate)
    todo = [c for c in cells(m, runs_root=a.runs_root) if c.compute and a.only in ("all", c.kind)]
    if a.list:
        for i, c in enumerate(todo):
            print(i, c.split, c.family, c.fraction, c.atlas, c.out, sep="\t")
    else:
        if not 0 <= a.index < len(todo):
            raise SystemExit(f"--index {a.index} out of range: {len(todo)} computed cells")
        print(shlex.join(command(todo[a.index], method=m["method"], device=a.device, extra=extra,
                                 k_grid=m.get("k_grid"), tau_grid=m.get("tau_grid"))))


if __name__ == "__main__":
    main()
