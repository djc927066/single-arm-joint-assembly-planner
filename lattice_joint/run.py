"""Default full pipeline: preparation, joint search and motion validation.

    python -X utf8 -m lattice_joint.run --model triangular_frame6 --quiet
Since 2026-11-22 the defaults are the reordered IK catalogue and the joint-time space-time conflict search.
Previous mainline (2026-11-10 .. 2026-11-22, lazy catalogue + Euclidean lattice search with table prices):
    python -X utf8 -m lattice_joint.run --model triangular_frame6 --quiet --catalogue lazy --search lattice
The original search entry (before the merged preparation) is preserved as python -m lattice_joint.run_before.
"""
from __future__ import annotations
import argparse
import json
import sys
from pathlib import Path
from time import perf_counter
from curobo_bridge.runtime import prepare

# Kept for legacy validate.py and callers importing the original output location.
OUT = Path(__file__).resolve().parent / "_output"
FRAME = {"post_A": "A", "post_B": "B", "post_C": "C", "beam_AB": "AB", "beam_BC": "BC", "beam_CA": "CA"}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default="triangular_frame6")
    ap.add_argument("--goal-pos", default=None)
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--quiet", action="store_true")
    ap.add_argument("--search", choices=("time", "lattice"), default="time",
                    help="time: joint-time space-time conflict search (default); lattice: previous Euclidean search")
    ap.add_argument("--catalogue", choices=("reordered", "lazy"), default="reordered",
                    help="reordered: IK catalogue with the checks before the pick IK (default); lazy: previous one")
    ap.add_argument("--no-merge", action="store_true")
    ap.add_argument("--no-prices", action="store_true")
    ap.add_argument("--no-self-mesh", action="store_true")
    ap.add_argument("--no-overlap", action="store_true")
    ap.add_argument("--chunk", type=int, default=8)
    ap.add_argument("--cap", type=int, default=5_000_000)
    ap.add_argument("--min-free-gb", type=float, default=2.5)
    ap.add_argument("--tries", type=int, default=5)
    ap.add_argument("--cache-dir", type=Path, default=OUT.parent / "_cache" / "merged")
    ap.add_argument("--output-dir", type=Path, default=OUT / "after")
    a = ap.parse_args(argv)
    if min(a.k, a.chunk, a.cap, a.tries) < 1:
        ap.error("k, chunk, cap and tries must be positive")
    if a.no_self_mesh and a.catalogue != "lazy":
        ap.error("--no-self-mesh needs --catalogue lazy (the reordered catalogue runs the mesh checks itself)")
    center = None if a.goal_pos is None else tuple(float(v) for v in a.goal_pos.split(","))
    if center is not None and len(center) != 3:
        ap.error("goal-pos must contain x,y,z")
    started = perf_counter()
    prepare()
    from .merged.pipeline import run
    result = run(a.model, a.cache_dir, k=a.k, overlap=not a.no_overlap,
                 cap=a.cap, min_free_gb=a.min_free_gb, goal_pos=center,
                 self_mesh=not a.no_self_mesh, prices=not a.no_prices,
                 merge=not a.no_merge, chunk=a.chunk, verbose=not a.quiet, tries=a.tries,
                 search=a.search, catalogue=a.catalogue)
    result["wall_s"] = perf_counter() - started
    result["config"] = {k: str(v) if isinstance(v, Path) else v for k, v in vars(a).items()}
    a.output_dir.mkdir(parents=True, exist_ok=True)
    path = a.output_dir / f"{a.model}.json"
    path.write_text(json.dumps(result, indent=1, default=float), encoding="utf-8")
    passed = bool(result.get("validated") and result["validated"]["passed"])
    print(f"-> {path}; full pipeline {result['wall_s']:.1f}s; validation {'PASSED' if passed else 'FAILED'}", flush=True)
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
