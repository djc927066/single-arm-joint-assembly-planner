"""Whole-pipeline time before / after the merged preparation, from empty caches, on one model.

    python -X utf8 -m lattice_joint.merged.compare --model triangular_frame8 --mode before
    python -X utf8 -m lattice_joint.merged.compare --model triangular_frame8 --mode after
before = the original code, unchanged, run as the three commands a user runs:
         sga_orders.py (S/G/A + orders), lattice_joint.run_before (instance, lattice, prices, search),
         lattice_joint.validate (rebuilds the instance from the IK cache, then validates)
after  = lattice_joint.run --catalogue lazy --search lattice (merged preparation, search and validation; pinned to
         the configuration this comparison was made for, since lattice_joint.run's defaults changed on 2026-11-22)
Caches and outputs go to a new timestamped lattice_joint/merged/_out/<model>_<mode>_<timestamp>/
directory. Both modes build everything; existing caches and results are preserved.
Output: summary.json in that directory. Timings exclude interpreter startup and runtime import.
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime
import sys
from pathlib import Path
from time import perf_counter

from curobo_bridge.runtime import prepare

prepare()

HERE = Path(__file__).resolve().parent
PROBLEMS = []                       # Problem.timing of every Problem built in this process


def _record_problems():
    import joint_search.problem as jp
    base = jp.Problem

    class Timed(base):
        def __init__(self, *a, **kw):
            super().__init__(*a, **kw)
            PROBLEMS.append(dict(self.timing))
    jp.Problem = Timed


def before(model, root):
    import joint_search.screen as screen
    import lattice_joint.instance as instance
    import lattice_joint.run_before as lrun
    import lattice_joint.validate as lval
    import experiments.bls_all_orders_20261031.sga_orders as sga
    screen.CACHE = root / "ik"
    self0, seat0 = instance.mesh_self_checks, instance.mesh_seat_checks
    instance.mesh_self_checks = lambda pb, cache_dir=None: self0(pb, root / "mesh")
    instance.mesh_seat_checks = lambda pb, orders, keep, cache_dir=None: seat0(pb, orders, keep, root / "mesh")
    out = root / "out"
    out.mkdir(parents=True, exist_ok=True)
    sga.OUT = lrun.OUT = lval.OUT = out
    T = {}
    t = perf_counter()
    argv, sys.argv = sys.argv, ["sga_orders", "--model", model]
    try:
        sga.main()
    finally:
        sys.argv = argv
    T["sga"] = perf_counter() - t
    t = perf_counter()
    lrun.main(["--model", model, "--quiet"])
    T["run"] = perf_counter() - t
    t = perf_counter()
    gp = ",".join(str(v) for v in instance.default_center(model))
    lval.main(["--model", model, "--goal-pos", gp])
    T["validate"] = perf_counter() - t
    T["total"] = T["sga"] + T["run"] + T["validate"]
    res = json.loads((out / f"{model}.json").read_text(encoding="utf-8"))
    val = json.loads((out / f"{model}_validated.json").read_text(encoding="utf-8"))
    sg = json.loads((out / f"sga_orders_{model}.json").read_text(encoding="utf-8"))
    return dict(model=model, U=res["U"], order=res["order"], layout=res["layout"], root=res["root"],
                root_plain=res.get("root_plain"), pops=res["stats"]["pops"], n_orders=res["n_orders"],
                validated=dict(passed=val["passed"], time=[t["time"] for t in val["tries"]]),
                sga=dict(best=sg["best"], best_xi=sg["best_xi"], edges=len(sg["edges"])),
                seconds=dict(T, run_parts=res["seconds"], problems=PROBLEMS))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default="triangular_frame8")
    ap.add_argument("--mode", choices=("before", "after"), required=True)
    ap.add_argument("--no-overlap", action="store_true", help="after: contact pairs after the IK catalogue, not during")
    a = ap.parse_args(argv)
    root = HERE / "_out" / f"{a.model}_{a.mode}_{datetime.now():%Y%m%d_%H%M%S_%f}"
    root.mkdir(parents=True, exist_ok=False)
    _record_problems()
    t = perf_counter()
    if a.mode == "before":
        r = before(a.model, root)
    else:
        from ..run import main as run_main
        args = ["--model", a.model, "--quiet", "--catalogue", "lazy", "--search", "lattice",
                "--cache-dir", str(root / "cache"), "--output-dir", str(root / "out")]
        if a.no_overlap:
            args.append("--no-overlap")
        code = run_main(args)
        r = json.loads((root / "out" / f"{a.model}.json").read_text(encoding="utf-8"))
        r["exit_code"] = code
        r["seconds"]["problems"] = PROBLEMS
    r["wall_s"] = perf_counter() - t
    f = root / "summary.json"
    f.write_text(json.dumps(r, indent=1, default=float), encoding="utf-8")
    print(f"-> {f}  wall {r['wall_s']:.0f}s", flush=True)
    return 0 if (r.get("validated") or {}).get("passed") else 1


if __name__ == "__main__":
    sys.exit(main())
