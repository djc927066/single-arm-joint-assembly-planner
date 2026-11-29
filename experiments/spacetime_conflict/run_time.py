"""Joint-time cost: space-time conflict search vs "Euclidean search, then grasps" on a cached instance.

    python -X utf8 -m experiments.spacetime_conflict.run_time --model triangular_frame6 --cache <dir> [--validate]
1. the Euclidean optimum (from _out/<model>_stc*.json, found by run.py) gets its best grasps by the validation's DP
   (lattice_joint.validate.choose_grasps, same joint-time lower bound): this is what the pipeline does today;
2. TimeConflictSearch minimises the same joint-time bound over order x layout x grasp, exactly; its incumbent
   U0 is the better of (1) and the reverse-greedy Euclidean plan with its best grasps;
3. --validate: both plans through the mainline validation (cuRobo + mesh check), real executed time.
Output: _out/<model>_time.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np

OUT = Path(__file__).resolve().parent / "_out"


def best_grasps(inst, plan):
    """plan [(p, pose index)] -> (catalogue grasps, joint-time bound) by the validation's DP"""
    from lattice_joint.validate import choose_grasps, usable_grasps
    O = inst.O
    steps = [(q, O["poses"][q][x]) for q, x in plan]
    cands = [usable_grasps(inst, list(plan), k) for k in range(len(plan))]
    gs, lb = choose_grasps(inst.pb, steps, cands, set())
    return gs, float(lb)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--cache", required=True)
    ap.add_argument("--cap", type=int, default=2_000_000)
    ap.add_argument("--validate", action="store_true")
    a = ap.parse_args()
    from lattice_joint.lattice import Lattice
    from lattice_joint.merged.pipeline import build_instance
    from lattice_joint.search import LatticeSearch
    from .time_search import TimeConflictSearch, TimeCost
    t = perf_counter()
    inst = build_instance(a.model, Path(a.cache))[0]
    lat = Lattice(inst).build()
    load_s = perf_counter() - t
    t = perf_counter()
    tc = TimeCost(inst)
    tc_s = perf_counter() - t
    print(f"time tables {tc_s:.1f}s", flush=True)
    O = inst.O
    eu = None
    for tag in ("_stc_prices", "_stc"):
        f = OUT / f"{a.model}{tag}.json"
        if f.exists():
            d = json.loads(f.read_text(encoding="utf-8"))
            eu = dict(U=d["U"], plan=[(q, int(x)) for q, x in d["plan"]])
            break
    out = dict(model=a.model, load_s=load_s, time_tables_s=tc_s)
    U0, plan0 = np.inf, None
    if eu is not None:
        gs, lb = best_grasps(inst, eu["plan"])
        eu.update(grasps=gs, time_lb=lb)
        out["euclid"] = eu
        print(f"Euclidean optimum {eu['U']:.4f} m -> with its best grasps joint-time bound {lb:.4f} s", flush=True)
        U0 = lb
    _, dplan = LatticeSearch(inst, lat).dive()
    if dplan is not None:
        gs, lb = best_grasps(inst, list(dplan))
        out["dive_time_lb"] = lb
        print(f"reverse-greedy Euclidean plan with its best grasps: {lb:.4f} s", flush=True)
        U0 = min(U0, lb)
    t = perf_counter()
    g0 = dict(inst.geo.st)
    s = TimeConflictSearch(inst, lat, tc, U0=U0 + 1e-6, cap=a.cap)     # + 1e-6: a tie with U0 is still found
    U, plan, st = s.run()
    secs = perf_counter() - t
    gs_ = {k: inst.geo.st[k] - g0.get(k, 0) for k in inst.geo.st}
    if plan is None or not isinstance(plan[0][1], (int, np.integer)) or st.get("complete", 0) == 0:
        print(f"no better plan than U0 {U0:.4f} (or capped): {dict(st)}", flush=True)
        out["time"] = dict(U=U, improved=False, stats=dict(st), search_s=secs, geometry=gs_)
    else:
        # the search returns (part, pose); recover the options from the last DP plan through a rerun of first_conflict
        # is unnecessary: rebuild the grasps by the validation DP on the same layout and check they tie
        gs, lb = best_grasps(inst, list(plan))
        print(f"time search: U {U:.4f} s (validation DP on its layout {lb:.4f} s); order {[q for q, _ in plan]}", flush=True)
        print(f"  search {secs:.1f}s, geometry {gs_}", flush=True)
        print(f"  {dict(st)}", flush=True)
        out["time"] = dict(U=U, lb_check=lb, plan=[[q, int(x)] for q, x in plan], grasps=gs, search_s=secs,
                           geometry=gs_, stats={k: (float(v) if isinstance(v, (float, np.floating)) else v) for k, v in st.items()})
    if a.validate:
        from lattice_joint.merged.pipeline import validate
        for name in ("euclid", "time"):
            r = out.get(name)
            if r and r.get("plan"):
                v, _ = validate(inst, [(q, int(x)) for q, x in r["plan"]])
                r["validated"] = dict(passed=v["passed"], time=(v["result"] or {}).get("time"),
                                      planned=(v["result"] or {}).get("planned"))
                print(f"  {name}: validation {r['validated']}", flush=True)
    OUT.mkdir(exist_ok=True)
    (OUT / f"{a.model}_time.json").write_text(json.dumps(out, indent=1, default=float), encoding="utf-8")


if __name__ == "__main__":
    main()
