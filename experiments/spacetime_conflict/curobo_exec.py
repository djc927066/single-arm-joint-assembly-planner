"""Old vs new layout executed on cuRobo paths only, repeated.

    python -X utf8 -m experiments.spacetime_conflict.curobo_exec --model castle10 --cache <dir> [--repeats 5] [--light]
Plans: _out/<model>_time.json -> "euclid" (Euclidean optimum, the mainline objective) and "time" (joint-time optimum).
The mainline validation executes a free segment along its straight joint line whenever that line is collision-free
(time = the lower bound) and uses cuRobo only for the others. Here EVERY transit / transfer / return segment is planned
by cuRobo (full planner with its time-optimal fine-tune unless --light, the pipeline's light TrajOpt pass) and executed
along that path, re-timed with topp (same joint velocity / acceleration limits as the bound); the fixed motions (descent,
grasp, lift, insertion, release, retreat) are the same as in the mainline. The whole execution is then mesh-checked.
Grasps: the validation's DP on the joint-time bound, a grasp whose segment fails is banned and the DP re-run (as in
lattice_joint.merged.pipeline.validate). Repeats alternate the two plans, each with a fresh segment cache and seed.
Output: _out/<model>_curobo.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import numpy as np

OUT = Path(__file__).resolve().parent / "_out"


def run_once(pb, inst, plan, ref, seed, tries=5, keep=None):
    """keep: dict, filled with the Validator, node and accepted result of the plan that passed (for the replay)"""
    import torch
    from joint_search.validate import Validator
    from lattice_joint.validate import choose_grasps, usable_grasps

    class CuroboOnly(Validator):
        def _straight_free(self, s):          # never take the straight line: execute the cuRobo path
            return False

    torch.manual_seed(seed)
    np.random.seed(seed)
    O = inst.O
    steps = [(q, O["poses"][q][x]) for q, x in plan]
    cands = [usable_grasps(inst, list(plan), k) for k in range(len(plan))]
    val, banned = CuroboOnly(pb, ref), set()
    t = perf_counter()
    for attempt in range(tries):
        gs, lb = choose_grasps(pb, steps, cands, banned)
        if gs is None:
            break
        node = SimpleNamespace(suffix=[(q, x, g) for (q, x), g in zip(steps, gs)])
        ok, total, rows, crows = val.validate(node)
        if ok:
            if keep is not None:
                keep.update(val=val, node=node, accepted=(ok, total, rows, crows))
            free = [r for r in rows if r["kind"] != "fixed"]
            return dict(ok=True, time=float(total), lb=float(lb), grasps=gs, attempt=attempt + 1,
                        free_time=float(sum(r["value"] for r in free)), free_lb=float(sum(r["lb"] for r in free)),
                        fixed_time=float(sum(r["value"] for r in rows if r["kind"] == "fixed")),
                        segments=[dict(kind=r["kind"], part=r["part"], lb=r["lb"], curobo=r["value"]) for r in free],
                        wall_s=perf_counter() - t, stats={k: v for k, v in val.stats.items() if k != "retried_segments"})
        idx = {q: k for k, (q, _) in enumerate(steps)}
        bad = [r for r in rows if r["kind"] != "fixed" and not np.isfinite(r["planned"])] + [r for r in crows if not r["ok"]]
        hit = [r for r in bad if r["part"] is not None]
        for r in hit:
            banned.add((idx[r["part"]], gs[idx[r["part"]]]))
        if not hit:
            break
    return dict(ok=False, wall_s=perf_counter() - t)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--cache", required=True)
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--light", action="store_true", help="the pipeline's light TrajOpt pass instead of the full planner")
    ap.add_argument("--pipeline", nargs=2, metavar=("EUCLID_JSON", "TIME_JSON"),
                    help="plans from two lattice_joint.run outputs (mainline, full_time) instead of _out/<model>_time.json")
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    from lattice_joint.merged.pipeline import build_instance
    from lazy_cost.refine import CuroboRefiner
    inst = build_instance(a.model, Path(a.cache))[0]
    pb = inst.pb
    if a.pipeline:
        P = [json.loads(Path(f).read_text(encoding="utf-8")) for f in a.pipeline]
        for p in P:          # pose indices must refer to this instance's candidates
            assert all(inst.O["poses"][q][int(x)] == key for q, x, key in p["layout"]), "pose keys differ from this cache"
        plans = {n: [(q, int(x)) for q, x, _ in p["layout"]] for n, p in zip(("euclid", "time"), P)}
        d = {"euclid": dict(time_lb=P[0]["validated"]["tries"][0]["lb"], validated=P[0]["validated"]["result"]),
             "time": dict(U=P[1]["U"], validated=P[1]["validated"]["result"])}
    else:
        d = json.loads((OUT / f"{a.model}_time.json").read_text(encoding="utf-8"))
        plans = {"euclid": [(q, int(x)) for q, x in d["euclid"]["plan"]], "time": [(q, int(x)) for q, x in d["time"]["plan"]]}
    kw = {} if a.light else dict(fast=None)
    ref = CuroboRefiner(pb.chk, detax=False, **kw)
    for p in pb.ids:
        ref.fit(p)
    out = dict(model=a.model, planner="light" if a.light else "full", runs={k: [] for k in plans},
               lb={"euclid": d["euclid"]["time_lb"], "time": d["time"]["U"]},
               mainline_validated={k: (d[k].get("validated") or {}).get("time") for k in plans})
    for r in range(a.repeats):
        for name, plan in plans.items():
            res = run_once(pb, inst, plan, ref, seed=1000 * r + (name == "time"))
            out["runs"][name].append(res)
            print(f"{a.model} run {r + 1} {name:6s}: " + (f"executed {res['time']:.3f} s (free {res['free_time']:.3f} vs"
                  f" bound {res['free_lb']:.3f}, fixed {res['fixed_time']:.3f}), grasp try {res['attempt']},"
                  f" {res['wall_s']:.1f}s" if res["ok"] else f"FAILED ({res['wall_s']:.1f}s)"), flush=True)
    summ = {}
    for name, runs in out["runs"].items():
        t = np.array([x["time"] for x in runs if x["ok"]])
        summ[name] = dict(n_ok=int(len(t)), n=len(runs), mean=float(t.mean()) if len(t) else None,
                          std=float(t.std()) if len(t) else None, min=float(t.min()) if len(t) else None,
                          max=float(t.max()) if len(t) else None)
    out["summary"] = summ
    if summ["euclid"]["mean"] and summ["time"]["mean"]:
        out["summary"]["gain"] = 1 - summ["time"]["mean"] / summ["euclid"]["mean"]
    print(json.dumps(out["summary"], indent=1), flush=True)
    tag = ("_light" if a.light else "") + (f"_{a.tag}" if a.tag else "")
    (OUT / f"{a.model}_curobo{tag}.json").write_text(json.dumps(out, indent=1, default=float), encoding="utf-8")


if __name__ == "__main__":
    main()
