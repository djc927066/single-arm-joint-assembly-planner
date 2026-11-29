"""What the in-node DP of the joint-time search computes, on the root node of a cached instance (for explaining it).

    python -X utf8 -m experiments.spacetime_conflict.explain_dp --model triangular_frame6 --cache <dir>
Prints the lattice, the DP plan step by step with its running cost, the best first step per part, the best plan
under each fixed order (DP restricted to that order) and the work done. Output: _out/<model>_dp_explain.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np

OUT = Path(__file__).resolve().parent / "_out"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--cache", required=True)
    a = ap.parse_args()
    from lattice_joint.lattice import Lattice
    from lattice_joint.merged.pipeline import build_instance
    from .time_search import TimeConflictSearch, TimeCost
    inst = build_instance(a.model, Path(a.cache))[0]
    lat = Lattice(inst).build()
    O = inst.O
    tc = TimeCost(inst)
    s = TimeConflictSearch(inst, lat, tc)
    root = tuple(s.new_dom(np.arange(len(s.opose[p]))) for p in s.ids)
    nm = lambda S: "{" + ",".join(sorted(s.Sset[S])) + "}"
    states = sorted({S for S, _, _, S2 in s.arcs} | {S2 for _, _, _, S2 in s.arcs}, key=lambda S: len(s.Sset[S]))
    print(f"lattice: {len(states)} states, {len(s.arcs)} (S, last, p) arcs")
    for k in range(len(inst.ids) + 1):
        print(f"  |S|={k}: " + "  ".join(nm(S) for S in states if len(s.Sset[S]) == k))

    t = perf_counter()
    f, plan, _ = s.dp(root, frozenset())
    t_dp = perf_counter() - t
    print(f"\nroot DP: {f:.3f} s in {1000 * t_dp:.1f} ms")
    run, prev, S, steps = 0.0, None, (), []
    for p, o in plan:
        x, g = int(s.opose[p][o]), int(s.og[p][o])
        tr = float(tc.home[p][o] if prev is None else tc.tr[prev[0], p][s.og[prev[0]][prev[1]], o])
        own = float(tc.own[p][o])
        n_ok = int(s.base(S, p).sum())
        run += tr + own
        steps.append(dict(part=p, pose=O["poses"][p][x], grasp=g, transit=tr, own=own, running=run, usable=n_ok))
        print(f"  {nm(S):24s} + {p:8s} pose {O['poses'][p][x].split(',yaw')[0]:>14s} grasp {g:4d}:"
              f" transit {tr:.3f} + own {own:.3f} -> {run:.3f}   ({n_ok} of {len(s.opose[p])} options usable here)")
        prev = (p, o)
        S = _next(s, S, p)
    back = float(tc.back[prev[0]][s.og[prev[0]][prev[1]]])
    print(f"  return HOME {back:.3f} -> {run + back:.3f}")

    print("\nfirst step alone (HOME -> part, its best option):")
    first = {}
    for p in inst.ids:
        ok = np.flatnonzero(s.base((), p))
        if len(ok):
            c = tc.home[p][ok] + tc.own[p][ok]
            first[p] = float(c.min())
            print(f"  {p:8s} {first[p]:.3f} s  (best of {len(ok)} options)")

    # best plan under each fixed order: DP with that order as precedence
    orders = sorted({tuple(o) for o in inst.orders}) if hasattr(inst, "orders") else []
    per = []
    for od in orders:
        prec = frozenset((od[i], od[i + 1]) for i in range(len(od) - 1))
        c, pl, _ = s.dp(root, prec)
        per.append((float(c), list(od)))
    per.sort()
    print(f"\nbest cost under each of the {len(per)} orders (DP restricted to the order):")
    for c, od in per[:6]:
        print(f"  {c:.3f}  {' > '.join(od)}")
    print("  ...")
    for c, od in per[-2:]:
        print(f"  {c:.3f}  {' > '.join(od)}")

    work = 0
    for S0, last, p, S2 in s.arcs:
        n_opt = int(s.base(S0, p).sum())
        n_g = 1 if last is None else len(O["gl"][last])
        work += n_opt * n_g
    n_pose = {p: len(O["poses"][p]) for p in inst.ids}
    n_opt = {p: len(s.opose[p]) for p in inst.ids}
    lay = float(np.prod([float(v) for v in n_pose.values()]))
    full = float(np.prod([float(v) for v in n_opt.values()]))
    print(f"\nwork: {work:,} (grasp of last part, option) pairs evaluated over all arcs;"
          f" brute force would be {len(per)} orders x {lay:.2e} layouts x grasps = {len(per) * full:.2e} plans")
    (OUT / f"{a.model}_dp_explain.json").write_text(json.dumps(dict(
        root=f, dp_ms=1000 * t_dp, steps=steps, first=first, per_order=per, work=work,
        brute_force=len(per) * full, states=[nm(S) for S in states]), indent=1), encoding="utf-8")


def _next(s, S, p):
    for S0, _, q, S2 in s.arcs:
        if S0 == S and q == p:
            return S2
    raise KeyError((S, p))


if __name__ == "__main__":
    main()
