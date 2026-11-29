"""Step-by-step trace of the joint-time space-time conflict search on a cached instance (for explaining it).

    python -X utf8 -m experiments.spacetime_conflict.trace_search --model triangular_frame6 --cache <dir>
Prints, per pop: the node's bound, the DP's plan (order, table pose, grasp), the first conflict and the children's
bounds. Same search as full_time.py, without an incumbent (U0 = inf), so every child is listed.
Output: _out/<model>_trace.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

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
    ev = []

    class Trace(TimeConflictSearch):
        def dp(self, doms, prec):
            r = super().dp(doms, prec)
            f, plan, plain = r
            sizes = {p: int(len(self.doms[doms[self.pi[p]]])) for p in self.ids}
            ev.append(dict(ev="dp", f=float(f), sizes=sizes, prec=sorted(prec),
                           plan=None if plan is None else [self._row(p, o) for p, o in plan]))
            return r

        def _row(self, p, o):
            x = int(self.opose[p][o])
            return dict(part=p, pose=x, key=O["poses"][p][x], grasp=int(self.og[p][o]), own=float(self.own_o[p][o]))

        def first_conflict(self, doms, plan):
            c, xs = super().first_conflict(doms, plan)
            row = None
            if c is not None:
                if c[0] == "fp":
                    row = dict(kind="footprint", p=plan[c[1]][0], q=plan[c[2]][0])
                else:
                    row = dict(kind="blocking", p=plan[c[1]][0], q=plan[c[3]][0])
            ev.append(dict(ev="check", plan=[p for p, _ in plan], conflict=row))
            return c, xs

        def children(self, doms, prec, plan, xs, c):
            out = super().children(doms, prec, plan, xs, c)
            ev.append(dict(ev="branch", kinds=[k for _, _, k in out]))
            return out

    s = Trace(inst, lat, tc)
    U, plan, st = s.run()
    n_opt = {p: int(len(s.opose[p])) for p in s.ids}
    print(f"options per part: {n_opt}; lattice orders {len(inst.orders) if hasattr(inst, 'orders') else '?'}")
    pop = 0
    for e in ev:
        if e["ev"] == "dp":
            if e["plan"] is None:
                print(f"    dp: infeasible  sizes {e['sizes']}")
                continue
            print(f"    dp bound {e['f']:.3f} s  order {[r['part'] for r in e['plan']]}  "
                  f"poses {[r['key'].split(',yaw')[0] for r in e['plan']]}  prec {e['prec']}  sizes {e['sizes']}")
        elif e["ev"] == "check":
            pop += 1
            print(f"pop {pop}: plan {e['plan']} -> conflict {e['conflict']}")
        else:
            print(f"  branch into {e['kinds']}")
    print(f"result {U:.4f} s, plan {plan}; stats {dict(st)}")
    (OUT / f"{a.model}_trace.json").write_text(json.dumps(dict(events=ev, U=U, options=n_opt, stats=dict(st)),
                                                          indent=1, default=float), encoding="utf-8")


if __name__ == "__main__":
    main()
