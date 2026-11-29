"""Old two-pass goal-side mesh checks (self, then seat) vs the merged one-pass check (reordered.goal_mesh_checks):
same verdicts? how much faster? Same goal configurations for both (catalogue of a cached instance).

    python -X utf8 -m experiments.ik_pipeline.check_goal_mesh --model castle10 --cache <cache dir of a merged run>
"""
from __future__ import annotations

import argparse
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import numpy as np


def two_pass(ns, goal, orders):
    """the previous reordered.goal_mesh_checks: self (only p, open) then seat (holding p, then p seated)."""
    from joint_search.wrs_check import MeshWorld
    sc = ns.scene
    W, G = MeshWorld(ns), sc.grasps()
    before = {p: set(ns.ids) for p in ns.ids}
    for o in orders:
        for i, p in enumerate(o):
            before[p] &= set(o[:i])
    ok = {}
    for p in ns.ids:
        inst = sorted(before[p])
        for g, v in goal[p].items():
            W.set([], {}, None, None)
            W.obs = [W._pose(W._cm, p, sc.goal[p])]
            if not (W.free(np.stack([v["ins"]]))[0] and W.free(np.stack([v["ins"], v["retreat"]]))[0]):
                ok[p, g] = False
                continue
            jaw = ns.jaw_all[p][g] if ns.close_fingers else None
            W.set(inst, {}, (p, G[p][g][0], v["preins"]), jaw, ("installed",))
            f = W.free(np.stack([v["preins"], v["ins"]]))[0]
            if f:
                W.set(inst + [p], {}, None, None)
                f = W.free(np.stack([v["ins"]]))[0] and W.free(np.stack([v["ins"], v["retreat"]]))[0]
            ok[p, g] = bool(f)
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--cache", required=True)
    a = ap.parse_args()
    from lattice_joint.merged.pipeline import build_instance
    from .reordered import goal_mesh_checks
    inst, trav, _, _ = build_instance(a.model, Path(a.cache))
    pb = inst.pb
    ns = SimpleNamespace(scene=pb.scene, ids=pb.ids, close_fingers=pb.close_fingers, jaw_all=pb.cat["jaw_all"])
    goal = pb.cat["goal"]
    t = perf_counter()
    old = two_pass(ns, goal, trav.orders)
    t_old = perf_counter() - t
    t = perf_counter()
    new, st = goal_mesh_checks(ns, goal, trav.orders)
    t_new = perf_counter() - t
    diff = [k for k in old if old[k] != new.get(k)]
    print(f"{a.model}: {len(old)} goal grasps; two-pass {t_old:.1f}s, merged {t_new:.1f}s ({1 - t_new / t_old:.0%} less);"
          f" accepted {sum(old.values())} vs {sum(new.values())}; differing verdicts {len(diff)}; merged stats {st}")


if __name__ == "__main__":
    main()
