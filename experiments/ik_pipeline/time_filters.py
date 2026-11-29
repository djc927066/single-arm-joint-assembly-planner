"""Measured time of the pick-side IK with and without the two pre-filters (same process, same IK solver).

    python -X utf8 -m experiments.ik_pipeline.time_filters --model triangular_frame6 --cache <cache dir of a merged run>
Per part, the pick loop of lattice_joint.merged.ik_lazy.build (positions in farthest-point order, 4 at a time, stop
at n_cand positions with a usable grasp; pick IK + collision, then the hover IK) is run twice:
  base      every goal-feasible grasp at every candidate pose (today)
  filtered  without (a) grasps the goal-side mesh checks reject (cached verdicts) and (b) (orientation, grasp)
            pairs whose approach axis (gripper local z) points level or upward (world z > --zmax)
Reports the time of each, the IK counts, and whether the usable (pose, grasp) entries that survive the mesh checks
are the same (so the search options would be the same). Output: _out/<model>_time_filters.json
"""
from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path
from time import perf_counter

import numpy as np

OUT = Path(__file__).resolve().parent / "_out"


def orient(x):
    return ",".join(x.split(",")[2:])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--cache", required=True)
    ap.add_argument("--zmax", type=float, default=0.0)
    ap.add_argument("--block", type=int, default=4)
    a = ap.parse_args()
    import torch
    from lattice_joint.merged.pipeline import build_instance
    inst, _, _, _ = build_instance(a.model, Path(a.cache))
    pb = inst.pb
    sc, chk, cat = pb.scene, pb.chk, pb.cat
    from curobo_bridge.assembly_demo import BatchIK
    from joint_search.screen import CLOSE_FINGERS, _nearest, _rise, _solve_free, _top
    from lattice_joint.merged.ik_lazy import _groups, _shift
    mesh = Path(a.cache) / "mesh"
    selfm = pickle.loads(next(mesh.glob("selfmesh_*.pkl")).read_bytes())
    seatm = pickle.loads(next(mesh.glob("seatmesh_*.pkl")).read_bytes())
    bik = BatchIK(batch=1024, seeds=32, returns=4)
    chk.set_world(chk.world_dict())
    need = sc.n_cand if getattr(sc, "sampler", "random") == "fps" else np.inf
    groups = _groups(sc)
    up = np.array([0.0, 0.0, 1.0])
    _solve_free(bik, chk, np.repeat(np.eye(4)[None], 8, 0), np.zeros(8))      # warm-up

    def goal_grasps(pid, Gs, jw):
        """goal-feasible grasps with preins and retreat, as ik_lazy.build computes them (gl there)"""
        from joint_search.screen import PREINS
        ins = sc.goal[pid][None] @ Gs
        q_ins, ok_ins = _solve_free(bik, chk, ins, jw)
        g1 = np.flatnonzero(ok_ins)
        rem = -np.asarray(getattr(sc, "removal_axis", {}).get(pid, up), float)
        I, qi = ins[g1], q_ins[g1]
        _, h1 = _nearest(bik, _shift(I, -rem / np.linalg.norm(rem), PREINS), qi)
        r_ret = _rise(chk, qi, np.full(len(qi), _top(sc, pid, sc.goal[pid])))
        _, h2 = _nearest(bik, _shift(I, up, r_ret), qi)
        return [int(g) for i, g in enumerate(g1) if h1[i] and h2[i]]

    def pick_loop(pid, Gs, jw, allowed, gl):
        """allowed(x, g) -> bool. Returns (seconds, IK solved, usable {(x, g)}, positions found)."""
        torch.cuda.synchronize()
        t = perf_counter()
        cands = sc.candidates[pid]
        tops = {x: _top(sc, pid, T) for x, T in cands}
        usable, found, solved, at = set(), 0, 0, set()
        for b in range(0, len(groups[pid]), a.block):
            if found >= need:
                break
            chunk = groups[pid][b:b + a.block]
            pairs = [(i, g) for grp in chunk for i in grp for g in gl if allowed(cands[i][0], g)]
            if pairs:
                Pk = np.stack([cands[i][1] @ Gs[g] for i, g in pairs])
                q_pk, ok = _solve_free(bik, chk, Pk, np.array([jw[g] for _, g in pairs]))
                solved += len(Pk)
                rows = np.flatnonzero(ok)
                if len(rows):
                    r_pk = _rise(chk, q_pk[rows], np.array([tops[cands[pairs[r][0]][0]] for r in rows]))
                    _, h3 = _nearest(bik, _shift(Pk[rows], up, r_pk), q_pk[rows])
                    for k, r in enumerate(rows):
                        if h3[k]:
                            x = cands[pairs[r][0]][0]
                            usable.add((x, pairs[r][1]))
                            at.add(x)
            for grp in chunk:
                found += any(cands[i][0] in at for i in grp)
        torch.cuda.synchronize()
        return perf_counter() - t, solved, usable, found

    res, tot = {}, dict(base_s=0.0, filt_s=0.0, base_ik=0, filt_ik=0)
    for pid in inst.ids:
        Gs = np.stack([G for G, _ in sc.grasps()[pid]])
        jw = np.array([j for _, j in sc.grasps()[pid]], float)
        bad = {g for (p, g), v in selfm["goal"].items() if p == pid and not v} | \
              {g for (p, g), v in seatm["ok"].items() if p == pid and not v}
        Tof = {}
        for x, T in sc.candidates[pid]:
            Tof.setdefault(orient(x), T)
        upz = {}

        def ok_dir(x, g):
            k = (orient(x), g)
            if k not in upz:
                upz[k] = float((Tof[k[0]][:3, :3] @ Gs[g][:3, :3])[2, 2])
            return upz[k] <= a.zmax
        gl = goal_grasps(pid, Gs, jw)
        tb, nb, ub, fb = pick_loop(pid, Gs, jw, lambda x, g: True, gl)
        tf, nf, uf, ff = pick_loop(pid, Gs, jw, lambda x, g: g not in bad and ok_dir(x, g), gl)
        # what survives the mesh checks in each (that is what build_options can use)
        pick_ok = {(o, g): v for (p, o, g), v in selfm["pick"].items() if p == pid}
        keep = lambda s: {(x, g) for x, g in s if g not in bad and pick_ok.get((orient(x), g), True)}
        kb, kf = keep(ub), keep(uf)
        res[pid] = dict(base_s=tb, filt_s=tf, base_ik=nb, filt_ik=nf, base_usable=len(kb), filt_usable=len(kf),
                        missing=len(kb - kf), extra=len(kf - kb), base_positions=fb, filt_positions=ff)
        for k in ("base_s", "filt_s", "base_ik", "filt_ik"):
            tot[k] += res[pid][k]
        print(f"{pid:8s} base {tb:6.1f}s {nb:7d} IK | filtered {tf:6.1f}s {nf:7d} IK | usable after mesh checks"
              f" {len(kb)} vs {len(kf)} (missing {len(kb - kf)}, extra {len(kf - kb)}) | positions {fb} vs {ff}", flush=True)
    print(f"total pick side: base {tot['base_s']:.1f}s / {tot['base_ik']} IK, filtered {tot['filt_s']:.1f}s /"
          f" {tot['filt_ik']} IK  ({1 - tot['filt_s'] / tot['base_s']:.1%} less time)", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{a.model}_time_filters.json").write_text(json.dumps(dict(parts=res, total=tot, zmax=a.zmax), indent=1),
                                                     encoding="utf-8")


if __name__ == "__main__":
    main()
