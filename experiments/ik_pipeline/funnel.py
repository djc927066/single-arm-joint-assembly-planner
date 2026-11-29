"""Where the grasps of each part are filtered out in today's IK catalogue, and what a reordered catalogue would save.

    python -X utf8 -m experiments.ik_pipeline.funnel --model triangular_frame6 --cache <cache dir of a merged run>
Not part of the mainline; nothing is changed. The instance is loaded from the cache (IK, S/G/A, mesh checks); the
catalogue's IK is then re-run, instrumented, with the same rules and stopping as lattice_joint.merged.ik_lazy.build:
  goal side  every grasp: insertion IK (reachable? collision-free vs table + base?), preins / retreat IK
  pick side  candidate positions in farthest-point order, 4 at a time, until n_cand positions have a usable grasp:
             pick IK per (candidate pose, goal-feasible grasp): reachable? free? hover IK found?
Then, per part: the funnel from the grasp library to the search options, the cause of every failed pick IK, how
much pick IK falls on (orientation, grasp) pairs that never work at any position, on grasps that the goal-side
mesh checks reject later, and what a "probe the first P positions" rule would save and lose.
cuRobo draws IK seeds per call, so counts differ slightly from the cached catalogue.
Output: experiments/ik_pipeline/_out/<model>_funnel.json
"""
from __future__ import annotations

import argparse
import json
import pickle
from collections import defaultdict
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
    ap.add_argument("--block", type=int, default=4)
    a = ap.parse_args()
    from lattice_joint.merged.pipeline import build_instance
    inst, trav, gtab, _ = build_instance(a.model, Path(a.cache))
    pb, O = inst.pb, inst.O
    sc, chk = pb.scene, pb.chk
    from curobo_bridge.assembly_demo import BatchIK
    from joint_search.screen import CLOSE_FINGERS, PREINS, _nearest, _rise, _top
    from lattice_joint.merged.ik_lazy import _groups, _shift
    mesh = Path(a.cache) / "mesh"
    selfm = pickle.loads(next(mesh.glob("selfmesh_*.pkl")).read_bytes())
    seatm = pickle.loads(next(mesh.glob("seatmesh_*.pkl")).read_bytes())

    bik = BatchIK(batch=1024, seeds=32, returns=4)
    chk.set_world(chk.world_dict())
    need = sc.n_cand if getattr(sc, "sampler", "random") == "fps" else np.inf
    groups = _groups(sc)
    up = np.array([0.0, 0.0, 1.0])

    def solve(poses, jaw):
        q, ok = bik.solve(poses)
        N, R = ok.shape
        idx = np.flatnonzero(ok.reshape(-1))
        free = np.zeros(N * R, bool)
        if len(idx):
            jw = np.repeat(jaw, R)[idx] if CLOSE_FINGERS else None
            free[idx] = chk.batch_free([(q.reshape(-1, 6)[idx], None, -1, -1, jw)])[0]
        free = free.reshape(N, R)
        return q[np.arange(N), free.argmax(1)], ok.any(1), free.any(1)

    out, out_pairs = {}, {}
    for pid in inst.ids:
        t0 = perf_counter()
        Gs = np.stack([G for G, _ in sc.grasps()[pid]])
        jw = np.array([j for _, j in sc.grasps()[pid]], float)
        ins = sc.goal[pid][None] @ Gs
        q_ins, reach_ins, free_ins = solve(ins, jw)
        g1 = np.flatnonzero(free_ins)
        rem = -np.asarray(getattr(sc, "removal_axis", {}).get(pid, up), float)
        I, qi = ins[g1], q_ins[g1]
        _, h1 = _nearest(bik, _shift(I, -rem / np.linalg.norm(rem), PREINS), qi)
        r_ret = _rise(chk, qi, np.full(len(qi), _top(sc, pid, sc.goal[pid])))
        _, h2 = _nearest(bik, _shift(I, up, r_ret), qi)
        gl = np.array(sorted(int(g) for i, g in enumerate(g1) if h1[i] and h2[i]), int)
        goal_s = perf_counter() - t0
        # goal-side mesh verdicts (cached; only for grasps the catalogue kept)
        gm_self = {g: v for (p, g), v in selfm["goal"].items() if p == pid}
        gm_seat = {g: v for (p, g), v in seatm["ok"].items() if p == pid}
        # ---- pick side, instrumented ------------------------------------------------------------
        t1 = perf_counter()
        cands = sc.candidates[pid]
        tops = {x: _top(sc, pid, T) for x, T in cands}
        rows = []                      # (x, orient, g, reach, free, hover)
        found, feasible_at = 0, set()
        for b in range(0, len(groups[pid]), a.block):
            if found >= need or not len(gl):
                break
            chunk = groups[pid][b:b + a.block]
            idx = [i for grp in chunk for i in grp]
            Tx = np.stack([cands[i][1] for i in idx])
            Pk = (Tx[:, None] @ Gs[gl][None]).reshape(-1, 4, 4)
            q_pk, reach, free = solve(Pk, np.tile(jw[gl], len(idx)))
            hover = np.zeros(len(Pk), bool)
            r = np.flatnonzero(free)
            if len(r):
                r_pk = _rise(chk, q_pk[r], np.array([tops[cands[idx[k // len(gl)]][0]] for k in r]))
                _, h3 = _nearest(bik, _shift(Pk[r], up, r_pk), q_pk[r])
                hover[r] = h3
            for k in range(len(Pk)):
                x, g = cands[idx[k // len(gl)]][0], int(gl[k % len(gl)])
                rows.append((x, orient(x), g, bool(reach[k]), bool(free[k]), bool(hover[k])))
                if hover[k]:
                    feasible_at.add(x)
            for grp in chunk:
                found += any(cands[i][0] in feasible_at for i in grp)
        pick_s = perf_counter() - t1
        # ---- final options of the search (cached instance) -------------------------------------
        opts = {(O["poses"][pid][xi], int(O["gl"][pid][gi])) for xi, gi in O["opt"][pid]}
        kept_poses = set(O["poses"][pid])
        n = len(rows)
        R = np.array([[r[3], r[4], r[5]] for r in rows], bool) if rows else np.zeros((0, 3), bool)
        feas = R[:, 2]
        # failure causes
        cause = dict(unreachable=int((~R[:, 0]).sum()), collides=int((R[:, 0] & ~R[:, 1]).sum()),
                     no_hover=int((R[:, 1] & ~R[:, 2]).sum()), feasible=int(feas.sum()))
        # per (orientation, grasp)
        by = defaultdict(list)
        for k, r in enumerate(rows):
            by[r[1], r[2]].append(k)
        never = [key for key, ks in by.items() if not feas[ks].any()]
        never_att = sum(len(by[k]) for k in never)
        never_unreach = sum(1 for k in never if not R[by[k], 0].any())
        # grasps the goal-side mesh checks reject (known verdicts only)
        bad_goal = {g for g, v in gm_self.items() if not v} | {g for g, v in gm_seat.items() if not v}
        att_bad_goal = sum(1 for r in rows if r[2] in bad_goal)
        # pick-side mesh self check (per orientation, grasp)
        pm = {(o, g): v for (p, o, g), v in selfm["pick"].items() if p == pid}
        # probe rule: an (orientation, grasp) is tried at its first P positions; if none works, skip the rest
        probe = {}
        for P in (1, 2, 3):
            skip, lost, lost_opt = 0, 0, 0
            for key, ks in by.items():
                if len(ks) > P and not feas[ks[:P]].any():
                    rest = ks[P:]
                    skip += len(rest)
                    lost += int(feas[rest].sum())
                    lost_opt += sum(1 for k in rest if feas[k] and (rows[k][0], rows[k][2]) in opts)
            probe[P] = dict(skipped=skip, skipped_share=skip / max(n, 1), lost_feasible=lost, lost_options=lost_opt)
        # example grasps for the walk-through
        ex = {}
        dead_ins = [int(g) for g in range(len(Gs)) if not reach_ins[g]][:1]
        dead_col = [int(g) for g in range(len(Gs)) if reach_ins[g] and not free_ins[g]][:1]
        dead_pts = [int(g) for g in g1 if g not in set(gl)][:1]
        ex.update(dead_at_insert_ik=dead_ins, dead_at_insert_collision=dead_col, dead_at_preins_retreat=dead_pts,
                  dead_at_goal_mesh=sorted(bad_goal)[:1])
        feas_g = defaultdict(int)
        for k, r in enumerate(rows):
            if feas[k]:
                feas_g[r[2]] += 1
        opt_g = defaultdict(int)
        for x, g in opts:
            opt_g[g] += 1
        never_g = [g for g in gl if feas_g.get(int(g), 0) == 0]
        cut_g = [g for g, c in sorted(feas_g.items(), key=lambda t: -t[1]) if opt_g.get(g, 0) == 0 and g not in bad_goal]
        used_g = sorted(opt_g, key=lambda g: -opt_g[g])
        ex.update(never_feasible_on_table=[int(g) for g in never_g[:1]],
                  feasible_but_never_in_top8=[(int(g), feas_g[g]) for g in cut_g[:1]],
                  most_used=[(int(g), feas_g.get(g, 0), opt_g[g]) for g in used_g[:1]])
        # per (orientation, grasp): world z of the gripper's three local axes at the pick (same at every position
        # of that orientation), attempts, reachable / feasible counts, final option count
        Tof = {}
        for x, T in cands:
            Tof.setdefault(orient(x), T)
        pairs = []
        for (o, g), ks in by.items():
            Rw = Tof[o][:3, :3] @ Gs[g][:3, :3]
            pairs.append(dict(o=o, g=int(g), n=len(ks), reach=int(R[ks, 0].sum()), feas=int(feas[ks].sum()),
                              opts=sum(1 for (x, gg) in opts if gg == g and orient(x) == o),
                              axz=[float(v) for v in Rw[2, :]], goal_bad=int(g in bad_goal)))
        out_pairs[pid] = pairs
        out[pid] = dict(
            library=len(Gs), insert_reachable=int(reach_ins.sum()), insert_free=int(len(g1)), goal_points=int(len(gl)),
            goal_mesh_checked=len(gm_self), goal_mesh_self_rejected=sum(not v for v in gm_self.values()),
            seat_checked=len(gm_seat), seat_rejected=sum(not v for v in gm_seat.values()),
            positions_tried=int(sum(1 for _ in {tuple(r[0].split(",")[:2]) for r in rows})),
            candidate_poses_tried=len({r[0] for r in rows}), pick_attempts=n, cause=cause,
            grasps_feasible_somewhere=len(feas_g), og_pairs=len(by), og_never=len(never), og_never_all_unreachable=never_unreach,
            attempts_on_never_pairs=never_att, attempts_on_goal_mesh_rejected=att_bad_goal,
            pick_mesh_checked=len(pm), pick_mesh_rejected=sum(not v for v in pm.values()),
            poses_kept=len(kept_poses), options=len(opts), option_grasps=len(opt_g), probe=probe, examples=ex,
            seconds=dict(goal=goal_s, pick=pick_s))
        d = out[pid]
        print(f"{pid}: library {d['library']} -> insert reachable {d['insert_reachable']} -> free {d['insert_free']}"
              f" -> preins/retreat {d['goal_points']}; pick attempts {n} ({cause}); (orient, grasp) pairs {len(by)},"
              f" never feasible {len(never)} ({never_unreach} never reachable) taking {never_att} attempts;"
              f" attempts on goal-mesh-rejected grasps {att_bad_goal}; options {len(opts)} from {len(feas_g)} feasible grasps;"
              f" probe {probe}  ({goal_s:.1f}+{pick_s:.1f}s)", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{a.model}_funnel.json").write_text(json.dumps(out, indent=1, default=float), encoding="utf-8")
    (OUT / f"{a.model}_pairs.json").write_text(json.dumps(out_pairs, default=float), encoding="utf-8")


if __name__ == "__main__":
    main()
