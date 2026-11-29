"""IK catalogue that solves the pick side position by position and stops when the search has enough.

ARCHIVED 2026-11-22: mainline catalogue from 2026-11-10 to 2026-11-22, kept unchanged and run with
lattice_joint.run --catalogue lazy (pipeline.build_instance). The default is now catalogue.py, which reuses
_groups and _shift from here.

Same moments, transition points and helpers as joint_search.screen.build. The difference is the pick side:
screen.build solves every candidate pose x every goal-feasible grasp, while joint_search.problem.Problem
then keeps only the first n_cand positions (farthest-point order) that have a usable grasp. Here the
candidates are solved in that order, a few positions at a time, and solving stops as soon as n_cand
positions have one, so the poses Problem keeps are the same and the rest is never solved.
Goal side: every grasp, as before, plus ins_all[p][g] (the insertion configuration of every
goal-feasible grasp, whether or not it has a pick pose), used by the merged S/G/A pass (sga.py).
cuRobo draws its IK seeds per call, so batches of a different size can return other solutions of the
same pose: the catalogue matches screen.build pose for pose in what is feasible, not bit for bit.
"""
from __future__ import annotations

import pickle
from time import perf_counter

import numpy as np


def _shift(P, v, d):
    P = P.copy()
    P[:, :3, 3] += np.asarray(d, float)[..., None] * np.asarray(v, float)
    return P


def _groups(scene):
    """candidate indices grouped as Problem counts them: per position (sealp) or per candidate."""
    from lazy_cost.scene import key_xy
    sealp = getattr(scene, "placements", "goal") == "sealp"
    out = {}
    for pid in scene.ids:
        gs, last = [], None
        for i, (x, _) in enumerate(scene.candidates[pid]):
            k = key_xy(x) if sealp else x
            if k != last:
                gs.append([])
                last = k
            gs[-1].append(i)
        out[pid] = gs
    return out


def build(scene, chk, block=4):
    from curobo_bridge.assembly_demo import BatchIK
    from joint_search.screen import PREINS, _nearest, _rise, _solve_free, _top
    bik = BatchIK(batch=1024, seeds=32, returns=4)
    chk.set_world(chk.world_dict())
    need = scene.n_cand if getattr(scene, "sampler", "random") == "fps" else np.inf   # Problem trims only fps
    groups = _groups(scene)
    up = np.array([0.0, 0.0, 1.0])
    t_all = perf_counter()
    goal, pick, jaw, report, ins_all, jaw_all = {}, {}, {}, {}, {}, {}
    for pid in scene.ids:
        t0 = perf_counter()
        Gs = np.stack([G for G, _ in scene.grasps()[pid]])
        jw = np.array([j for _, j in scene.grasps()[pid]], float)
        # ---- insertion moment, every grasp (as screen.build) ----------------------------------------
        ins = scene.goal[pid][None] @ Gs
        q_ins, ok_ins = _solve_free(bik, chk, ins, jw)
        g1 = np.flatnonzero(ok_ins)
        ins_all[pid] = {int(g): q_ins[g] for g in g1}
        jaw_all[pid] = {int(g): float(jw[g]) for g in g1}
        # goal-side transition points of every goal-feasible grasp (screen.build: of those with a pick pose)
        out = -np.asarray(getattr(scene, "removal_axis", {}).get(pid, up), float)
        I, qi = ins[g1], q_ins[g1]
        q_pre, h1 = _nearest(bik, _shift(I, -out / np.linalg.norm(out), PREINS), qi)
        r_ret = _rise(chk, qi, np.full(len(qi), _top(scene, pid, scene.goal[pid])))
        q_ret, h2 = _nearest(bik, _shift(I, up, r_ret), qi)
        gi = {int(g): i for i, g in enumerate(g1) if h1[i] and h2[i]}
        t_goal = perf_counter() - t0
        # ---- pick moment, a few positions at a time ---------------------------------------------------
        t1 = perf_counter()
        cands = scene.candidates[pid]
        tops = {x: _top(scene, pid, T) for x, T in cands}
        pick[pid], found, solved, n_pos = {}, 0, 0, 0
        gl = np.array(sorted(gi), int)                    # grasps that still have both goal-side points
        for b in range(0, len(groups[pid]), block):
            if found >= need or not len(gl):
                break
            chunk = groups[pid][b:b + block]
            idx = [i for grp in chunk for i in grp]
            Tx = np.stack([cands[i][1] for i in idx])
            Pk = (Tx[:, None] @ Gs[gl][None]).reshape(-1, 4, 4)
            q_pk, ok_pk = _solve_free(bik, chk, Pk, np.tile(jw[gl], len(idx)))
            solved += len(Pk)
            n_pos += len(chunk)
            rows = np.flatnonzero(ok_pk)
            if len(rows):
                r_pk = _rise(chk, q_pk[rows], np.array([tops[cands[idx[r // len(gl)]][0]] for r in rows]))
                q_above, h3 = _nearest(bik, _shift(Pk[rows], up, r_pk), q_pk[rows])
                for k, r in enumerate(rows):
                    if h3[k]:
                        x, g = cands[idx[r // len(gl)]][0], int(gl[r % len(gl)])
                        pick[pid].setdefault(x, {})[g] = dict(hover=q_above[k], prepick=q_pk[r], pick=q_pk[r], lift=q_above[k])
            for grp in chunk:
                found += any(cands[i][0] in pick[pid] for i in grp)
        t_pick = perf_counter() - t1
        kept = {g for d in pick[pid].values() for g in d}
        goal[pid] = {g: dict(preins=q_pre[gi[g]], ins=q_ins[g], retreat=q_ret[gi[g]]) for g in sorted(kept)}
        jaw[pid] = {g: float(jw[g]) for g in kept}
        report[pid] = dict(grasps=len(Gs), ins_ok=int(len(g1)), positions=len(groups[pid]), positions_solved=n_pos,
                           pick_ik_solved=int(solved), pick_ik_full=int(len(cands) * len(gl)), positions_found=int(found),
                           grasps_used=len(kept), candidates_with_grasp=len(pick[pid]),
                           seconds=dict(goal=round(t_goal, 2), pick=round(t_pick, 2)))
    del bik
    return dict(goal=goal, pick=pick, jaw=jaw, report=report, ins_all=ins_all, jaw_all=jaw_all,
                seconds=perf_counter() - t_all)


def loader(cache_dir):
    """drop-in for joint_search.screen.load_or_build, caching under cache_dir with a "_lazy" name."""
    def load_or_build(scene, chk):
        import gc
        import torch
        from joint_search.screen import CLOSE_FINGERS
        cache_dir.mkdir(parents=True, exist_ok=True)
        c = getattr(scene, "center", None)
        tag = "" if c is None else "_c" + "_".join(f"{1e3 * v:g}" for v in c)
        path = cache_dir / (f"{scene.name}_n{scene.n_cand}{tag}_h{getattr(scene, 'home_removed', 0)}_lazy_v1"
                            f"_{'closed' if CLOSE_FINGERS else 'open'}_d{chk.density:g}_b{1e3 * chk.buffer:g}.pkl")
        if path.exists():
            return pickle.loads(path.read_bytes()), "cache"
        tab = build(scene, chk)
        gc.collect()
        torch.cuda.empty_cache()
        path.write_bytes(pickle.dumps(tab))
        return tab, "built"
    return load_or_build
