"""Reordered IK catalogue: the default preparation of lattice_joint.run since 2026-11-22.

From experiments/ik_pipeline/reordered.py (kept there unchanged). The previous catalogue (ik_lazy.py, with
pipeline.build_instance) is kept and runs with --catalogue lazy.
Previous order: goal IK + pick IK for every goal-feasible grasp at every candidate pose (ik_lazy) ->
S/G/A -> mesh self checks (goal + pick side) -> mesh seat checks -> options.
Here, everything that does not depend on the table position runs before the pick IK, so the pick IK is only solved
for grasps and (orientation, grasp) pairs that can still be used:
  1  goal side IK, every grasp (as ik_lazy): insertion (collision-free vs table + base), preins, retreat
  2  grasp table + S/G/A (they only need the insertion configurations) -> feasible orders
  3  goal-side mesh check, every goal grasp, one pass: release / retreat vs table + base + parts installed before p
     in every order + p itself, then insert vs the same world holding p (mesh_seat_checks; its world contains p,
     so mesh_self_checks' goal side is implied and not run separately)
  4  approach pre-filter, no IK: (candidate pose x grasp) whose gripper approach axis (local z) points level or
     upward (world z > zmax) is skipped (frame6: 37.6% of the pick IK, no search option lost; funnel.py)
  5  pick IK + hover IK for what is left, positions in farthest-point order, 4 at a time, until n_cand positions
     have a usable grasp (as ik_lazy)
  6  pick-side mesh self check, once per (part, orientation, grasp) (as mesh_self_checks, pick side)
Options, footprints, Geo, Feasibility, lattice, search and validation are unchanged.
"""
from __future__ import annotations

import pickle
import threading
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import numpy as np

ZMAX = 0.0


def orient(x):
    return ",".join(x.split(",")[2:])


def goal_mesh_checks(ns, goal, orders):
    """step 3: {(p, g): ok} for every goal grasp, before any pick IK.
    One check per grasp, meshes (WRS), world = table + base + the parts installed before p in every order:
      a  release at ins and retreat ins -> retreat, gripper open, p in its seat (world + p)
      b  insert preins -> ins, holding p, jaw closed (p not checked against base / installed: it reaches its seat)
    mesh_self_checks' goal side (release / retreat against p alone) is implied by (a), whose world contains p,
    so it is not run separately (2026-11-22); (a) runs first because it rejects most grasps."""
    from joint_search.wrs_check import MeshWorld
    sc = ns.scene
    W, G = MeshWorld(ns), sc.grasps()
    before = {p: set(ns.ids) for p in ns.ids}
    for o in orders:
        for i, p in enumerate(o):
            before[p] &= set(o[:i])
    ok = {}
    st = dict(checked=0, release_retreat_rejected=0, insert_rejected=0)
    for p in ns.ids:
        inst = sorted(before[p])
        for g, v in goal[p].items():
            st["checked"] += 1
            W.set(inst + [p], {}, None, None)                         # (a) open gripper, p seated
            f = W.free(np.stack([v["ins"]]))[0] and W.free(np.stack([v["ins"], v["retreat"]]))[0]
            if not f:
                st["release_retreat_rejected"] += 1
                ok[p, g] = False
                continue
            jaw = ns.jaw_all[p][g] if ns.close_fingers else None      # (b) holding p
            W.set(inst, {}, (p, G[p][g][0], v["preins"]), jaw, ("installed",))
            f = W.free(np.stack([v["preins"], v["ins"]]))[0]
            st["insert_rejected"] += int(not f)
            ok[p, g] = bool(f)
    return ok, st


def pick_mesh_checks(ns, pick):
    """step 6: {(p, orientation, g): ok}, gripper vs the part on the table (descent open, grasp at the jaw width)."""
    from joint_search.wrs_check import MeshWorld
    sc = ns.scene
    W = MeshWorld(ns)

    def free(P, p, T, jaw=None):
        W.set([], {}, None, jaw)
        W.obs = [W._pose(W._cm, p, T)]
        return W.free(np.stack(P))[0]
    ok = {}
    for p in ns.ids:
        for x, gs in pick[p].items():
            for g, e in gs.items():
                k = (p, orient(x), g)
                if k in ok:
                    continue
                jaw = ns.jaw_all[p][g] if ns.close_fingers else None
                ok[k] = free([e["hover"], e["pick"]], p, sc.pose[p][x]) and free([e["pick"]], p, sc.pose[p][x], jaw)
    return ok


def build(scene, chk, sga, th, zmax=ZMAX, block=4, log=print):
    """steps 1-5 -> catalogue (same fields as ik_lazy.build) + extra (orders, grasp table, goal verdicts, timing)."""
    from curobo_bridge.assembly_demo import BatchIK
    from joint_search.screen import CLOSE_FINGERS, PREINS, _nearest, _rise, _solve_free, _top
    from .ik_lazy import _groups, _shift
    from .sga import grasp_table
    T = {}
    t_all = perf_counter()
    bik = BatchIK(batch=1024, seeds=32, returns=4)
    chk.set_world(chk.world_dict())
    need = scene.n_cand if getattr(scene, "sampler", "random") == "fps" else np.inf
    groups = _groups(scene)
    up = np.array([0.0, 0.0, 1.0])
    GJ = {p: (np.stack([G for G, _ in scene.grasps()[p]]), np.array([j for _, j in scene.grasps()[p]], float))
          for p in scene.ids}
    # ---- 1 goal side ---------------------------------------------------------------------------
    t = perf_counter()
    goal_all, ins_all, jaw_all, report = {}, {}, {}, {}
    for pid in scene.ids:
        Gs, jw = GJ[pid]
        ins = scene.goal[pid][None] @ Gs
        q_ins, ok_ins = _solve_free(bik, chk, ins, jw)
        g1 = np.flatnonzero(ok_ins)
        ins_all[pid] = {int(g): q_ins[g] for g in g1}
        jaw_all[pid] = {int(g): float(jw[g]) for g in g1}
        rem = -np.asarray(getattr(scene, "removal_axis", {}).get(pid, up), float)
        I, qi = ins[g1], q_ins[g1]
        q_pre, h1 = _nearest(bik, _shift(I, -rem / np.linalg.norm(rem), PREINS), qi)
        r_ret = _rise(chk, qi, np.full(len(qi), _top(scene, pid, scene.goal[pid])))
        q_ret, h2 = _nearest(bik, _shift(I, up, r_ret), qi)
        goal_all[pid] = {int(g): dict(preins=q_pre[i], ins=q_ins[g], retreat=q_ret[i])
                         for i, g in enumerate(g1) if h1[i] and h2[i]}
        report[pid] = dict(grasps=len(Gs), ins_ok=int(len(g1)), goal_points=len(goal_all[pid]))
    T["ik_goal_s"] = perf_counter() - t
    # ---- 2 grasp table + S/G/A -----------------------------------------------------------------
    t = perf_counter()
    ns = SimpleNamespace(scene=scene, chk=chk, ids=tuple(scene.ids), close_fingers=CLOSE_FINGERS,
                         cat=dict(ins_all=ins_all, jaw_all=jaw_all), jaw_all=jaw_all)
    gtab = grasp_table(ns)
    if th is not None:
        th.join()
    trav = sga.run(scene, gtab, log=log)
    chk.set_world(chk.world_dict())
    T["sga_s"] = perf_counter() - t
    if not trav.orders:
        raise RuntimeError("S/G/A found no complete feasible assembly order")
    # ---- 3 goal-side mesh checks -------------------------------------------------------------------
    t = perf_counter()
    okg, gst = goal_mesh_checks(ns, goal_all, trav.orders)
    T["goal_mesh_s"] = perf_counter() - t
    # ---- 4 + 5 pick side --------------------------------------------------------------------------
    t = perf_counter()
    chk.set_world(chk.world_dict())
    goal, pick, jaw = {}, {}, {}
    for pid in scene.ids:
        t0 = perf_counter()
        Gs, jw = GJ[pid]
        gl = np.array(sorted(g for g in goal_all[pid] if okg.get((pid, g), False)), int)
        cands = scene.candidates[pid]
        tops = {x: _top(scene, pid, Tx) for x, Tx in cands}
        pick[pid], found, solved, n_pos, skipped = {}, 0, 0, 0, 0
        az = Gs[gl][:, :3, 2] if len(gl) else np.zeros((0, 3))           # approach axes in the part frame
        for b in range(0, len(groups[pid]), block):
            if found >= need or not len(gl):
                break
            chunk = groups[pid][b:b + block]
            pairs = []
            for grp in chunk:
                for i in grp:
                    zz = az @ cands[i][1][2, :3]                            # world z of the approach axis
                    keep = zz <= zmax
                    skipped += int((~keep).sum())
                    pairs += [(i, int(g)) for g in gl[keep]]
            n_pos += len(chunk)
            if pairs:
                Pk = np.stack([cands[i][1] @ Gs[g] for i, g in pairs])
                q_pk, ok_pk = _solve_free(bik, chk, Pk, np.array([jw[g] for _, g in pairs]))
                solved += len(Pk)
                rows = np.flatnonzero(ok_pk)
                if len(rows):
                    r_pk = _rise(chk, q_pk[rows], np.array([tops[cands[pairs[r][0]][0]] for r in rows]))
                    q_above, h3 = _nearest(bik, _shift(Pk[rows], up, r_pk), q_pk[rows])
                    for k, r in enumerate(rows):
                        if h3[k]:
                            x, g = cands[pairs[r][0]][0], pairs[r][1]
                            pick[pid].setdefault(x, {})[g] = dict(hover=q_above[k], prepick=q_pk[r], pick=q_pk[r],
                                                                  lift=q_above[k])
            for grp in chunk:
                found += any(cands[i][0] in pick[pid] for i in grp)
        kept = {g for d in pick[pid].values() for g in d}
        goal[pid] = {g: goal_all[pid][g] for g in sorted(kept)}
        jaw[pid] = {g: float(jw[g]) for g in kept}
        report[pid].update(goal_mesh_ok=int(len(gl)), positions=len(groups[pid]), positions_solved=n_pos,
                           pick_ik_solved=int(solved), approach_skipped=int(skipped), positions_found=int(found),
                           grasps_used=len(kept), candidates_with_grasp=len(pick[pid]),
                           seconds=dict(pick=round(perf_counter() - t0, 2)))
    T["ik_pick_s"] = perf_counter() - t
    del bik
    T["catalogue_s"] = perf_counter() - t_all
    log(f"reordered catalogue: goal IK {T['ik_goal_s']:.1f}s, S/G/A {T['sga_s']:.1f}s, goal mesh {T['goal_mesh_s']:.1f}s"
        f" ({gst}), pick IK {T['ik_pick_s']:.1f}s ({sum(r['pick_ik_solved'] for r in report.values())} solved,"
        f" {sum(r['approach_skipped'] for r in report.values())} skipped by the approach filter)")
    return dict(goal=goal, pick=pick, jaw=jaw, report=report, ins_all=ins_all, jaw_all=jaw_all,
                seconds=T["catalogue_s"], extra=dict(trav=trav, gtab=gtab, goal_ok=okg, goal_mesh=gst, T=T, zmax=zmax))


def loader(cache_dir, sga, th, holder, zmax=ZMAX, log=print):
    """drop-in for joint_search.screen.load_or_build; holder receives the extra results."""
    def load_or_build(scene, chk):
        import gc
        import torch
        from joint_search.screen import CLOSE_FINGERS
        cache_dir.mkdir(parents=True, exist_ok=True)
        c = getattr(scene, "center", None)
        tag = "" if c is None else "_c" + "_".join(f"{1e3 * v:g}" for v in c)
        path = cache_dir / (f"{scene.name}_n{scene.n_cand}{tag}_h{getattr(scene, 'home_removed', 0)}_reordered_v2"
                            f"_z{zmax:g}_{'closed' if CLOSE_FINGERS else 'open'}_d{chk.density:g}_b{1e3 * chk.buffer:g}.pkl")
        if path.exists():
            tab = pickle.loads(path.read_bytes())
            holder.update(tab["extra"], cached=True)
            if th is not None:
                th.join()
            return tab, "cache"
        tab = build(scene, chk, sga, th, zmax=zmax, log=log)
        gc.collect()
        torch.cuda.empty_cache()
        path.write_bytes(pickle.dumps(tab))
        holder.update(tab["extra"], cached=False)
        return tab, "built"
    return load_or_build


def build_instance_reordered(model, cache_root: Path, k=8, overlap=True, log=print, goal_pos=None):
    """same result as pipeline.build_instance (instance, S/G/A traversal, grasp table, timing), with this catalogue.
    The goal- and pick-side mesh checks are part of the catalogue, so there is no self_mesh switch."""
    import torch
    import joint_search.screen as screen
    from joint_search.problem import Problem
    from ..geometry import Feasibility, Geo, build_options, footprints
    from ..instance import Instance, default_center
    from .sga import MergedSGA
    T = {}
    t = perf_counter()
    sga = MergedSGA(model, cache_root / "sga")
    T["sga_setup"] = perf_counter() - t
    th = threading.Thread(target=sga.prefetch_contacts, daemon=True) if overlap else None
    if th is not None:
        th.start()
    holder = {}
    t = perf_counter()
    orig, screen.load_or_build = screen.load_or_build, loader(cache_root / "ik", sga, th, holder, log=log)
    try:
        pb = Problem(model, center=tuple(default_center(model) if goal_pos is None else goal_pos))
    finally:
        screen.load_or_build = orig
    T["problem"] = perf_counter() - t
    T["problem_parts"] = dict(pb.timing)
    T["catalogue"] = dict(holder["T"])               # goal IK, S/G/A, goal mesh, pick IK: all inside "problem"
    T["contacts_prefetch"] = sga.st["prefetch_s"]
    T["sga_pass"] = 0.0                              # inside "problem" (catalogue.sga_s)
    trav, gtab, okg = holder["trav"], holder["gtab"], holder["goal_ok"]
    t = perf_counter()
    ns = SimpleNamespace(scene=pb.scene, ids=pb.ids, close_fingers=pb.close_fingers, jaw_all=pb.cat["jaw_all"])
    okp = pick_mesh_checks(ns, pb.cat["pick"])
    keep = lambda p, x, g: okg.get((p, g), False) and okp.get((p, orient(x), g), False)
    T["mesh_checks"] = perf_counter() - t           # pick side only (goal side: catalogue.goal_mesh_s)
    T["pick_mesh"] = dict(checked=len(okp), rejected=sum(not v for v in okp.values()))
    t = perf_counter()
    O = build_options(pb, k, keep)
    fp = footprints(pb, O["ids"], O["poses"])
    geo = Geo(pb, O)
    feas = Feasibility(pb, O, geo, fp)
    _, _, tcp = pb.chk.kinematics(torch.zeros((1, 6), dtype=torch.float32, device=pb.chk.device))
    sc = pb.scene
    start = {p: np.stack([sc.pose[p][x][:3, 3] for x in O["poses"][p]]) for p in O["ids"]}
    goal = {p: sc.goal[p][:3, 3].copy() for p in O["ids"]}
    T["options"] = perf_counter() - t
    inst = Instance(model, pb, O, geo, feas, trav.orders, tcp[0].cpu().numpy(), start, goal,
                    dict(problem_s=T["problem"], catalogue=T["catalogue"]))
    return inst, trav, gtab, T
