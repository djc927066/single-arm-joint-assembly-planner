"""The whole merged run on one model: instance, lattice, search, validation.

Default since 2026-11-22 (search="time", catalogue="reordered"):
  1. instance with the reordered IK catalogue (catalogue.build_instance_reordered): goal IK -> grasp table + S/G/A ->
     goal-side mesh check -> approach pre-filter -> pick IK -> pick-side mesh check -> options, footprints, Geo;
  2. lattice (installed-set DAG, D(S, p));
  3. incumbent: the lattice's reverse-greedy plan (LatticeSearch.dive) with its best grasps, in joint time;
  4. joint-time space-time conflict search (time_search.TimeConflictSearch): layout outside, order inside;
  5. validation (grasp choice + joint_search.validate.Validator) on the same instance.
Previous mainline, kept and still selectable (archived, 2026-11-10 .. 2026-11-22):
  catalogue="lazy"   build_instance below: lazy IK catalogue (ik_lazy) -> grasp table + S/G/A -> mesh self checks ->
                     mesh seat checks -> options (this function also serves the experiments' cached instances)
  search="lattice"   Euclidean chain cost: table prices (prices.py) + reverse best-first LatticeSearch
"""
from __future__ import annotations

import threading
from pathlib import Path
from time import perf_counter

import numpy as np


def build_instance(model, cache_root: Path, k=8, overlap=True, log=print, goal_pos=None, self_mesh=True):
    import torch
    import joint_search.screen as screen
    from joint_search.problem import Problem
    from ..geometry import Feasibility, Geo, build_options, footprints, mesh_seat_checks, mesh_self_checks
    from ..instance import Instance, default_center
    from .ik_lazy import loader
    from .sga import MergedSGA, grasp_table
    T = {}
    t = perf_counter()
    sga = MergedSGA(model, cache_root / "sga")
    T["sga_setup"] = perf_counter() - t
    th = threading.Thread(target=sga.prefetch_contacts, daemon=True) if overlap else None
    if th is not None:
        th.start()
    t = perf_counter()
    orig, screen.load_or_build = screen.load_or_build, loader(cache_root / "ik")
    try:
        pb = Problem(model, center=tuple(default_center(model) if goal_pos is None else goal_pos))
    finally:
        screen.load_or_build = orig
    T["problem"] = perf_counter() - t
    T["problem_parts"] = dict(pb.timing)
    t = perf_counter()
    if th is not None:
        th.join()
    else:
        sga.prefetch_contacts()
    T["contacts_wait"] = perf_counter() - t
    T["contacts_prefetch"] = sga.st["prefetch_s"]
    t = perf_counter()
    gtab = grasp_table(pb)
    T["grasp_table"] = perf_counter() - t
    t = perf_counter()
    trav = sga.run(pb.scene, gtab, log=log)
    T["sga_pass"] = perf_counter() - t
    if not trav.orders:
        raise RuntimeError("S/G/A found no complete feasible assembly order; check stability, goal grasps and insertion constraints before building the search geometry.")
    t = perf_counter()
    keep, self_st = None, None
    if self_mesh:
        keep, self_st = mesh_self_checks(pb, cache_root / "mesh")
        self_ok = keep
        seat, seat_st = mesh_seat_checks(pb, trav.orders, self_ok, cache_root / "mesh")
        keep = lambda p, x, g: self_ok(p, x, g) and seat.get((p, g), False)
    T["mesh_checks"] = perf_counter() - t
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
                    dict(problem_s=T["problem"], self_mesh=self_st))
    return inst, trav, gtab, T


def validate(inst, plan, tries=5, log=print):
    """lattice_joint.validate.main on this instance (same grasp choice and Validator)."""
    from joint_search.validate import Validator
    from lazy_cost.refine import CuroboRefiner
    from ..validate import choose_grasps, usable_grasps
    pb, O = inst.pb, inst.O
    steps = [(q, O["poses"][q][x]) for q, x in plan]
    cands = [usable_grasps(inst, list(plan), k) for k in range(len(plan))]
    t = perf_counter()
    ref = CuroboRefiner(pb.chk, detax=False)
    for p in pb.ids:
        ref.fit(p)
    fit_s = perf_counter() - t
    val, banned, result, attempts = Validator(pb, ref), set(), None, []
    from types import SimpleNamespace
    for _ in range(tries):
        gs, lb = choose_grasps(pb, steps, cands, banned)
        if gs is None:
            break
        ok, time, rows, crows = val.validate(SimpleNamespace(suffix=[(q, x, g) for (q, x), g in zip(steps, gs)]))
        attempts.append(dict(grasps=gs, lb=lb, ok=bool(ok), time=float(time), rows=rows, check_rows=crows))
        if ok:
            result = dict(time=float(time), grasps=gs, planned=sum(r["how"] == "planned" for r in rows))
            break
        idx = {q: k for k, (q, _) in enumerate(steps)}
        bad = [r for r in rows if not np.isfinite(r["planned"])] + [r for r in crows if not r["ok"]]
        for r in bad:
            if r["part"] is not None:
                banned.add((idx[r["part"]], gs[idx[r["part"]]]))
        if not any(r["part"] is not None for r in bad):
            break
    log(f"validation {'PASSED, executed %.3f s' % result['time'] if result else 'FAILED'}")
    return dict(passed=result is not None, result=result, tries=attempts,
                usable_grasps=cands, stats=dict(val.stats)), fit_s


def search_lattice(inst, lat, cap, min_free_gb, prices, merge, chunk, verbose, T):
    """previous mainline search (archived): Euclidean chain cost, table prices, reverse best-first on the lattice."""
    from ..prices import table_prices
    from ..search import LatticeSearch, plan_cost
    t = perf_counter()
    root0 = lat.root
    probe = LatticeSearch(inst, lat, chunk=chunk)
    U0, plan0 = probe.dive()
    if prices:
        lat.root = max(root0, table_prices(inst, lat, 1.2 * root0 if U0 is None else U0))
        U1, plan1 = probe.dive()
        if U1 is not None and (U0 is None or U1 < U0):
            U0, plan0 = U1, plan1
    T["bound"] = perf_counter() - t
    t = perf_counter()
    res = LatticeSearch(inst, lat, U0=np.inf if U0 is None else U0, plan0=plan0, cap=cap,
                        min_free_gb=min_free_gb, merge=merge, chunk=chunk, verbose=verbose).run()
    T["search"] = perf_counter() - t
    if res.plan is not None:
        assert abs(plan_cost(inst, res.plan) - res.U) < 1e-9
    return res.U, res.plan, res.stats, dict(root=float(lat.root), root_plain=float(root0), left=res.left, trace=res.trace)


def search_time(inst, lat, cap, min_free_gb, chunk, log, T):
    """default search: joint-time space-time conflict search; incumbent = the lattice's reverse-greedy plan with its
    best grasps (joint time). Table prices are in metres and are not used."""
    from ..search import LatticeSearch
    from ..time_search import TimeConflictSearch, TimeCost, best_grasps
    t = perf_counter()
    _, plan0 = LatticeSearch(inst, lat, chunk=chunk).dive()
    U0 = np.inf if plan0 is None else best_grasps(inst, list(plan0))[1] + 1e-6
    tc = TimeCost(inst)
    T["bound"] = perf_counter() - t
    t = perf_counter()
    U, plan, st = TimeConflictSearch(inst, lat, tc, U0=U0, cap=cap, min_free_gb=min_free_gb, log=log).run()
    T["search"] = perf_counter() - t
    if plan is None and plan0 is not None and np.isfinite(U0):      # nothing below the incumbent: it is optimal
        U, plan = U0 - 1e-6, tuple(plan0)
    check = None if plan is None else best_grasps(inst, list(plan))[1]
    if check is not None and abs(check - U) > 1e-6:
        log(f"warning: grasp DP on the plan gives {check:.6f}, search bound {U:.6f}")
    return U, plan, st, dict(root=float(st.get("root", np.nan)), root_euclid=float(lat.root), U0=float(U0),
                             U_grasp_check=check, left=[], trace=[])


def run(model, cache_root: Path, k=8, overlap=True, cap=5_000_000, min_free_gb=2.5, log=print,
        goal_pos=None, self_mesh=True, prices=True, merge=True, chunk=8, verbose=False, tries=5,
        search="time", catalogue="reordered"):
    """search: "time" (default) or "lattice" (previous mainline); catalogue: "reordered" (default) or "lazy".
    prices / merge only apply to search="lattice", self_mesh only to catalogue="lazy"."""
    from ..lattice import Lattice
    from .catalogue import build_instance_reordered
    if search not in ("time", "lattice") or catalogue not in ("reordered", "lazy"):
        raise ValueError(f"unknown search {search!r} or catalogue {catalogue!r}")
    T0 = perf_counter()
    cache_root.mkdir(parents=True, exist_ok=True)
    if catalogue == "lazy":
        inst, trav, gtab, T = build_instance(model, cache_root, k, overlap, log, goal_pos, self_mesh)
    else:
        inst, trav, gtab, T = build_instance_reordered(model, cache_root, k, overlap, log, goal_pos)
    t = perf_counter()
    lat = Lattice(inst).build()
    T["lattice"] = perf_counter() - t
    if search == "time":
        U, plan, stats, extra = search_time(inst, lat, cap, min_free_gb, chunk, log, T)
    else:
        U, plan, stats, extra = search_lattice(inst, lat, cap, min_free_gb, prices, merge, chunk, verbose, T)
    head = dict(model=model, pipeline="after", search=search, catalogue=catalogue,
                objective="joint_time_s" if search == "time" else "euclid_chain_m")
    if plan is None:
        T["total"] = perf_counter() - T0
        return dict(head, U=None, optimal=False, validated=None, stats=dict(stats), seconds=T, status="no_plan",
                    left=extra["left"])
    log(f"result: cost {U:.4f}, order {' -> '.join(q for q, _ in plan)}; pops {stats['pops']}")
    t = perf_counter()
    val, fit_s = validate(inst, plan, tries=tries, log=log)
    T["validate"] = perf_counter() - t
    T["validate_fit"] = fit_s
    T["total"] = perf_counter() - T0
    O = inst.O
    return dict(head, U=float(U), order=[q for q, _ in plan],
                layout=[[q, int(x), O["poses"][q][x]] for q, x in plan], **{k: v for k, v in extra.items()},
                pops=int(stats["pops"]), optimal=not stats.get("capped"), n_orders=len(inst.orders),
                n_arrows=len(lat.arrows), validated=val, stats=dict(stats),
                n_poses=sum(len(O["poses"][p]) for p in inst.ids), sga=dict(n_orders=trav.n_orders, states=trav.states,
                best=trav.best, best_xi=trav.best_xi, stats=trav.stats, grasp_rows=gtab["n"]),
                ik_report=inst.pb.cat.get("report"), seconds=T)
