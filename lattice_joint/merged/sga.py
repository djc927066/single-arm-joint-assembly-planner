"""S, G, A in one disassembly pass that also gives the lattice (points 1, 3, 4).

Same quantities and the same disassembly rule as experiments/bls_all_orders_20261031/sga_orders.py:
an edge (S, p) = install p after S; it is feasible if p's insertion path is free, S and S + p stand
(frames: asmcore equilibrium, benchmarks: support rule), S_after, S_left, G and A are all positive.
Differences:
  G      from the IK catalogue (joint_search.screen / ik_lazy): the insertion configuration of each
         goal-feasible grasp is already free of the table and the base; it is checked once against
         each other part at its goal (GPU spheres, gripper closed to the jaw width), and G(S, p) is the
         number of grasps free of every part of S. sga_orders.py solves WRS IK and checks meshes again
         on every edge. The two counts differ (cuRobo IK + spheres vs WRS IK + meshes).
  graphs contacts per part pair (contacts.PairCachedEvaluator); the pairs of the finished assembly can
         be computed in a thread while the IK catalogue is built (prefetch_contacts)
  S      cached on disk per model and state (StabilitySweepConfig defaults)
  orders the feasible orders are read off the pass (paths from the finished assembly to the empty
         set), so the lattice no longer needs a separate list of stable orders
"""
from __future__ import annotations

import pickle
from dataclasses import dataclass, field
from time import perf_counter
from types import SimpleNamespace

import numpy as np


def assembly_for(model):
    """asmcore assembly as sga_orders.build_asm builds it (model's own centre), without a full scene."""
    from experiments.bls_all_orders_20261031.sga_orders import build_asm
    if model.startswith("triangular_frame"):
        from lazy_cost.scene import FRAME_DIRS
        return build_asm(SimpleNamespace(dir=FRAME_DIRS[model]), model)[0]
    import importlib
    from scenes.benchmarks.common import Model
    return build_asm(SimpleNamespace(model=Model(importlib.import_module(f"scenes.benchmarks.{model}").spec())), model)[0]


def grasp_table(pb):
    """free[q][rows of p]: insertion configuration of p's grasp free of part q at its goal (point 1)."""
    import torch
    t0 = perf_counter()
    cat, chk = pb.cat, pb.chk
    ins = cat.get("ins_all") or {p: {g: v["ins"] for g, v in cat["goal"][p].items()} for p in pb.ids}
    jaws = cat.get("jaw_all") or cat["jaw"]
    at, Q, J = {}, [], []
    for p in pb.ids:
        gs = sorted(ins[p])
        at[p] = (len(Q), len(Q) + len(gs))
        Q += [ins[p][g] for g in gs]
        J += [jaws[p][g] if pb.close_fingers else np.nan for g in gs]
    Q, J = np.asarray(Q, float).reshape(-1, 6), np.asarray(J, float)
    free = {}
    for q in pb.ids:
        chk.set_world(chk.world_dict((q,)))
        free[q] = chk.batch_free([(Q, None, -1, -1, J)])[0]
    chk.set_world(chk.world_dict())
    torch.cuda.synchronize()
    return dict(at=at, free=free, n=len(Q), seconds=perf_counter() - t0)


@dataclass
class PassResult:
    edges: dict                    # (S, p) -> S_after, S_left, G, A of the feasible edges on complete paths
    nxt: dict                      # S -> parts that can be installed next (the lattice)
    orders: list
    n_orders: int
    states: int
    rejected: dict
    best: list
    best_xi: float
    stats: dict = field(default_factory=dict)


class MergedSGA:
    def __init__(self, model, cache_dir=None):
        from asmcore.model import AssemblyState
        from asmcore.planning.sequence import SequenceConfig
        from .contacts import PairCachedEvaluator
        self.model, self.cache_dir = model, cache_dir
        self.asm = assembly_for(model)
        self.ev = PairCachedEvaluator(self.asm, SequenceConfig(max_auxiliary_resources=0))
        tf = {p.part_id: p.assembled_tf for p in self.asm.parts}
        fixed = {p.part_id: p.assembled_tf for p in self.asm.parts if p.fixed}
        self.state = lambda parts: AssemblyState(dict(fixed, **{q: tf[q] for q in parts}))
        self.movable = tuple(sorted(p.part_id for p in self.asm.parts if not p.fixed))
        self.S_file = None if cache_dir is None else cache_dir / f"sga_S_{model}.pkl"
        self.S_cache = pickle.loads(self.S_file.read_bytes()) if self.S_file is not None and self.S_file.exists() else {}
        self.st = dict(S_calls=0, S_s=0.0, S_cached=0, A_s=0.0, path_s=0.0, prefetch_s=0.0)

    def prefetch_contacts(self):
        """contact pairs of the finished assembly: every pair any state can need (run in a thread)."""
        t0 = perf_counter()
        self.ev.graph(self.state(self.movable))
        self.st["prefetch_s"] = perf_counter() - t0

    def S(self, parts):
        from asmcore.mechanics.stability_sweep import DirectionalStabilityAnalyzer, StabilitySweepConfig
        key = frozenset(parts)
        if not key:
            return float("nan")
        if key in self.S_cache:
            self.st["S_cached"] += 1
            return self.S_cache[key]
        t0 = perf_counter()
        st = self.state(key)
        v = DirectionalStabilityAnalyzer(self.asm, st, self.ev.graph(st), config=StabilitySweepConfig()).analyze().sampled_minimum_load_factor
        self.S_cache[key] = v
        self.st["S_calls"] += 1
        self.st["S_s"] += perf_counter() - t0
        return v

    def run(self, scene, gtab, log=print):
        """the disassembly pass (sga_orders.py's rule) with G from gtab (grasp_table)."""
        from asmcore.motion.directions import DirectionConfig, assembly_directions
        from asmcore.planning.quality import score_assemblability
        frame = self.model.startswith("triangular_frame")
        stable_cache = {}

        def stable(parts):
            key = frozenset(parts)
            if key not in stable_cache:
                stable_cache[key] = (self.ev.equilibrium(self.state(key), ()).status == "feasible" if frame
                                     else scene.model.stable_rule(set(key)))
            return stable_cache[key]

        def path_ok(S, p):
            t0 = perf_counter()
            ok = scene.insertable(p, frozenset(S)) if frame else not scene.model.insertion_blockers(p, set(S))
            self.st["path_s"] += perf_counter() - t0
            return ok

        def G(S, p):
            i, j = gtab["at"][p]
            m = np.ones(j - i, bool)
            for q in S:
                m &= gtab["free"][q][i:j]
            return int(m.sum())

        t0 = perf_counter()
        full = self.movable
        E, removals, rejected = {}, {}, {}
        level = [full]
        while level:
            nxt = set()
            for R in level:
                removals[R] = []
                for p in R:
                    S = tuple(q for q in R if q != p)
                    if not (stable(R) and stable(S) and path_ok(S, p)):
                        rejected[S, p] = "path or support"
                        continue
                    t1 = perf_counter()
                    A = float(score_assemblability(assembly_directions(self.ev.graph(self.state(R)), (p,), config=DirectionConfig())).score)
                    self.st["A_s"] += perf_counter() - t1
                    e = dict(S_after=self.S(R), S_left=self.S(S), G=G(S, p), A=A)
                    bad = [k for k, v in (("S", e["S_after"]), ("S", e["S_left"] if S else 1.0), ("G", e["G"]), ("A", e["A"])) if not v > 0]
                    if bad:
                        rejected[S, p] = "+".join(sorted(set(bad)))
                        continue
                    E[S, p] = e
                    removals[R].append(p)
                    nxt.add(S)
            level = sorted(s for s in nxt if s)
        paths = {(): 1}

        def count(R):
            if R not in paths:
                paths[R] = sum(count(tuple(q for q in R if q != p)) for p in removals[R])
            return paths[R]
        n_orders = count(full)
        E = {(S, p): e for (S, p), e in E.items() if paths[S] and paths.get(tuple(sorted(S + (p,))), 0)}
        nxt = {}
        for S, p in E:
            nxt.setdefault(S, set()).add(p)
        orders = []

        def rec(R, suf):
            if not R:
                orders.append(tuple(suf))
            for p in removals.get(R, ()):
                S = tuple(q for q in R if q != p)
                if (S, p) in E:
                    rec(S, [p] + suf)
        rec(full, [])
        assert len(orders) == n_orders

        def xi(order):
            steps = [E[tuple(sorted(order[:k])), order[k]] for k in range(len(order))]
            return min(s["S_after"] for s in steps) * min(s["G"] for s in steps) * min(s["A"] for s in steps)
        vals = [xi(o) for o in orders]
        top = max(vals) if vals else float("nan")
        best = [list(o) for o, v in zip(orders, vals) if abs(v - top) < 1e-12]
        if self.S_file is not None:
            self.S_file.parent.mkdir(parents=True, exist_ok=True)
            self.S_file.write_bytes(pickle.dumps(self.S_cache))
        self.st.update(pass_s=perf_counter() - t0, contact_pairs=self.ev.stats["pairs"], contact_pair_s=self.ev.stats["pair_s"],
                       graphs=self.ev.stats["graphs"], graph_s=self.ev.stats["graph_s"])
        log(f"merged S/G/A pass: {len(removals)} states, {len(E)} feasible edges, {len(rejected)} rejected, {n_orders} orders;"
            f" best xi {top:.4f} by {len(best)} order(s); S {self.st['S_calls']} sweeps {self.st['S_s']:.1f}s"
            f" ({self.st['S_cached']} cached), A {self.st['A_s']:.1f}s, contact pairs {self.ev.stats['pairs']}"
            f" {self.ev.stats['pair_s']:.1f}s  ({self.st['pass_s']:.0f}s)")
        return PassResult(E, nxt, orders, n_orders, len(removals), rejected, best, top, dict(self.st))
