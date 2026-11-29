"""Space-time conflict search with the joint-time cost: the default search of lattice_joint.run since 2026-11-22.

From experiments/spacetime_conflict/time_search.py (2026-11-21, kept there unchanged); best_grasps from
experiments/spacetime_conflict/run_time.py.

Same nodes, conflicts and branching as search.SpaceTimeConflictSearch; only the cost and the in-node DP change.
Cost of a plan (rest-to-rest joint-time lower bound t_acc, as joint_search.problem / lattice_joint.validate):
    per step, option o = (pose x, grasp g) of part p
        transit   t_acc(start, hover(x, g))         start = HOME or retreat(g_prev) of the previous part
        own       fix_pick(p, x, g) + fix_goal(p, g) + t_acc(lift(x, g), preins(g))
    + t_acc(retreat(g_last), HOME)
The previous step enters only through its goal-side grasp (retreat depends on the grasp, not on the pose), so
the DP state is (installed set S, last part, last part's grasp): the grasp is chosen by the DP and the plan's
optimality covers it. A plan is conflict-free when its OWN option of every part is free of the later parts on
the table (the cost depends on the grasp, so another option at the same pose does not do).
"""
from __future__ import annotations

import numpy as np

from .conflict_search import SpaceTimeConflictSearch


class TimeCost:
    """per option own time, transit matrices retreat(q, g) -> hover(p, o), HOME rows."""

    def __init__(self, inst):
        from joint_search.problem import HOME, t_acc
        pb, O, cat = inst.pb, inst.O, inst.pb.cat
        self.ids = inst.ids
        self.og = {p: np.array([g for _, g in O["opt"][p]]) for p in self.ids}
        hover, own, ret = {}, {}, {}
        for p in self.ids:
            gl = O["gl"][p]
            H, L, own_p = [], [], []
            for xi, gi in O["opt"][p]:
                x, g = O["poses"][p][xi], gl[gi]
                e, v = cat["pick"][p][x][g], cat["goal"][p][g]
                H.append(e["hover"])
                own_p.append(pb.fix_pick[p, x, g] + pb.fix_goal[p, g] + float(t_acc(e["lift"], v["preins"])))
            hover[p], own[p] = np.array(H), np.array(own_p)
            ret[p] = np.array([cat["goal"][p][g]["retreat"] for g in gl])
        self.own = own
        self.home = {p: t_acc(HOME[None], hover[p]) for p in self.ids}                  # [n_opt]
        self.back = {p: t_acc(ret[p], HOME[None]) for p in self.ids}                    # [n_grasp]
        self.tr = {(q, p): t_acc(ret[q][:, None], hover[p][None]).astype(np.float64)    # [n_grasp_q, n_opt_p]
                   for q in self.ids for p in self.ids if q != p}
        self.hover, self.ret = hover, ret

    def plan_cost(self, plan):
        """plan = [(p, option)] in forward order -> joint-time lower bound of the execution"""
        c, prev = 0.0, None
        for p, o in plan:
            c += float(self.home[p][o] if prev is None else self.tr[prev[0], p][self.og[prev[0]][prev[1]], o])
            c += float(self.own[p][o])
            prev = (p, o)
        return c + float(self.back[prev[0]][self.og[prev[0]][prev[1]]])


class TimeConflictSearch(SpaceTimeConflictSearch):
    def __init__(self, inst, lat, tc, **kw):
        super().__init__(inst, lat, prices=None, **kw)
        self.tc = tc
        self.own_o = tc.own                       # used to rank poses in lazy blocking splits

    def dp(self, doms, prec):
        from time import perf_counter
        t = perf_counter()
        tc = self.tc
        pred = {}
        for a, b in prec:
            pred.setdefault(b, set()).add(a)
        F = {((), None): np.zeros(1)}
        back = {}                                  # (S2, p) -> (arc index, g_last row, option) per grasp of p
        for ai, (S, last, p, S2) in enumerate(self.arcs):
            V = F.get((S, last))
            if V is None:
                continue
            pr = pred.get(p)
            if pr and not pr <= self.Sset[S]:
                continue
            dom = self.doms[doms[self.pi[p]]]
            opts = dom[self.base(S, p)[dom]]
            if not len(opts):
                continue
            rows = np.flatnonzero(np.isfinite(V))
            if not len(rows):
                continue
            if last is None:
                M = (tc.home[p][opts] + tc.own[p][opts])[None]
            else:
                M = V[rows][:, None] + tc.tr[last, p][rows][:, opts] + tc.own[p][opts][None]
            j = M.argmin(0)
            val = M[j, np.arange(len(opts))]
            gidx = self.og[p][opts]
            order = np.lexsort((val, gidx))
            gs = gidx[order]
            first = order[np.r_[True, gs[1:] != gs[:-1]]]
            key = (S2, p)
            cur = F.get(key)
            if cur is None:
                n = len(self.inst.O["gl"][p])
                cur = F[key] = np.full(n, np.inf)
                back[key] = (np.full(n, -1), np.full(n, -1), np.full(n, -1))
            ba, bg, bo = back[key]
            g1 = gidx[first]
            better = val[first] < cur[g1]
            if better.any():
                sel, gsel = first[better], g1[better]
                cur[gsel] = val[sel]
                ba[gsel] = ai
                bg[gsel] = rows[j[sel]] if last is not None else 0
                bo[gsel] = opts[sel]
        best, end = np.inf, None
        for l in self.full_lasts:
            V = F.get((self.full, l))
            if V is None:
                continue
            w = V + tc.back[l]
            g = int(np.argmin(w))
            if w[g] < best:
                best, end = float(w[g]), (l, g)
        self.st["t_dp"] += perf_counter() - t
        self.st["dp_calls"] += 1
        if end is None:
            return np.inf, None, np.inf
        plan, (p, g), S2 = [], end, self.full
        while True:
            ba, bg, bo = back[S2, p]
            ai, gl_, o = int(ba[g]), int(bg[g]), int(bo[g])
            plan.append((p, o))
            S, last, _, _ = self.arcs[ai]
            if last is None:
                break
            S2, p, g = S, last, gl_
        return best, plan[::-1], best

    def first_conflict(self, doms, plan):
        """as the parent, but the plan's own option must be free (cost depends on the grasp)."""
        geo, fp, oi = self.geo, self.feas.fp, self.geo.oi
        n = len(plan)
        xs = [int(self.opose[p][o]) for p, o in plan]
        for i in range(n):
            for j in range(i + 1, n):
                f = fp.get(((plan[i][0], xs[i]), plan[j][0]))
                if f is not None and xs[j] in f:
                    return ("fp", i, j), xs
        pick, goal = [], []
        for i in range(n):
            for j in range(i + 1, n):
                b = oi[(plan[j][0], xs[j])]
                if (b, plan[i][0], xs[i]) not in geo.bp:
                    pick.append((b, plan[i][0], xs[i]))
                if (b, plan[i][0]) not in geo.bg:
                    goal.append((b, plan[i][0]))
        if pick or goal:
            self.st["check_calls"] += 1
            from time import perf_counter
            t = perf_counter()
            geo.resolve(pick, goal)
            self.st["t_res_check"] += perf_counter() - t
        for i in range(n):
            p, o = plan[i]
            x = xs[i]
            lo, go = int(self.loc(p, x, np.array([o]))[0]), int(self.og[p][o])
            for j in range(i + 1, n):
                b = oi[(plan[j][0], xs[j])]
                if geo.bp[b, p, x][lo] or geo.bg[b, p][go]:
                    return ("blk", i, o, j), xs
        return None, xs


def best_grasps(inst, plan):
    """plan [(p, pose index)] -> (catalogue grasps, joint-time bound) by the validation's grasp DP"""
    from .validate import choose_grasps, usable_grasps
    O = inst.O
    steps = [(q, O["poses"][q][x]) for q, x in plan]
    cands = [usable_grasps(inst, list(plan), k) for k in range(len(plan))]
    gs, lb = choose_grasps(inst.pb, steps, cands, set())
    return gs, float(lb)
