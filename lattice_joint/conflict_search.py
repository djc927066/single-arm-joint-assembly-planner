"""Space-time conflict search: the node, bound, conflict and branching machinery (mainline since 2026-11-22).

From experiments/spacetime_conflict/search.py (2026-11-21, kept there unchanged). The cost here is the Euclidean
chain cost of the lattice (Lattice.own / Lattice.tr); the default pipeline uses its joint-time subclass
(time_search.TimeConflictSearch).

Layout outside, order inside.
  node      = a domain (set of options (pose, grasp)) per part + a set of precedence constraints a < b
  bound     = ONE forward DP on the installed-set lattice that chooses the order AND one option per part:
              arc (S, last) --p--> costs min over the options of p in its domain that are free under the
              installed set S (Feasibility.base_ok) of own + transit(last -> p); arcs that break a precedence
              constraint are left out. Conflicts between parts on the table are ignored here, so the value
              is a lower bound of every plan in the node, and it is exact for the plan it returns.
  check     = the DP plan's pairwise conflicts, cheapest first:
                footprint  p at x and q at y closer than the gap (any order)
                blocking   q (installed after p) lying at y kills every option of p at x still allowed
  branch    blocking of option o of p at x by q at y (q after p in the plan), three disjoint children:
                T   q < p                                    (time: q leaves the table before p is picked)
                S1  p < q, q drops the poses that kill o     (space)
                S2  p < q, q keeps only those poses, p drops o and every option at x all of them kill
              footprint p at x / q at y, two children (order does not matter):
                A   q drops the poses overlapping p at x
                B   q keeps only those poses, p drops pose x
  A node whose DP plan has no conflict is a feasible plan with cost = bound: the first one popped is optimal.

The order is never branched on directly: the lattice is narrow (tens of arrows for ten parts), so the DP
re-solves it inside every node; a precedence constraint only removes lattice arrows.
"""
from __future__ import annotations

import heapq
from collections import Counter
from time import perf_counter

import numpy as np
import psutil


class SpaceTimeConflictSearch:
    def __init__(self, inst, lat, U0=np.inf, plan0=None, cap=2_000_000, min_free_gb=2.0, log=print,
                 split_k=8, use_time=True, prices=None):
        """prices = (price[p] per pose index, total) from prices_whole: the bound becomes
        max(plain DP, priced DP - total); conflicts are still read off the plain DP plan."""
        self.inst, self.lat, self.geo, self.feas = inst, lat, inst.geo, inst.feas
        self.prices = prices
        self.U0, self.plan0, self.cap, self.min_free_gb, self.log = U0, plan0, cap, min_free_gb, log
        self.split_k, self.use_time = split_k, use_time
        O = inst.O
        self.ids = inst.ids
        self.pi = {p: i for i, p in enumerate(self.ids)}
        self.opose = {p: np.array([x for x, _ in O["opt"][p]]) for p in self.ids}
        self.og = self.feas.opt_g
        own = {p: lat.own[p][self.opose[p]] for p in self.ids}
        self.own_o = own
        # option cost per (last, p): own + transit from last's goal (None = HOME)
        self.acost = {(q, p): own[p] + lat.tr[q, p][self.opose[p]] for p in self.ids for q in [None, *self.ids] if q != p}
        self.const = {p: lat.const(p) for p in self.ids}
        self.price_o = None if prices is None else {p: prices[0][p][self.opose[p]] for p in self.ids}
        # lattice arcs in DP order: (S, last, p, S2)
        lasts = {(): [None]}
        self.arcs = []
        for S in sorted(lat.nxt, key=len):
            for last in lasts.get(S, []):
                for p in sorted(lat.nxt[S]):
                    S2 = tuple(sorted(S + (p,)))
                    self.arcs.append((S, last, p, S2))
                    if p not in lasts.setdefault(S2, []):
                        lasts[S2].append(p)
        self.full = self.ids
        self.full_lasts = lasts.get(self.full, [])
        self.Sset = {S: frozenset(S) for S in lasts}
        self._base = {}
        self.doms, self._arc = [], {}           # domain registry; arc cache (dom id, S, last, p) -> (cost, option)
        self.st = Counter()

    # ---- helpers ------------------------------------------------------------------------------
    def base(self, S, p):
        k = (S, p)
        if k not in self._base:
            okp, okg = self.feas.base_ok(S, p)
            self._base[k] = okp & okg[self.og[p]]
        return self._base[k]

    def new_dom(self, arr):
        self.doms.append(np.asarray(arr, dtype=int))
        return len(self.doms) - 1

    def loc(self, p, x, opts):
        return np.searchsorted(self.geo.opt_at[p][x], opts)

    def arc(self, d, S, last, p):
        k = (d, S, last, p)
        v = self._arc.get(k)
        if v is None:
            dom = self.doms[d]
            m = self.base(S, p)[dom]
            if m.any():
                opts = dom[m]
                c = self.acost[last, p][opts]
                j = int(np.argmin(c))
                cp = float(np.min(c + self.price_o[p][opts])) if self.price_o is not None else 0.0
                v = (float(c[j]), int(opts[j]), cp)
            else:
                v = (np.inf, -1, np.inf)
            self._arc[k] = v
        return v

    # ---- bound: one DP over the lattice -------------------------------------------------------
    def dp(self, doms, prec):
        t = perf_counter()
        pred = {}
        for a, b in prec:
            pred.setdefault(b, set()).add(a)
        F, back, P = {((), None): 0.0}, {}, {((), None): 0.0}
        for S, last, p, S2 in self.arcs:
            v = F.get((S, last))
            if v is None:
                continue
            pr = pred.get(p)
            if pr and not pr <= self.Sset[S]:
                continue
            c, o, cp = self.arc(doms[self.pi[p]], S, last, p)
            if c == np.inf:
                continue
            if v + c < F.get((S2, p), np.inf):
                F[S2, p] = v + c
                back[S2, p] = (S, last, o)
            w = P[S, last] + cp
            if w < P.get((S2, p), np.inf):
                P[S2, p] = w
        best, q = np.inf, None
        for l in self.full_lasts:
            v = F.get((self.full, l))
            if v is not None and v + self.const[l] < best:
                best, q = v + self.const[l], l
        if self.price_o is not None and q is not None:
            pb = min(P[self.full, l] + self.const[l] for l in self.full_lasts if (self.full, l) in P) - self.prices[1]
            if pb > best + 1e-12:
                self.st["priced_wins"] += 1
            best_bound = max(best, pb)
        else:
            best_bound = best
        self.st["t_dp"] += perf_counter() - t
        self.st["dp_calls"] += 1
        if q is None:
            return np.inf, None, np.inf
        plan, k = [], (self.full, q)
        while k[0]:
            S, last, o = back[k]
            plan.append((k[1], o))
            k = (S, last)
        return best_bound, plan[::-1], best

    # ---- conflicts ----------------------------------------------------------------------------
    def first_conflict(self, doms, plan):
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
            t = perf_counter()
            geo.resolve(pick, goal)
            self.st["t_res_check"] += perf_counter() - t
        S = ()
        for i in range(n):
            p, o = plan[i]
            x = xs[i]
            dom = self.doms[doms[self.pi[p]]]
            at = dom[(self.opose[p][dom] == x) & self.base(S, p)[dom]]
            li, gi = self.loc(p, x, at), self.og[p][at]
            alive = np.ones(len(at), bool)
            for j in range(i + 1, n):
                b = oi[(plan[j][0], xs[j])]
                alive &= ~(geo.bp[b, p, x][li] | geo.bg[b, p][gi])
                if not alive.any():
                    break
            if not alive.any():
                # the DP's own option o: find a later part that kills it
                lo, go = int(self.loc(p, x, np.array([o]))[0]), int(self.og[p][o])
                for j in range(i + 1, n):
                    b = oi[(plan[j][0], xs[j])]
                    if geo.bp[b, p, x][lo] or geo.bg[b, p][go]:
                        return ("blk", i, o, j), xs
            S = tuple(sorted(S + (p,)))
        return None, xs

    # ---- branching ----------------------------------------------------------------------------
    def children(self, doms, prec, plan, xs, c):
        geo, oi = self.geo, self.geo.oi
        out = []
        if c[0] == "fp":
            _, i, j = c
            p, x, q = plan[i][0], xs[i], plan[j][0]
            ip, iq = self.pi[p], self.pi[q]
            dq, dp_ = self.doms[doms[iq]], self.doms[doms[ip]]
            kill = np.isin(self.opose[q][dq], self.feas.fp[((p, x), q)])
            A = list(doms); A[iq] = self.new_dom(dq[~kill])
            B = list(doms); B[iq] = self.new_dom(dq[kill]); B[ip] = self.new_dom(dp_[self.opose[p][dp_] != x])
            self.st["split_fp"] += 1
            return [(tuple(A), prec, "fp"), (tuple(B), prec, "fp")]
        _, i, o, j = c
        p, x, q, y = plan[i][0], xs[i], plan[j][0], xs[j]
        ip, iq = self.pi[p], self.pi[q]
        dq, dp_ = self.doms[doms[iq]], self.doms[doms[ip]]
        if self.use_time:
            out.append((doms, prec | {(q, p)}, "time"))
        qposes = np.unique(self.opose[q][dq])
        if self.split_k is not None:
            cost = {}
            cq = self.own_o[q]
            for o2 in dq:
                yy = int(self.opose[q][o2])
                cost[yy] = min(cost.get(yy, np.inf), float(cq[o2]))
            want = set(sorted(cost, key=cost.get)[:self.split_k]) | {y}
            want |= {int(yy) for yy in qposes if (oi[(q, int(yy))], p, x) in geo.bp and (oi[(q, int(yy))], p) in geo.bg}
            qposes = np.array(sorted(want))
        bs = [oi[(q, int(yy))] for yy in qposes]
        t = perf_counter()
        geo.resolve([(b, p, x) for b in bs], [(b, p) for b in bs])
        self.st["t_res_split"] += perf_counter() - t
        lo, go = int(self.loc(p, x, np.array([o]))[0]), int(self.og[p][o])
        kp = np.array([bool(geo.bp[b, p, x][lo] or geo.bg[b, p][go]) for b in bs])
        kill = np.isin(self.opose[q][dq], qposes[kp])
        at_x = dp_[self.opose[p][dp_] == x]
        li, gi = self.loc(p, x, at_x), self.og[p][at_x]
        allk = np.ones(len(at_x), bool)
        for b in np.array(bs)[kp]:
            allk &= geo.bp[b, p, x][li] | geo.bg[b, p][gi]
        pq = prec | {(p, q)}
        S1 = list(doms); S1[iq] = self.new_dom(dq[~kill])
        S2 = list(doms); S2[iq] = self.new_dom(dq[kill])
        S2[ip] = self.new_dom(np.setdiff1d(dp_, np.union1d(at_x[allk], [o]), assume_unique=False))
        out += [(tuple(S1), pq, "space"), (tuple(S2), pq, "space")]
        self.st["split_blk"] += 1
        return out

    # ---- search -------------------------------------------------------------------------------
    def run(self):
        st, log = self.st, self.log
        U, best = self.U0, None
        heap, cnt = [], [0]
        nodes = []

        def push(doms, prec, hist):
            f, plan, plain = self.dp(doms, prec)
            if f >= U - 1e-12 or plan is None:
                st["pruned_at_push"] += 1
                return
            nodes.append((doms, prec, plan, hist, plain))
            heapq.heappush(heap, (f, -len(prec), cnt[0], len(nodes) - 1))
            cnt[0] += 1

        t0 = perf_counter()
        gpu0 = self.geo.st.get("gpu_s", 0.0)
        root = tuple(self.new_dom(np.arange(len(self.opose[p]))) for p in self.ids)
        f_root, _, plain_root = self.dp(root, frozenset())
        st["root"], st["root_plain"] = f_root, plain_root
        push(root, frozenset(), Counter())
        while heap:
            f, _, _, nid = heapq.heappop(heap)
            if f >= U - 1e-12:
                st["stopped_at_f"] = f
                break
            st["pops"] += 1
            if st["pops"] >= self.cap:
                st["capped"] = True
                break
            if st["pops"] % 5000 == 0:
                log(f"  ... pops {st['pops']}, f {f:.4f}, U {U:.4f}, heap {len(heap)}, splits time/space/fp"
                    f" {st['br_time']}/{st['split_blk']}/{st['split_fp']}  ({perf_counter() - t0:.0f}s)")
                if psutil.virtual_memory().available < self.min_free_gb * 2 ** 30:
                    st["capped"] = st["out_of_memory"] = True
                    break
            doms, prec, plan, hist, plain = nodes[nid]
            nodes[nid] = None
            c, xs = self.first_conflict(doms, plan)
            if c is None:
                assert plain >= f - 1e-9, (plain, f)       # a conflict-free relaxed plan meets the priced bound
                U, best = plain, tuple((p, x) for (p, _), x in zip(plan, xs))
                st["complete"] += 1
                st["win_time_branches"] = hist["time"]
                st["win_space_branches"] = hist["space"]
                st["win_fp_branches"] = hist["fp"]
                st["win_precedences"] = len(prec)
                log(f"  conflict-free plan {U:.4f} at pop {st['pops']}  ({perf_counter() - t0:.0f}s)")
                break
            for d, pr, kind in self.children(doms, prec, plan, xs, c):
                if kind == "time":
                    st["br_time"] += 1
                if any(len(self.doms[k]) == 0 for k in d):
                    st["empty_domain"] += 1
                    continue
                h = Counter(hist)
                h[kind] += 1
                push(d, pr, h)
        st["seconds"] = perf_counter() - t0
        st["gpu_s"] = self.geo.st.get("gpu_s", 0.0) - gpu0
        st["nodes"] = len(nodes)
        st["arc_cache"] = len(self._arc)
        if best is None and self.plan0 is not None:
            best = self.plan0
        return U, best, st
