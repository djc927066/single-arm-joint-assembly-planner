"""Table prices for the WHOLE assembly (lattice_joint.prices.table_prices tunes them too, but keeps only the
bound, not the prices). Same subgradient ascent as table_prices' tune(R) with R = every part.
Returns price[p] (per pose index of p) and the price total: for any plan
    cost + sum_p price[p][x_p] - total  <=  cost.
"""
from __future__ import annotations

import numpy as np

from lattice_joint.prices import cover


def whole_prices(inst, lat, U, step=0.005, iters=1500):
    ids, fp = inst.ids, inst.feas.fp
    used, C, T = cover(inst, lat, step)
    row = {p: {int(x): i for i, x in enumerate(used[p])} for p in ids}
    arcs, lasts = [], {(): [None]}
    for S in sorted(lat.nxt, key=len):
        for last in lasts.get(S, []):
            for p in lat.nxt[S]:
                xs = lat.domain(S, p)
                S2 = tuple(sorted(S + (p,)))
                if p not in lasts.setdefault(S2, []):
                    lasts[S2].append(p)
                if len(xs):
                    arcs.append((S, last, p, S2, np.array([row[p][int(x)] for x in xs]), xs, lat.tr[last, p][xs] + lat.own[p][xs]))
    const = {p: lat.const(p) for p in ids}

    def dp(lam):
        pen = {p: C[p] @ lam for p in ids}
        F, pred = {((), None): 0.0}, {}
        for S, last, p, S2, ri, xs, base in arcs:
            v = F.get((S, last))
            if v is None:
                continue
            c = base + pen[p][ri]
            j = int(c.argmin())
            if v + c[j] < F.get((S2, p), np.inf):
                F[S2, p] = v + c[j]
                pred[S2, p] = (S, last, int(xs[j]), int(ri[j]))
        q = min(lasts[ids], key=lambda q: F.get((ids, q), np.inf) + const[q])
        plan, k = [], (ids, q)
        while k[0]:
            S, last, x, i = pred[k]
            plan.append((k[1], x, i))
            k = (S, last)
        return F[ids, q] + const[q] - lam.sum(), plan[::-1]

    def real_cost(plan):
        c, last = 0.0, None
        for p, x, _ in plan:
            c += lat.tr[last, p][x] + lat.own[p][x]
            last = p
        return c + const[last]

    def clear(plan):
        for a, (p, x, _) in enumerate(plan):
            for q, y, _ in plan[a + 1:]:
                f = fp.get(((p, x), q))
                if f is not None and y in f:
                    return False
        return True

    lam = np.zeros(T)
    best, blam, alpha, stall, ub = -np.inf, lam, 1.0, 0, U
    for _ in range(iters):
        L, plan = dp(lam)
        if L > best + 1e-7:
            best, blam, stall = L, lam.copy(), 0
        else:
            stall += 1
            if stall >= 40:
                alpha, stall, lam = max(alpha / 2, 1e-3), 0, blam.copy()
                L, plan = dp(lam)
        if clear(plan):
            ub = min(ub, real_cost(plan))
        g = sum(C[p][i].toarray().ravel() for p, _, i in plan) - 1
        g[(lam <= 0) & (g < 0)] = 0
        n = float(g @ g)
        if n == 0:
            break
        lam = np.maximum(0, lam + alpha * max(ub - L, 1e-4) / n * g)
    price = {}
    for p in ids:
        price[p] = np.zeros(len(lat.own[p]))
        price[p][used[p]] = C[p] @ blam
    return best, price, float(blam.sum())
