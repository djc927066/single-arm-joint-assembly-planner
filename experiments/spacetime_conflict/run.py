"""Run one search on a cached instance, cold geometry cache (one method per process, so GPU times compare).

    python -X utf8 -m experiments.spacetime_conflict.run --model triangular_frame6 --cache <dir> --method stc
methods: stc (space-time conflict search), stc_notime (same, without the time branch: order only through
the DP), split (experiments/conflict_split, --split-k 8), main (lattice_joint.search).
All plain (no table prices) unless --prices; the same reverse-greedy incumbent U0 for every method
(with --prices the per-set prices are tuned for every method, so U0 is the same too).
Output: _out/<model>_<method>[_prices].json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np

OUT = Path(__file__).resolve().parent / "_out"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--cache", required=True)
    ap.add_argument("--method", required=True, choices=("stc", "stc_notime", "split", "main"))
    ap.add_argument("--prices", action="store_true",
                    help="table prices: per undecided set for split / main, whole-assembly prices for stc")
    ap.add_argument("--cap", type=int, default=2_000_000)
    a = ap.parse_args()
    from lattice_joint.lattice import Lattice
    from lattice_joint.merged.pipeline import build_instance
    from lattice_joint.prices import table_prices
    from lattice_joint.search import LatticeSearch, plan_cost
    OUT.mkdir(exist_ok=True)
    t = perf_counter()
    inst = build_instance(a.model, Path(a.cache))[0]
    lat = Lattice(inst).build()
    load_s = perf_counter() - t
    probe = LatticeSearch(inst, lat)
    root0 = lat.root
    U0, plan0 = probe.dive()
    if a.prices:
        lat.root = max(root0, table_prices(inst, lat, 1.2 * root0 if U0 is None else U0))
        U1, plan1 = probe.dive()
        if U1 is not None and (U0 is None or U1 < U0):
            U0, plan0 = U1, plan1
    U0 = np.inf if U0 is None else U0
    g0 = dict(inst.geo.st)
    print(f"root {root0:.4f} -> {lat.root:.4f}, U0 {U0:.4f}; geometry so far {g0}", flush=True)
    t = perf_counter()
    if a.method in ("stc", "stc_notime"):
        from .search import SpaceTimeConflictSearch
        pr = None
        if a.prices:
            from .prices_whole import whole_prices
            t1 = perf_counter()
            wb, price, total = whole_prices(inst, lat, U0)
            pr = (price, total)
            print(f"whole-assembly prices: bound {wb:.4f}  ({perf_counter() - t1:.0f}s, part of the search time)", flush=True)
        U, plan, st = SpaceTimeConflictSearch(inst, lat, U0=U0, plan0=plan0, cap=a.cap,
                                              use_time=a.method == "stc", prices=pr).run()
    elif a.method == "split":
        # archived 2026-11-29 (archive/cleanup_20261129/experiments/conflict_split, local only): copy it back to use
        from experiments.conflict_split.search import ConflictSplitSearch
        U, plan, st = ConflictSplitSearch(inst, lat, U0=U0, plan0=plan0, cap=a.cap, prices=a.prices, split_k=8).run()
    else:
        res = LatticeSearch(inst, lat, U0=U0, plan0=plan0, cap=a.cap, min_free_gb=2.0).run()
        U, plan, st = res.U, res.plan, res.stats
    secs = perf_counter() - t
    gs = {k: inst.geo.st[k] - g0.get(k, 0) for k in inst.geo.st}
    ok = plan is not None and abs(plan_cost(inst, plan) - U) < 1e-9
    print(f"{a.method}: U {U:.6f} cost check {ok} order {[q for q, _ in plan] if plan else None}", flush=True)
    print(f"  search {secs:.1f}s, geometry {gs}", flush=True)
    print(f"  {dict(st)}", flush=True)
    out = dict(model=a.model, method=a.method, prices=a.prices, root_plain=root0, root=lat.root, U0=U0, U=U,
               cost_check=ok, plan=[[q, int(x)] for q, x in plan] if plan else None, search_s=secs, load_s=load_s,
               geometry=gs, stats={k: (float(v) if isinstance(v, (float, np.floating)) else v) for k, v in st.items()})
    tag = "_prices" if a.prices else ""
    (OUT / f"{a.model}_{a.method}{tag}.json").write_text(json.dumps(out, indent=1, default=float), encoding="utf-8")


if __name__ == "__main__":
    main()
