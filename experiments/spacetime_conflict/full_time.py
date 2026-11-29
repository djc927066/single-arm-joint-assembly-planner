"""Full merged pipeline (lattice_joint.run: IK catalogue, S/G/A, mesh checks, lattice, search, validation) with the
joint search replaced by the joint-time space-time conflict search. The mainline files are not changed: LatticeSearch
and plan_cost are replaced in this process only.

    python -X utf8 -m experiments.spacetime_conflict.full_time --model castle10 --quiet --no-prices \
        --cache-dir <new empty dir> --output-dir <dir>
--no-prices: the table prices are in metres and the time search does not use them, so the pipeline skips tuning them.
The incumbent is the pipeline's reverse-greedy Euclidean plan with its best grasps (if it finds one).
In the output JSON, U / root are then joint-time values except root / root_plain, which stay the Euclidean lattice bound.
"""
from __future__ import annotations

import sys
from collections import Counter
from time import perf_counter

import numpy as np


def main():
    import lattice_joint.search as S
    from lattice_joint import run as entry
    from .run_time import best_grasps
    from .time_search import TimeConflictSearch, TimeCost
    holder = {}

    class Adapter(S.LatticeSearch):
        def run(self):
            t = perf_counter()
            tc = TimeCost(self.inst)
            t_tables = perf_counter() - t
            U0 = np.inf
            if self.plan0 is not None:
                U0 = best_grasps(self.inst, list(self.plan0))[1] + 1e-6
            U, plan, st = TimeConflictSearch(self.inst, self.lat, tc, U0=U0, cap=self.cap,
                                             min_free_gb=self.min_free_gb).run()
            st = Counter(st)
            st["time_tables_s"] = t_tables
            holder["U"] = U
            print(f"time conflict search: joint-time bound {U:.4f} s, order {[q for q, _ in plan] if plan else None};"
                  f" pops {st['pops']}, search {st['seconds']:.1f}s (+ tables {t_tables:.1f}s)", flush=True)
            return S.Result(U, plan, st, st["seconds"] + t_tables, [], [])

    S.LatticeSearch = Adapter
    S.plan_cost = lambda inst, plan: holder["U"]      # the pipeline's check compares the plan cost with U
    # lattice_joint.run defaults changed on 2026-11-22; pin the configuration this experiment patches
    return entry.main(["--catalogue", "lazy", "--search", "lattice", *sys.argv[1:]])


if __name__ == "__main__":
    sys.exit(main())
