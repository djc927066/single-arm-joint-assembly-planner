"""lattice_joint: exact joint search of assembly order x initial layout on the installed-set lattice.

Mainline since 2026-11-02 (the beam search joint_search stays as it is). See README.md.
    instance.py  scene, IK catalogue, stable orders, options, lazy geometry (from joint_search)
    lattice.py   steps 1-2: D(S, p) per arrow, step costs, forward DP F, root bound
    geometry.py  options and collision checks (unchanged from experiments/bls_all_orders_20261031)
    run.py       default full pipeline: preparation + search + validation
  current (default since 2026-11-22)
    time_search.py      joint-time space-time conflict search (TimeCost, TimeConflictSearch, best_grasps)
    conflict_search.py  its node / DP bound / conflict / branching machinery (Euclidean-cost base class)
    merged/catalogue.py reordered IK catalogue (checks that do not depend on the table pose before the pick IK)
  archived (kept unchanged, still runnable)
    search.py           Euclidean reverse best-first LatticeSearch, 2026-11-02 .. 2026-11-22 (run --search lattice;
                        its dive() still gives the default search's incumbent)
    prices.py           table-price bound, used only by --search lattice
    merged/ik_lazy.py   lazy IK catalogue, 2026-11-10 .. 2026-11-22 (run --catalogue lazy)
    run_before.py       original search-only entry, before the merged preparation
    merged/compare.py   cold before/after comparison of the merged preparation (pinned to the archived options)
"""
