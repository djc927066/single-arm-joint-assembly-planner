"""Merged preparation for lattice_joint: IK catalogue and S/G/A in one pass (2026-11-10).

The original search entry is preserved in lattice_joint.run_before; lattice_joint.run now uses this
package by default. joint_search.screen and sga_orders.py are preserved. This
package builds the same instance with less repeated work:
  catalogue  reordered IK catalogue, default since 2026-11-22: goal IK -> S/G/A -> goal-side mesh check ->
             approach pre-filter -> pick IK -> pick-side mesh check
  ik_lazy    (archived, --catalogue lazy) IK catalogue that stops solving pick poses once the positions the
             search keeps are found (5)
  contacts   contact analysis cached per part pair, shared by every assembly state (2)
  sga        G from the IK catalogue's goal configurations with per-part collision tables (1); one
             disassembly pass computes S, A, G and the lattice (3); S cached per model, contact pairs
             computed while the IK catalogue is built (4)
  pipeline   the whole run: instance, lattice, search (default joint-time conflict search; archived lattice
             search with prices), validation
  compare    before / after timing on one model with cold caches

    python -X utf8 -m lattice_joint.merged.compare --model triangular_frame8 --mode after
"""
