"""Contact analysis cached per part pair (point 2).

asmcore.contact.analysis.analyze_contacts analyses every pair of present parts again for each assembly
state. Two parts at their goal poses touch in the same way whatever else is installed, so the pair
results are cached and every state's analysis is assembled from them. The assembled ContactAnalysis is
the one analyze_contacts would return (same loop, same digest), so graphs, S and A are unchanged.
"""
from __future__ import annotations

from itertools import combinations
from time import perf_counter

from asmcore.contact.analysis import analyze_pair
from asmcore.contact.graph import build_contact_graph, state_geometry_binding
from asmcore.model import ContactAnalysis, ContactConfig, digest
from asmcore.planning.sequence import SequenceEvaluator


class PairCachedEvaluator(SequenceEvaluator):
    """SequenceEvaluator whose contact graphs reuse the analysis of each part pair (poses included in the key)."""

    def __init__(self, assembly, config, supports=()):
        super().__init__(assembly, config, supports)
        self.pairs = {}
        self.stats = dict(pairs=0, pair_s=0.0, graphs=0, graph_s=0.0)

    def _pair(self, a, ta, b, tb, cfg):
        key = (a.part_id, b.part_id, digest((ta, tb)))
        if key not in self.pairs:
            t0 = perf_counter()
            self.pairs[key] = analyze_pair(a, ta, b, tb, config=cfg, backend=self.backend)
            self.stats["pairs"] += 1
            self.stats["pair_s"] += perf_counter() - t0
        return self.pairs[key]

    def analysis(self, state):
        """as analyze_contacts(assembly, state, backend=self.backend) (the MeshProximity branch)."""
        cfg, backend, asm = ContactConfig(), self.backend, self.assembly
        by_id = {p.part_id: p for p in asm.parts}
        patches, diagnostics, stats = [], [], []
        for aid, bid in combinations(state.present_part_ids, 2):
            r = self._pair(by_id[aid], state.poses[aid], by_id[bid], state.poses[bid], cfg)
            patches.extend(r.patches)
            diagnostics.extend(r.pair_diagnostics)
            stats.append(r.statistics)
        mates = tuple(m for m in asm.mating_relations if m.part_a in state.poses and m.part_b in state.poses)
        return ContactAnalysis(
            tuple(patches), tuple(diagnostics),
            digest(("mesh_contact/3", [(p.part_id, p.geometry.geometry_id) for p in asm.parts], state, cfg,
                    backend.geometry_config, backend.tol)),
            mates, {"pair_count": len(diagnostics), "pairs": stats},
            input_binding=state_geometry_binding(asm, state))

    def graph(self, state):
        key = digest(state)
        if key not in self.graphs:
            t0 = perf_counter()
            self.graphs[key] = build_contact_graph(self.assembly, state, self.analysis(state))
            self.stats["graphs"] += 1
            self.stats["graph_s"] += perf_counter() - t0
        return self.graphs[key]
