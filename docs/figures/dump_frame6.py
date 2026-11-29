"""Geometry for the STC slide figures (frame6): table, assembly, HOME, footprints of every pose in the search trace,
per-part goal outlines, the S/G/A lattice. Reads the default-entry cache (no IK solved: cache hit)."""
import json
import pickle
import sys
from pathlib import Path

import numpy as np

R = Path("E:/Projects/single-arm-joint-assembly-planner")
CACHE = R / "lattice_joint/_output/triangular_frame6_default_20261122_202009/cache"
TRACE = R / "experiments/spacetime_conflict/_out/triangular_frame6_trace.json"
OUT = Path(sys.argv[1])

from curobo_bridge.runtime import prepare
prepare()
from shapely.geometry import MultiPoint
from lattice_joint.merged.catalogue import build_instance_reordered

inst = build_instance_reordered("triangular_frame6", CACHE, log=lambda *a: None)[0]
sc = inst.pb.scene
tr = json.loads(TRACE.read_text(encoding="utf-8"))
keys = set()
for e in tr["events"]:
    if e["ev"] == "dp":
        for r in e["plan"]:
            keys.add((r["part"], r["key"]))
poly = {f"{q}|{k}": np.asarray(sc.polygons[q][k].exterior.coords).tolist() for q, k in sorted(keys)}
goal = {}
for q in ("base",) + tuple(inst.ids):
    V = np.asarray(sc.meshes[q].vertices) @ sc.goal[q][:3, :3].T + sc.goal[q][:3, 3]
    goal[q] = np.asarray(MultiPoint(V[:, :2]).convex_hull.exterior.coords).tolist()
# all candidate positions per part (for the "domain" picture)
allpos = {q: [[float(v) for v in k.split(",")[:2]] for k in inst.O["poses"][q]] for q in inst.ids}
tab = pickle.loads(next((CACHE / "ik").glob("*.pkl")).read_bytes())
trav = tab["extra"]["trav"]
d = dict(table_center=np.asarray(sc.table_center).tolist(), table_size=np.asarray(sc.table_size).tolist(),
         home=inst.home[:2].tolist(), poly=poly, goal=goal, allpos=allpos,
         lattice=[[list(S), p] for (S, p) in trav.edges], orders=[list(o) for o in trav.orders],
         n_options={q: len(inst.O["opt"][q]) for q in inst.ids})
OUT.write_text(json.dumps(d), encoding="utf-8")
print("->", OUT, len(poly), "footprints")
