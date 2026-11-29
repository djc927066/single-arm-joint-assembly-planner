"""Animation of a new-mainline (STC) run: rebuild its instance from the run's cache, validate its optimal plan again
with the mainline validation (straight joint line if free, cuRobo plan otherwise; WRS mesh check of the whole
execution), keep the accepted paths and export them with lattice_joint.validated_replay (unchanged).
    python replay_default.py <run dir> <model>
writes <run dir>/assembly_animation.html, replay_data.json, accepted_paths.json
"""
import json
import sys
from pathlib import Path

from curobo_bridge.runtime import prepare

prepare()
from joint_search.validate import Validator
from lattice_joint.merged.catalogue import build_instance_reordered
from lattice_joint.merged.pipeline import validate
from lattice_joint.validated_replay import export

run, model = Path(sys.argv[1]), sys.argv[2]
res = json.loads((run / "out" / f"{model}.json").read_text(encoding="utf-8"))
inst = build_instance_reordered(model, run / "cache", log=lambda *a: None)[0]
plan = []
for q, x, key in res["layout"]:
    assert inst.O["poses"][q][int(x)] == key, (q, x, key)
    plan.append((q, int(x)))
kept, orig = {}, Validator.validate


def observe(self, node):
    r = orig(self, node)
    if r[0]:
        kept.update(val=self, node=node, accepted=r)
    return r


Validator.validate = observe
val, _ = validate(inst, plan, tries=5, log=print)
Validator.validate = orig
assert val["passed"], "validation failed"
print(f"{model}: executed {val['result']['time']:.3f} s (run reported {res['validated']['result']['time']:.3f} s)", flush=True)
sc = inst.pb.scene
if not hasattr(sc, "model"):            # frame scenes: the exporter only reads names, colours and a title
    from types import SimpleNamespace as NS
    names = {"post_A": ("A 柱", (0.37, 0.24, 0.17)), "post_B": ("B 柱", (0.37, 0.24, 0.17)),
             "post_C": ("C 柱", (0.37, 0.24, 0.17)), "beam_AB": ("AB 横梁", (0.76, 0.48, 0.24)),
             "beam_BC": ("BC 横梁", (0.76, 0.48, 0.24)), "beam_CA": ("CA 横梁", (0.76, 0.48, 0.24)),
             "cap_AB": ("AB 盖板", (0.18, 0.44, 0.48)), "cap_BC": ("BC 盖板", (0.18, 0.44, 0.48)),
             "base": ("底座", (0.83, 0.79, 0.71))}
    sc.model = NS(by={p: NS(name=names.get(p, (p,))[0], color=list(names.get(p, (p, (0.6, 0.6, 0.6)))[1]))
                      for p in ("base",) + tuple(inst.ids)},
                  spec=NS(title=f"{model} · 时空冲突搜索 STC 最优方案"))
out = export(kept["val"], kept["node"], kept["accepted"], res, run)
print(out, flush=True)
