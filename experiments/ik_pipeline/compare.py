"""Stage times and results of full runs with the old (ik_lazy) and the reordered IK catalogue.

    python -X utf8 -m experiments.ik_pipeline.compare <run dir>      (default: _out/LAST_RUN)
Reads <run dir>/<model>_{old,new}/out/<model>.json, process_time.txt and pipeline.log.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

OUT = Path(__file__).resolve().parent / "_out"


def stages(d):
    s, pp = d["seconds"], d["seconds"].get("problem_parts", {})
    cat = s.get("catalogue")
    if cat:                                            # reordered: goal IK, S/G/A, goal mesh, pick IK inside "problem"
        ik = cat["ik_goal_s"] + cat["ik_pick_s"]
        sga = cat["sga_s"]
        mesh = cat["goal_mesh_s"] + s["mesh_checks"]
        extra = pp.get("ik_catalogue_s", 0.0) - cat["catalogue_s"]       # loader overhead (pickling)
    else:
        ik, sga, mesh, extra = pp.get("ik_catalogue_s", 0.0), s["sga_pass"], s["mesh_checks"], 0.0
    return {"scene + HOME": pp.get("scene_s", 0) + pp.get("home_checks_s", 0), "IK catalogue": ik + max(extra, 0),
            "S/G/A": sga, "mesh checks": mesh, "bounds table": pp.get("bounds_s", 0), "options": s["options"],
            "lattice": s["lattice"], "initial plan": s["bound"], "search": s["search"], "validate": s["validate"],
            "internal total": s["total"]}


def main():
    run = Path(sys.argv[1]) if len(sys.argv) > 1 else Path((OUT / "LAST_RUN").read_text().strip())
    rows = {}
    for f in sorted(run.glob("*/out/*.json")):
        tag = f.parent.parent.name
        model, v = tag.rsplit("_", 1)
        d = json.loads(f.read_text(encoding="utf-8"))
        pt = (f.parent.parent / "process_time.txt").read_text()
        log = (f.parent.parent / "pipeline.log").read_text(encoding="utf-8", errors="ignore")
        m = re.search(r"options: (.*)", log)
        n_opt = sum(int(k) for k in re.findall(r"/ (\d+) \(pose, grasp\)", m.group(1))) if m else None
        ik = d.get("ik_report") or {}
        r = dict(process_s=int(re.search(r"process_s (\d+)", pt).group(1)), stages=stages(d), U=d["U"], order=d["order"],
                 pops=d["pops"], executed=(d["validated"]["result"] or {}).get("time"), passed=d["validated"]["passed"],
                 n_poses=d["n_poses"], options=n_opt, pick_ik=sum(v.get("pick_ik_solved", 0) for v in ik.values()))
        rows.setdefault(model, {})[v] = r
    for model, vs in rows.items():
        print(f"\n## {model}")
        print(f"{'':16s}" + "".join(f"{v:>12s}" for v in ("old", "new")))
        keys = list(next(iter(vs.values()))["stages"])
        for k in keys:
            print(f"{k:16s}" + "".join(f"{vs[v]['stages'][k]:12.1f}" if v in vs else f"{'-':>12s}" for v in ("old", "new")))
        for k in ("process_s", "pick_ik", "n_poses", "options", "pops", "U", "executed", "passed"):
            print(f"{k:16s}" + "".join(f"{str(round(vs[v][k], 4) if isinstance(vs[v][k], float) else vs[v][k]):>12s}"
                                        if v in vs else f"{'-':>12s}" for v in ("old", "new")))
        same = all(vs[v]["order"] == vs["old"]["order"] for v in vs) if "old" in vs else None
        print(f"same order: {same}; orders {[vs[v]['order'] for v in vs]}")
    (run / "compare.json").write_text(json.dumps(rows, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
