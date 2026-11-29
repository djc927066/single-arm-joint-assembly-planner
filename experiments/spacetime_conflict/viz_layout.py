"""Layouts of the Euclidean optimum (mainline objective) vs the joint-time optimum (new search), side by side.

    python -X utf8 -m experiments.spacetime_conflict.viz_layout dump --model castle10 --cache <dir>   (GPU instance)
    python -X utf8 -m experiments.spacetime_conflict.viz_layout plot                                   (offline)
dump reads _out/<model>_stc*.json (Euclidean plan) and _out/<model>_time.json (joint-time plan, its validation),
writes _out/layout_<model>.json (table, robot keep-out, assembly outline, footprints of both plans).
plot draws _out/layout_compare.png: per model, left = Euclidean optimum, right = joint-time optimum; a part is blue
if it lies at the same pose in both plans, orange if it moved (its old place dotted on the right); the number is
the install order.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parent / "_out"
MODELS = ("triangular_frame6", "triangular_frame8", "twin10", "castle10")
SAME, MOVED = "#2a78d6", "#eb6834"          # reference palette slots 1, 2 (validated pair)
INK, INK2, MUTED, SURFACE = "#0b0b0b", "#52514e", "#8a8984", "#fcfcfb"


def dump(model, cache):
    from curobo_bridge.runtime import prepare
    prepare()                                   # torch before shapely / numpy DLLs on Windows (c10.dll)
    from shapely.geometry import MultiPoint
    from lattice_joint.merged.pipeline import build_instance
    inst = build_instance(model, Path(cache))[0]
    sc, O = inst.pb.scene, inst.O
    eu = None
    for tag in ("_stc_prices", "_stc"):
        f = OUT / f"{model}{tag}.json"
        if f.exists():
            eu = json.loads(f.read_text(encoding="utf-8"))
            break
    tm = json.loads((OUT / f"{model}_time.json").read_text(encoding="utf-8"))

    def plan(rows):
        out = []
        for q, x in rows:
            key = O["poses"][q][int(x)]
            P = sc.polygons[q][key]
            out.append(dict(part=q, key=key, poly=np.asarray(P.exterior.coords).tolist(),
                            c=[P.centroid.x, P.centroid.y]))
        return out
    pts = np.vstack([np.asarray(sc.meshes[q].vertices) @ sc.goal[q][:3, :3].T + sc.goal[q][:3, 3]
                     for q in ("base",) + tuple(inst.ids)])[:, :2]
    hull = MultiPoint(pts).convex_hull
    d = dict(model=model, table_center=np.asarray(sc.table_center).tolist(), table_size=np.asarray(sc.table_size).tolist(),
             assembly=np.asarray(hull.exterior.coords).tolist(), home=inst.home[:2].tolist(),
             euclid=dict(plan=plan(eu["plan"]), cost_m=eu["U"], time_lb=tm["euclid"]["time_lb"],
                         executed=(tm["euclid"].get("validated") or {}).get("time")),
             time=dict(plan=plan(tm["time"]["plan"]), time_lb=tm["time"]["U"],
                       executed=(tm["time"].get("validated") or {}).get("time")))
    (OUT / f"layout_{model}.json").write_text(json.dumps(d, indent=1), encoding="utf-8")
    print(f"-> layout_{model}.json", flush=True)


def plot():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Polygon, Rectangle
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    data = [json.loads((OUT / f"layout_{m}.json").read_text(encoding="utf-8")) for m in MODELS
            if (OUT / f"layout_{m}.json").exists()]
    fig, axes = plt.subplots(len(data), 2, figsize=(13, 5.6 * len(data)), facecolor=SURFACE)
    axes = np.atleast_2d(axes)
    summary = []
    for r, d in enumerate(data):
        e, t = d["euclid"]["plan"], d["time"]["plan"]
        ek = {s["part"]: s["key"] for s in e}
        tk = {s["part"]: s["key"] for s in t}
        epos = {s["part"]: s for s in e}
        moved = {q for q in tk if tk[q] != ek[q]}
        same_order = [s["part"] for s in e] == [s["part"] for s in t]
        dist = [float(np.hypot(*(np.subtract(epos[s["part"]]["c"], s["c"])))) for s in t if s["part"] in moved]
        summary.append(dict(model=d["model"], same_order=same_order, moved=len(moved), parts=len(t),
                            mean_shift_cm=100 * float(np.mean(dist)) if dist else 0.0))
        tc, ts = np.array(d["table_center"]), np.array(d["table_size"])
        lo, hi = tc[:2] - ts[:2] / 2, tc[:2] + ts[:2] / 2
        for c, (name, pl) in enumerate((("原方法：欧氏最优 + 事后选抓取", e), ("新方法：关节时间最优（顺序×布局×抓取）", t))):
            ax = axes[r, c]
            ax.set_facecolor(SURFACE)
            ax.add_patch(Rectangle(lo, *(hi - lo), fill=False, ec=MUTED, lw=1))
            ax.add_patch(Rectangle((-0.12, -0.12), 0.24, 0.24, fc="#e6e5e0", ec=MUTED, lw=1))
            ax.text(0, 0, "机械臂\n底座", ha="center", va="center", fontsize=8, color=INK2)
            ax.add_patch(Polygon(d["assembly"], closed=True, fc="#efeee9", ec=INK2, lw=1, hatch="///"))
            a = np.mean(np.array(d["assembly"]), 0)
            ax.text(a[0], a[1], "装配体", ha="center", va="center", fontsize=8, color=INK2,
                    bbox=dict(fc=SURFACE, ec="none", pad=1))
            if c == 1:
                for q in moved:
                    ax.add_patch(Polygon(epos[q]["poly"], closed=True, fill=False, ec=MOVED, lw=1, ls=":"))
            for k, s in enumerate(pl):
                col = MOVED if s["part"] in moved else SAME
                ax.add_patch(Polygon(s["poly"], closed=True, fc=col, alpha=0.85, ec=SURFACE, lw=2))
                ax.text(*s["c"], str(k + 1), ha="center", va="center", fontsize=8, color=INK, weight="bold",
                        bbox=dict(boxstyle="circle,pad=0.25", fc="white", ec=col, lw=1.2))
            ax.set_xlim(lo[0] - 0.02, hi[0] + 0.02)
            ax.set_ylim(lo[1] - 0.02, hi[1] + 0.02)
            ax.set_aspect("equal")
            ax.tick_params(colors=MUTED, labelsize=7)
            for sp in ax.spines.values():
                sp.set_visible(False)
            res = d["euclid"] if c == 0 else d["time"]
            ex = res.get("executed")
            ax.set_title(f"{d['model']}  {name}\n时间下界 {res['time_lb']:.2f} s，验证后执行 "
                         + (f"{ex:.2f} s" if ex else "—"), fontsize=10, color=INK, loc="left")
            names = [f"{k + 1}.{s['part']}" for k, s in enumerate(pl)]
            order = "  ".join(names[:5]) + ("\n" + "  ".join(names[5:]) if len(names) > 5 else "")
            ax.text(0.0, -0.06, "顺序：" + order, transform=ax.transAxes, fontsize=7.5, color=INK2, va="top")
    fig.legend(handles=[Rectangle((0, 0), 1, 1, fc=SAME), Rectangle((0, 0), 1, 1, fc=MOVED),
                        Rectangle((0, 0), 1, 1, fill=False, ec=MOVED, ls=":")],
               labels=["两种方法位置相同", "新方法换了位置", "原方法中的位置"], loc="upper center", ncol=3,
               frameon=False, fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.985), h_pad=3)
    f = OUT / "layout_compare.png"
    fig.savefig(f, dpi=110, facecolor=SURFACE)
    (OUT / "layout_compare.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"-> {f}")
    for s in summary:
        print(s)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=("dump", "plot"))
    ap.add_argument("--model")
    ap.add_argument("--cache")
    a = ap.parse_args()
    if a.what == "dump":
        dump(a.model, a.cache)
    else:
        plot()


if __name__ == "__main__":
    main()
