"""Comparison table (previous mainline vs new mainline) as a PNG for slides."""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

font_manager.fontManager.addfont("C:/Windows/Fonts/msyh.ttc")
font_manager.fontManager.addfont("C:/Windows/Fonts/msyhbd.ttc")
plt.rcParams["font.family"] = "Microsoft YaHei"

N = json.load(open(Path(__file__).with_name("table_nums.json"), encoding="utf-8"))
OLD = "原主线：状态网逆向搜索"
NEW = "新主线：时空冲突搜索 STC"
MODELS = [("castle10", "castle10（10 件）"), ("frame6", "frame6（6 件）"), ("frame8", "frame8（8 件）")]


def t(s):
    return f"{s:.1f} s（{s / 60:.2f} min）" if s >= 60 else f"{s:.1f} s（{s / 60:.2f} min）"


def gain(a, b):
    return f"−{(1 - b / a) * 100:.1f}%，快 {a / b:.1f} 倍"


rows, kinds = [], []
for key, name in MODELS:
    o, n = N[key]
    rows.append([name, OLD, t(o["full"]), t(o["search"]), f"{o['exe']:.2f} s"]); kinds.append("old")
    rows.append(["", NEW, t(n["full"]), t(n["search"]), f"{n['exe']:.2f} s"]); kinds.append("new")
    rows.append(["", "变化", gain(o["full"], n["full"]), gain(o["search"], n["search"]),
                 f"−{(1 - n['exe'] / o['exe']) * 100:.1f}%，少 {o['exe'] - n['exe']:.2f} s"]); kinds.append("gain")

head = ["模型", "方法", "全流程耗时", "其中：搜索耗时", "规划方案的执行时间"]
widths = [0.14, 0.24, 0.21, 0.21, 0.20]
H_HEAD, H_ROW = 0.62, 0.52
fig_h = H_HEAD + H_ROW * len(rows) + 0.75
fig, ax = plt.subplots(figsize=(13.33, fig_h), dpi=200)
ax.set_xlim(0, 1)
ax.set_ylim(0, fig_h)
ax.axis("off")
fig.patch.set_facecolor("white")

INK, MUTED, LINE = "#1f2328", "#57606a", "#d0d7de"
HEAD_BG, NEW_BG, GAIN_BG = "#24292f", "#e8f1fb", "#ffffff"
ACCENT = "#0b5cad"

y = fig_h - H_HEAD
x = 0.0
for w, h in zip(widths, head):
    ax.add_patch(plt.Rectangle((x, y), w, H_HEAD, color=HEAD_BG, lw=0))
    ax.text(x + w / 2, y + H_HEAD / 2, h, ha="center", va="center", color="white", fontsize=13, fontweight="bold")
    x += w

for i, (r, k) in enumerate(zip(rows, kinds)):
    y -= H_ROW
    bg = NEW_BG if k == "new" else GAIN_BG
    x = 0.0
    for j, (w, c) in enumerate(zip(widths, r)):
        if j > 0:
            ax.add_patch(plt.Rectangle((x, y), w, H_ROW, color=bg, lw=0))
        weight = "bold" if (k == "new" and j >= 1) or (k == "gain" and j >= 2) or j == 0 else "normal"
        color = ACCENT if k == "gain" and j >= 2 else (MUTED if k == "gain" else INK)
        size = 12 if j == 0 else 11.5
        yc = y + H_ROW / 2 - (H_ROW if j == 0 else 0)          # model name: centre of its three rows
        ax.text(x + w / 2, yc, c, ha="center", va="center", color=color, fontsize=size, fontweight=weight)
        x += w
    if k == "gain":
        ax.plot([0, 1], [y, y], color=INK, lw=1.2)
        # model cell spans its three rows
        ax.plot([widths[0], widths[0]], [y, y + 3 * H_ROW], color=LINE, lw=0.8)
    else:
        ax.plot([widths[0], 1], [y, y], color=LINE, lw=0.8)

note = ("原主线：欧氏代价 + 桌面定价下界 + 状态网逆向最优优先搜索（按需 IK 目录）。"
        "新主线：关节时间代价 + 时空冲突搜索（重排 IK 目录）。\n"
        "全流程 = 从空缓存开始的 lattice_joint.run 墙钟时间（IK 目录、S/G/A、网格检查、状态网、搜索、运动验证）；"
        "执行时间 = cuRobo 规划 + 网格检查验证通过的方案时长。")
ax.text(0.0, 0.32, note, ha="left", va="center", color=MUTED, fontsize=9.5, linespacing=1.6)
out = Path(sys.argv[1])
out.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(out, bbox_inches="tight", pad_inches=0.15, facecolor="white")
print(out)
