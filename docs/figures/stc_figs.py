"""Three slide figures explaining the space-time conflict search (STC) on frame6.
  stc_1_idea.png      the loop (relax -> DP -> check -> branch) and the two ways to resolve a conflict (space / time)
  stc_2_lattice.png   frame6 state lattice with the optimal path and what the DP state holds
  stc_3_search.png    the real frame6 search tree (5 pops) with the table at the root and at the optimum
python stc_figs.py <frame6_fig.json> <trace.json> <out dir>
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle

font_manager.fontManager.addfont("C:/Windows/Fonts/msyh.ttc")
font_manager.fontManager.addfont("C:/Windows/Fonts/msyhbd.ttc")
plt.rcParams["font.family"] = "Microsoft YaHei"

G = json.load(open(sys.argv[1], encoding="utf-8"))
TR = json.load(open(sys.argv[2], encoding="utf-8"))
OUT = Path(sys.argv[3])
OUT.mkdir(parents=True, exist_ok=True)

INK, INK2, MUTED, LINE = "#1f2328", "#57606a", "#8c959f", "#d0d7de"
BLUE, BLUE_BG = "#2a78d6", "#e8f1fb"
RED, RED_BG = "#d1242f", "#ffebe9"
GREEN, GREEN_BG = "#1a7f37", "#dafbe1"
ORANGE = "#eb6834"
PART_FILL, PART_EDGE = "#c9d6e3", "#6e7f91"
SHORT = {"post_A": "A", "post_B": "B", "post_C": "C", "beam_AB": "AB", "beam_BC": "BC", "beam_CA": "CA"}
DPI = 200


def box(ax, x, y, w, h, text, fc="white", ec=LINE, lw=1.2, fs=13, color=INK, weight="normal", r=0.02, ha="center"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc, ec=ec, lw=lw))
    tx = x + w / 2 if ha == "center" else x + 0.02
    ax.text(tx, y + h / 2, text, ha=ha, va="center", fontsize=fs, color=color, fontweight=weight, linespacing=1.5)


def arrow(ax, a, b, color=INK2, lw=1.6, style="-|>", rad=0.0, ms=14):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle=style, mutation_scale=ms, color=color, lw=lw,
                                 connectionstyle=f"arc3,rad={rad}", shrinkA=0, shrinkB=0))


# =================================================================================================== figure 1
def fig_idea():
    fig = plt.figure(figsize=(13.33, 6.4), dpi=DPI)
    ax = fig.add_axes([0, 0, 0.47, 1]); ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    ax.text(0.12, 0.94, "STC 的主循环", fontsize=17, fontweight="bold", color=INK)
    box(ax, 0.12, 0.68, 0.56, 0.18, "① 先忽略桌上零件之间的冲突\n在状态网上动态规划，一次得到\n完整方案（顺序 + 位置 + 抓取）和下界 f",
        fc=BLUE_BG, ec=BLUE, fs=12.5)
    box(ax, 0.12, 0.43, 0.56, 0.15, "② 检查这个方案：桌上有没有\n两个零件冲突？（占地重叠 / 挡住抓取）", fs=12.5)
    box(ax, 0.12, 0.14, 0.56, 0.19, "③ 只针对这一对零件加一条规矩\n把方案分成互不重叠的几份：\n空间（换位置）或 时间（改先后）", fc=RED_BG, ec=RED, fs=12.5)
    box(ax, 0.74, 0.43, 0.24, 0.15, "最优！\n第一个无冲突的\n方案就是最优", fc=GREEN_BG, ec=GREEN, fs=12, weight="bold", color=GREEN)
    arrow(ax, (0.40, 0.68), (0.40, 0.58))
    arrow(ax, (0.40, 0.43), (0.40, 0.33)); ax.text(0.42, 0.375, "有冲突", fontsize=11.5, color=RED, va="center")
    arrow(ax, (0.68, 0.505), (0.74, 0.505)); ax.text(0.71, 0.535, "无", fontsize=11.5, color=GREEN, ha="center")
    arrow(ax, (0.12, 0.235), (0.12, 0.77), rad=-0.3, color=MUTED, lw=2)
    ax.text(0.018, 0.50, "子节点各自重新动态规划，按 f 从小到大取下一个", fontsize=10.5, color=INK2, ha="center", va="center", rotation=90)
    ax.text(0.12, 0.05, "布局在外（分枝只改位置范围和先后规矩），顺序在内（每个节点里由动态规划求出）",
            fontsize=10.5, color=INK2)

    # right: one conflict, two cures (schematic, top view)
    titles = [("冲突：q 躺在桌上，挡住了取 p 的路", RED), ("空间化解：q 换个位置", BLUE), ("时间化解：q 先装走", BLUE)]
    for k, (title, col) in enumerate(titles):
        a = fig.add_axes([0.50 + k * 0.165, 0.18, 0.155, 0.62]); a.set_xlim(0, 1); a.set_ylim(0, 1.5); a.axis("off")
        a.add_patch(Rectangle((0, 0), 1, 1.5, fc="#f6f8fa", ec=LINE, lw=1))
        a.add_patch(Rectangle((0.25, 1.12), 0.5, 0.28, fc="#e6e9ed", ec=MUTED, lw=1))
        a.text(0.5, 1.44, "装配位置", ha="center", va="center", fontsize=10, color=INK2)
        a.add_patch(Rectangle((0.18, 0.30), 0.30, 0.16, fc=BLUE, ec="none", alpha=0.85))
        a.text(0.33, 0.38, "p", ha="center", va="center", color="white", fontsize=13, fontweight="bold")
        a.add_patch(Circle((0.33, 0.38), 0.26, fc="none", ec=INK2, lw=1.2, ls="--"))
        a.text(0.33, 0.06, "夹爪下降区域", ha="center", fontsize=9, color=INK2)
        if k == 0:
            a.add_patch(Rectangle((0.48, 0.48), 0.30, 0.16, fc=ORANGE, ec="none", alpha=0.9))
            a.text(0.63, 0.56, "q", ha="center", va="center", color="white", fontsize=13, fontweight="bold")
            a.text(0.53, 0.50, "×", ha="center", va="center", color=RED, fontsize=24, fontweight="bold")
        elif k == 1:
            a.add_patch(Rectangle((0.48, 0.48), 0.30, 0.16, fc="none", ec=ORANGE, lw=1.2, ls=":"))
            a.add_patch(Rectangle((0.62, 0.80), 0.30, 0.16, fc=ORANGE, ec="none", alpha=0.9))
            a.text(0.77, 0.88, "q", ha="center", va="center", color="white", fontsize=13, fontweight="bold")
            arrow(a, (0.66, 0.65), (0.74, 0.79), color=ORANGE, lw=1.4, ms=10)
            a.text(0.33, 0.70, "√", ha="center", color=GREEN, fontsize=20, fontweight="bold")
        else:
            a.add_patch(Rectangle((0.48, 0.48), 0.30, 0.16, fc="none", ec=ORANGE, lw=1.2, ls=":"))
            a.add_patch(Rectangle((0.42, 1.18), 0.22, 0.12, fc=ORANGE, ec="none", alpha=0.9))
            a.text(0.53, 1.24, "q", ha="center", va="center", color="white", fontsize=11, fontweight="bold")
            a.text(0.5, 0.86, "顺序：q → p", ha="center", fontsize=11, color=INK, fontweight="bold")
            a.text(0.33, 0.70, "√", ha="center", color=GREEN, fontsize=20, fontweight="bold")
        fig.text(0.50 + k * 0.165 + 0.0775, 0.83, title, ha="center", va="bottom", fontsize=11, color=col,
                 fontweight="bold", wrap=True)
    fig.text(0.745, 0.93, "“时空”冲突：同一个冲突，可以从空间或时间上化解", ha="center", fontsize=15,
             fontweight="bold", color=INK)
    fig.text(0.745, 0.09, "占地重叠只能靠空间化解（两件都躺在桌上）；挡路还可以靠时间化解（挡路的先装走）",
             ha="center", fontsize=10.5, color=INK2)
    fig.savefig(OUT / "stc_1_idea.png", facecolor="white")
    plt.close(fig)


# =================================================================================================== figure 2
def label(S):
    posts = [SHORT[p] for p in ("post_A", "post_B", "post_C") if p in S]
    beams = [SHORT[p] for p in ("beam_AB", "beam_BC", "beam_CA") if p in S]
    if not S:
        return "空"
    return " ".join(posts) + ("\n+" + " ".join(beams) if beams else "")


def fig_lattice():
    states = set()
    for s, p in G["lattice"]:
        states.add(tuple(sorted(s))); states.add(tuple(sorted(s + [p])))
    lv = {k: sorted([s for s in states if len(s) == k], key=lambda s: [SHORT[x] for x in sorted(s, key=lambda q: (len(SHORT[q]), q))])
          for k in range(7)}
    best = ["post_C", "post_A", "post_B", "beam_AB", "beam_BC", "beam_CA"]
    path = [tuple(sorted(best[:k])) for k in range(7)]
    fig = plt.figure(figsize=(13.33, 6.4), dpi=DPI)
    ax = fig.add_axes([0.0, 0.0, 0.66, 0.88]); ax.set_xlim(-0.075, 1.075); ax.set_ylim(-0.08, 1.0); ax.axis("off")
    pos = {}
    for k in range(7):
        n = len(lv[k])
        for i, s in enumerate(lv[k]):
            pos[s] = (k / 6, 0.5 + (i - (n - 1) / 2) * 0.24)
    W, H = 0.128, 0.13
    for s, p in G["lattice"]:
        a, b = tuple(sorted(s)), tuple(sorted(s + [p]))
        on = a in path and b in path and path.index(b) == path.index(a) + 1
        (x0, y0), (x1, y1) = pos[a], pos[b]
        ax.plot([x0 + W / 2, x1 - W / 2], [y0, y1], color=GREEN if on else LINE, lw=3.2 if on else 1.1, zorder=1)
        if on:
            ax.text((x0 + x1) / 2, (y0 + y1) / 2 + 0.035, f"装 {SHORT[p]}", ha="center", fontsize=11, color=GREEN,
                    fontweight="bold", zorder=4, bbox=dict(fc="white", ec="none", pad=0.6))
    for s, (x, y) in pos.items():
        on = s in path
        box(ax, x - W / 2, y - H / 2, W, H, label(s), fc=GREEN_BG if on else "white", ec=GREEN if on else PART_EDGE,
            lw=1.8 if on else 1.0, fs=10.5, r=0.015)
    for k in range(7):
        ax.text(k / 6, -0.05, f"已装 {k} 件", ha="center", fontsize=10.5, color=INK2)
    fig.text(0.02, 0.93, "frame6 的装配状态网：6! = 720 个排列 → 48 个可行顺序，只有 17 个状态、30 条箭头",
             fontsize=15, fontweight="bold", color=INK)
    # right: what the DP does
    ax2 = fig.add_axes([0.67, 0.04, 0.32, 0.84]); ax2.set_xlim(0, 1); ax2.set_ylim(0, 1); ax2.axis("off")
    items = [
        ("① 顺序很少，结构很窄", "稳定 + 插入约束把顺序压成这张网；\n每个节点 = 已装集合，每条箭头 = 再装一件"),
        ("② 已装检查只看集合 S", "装 p 时碰不碰已装零件，只和 S 有关，\n每条箭头预先算一次（与先后无关）"),
        ("③ 代价是相邻两步之和", "状态 =（S，上一件，上一件的抓取）\n箭头代价 = 空手移动 + 取件·搬运·装配\n→ 顺序、位置、抓取一次求出"),
        ("④ 桌上冲突两两、稀疏", "两件同时躺桌上才会冲突，先不管它：\n动态规划的结果是下界（12.705 s），\n与最优（12.776 s）只差 0.6%"),
    ]
    y = 0.98
    for t, d in items:
        hh = 0.205 if d.count("\n") >= 2 else 0.17
        ax2.add_patch(FancyBboxPatch((0, y - hh), 1, hh, boxstyle="round,pad=0,rounding_size=0.02", fc="#f6f8fa", ec=LINE))
        ax2.text(0.04, y - 0.035, t, fontsize=12.5, fontweight="bold", color=INK, va="top")
        ax2.text(0.04, y - 0.085, d, fontsize=10.5, color=INK2, va="top", linespacing=1.45)
        y -= hh + 0.035
    ax.text(0.5, 0.985, "绿色 = 动态规划选出的顺序 C → A → B → AB → BC → CA", ha="center", fontsize=11.5, color=GREEN)
    fig.savefig(OUT / "stc_2_lattice.png", facecolor="white")
    plt.close(fig)


# =================================================================================================== figure 3
def top_view(a, plan, title, bad=(), moved=(), tcolor=INK, cluster=False):
    tc, ts = G["table_center"], G["table_size"]
    x0, y0 = tc[0] - ts[0] / 2, tc[1] - ts[1] / 2
    a.add_patch(Rectangle((x0, y0), ts[0], ts[1], fc="#f6f8fa", ec=LINE, lw=1))
    a.add_patch(Polygon(G["goal"]["base"], closed=True, fc="#e6e9ed", ec=MUTED, lw=0.8))
    for q in SHORT:
        a.add_patch(Polygon(G["goal"][q], closed=True, fc="none", ec=MUTED, lw=0.6, ls="--"))
    a.text(0.373, 0.0, "装配位置", ha="center", va="center", fontsize=9, color=INK2)
    for i, (q, key) in enumerate(plan):
        P = G["poly"][f"{q}|{key}"]
        fc, ec = (RED_BG, RED) if q in bad else ((BLUE_BG, BLUE) if q in moved else (PART_FILL, PART_EDGE))
        a.add_patch(Polygon(P, closed=True, fc=fc, ec=ec, lw=1.8 if (q in bad or q in moved) else 1.0, alpha=0.85))
    for i, (q, key) in enumerate(plan):
        P = G["poly"][f"{q}|{key}"]
        cx = sum(p[0] for p in P[:-1]) / (len(P) - 1); cy = sum(p[1] for p in P[:-1]) / (len(P) - 1)
        if cluster and q in bad:
            continue
        a.text(cx, cy + (0.03 if q.startswith("beam") else 0), f"{i + 1}·{SHORT[q]}", ha="center", va="center", fontsize=10,
               fontweight="bold", color=RED if q in bad else (BLUE if q in moved else INK),
               bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.85))
    if cluster:
        a.add_patch(Circle((0.452, -0.19), 0.055, fc="none", ec=RED, lw=2, ls="--"))
        a.text(0.452, -0.265, "3·B  4·AB  5·BC 重叠", ha="center", va="center", fontsize=10.5, fontweight="bold", color=RED,
               bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.9))
    a.set_xlim(-0.01, 0.55); a.set_ylim(-0.29, 0.31)
    a.set_aspect("equal"); a.axis("off")
    a.set_title(title, fontsize=11.5, color=tcolor, fontweight="bold", pad=4)


def fig_search():
    dps = [e for e in TR["events"] if e["ev"] == "dp"][1:]           # first one is the stats-only root DP
    plans = [[(r["part"], r["key"]) for r in e["plan"]] for e in dps]
    f = [e["f"] for e in dps]
    # node ids in DP order: 0 root, 1 A(AB moves), 2 B(B moves), 3,4 children of 2, 5,6 of 1, 7,8 of 4
    tree = {0: [1, 2], 2: [3, 4], 1: [5, 6], 4: [7, 8]}
    edge_lbl = {1: "AB 让开", 2: "B 让开", 3: "AB 让开", 4: "B 再让开", 5: "BC 让开", 6: "B 让开", 7: "BC 让开", 8: "AB 让开"}
    conflict = {0: "B 与 AB 占地重叠", 2: "B 与 AB 仍重叠", 1: "B 与 BC 占地重叠", 4: "AB 与 BC 占地重叠", 5: "无冲突 → 最优"}
    pop = {0: 1, 2: 2, 1: 3, 4: 4, 5: 5}
    P = {0: (0.50, 0.86), 1: (0.27, 0.62), 2: (0.73, 0.62), 5: (0.14, 0.36), 6: (0.39, 0.36),
         3: (0.61, 0.36), 4: (0.86, 0.36), 7: (0.74, 0.10), 8: (0.97, 0.10)}
    fig = plt.figure(figsize=(13.33, 6.6), dpi=DPI)
    ax = fig.add_axes([0.0, 0.0, 0.56, 0.90]); ax.set_xlim(0, 1.08); ax.set_ylim(-0.06, 1); ax.axis("off")
    W, H = 0.19, 0.135
    for a_, cs in tree.items():
        for c in cs:
            (x0, y0), (x1, y1) = P[a_], P[c]
            ax.plot([x0, x1], [y0 - H / 2, y1 + H / 2], color=GREEN if c == 5 or (a_ == 0 and c == 1) else LINE,
                    lw=2.6 if c == 5 or (a_ == 0 and c == 1) else 1.2, zorder=1)
            ax.text((x0 + x1) / 2 + (0.035 if x1 > x0 else -0.035), (y0 + y1) / 2, edge_lbl[c], ha="center", va="center",
                    fontsize=10, color=INK2, bbox=dict(fc="white", ec="none", pad=0.5), zorder=3)
    for n, (x, y) in P.items():
        win = n == 5
        expanded = n in pop
        fc, ec = (GREEN_BG, GREEN) if win else ((BLUE_BG, BLUE) if expanded else ("#f6f8fa", LINE))
        txt = f"f = {f[n]:.4f} s"
        if n in conflict:
            txt += "\n" + conflict[n]
        else:
            txt += "\n不必展开"
        box(ax, x - W / 2, y - H / 2, W, H, txt, fc=fc, ec=ec, lw=1.8 if expanded else 1.0, fs=10.5,
            color=GREEN if win else (INK if expanded else MUTED), weight="bold" if win else "normal", r=0.015)
        if n in pop:
            ax.add_patch(Circle((x - W / 2, y + H / 2), 0.026, fc=GREEN if win else BLUE, ec="white", lw=1.5, zorder=5))
            ax.text(x - W / 2, y + H / 2, str(pop[n]), ha="center", va="center", color="white", fontsize=10,
                    fontweight="bold", zorder=6)
    fig.text(0.02, 0.93, "frame6 的真实搜索过程：只弹出 5 个节点、做了 10 次动态规划，0.5 秒得到证明过的最优",
             fontsize=15, fontweight="bold", color=INK)
    ax.text(0.01, -0.045, "圈内数字 = 弹出顺序（按 f 从小到大）；灰色节点 f ≥ 12.7765，不可能更好，不必展开", fontsize=10.5, color=INK2)
    a1 = fig.add_axes([0.57, 0.46, 0.42, 0.40]); a2 = fig.add_axes([0.57, 0.02, 0.42, 0.40])
    top_view(a1, plans[0], "根节点方案（f = 12.7051）：冲突先不管，B / AB / BC 挤在一处", bad=("post_B", "beam_AB", "beam_BC"), tcolor=RED, cluster=True)
    top_view(a2, plans[5], "最优方案（12.7765 s）：AB、BC 让开，无冲突", moved=("beam_AB", "beam_BC"), tcolor=GREEN)
    fig.savefig(OUT / "stc_3_search.png", facecolor="white")
    plt.close(fig)


fig_idea()
fig_lattice()
fig_search()
print("ok", OUT)
