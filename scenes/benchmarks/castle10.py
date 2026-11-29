"""Concept A: ten-part castle-joint frame. Geometry preview only; no robot experiments yet.

Build previews with: python -m scenes.benchmarks.joinery_preview
Dimensions below are mm. The fixed base is not included in the ten moving parts.
"""
from .common import ModelSpec, part

POST = (.37, .24, .17)
LONG = (.76, .48, .24)
CROSS = (.18, .44, .48)
PANEL = (.80, .74, .60)
CROWN = (.73, .25, .16)


def spec():
    locs = [('post_fl', -68, -50), ('post_fr', 68, -50),
            ('post_rl', -68, 50), ('post_rr', 68, 50)]
    base = part('base', '固定定位底座', [(-108,108,-88,88,0,14)],
                [(x-8.2,x+8.2,y-8.2,y+8.2,6,15) for _,x,y in locs],
                color=(.22,.25,.28), role='fixed')
    parts=[]
    for pid,x,y in locs:
        parts.append(part(pid, {'post_fl':'前左城堡柱','post_fr':'前右城堡柱',
                               'post_rl':'后左城堡柱','post_rr':'后右城堡柱'}[pid],
            [(x-8,x+8,y-8,y+8,6,14), (x-15,x+15,y-15,y+15,14,140),
             (x-19,x+19,y-19,y+19,14,22)],
            [(x-16,x+16,y-5,y+5,110,141), (x-5,x+5,y-16,y+16,110,141),
             (x-5,x+5,y-16,y+16,35,83)], color=POST, role='castle_post'))
    for pid,y,deps in [('beam_front',-50,('post_fl','post_fr')),
                        ('beam_rear',50,('post_rl','post_rr'))]:
        parts.append(part(pid, '前侧纵梁' if y<0 else '后侧纵梁',
            [(-48,48,y-13,y+13,110,140),(-90,-48,y-4.8,y+4.8,110,140),
             (48,90,y-4.8,y+4.8,110,140)],
            [(x-5.1,x+5.1,y-6,y+6,125,141) for x in (-68,68)]
            +[(-28,28,y-14,y+14,119,129)],
            color=LONG,supports=deps,role='lower_rail'))
    for pid,x in [('cross_left',-68),('cross_right',68)]:
        parts.append(part(pid,'左侧交错横梁' if x<0 else '右侧交错横梁',
            [(x-13,x+13,-30,30,110,140),(x-4.8,x+4.8,-72,-30,110,140),
             (x-4.8,x+4.8,30,72,110,140),(x-22,x+22,-12,12,140,174)],
            [(x-6,x+6,y-5.1,y+5.1,109,125) for y in (-50,50)]
            +[(x-4.2,x+4.2,-5.2,5.2,168,175)],
            color=CROSS,supports=('beam_front','beam_rear'),role='cross_rail'))
    parts.append(part('window_panel','双榫开窗托板',
        [(-81,81,-25,25,174,200),(-71.8,-64.2,-4.8,4.8,168,174),
         (64.2,71.8,-4.8,4.8,168,174)],
        [(-38,38,-9,9,173,201)]+[(-4.2,4.2,y-4.2,y+4.2,194,201) for y in (-18,18)],
        color=PANEL,supports=('cross_left','cross_right'),role='window_panel'))
    parts.append(part('top_key','双脚跨槽连接件',
        [(-12,12,-38,38,200,228),(-32,32,-12,12,228,254)]
        +[(-3.8,3.8,y-3.8,y+3.8,194,200) for y in (-18,18)],
        [(-13,13,-10,10,224,229)],color=CROWN,supports=('window_panel',),role='top_key'))
    return ModelSpec('castle10','方案一 · 交错榫卯门架',base,parts,
        ['4 根城堡柱 + 2 根纵梁 + 2 根交错横梁 + 开窗托板 + 跨槽连接件。',
         '柱头交叉槽、梁端半搭接、托板双榫均为真实几何。',
         '外形参考 Castle Joint；这是原创十零件概念，并非传统节点的等比例复刻。',
         '仅完成建模与基础几何检查，未运行抓取、IK、稳定性求解或机器人实验。'])


LEVELS={**{p:0 for p in ('post_fl','post_fr','post_rl','post_rr')},
        'beam_front':1,'beam_rear':1,'cross_left':2,'cross_right':2,
        'window_panel':3,'top_key':4}
ORDER=list(LEVELS)
