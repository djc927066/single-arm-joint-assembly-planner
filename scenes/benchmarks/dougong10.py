"""Concept B: ten-part stepped bracket frame inspired by dougong, not a historic replica.

Only geometry; robot IK, stability and motion validation have NOT been run.
"""
from .common import ModelSpec, part


def spec():
    base=part('base','固定定位底座',[(-108,108,-80,80,0,14)],
        [(x-8.2,x+8.2,-8.2,8.2,6,15) for x in (-48,48)],color=(.22,.25,.28),role='fixed')
    ps=[]
    for pid,x in [('pillar_left',-48),('pillar_right',48)]:
        ps.append(part(pid,'左侧立柱' if x<0 else '右侧立柱',
            [(x-8,x+8,-8,8,6,14),(x-14,x+14,-16,16,14,62),
             (x-18,x+18,-20,20,14,22),(x-5,x+5,-5,5,62,68)],
            [(x-4,x+4,-17,17,30,47)],color=(.49,.20,.16),role='pillar'))
    for pid,x,dep in [('seat_left',-48,'pillar_left'),('seat_right',48,'pillar_right')]:
        ps.append(part(pid,'左侧承托斗座' if x<0 else '右侧承托斗座',
            [(x-18,x+18,-15,15,62,70),(x-22,x+22,-18,18,70,82)],
            [(x-5.2,x+5.2,-5.2,5.2,61,68.2),(x-6.2,x+6.2,-19,19,74,83)],
            color=(.77,.57,.32),supports=(dep,),role='seat'))
    for pid,x,dep in [('arm_left',-48,'seat_left'),('arm_right',48,'seat_right')]:
        solids=[(x-6,x+6,-14,14,74,96),
                (x-6,x+6,-30,-14,82,96),(x-6,x+6,14,30,82,96),
                (x-6,x+6,-46,-30,88,100),(x-6,x+6,30,46,88,100)]
        holes=[(x-5.2,x+5.2,y-5.2,y+5.2,94,101) for y in (-32,32)]
        ps.append(part(pid,'左侧一级托臂' if x<0 else '右侧一级托臂',solids,holes,
            color=(.71,.36,.17),supports=(dep,),role='first_arm'))
    for pid,y in [('cross_front',-32),('cross_rear',32)]:
        solids=[(-30,30,y-7,y+7,108,126),(-64,-30,y-7,y+7,100,122),
                (30,64,y-7,y+7,100,122),(-82,-64,y-7,y+7,110,128),
                (64,82,y-7,y+7,110,128)]
        solids += [(x-5,x+5,y-5,y+5,94,100) for x in (-48,48)]
        ps.append(part(pid,'前侧二级交叉托臂' if y<0 else '后侧二级交叉托臂',solids,
            color=(.19,.43,.43),supports=('arm_left','arm_right'),role='second_arm'))
    ps.append(part('top_beam','开窗承梁',[(-17,17,-49,49,126,140)],
        [(-18,18,-15,15,130,136),(-7.2,7.2,-6.2,6.2,136,141)],
        color=(.80,.72,.54),supports=('cross_front','cross_rear'),role='top_beam'))
    ps.append(part('crown','翼形压顶',[(-60,60,-15,15,140,152),
        (-76,-46,-15,15,146,158),(46,76,-15,15,146,158),
        (-24,24,-12,12,152,162),(-7,7,-6,6,136,140)],
        color=(.49,.20,.16),supports=('top_beam',),role='crown'))
    return ModelSpec('dougong10','方案二 · 斗拱风格层叠支架',base,ps,
        ['2 根立柱 + 2 个斗座 + 2 根一级托臂 + 2 根二级托臂 + 承梁 + 翼形压顶。',
         '托臂分级向外展开、两层方向交错，榫槽和台肩提供明确的承托关系。',
         '原创的斗拱风格简化结构，不是历史建筑斗拱的测绘复刻。',
         '仅完成建模与基础几何检查，未运行抓取、IK、稳定性求解或机器人实验。'])


LEVELS={'pillar_left':0,'pillar_right':0,'seat_left':1,'seat_right':1,
        'arm_left':2,'arm_right':2,'cross_front':3,'cross_rear':3,'top_beam':4,'crown':5}
ORDER=list(LEVELS)
