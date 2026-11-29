"""VISION-10: a miniature gantry inspection station, ten movable modules + fixed base.

Industrial-form assembly benchmark inspired by camera housings and linear stages;
an original simplified model, not a production CAD replica. Units in spec(): mm.
All machining details are part of the planning/collision mesh. Bolts, wiring,
actuation and optical function are intentionally outside the assembly task.

Build assets: python -m scenes.benchmarks.vision10
Generate grasps: python -m lazy_cost.gen_grasps --model vision10
Full planner: python -m lattice_joint.run --model vision10 --quiet
"""
from pathlib import Path

from .common import ModelSpec, part


SILVER = (0.64, 0.71, 0.78)
BLUE = (0.13, 0.30, 0.45)
BLACK = (0.16, 0.19, 0.23)
ORANGE = (0.94, 0.42, 0.12)
TEAL = (0.15, 0.57, 0.59)
FRONT, REAR = 62, -62


def at_y(x0, x1, y, half_y, z0, z1):
    return (x0, x1, y - half_y, y + half_y, z0, z1)


def spec() -> ModelSpec:
    pockets = [(-58.2, -31.8, REAR - 22.2, REAR + 22.2, 6, 15),
               (29.8, 60.2, REAR - 18.2, REAR + 18.2, 6, 15),
               (-24.2, 24.2, FRONT - 22.2, FRONT + 22.2, 6, 15)]
    # T-slot-like mounting channels and corner fixing slots, all real cut geometry.
    mounting = [(x - 3, x + 3, -104, 104, 10, 15) for x in (-99, 99)]
    mounting += [(x - 5, x + 5, y - 9, y + 9, -1, 15)
                 for x in (-84, 84) for y in (-101, 101)]
    base = part('base', '开槽定位底板', [(-120, 120, -120, 120, 0, 14)],
                pockets + mounting, color=BLACK, role='fixed')

    left = part('gantry_left', '左侧开窗立柱',
                [at_y(-58, -32, REAR, 22, 6, 66), at_y(-63, -27, REAR, 26, 14, 22)],
                [at_y(-50, -40, REAR, 28, 29, 51)],
                color=BLUE, role='upright')
    right = part('gantry_right', '右侧开窗立柱',
                 [at_y(30, 60, REAR, 18, 6, 66), at_y(25, 65, REAR, 23, 14, 22)],
                 [at_y(40, 50, REAR, 25, 29, 51)],
                 color=BLUE, role='upright')
    bridge = part('gantry_bridge', '开槽龙门横梁', [at_y(-64, 64, REAR, 13, 66, 86)],
                  [(-27, 27, REAR - 14, REAR - 9, 72, 80),
                   (-27, 27, REAR + 9, REAR + 14, 72, 80)],
                  color=SILVER, supports=('gantry_left', 'gantry_right'), role='bridge')
    mount = part('camera_mount', '相机调节座',
                 [at_y(-27, 27, REAR, 18, 86, 92), at_y(-18, 18, REAR, 13, 92, 110)],
                 [(-9, 9, REAR - 14, REAR - 9, 96, 105)],
                 color=ORANGE, supports=('gantry_bridge',), role='mount')
    camera = part('camera_body', '工业相机与镜头壳体',
                  [at_y(-23, 23, REAR, 19, 110, 115),
                   at_y(-20, 20, REAR, 16, 115, 152),
                   (-12, 12, REAR + 16, REAR + 25, 123, 143)],
                  [(-8, 8, REAR + 20, REAR + 26, 127, 139),
                   (-21, -17, REAR - 11, REAR + 9, 123, 145),
                   (17, 21, REAR - 11, REAR + 9, 123, 145)],
                  color=BLACK, supports=('camera_mount',), role='camera')

    riser = part('stage_riser', '滑台安装支座',
                 [at_y(-24, 24, FRONT, 22, 6, 44), at_y(-33, 33, FRONT, 27, 14, 22)],
                 [(-14, 14, FRONT - 23, FRONT - 17, 27, 37)],
                 color=BLUE, role='riser')
    guide = part('linear_guide', '双侧槽直线导轨座',
                 [at_y(-61, 61, FRONT, 16, 44, 51), at_y(-54, 54, FRONT, 12, 51, 64)],
                 [(-45, 45, FRONT - 13, FRONT - 9, 54, 59),
                  (-45, 45, FRONT + 9, FRONT + 13, 54, 59)],
                 color=SILVER, supports=('stage_riser',), role='guide')
    carriage = part('slide_carriage', '阶梯式滑块',
                    [at_y(-22, 22, FRONT, 11, 64, 70), at_y(-31, 31, FRONT, 22, 70, 84)],
                    [(-32, -27, FRONT - 15, FRONT + 15, 74, 81),
                     (27, 32, FRONT - 15, FRONT + 15, 74, 81)],
                    color=ORANGE, supports=('linear_guide',), role='carriage')
    nest = part('fixture_nest', '工件定位夹具',
                [at_y(-28, 28, FRONT, 22, 84, 108)],
                [at_y(-18.2, 18.2, FRONT, 14.2, 103, 109),
                 (-29, -23, FRONT - 14, FRONT + 14, 90, 99),
                 (23, 29, FRONT - 14, FRONT + 14, 90, 99)],
                color=TEAL, supports=('slide_carriage',), role='fixture')
    coupon = part('inspection_coupon', '阶梯检测工件',
                  [at_y(-18, 18, FRONT, 14, 103, 116), at_y(-10, 10, FRONT, 9, 116, 126)],
                  [(-4, 4, FRONT - 4, FRONT + 4, 119, 127)],
                  color=SILVER, supports=('fixture_nest',), role='workpiece')

    return ModelSpec('vision10', 'VISION-10 · 微型龙门视觉检测台', base,
                     [left, right, bridge, mount, camera, riser, guide, carriage, nest, coupon],
                     ['10 个可装配模块 + 1 个固定底座，底板 240 × 240 mm，总高 152 mm。',
                      '后方：开窗立柱、龙门横梁、调节座和相机壳体；前方：导轨、滑块、夹具与检测工件。',
                      '原创简化工业构型；真实开槽、凹腔和法兰参与碰撞。未模拟螺钉、线缆、驱动和光学功能。',
                      '全部采用从上方装入的模块化装配。两条分支允许交错，最终可行性由主线检查。'])


def build_assets():
    """Export the exact planning geometry and a preview; do not claim motion validation."""
    import itertools
    import json
    import numpy as np
    import trimesh
    from .common import (Model, aabb_hits, PART_TOL, explore, pack_layout, sample_orders,
                         SITE, TABLE_CENTER, TABLE_SIZE, DENSITY)
    model = Model(spec())
    out = Path(__file__).with_suffix('')
    for a, b in itertools.combinations(model.by, 2):
        if aabb_hits(model.world_cells[a], model.world_cells[b], PART_TOL).any():
            raise ValueError(f'Final geometry interpenetration: {a}, {b}')
    static_graph = explore(model, 'static')
    graph = explore(model, 'insertion')
    if not graph['orders']:
        raise ValueError('No support/insertion-feasible assembly order')
    orders = sample_orders(model, graph, np.random.default_rng(0))
    layout = pack_layout(model)
    levels = {lv: {'states': g['n_states'], 'transitions': g['n_transitions'],
                    'orders': g['orders']} for lv, g in [('static', static_graph), ('insertion', graph)]}
    stats = dict(parts=10, levels=levels, motion_validation=None,
                 scope='Geometry/support/insertion only; see the separate full-pipeline result.')
    (out / 'stl_m').mkdir(parents=True, exist_ok=True)
    all_meshes = []
    for p in model.all:
        md = model.mesh(p.pid)
        tm = trimesh.Trimesh(md.vertices, md.faces, process=False)
        if not (tm.is_watertight and tm.is_winding_consistent and tm.volume > 0 and len(tm.split()) == 1):
            raise ValueError(f'{p.pid} must be a single watertight positive-volume body')
        tm.export(out / 'stl_m' / f'{p.pid}.stl')
        tm.apply_translation(model.goal[p.pid][:3, 3] - SITE)
        tm.apply_scale(1000)
        all_meshes.append(tm)
    trimesh.util.concatenate(all_meshes).export(out / 'vision10_assembled_mm.stl')
    task = dict(name=model.spec.name, units='metre', site=SITE.tolist(),
                table_center=TABLE_CENTER.tolist(), table_size=TABLE_SIZE.tolist(), density_kg_m3=DENSITY,
                parts={p.pid: dict(name=p.name, role=p.role, fixed=p.pid == 'base',
                                  goal_tf=model.goal[p.pid].tolist(), supports=list(p.supports),
                                  mass_kg=model.mass(p.pid), stl=f'stl_m/{p.pid}.stl') for p in model.all},
                example_orders=orders, example_layout={p: T.tolist() for p, T in layout.items()})
    (out / 'task.json').write_text(json.dumps(task, ensure_ascii=False, indent=2), encoding='utf-8')
    (out / 'geometry_report.json').write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding='utf-8')
    from .vision10_visuals import render, viewer
    render(model, out)
    viewer(model, out, orders[0])
    print(f'{out}: {len(model.ids)} movable parts, {graph["orders"]} insertion-feasible orders', flush=True)
    return model, out


if __name__ == '__main__':
    build_assets()
