"""Build two ten-part joinery concepts, without running assembly/IK/search experiments.

python -B -X utf8 -m scenes.benchmarks.joinery_preview
"""
from __future__ import annotations

import importlib
import itertools
import json
from pathlib import Path

import numpy as np
import trimesh

from .common import Model, SITE, aabb_hits


def check_geometry(model):
    report={}
    assert len(model.ids)==10
    for p in model.all:
        md=model.mesh(p.pid)
        tm=trimesh.Trimesh(md.vertices,md.faces,process=False)
        assert tm.is_watertight and tm.is_winding_consistent and tm.volume>0,p.pid
        assert len(tm.split())==1, f'{p.pid}: disconnected'
        report[p.pid]=dict(watertight=True,connected=True,triangles=len(tm.faces),
                          volume_mm3=round(tm.volume*1e9,3))
    for a,b in itertools.combinations(model.by,2):
        assert not aabb_hits(model.world_cells[a],model.world_cells[b],1e-8).any(),f'overlap: {a}, {b}'
    # This confirms only geometric bearing faces, not force equilibrium or stability.
    for p in model.spec.parts:
        for q in p.supports or ('base',):
            a,b=model.world_cells[p.pid],model.world_cells[q]
            xy=(np.minimum(a[:,None,1],b[None,:,1])-np.maximum(a[:,None,0],b[None,:,0])>1e-7)
            xy &= (np.minimum(a[:,None,3],b[None,:,3])-np.maximum(a[:,None,2],b[None,:,2])>1e-7)
            contact=np.abs(a[:,None,4]-b[None,:,5])<1e-8
            assert np.any(xy & contact),f'no bearing face: {p.pid}, {q}'
    return dict(parts=report,final_interpenetration=False,declared_bearing_faces_present=True,
                scope='Geometry only. No IK, grasp generation, force equilibrium, order search or motion experiment.')


def payload(mod,model):
    parts=[]
    for index,p in enumerate(model.all):
        md=model.mesh(p.pid)
        parts.append(dict(id=p.pid,name=p.name,number=index,color=p.color,
            v=((md.vertices+model.goal[p.pid][:3,3]-SITE)*1000).round(5).tolist(),
            f=md.faces.tolist(),level=mod.LEVELS.get(p.pid,-1),supports=list(p.supports)))
    return dict(name=model.spec.name,title=model.spec.title,description=model.spec.description,
                parts=parts,order=mod.ORDER)


def draw_model(ax,data,exploded=False):
    """Orthographic z-buffer rendering; avoids painter-sort artefacts at touching joints."""
    light=np.array([.25,-.45,1.]);light/=np.linalg.norm(light)
    az,el=-52,26
    eye=np.array([np.cos(np.deg2rad(az))*np.cos(np.deg2rad(el)),
                  np.sin(np.deg2rad(az))*np.cos(np.deg2rad(el)),np.sin(np.deg2rad(el))])
    tris=[];cols=[]
    for p in data['parts']:
        v=np.array(p['v']);f=np.array(p['f'])
        if exploded and p['level']>=0:v[:,2]+=22+26*p['level']
        t=v[f];n=np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0]);n/=np.linalg.norm(n,axis=1)[:,None]
        shade=.56+.44*np.maximum(n@light,0)
        c=np.clip(np.array(p['color'])[None]*shade[:,None]+.045,0,1)
        vis=n@eye>1e-9;tris.extend(t[vis]);cols.extend(c[vis])
    tris=np.array(tris);cols=np.array(cols)
    yaw,pitch=np.deg2rad(az),np.deg2rad(el)
    right=np.array([-np.sin(yaw),np.cos(yaw),0.])
    up=np.array([-np.sin(pitch)*np.cos(yaw),-np.sin(pitch)*np.sin(yaw),np.cos(pitch)])
    q=np.stack((tris@right,-(tris@up),tris@eye),axis=-1)
    lo=q[:,:,:2].reshape(-1,2).min(0);hi=q[:,:,:2].reshape(-1,2).max(0)
    width,height=1400,1450
    scale=min((width-90)/(hi[0]-lo[0]),(height-90)/(hi[1]-lo[1]))
    q[:,:,:2]=(q[:,:,:2]-(lo+hi)/2)*scale+np.array([width/2,height/2])
    rgb=np.empty((height,width,3),np.uint8);rgb[:]=[247,244,238]
    depth=np.full((height,width),-np.inf)
    for t,color in zip(q,cols):
        x0,y0=np.maximum(np.floor(t[:,:2].min(0)).astype(int),[0,0])
        x1,y1=np.minimum(np.ceil(t[:,:2].max(0)).astype(int),[width-1,height-1])
        if x1<x0 or y1<y0:continue
        a,b,c=t
        den=(b[1]-c[1])*(a[0]-c[0])+(c[0]-b[0])*(a[1]-c[1])
        if abs(den)<1e-9:continue
        yy,xx=np.mgrid[y0:y1+1,x0:x1+1];xx=xx+.5;yy=yy+.5
        u=((b[1]-c[1])*(xx-c[0])+(c[0]-b[0])*(yy-c[1]))/den
        v=((c[1]-a[1])*(xx-c[0])+(a[0]-c[0])*(yy-c[1]))/den
        w=1-u-v;z=u*a[2]+v*b[2]+w*c[2]
        old=depth[y0:y1+1,x0:x1+1]
        mask=(u>=-1e-8)&(v>=-1e-8)&(w>=-1e-8)&(z>old)
        old[mask]=z[mask];rgb[y0:y1+1,x0:x1+1][mask]=np.round(color*255).astype(np.uint8)
    ax.imshow(rgb);ax.set_axis_off()


def render(data,out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams['font.sans-serif']=['Microsoft YaHei','DejaVu Sans']
    plt.rcParams['axes.unicode_minus']=False
    bg='#f7f4ee'
    fig=plt.figure(figsize=(16,10),facecolor=bg)
    fig.text(.045,.94,data['title'],fontsize=27,weight='bold',color='#253c40')
    fig.text(.045,.897,'10 个可动零件 + 固定定位底座',fontsize=15,color='#60716c')
    fig.text(.955,.94,'概念建模 / 尚未运行机器人实验',ha='right',fontsize=12,color='#9b5632')
    for k,exploded in enumerate((False,True)):
        ax=fig.add_axes([.015+k*.50,.195,.47,.65],facecolor=bg)
        draw_model(ax,data,exploded)
        fig.text(.245+k*.50,.17,'装配完成态' if not exploded else '分层爆炸图',
                 fontsize=17,ha='center',weight='bold',color='#253c40')
    # Two rows of five keyed part names, matching the interactive preview.
    for i,p in enumerate(data['parts'][1:]):
        x=.045+(i%5)*.188;y=.105-(i//5)*.037
        fig.text(x,y,f'{i+1:02d}  {p["name"]}',fontsize=10.5,color=p['color'])
    fig.text(.045,.025,'图示来自实际实体网格。已检查封闭性、连通性、最终穿透及支承面；未验证抓取、IK、力学稳定性与运动。',
             fontsize=9.5,color='#7a827d')
    fig.savefig(out/'presentation.png',dpi=150,facecolor=bg)
    plt.close(fig)


def build(name):
    mod=importlib.import_module(f'scenes.benchmarks.{name}')
    model=Model(mod.spec());report=check_geometry(model);data=payload(mod,model)
    out=Path(__file__).with_name(name);(out/'stl_m').mkdir(parents=True,exist_ok=True)
    scene=trimesh.Scene();assembled=[]
    for p in model.all:
        md=model.mesh(p.pid);tm=trimesh.Trimesh(md.vertices,md.faces,process=False)
        tm.export(out/'stl_m'/f'{p.pid}.stl')
        tm.apply_translation(model.goal[p.pid][:3,3]-SITE);tm.apply_scale(1000)
        tm.visual.face_colors=np.array([*p.color,1.])*255
        scene.add_geometry(tm,geom_name=p.pid,node_name=p.pid)
        assembled.append(tm)
    trimesh.util.concatenate(assembled).export(out/f'{name}_assembled_mm.stl')
    scene.export(out/f'{name}_colored_mm.glb')
    (out/'geometry_report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    (out/'model.json').write_text(json.dumps(data,ensure_ascii=False),encoding='utf-8')
    render(data,out)
    return data,out


def main():
    data=[]
    for name in ('castle10','dougong10'):
        d,out=build(name);data.append(d)
        print(f'{name}: 10 moving bodies + fixed base; geometry checks passed -> {out}',flush=True)
    script=Path(__file__).with_name('joinery_viewer.js').read_text(encoding='utf-8')
    html=HTML.replace('__SCRIPT__',script).replace('__DATA__',json.dumps(data,ensure_ascii=False).replace('<','\\u003c'))
    out=Path(__file__).with_name('joinery_concepts');out.mkdir(exist_ok=True)
    (out/'viewer.html').write_text(html,encoding='utf-8')
    (out/'README.md').write_text('''# 两种十零件榫卯概念

仅建模与可视化，未运行机器人实验。两种模型均为 10 个可动件 + 1 个固定底座。

- 方案一 castle10：城堡柱头交叉槽、两方向梁端半搭接、开窗托板和双脚连接件。
- 方案二 dougong10：两根立柱、两斗座、两级交叉托臂、开窗承梁、翼形压顶；原创斗拱风格，不是传统建筑测绘复刻。
- viewer.html：离线可旋转预览，可切换方案、爆炸图、零件高亮及示意装配步骤。
- ../castle10/ 与 ../dougong10/：presentation.png、局部米制 STL、整体毫米 STL、毫米制着色 GLB、model.json、geometry_report.json。
- 两个同名 Python 文件：参数化模型源代码；joinery_preview.py：导出和可视化脚本。

## 边界

基础检查覆盖封闭网格、单体连通、正体积、最终状态无穿透、声明支撑的水平接触面存在。没有计算抓取、IK、稳定性、插入轨迹或可行顺序数量。预览中的步骤只是设计示意，不是验证通过的装配顺序。没有改变现有主线搜索逻辑。

运行：`python -B -X utf8 -m scenes.benchmarks.joinery_preview`。

castle10 的节点参考 Castle Joint：https://www.bobswoodstuff.com/store/p/castle-joint-plans 。整架参考：https://allflavorworkshop.com/castle-joint-outdoor-coffee-table-with-herringbone-pattern/ 。实际尺寸、开窗、中央托板和顶部连接件为原创设计。
''',encoding='utf-8')
    print(out/'viewer.html')


HTML=r'''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>十零件榫卯概念对比</title>
<style>*{box-sizing:border-box}body{margin:0;background:#f7f4ee;color:#253c40;font:14px/1.6 'Microsoft YaHei',sans-serif}header{padding:22px 28px 10px;display:flex;justify-content:space-between;align-items:center}h1{margin:0;font-size:25px}header p{margin:2px 0;color:#6f7971}.grid{display:grid;grid-template-columns:1fr 340px;gap:18px;margin:8px 26px 24px}.view,aside{background:white;border:1px solid #deded4;border-radius:14px}.view{height:76vh;min-height:560px;position:relative;overflow:hidden}canvas{width:100%;height:100%;display:block;touch-action:none;cursor:grab}aside{padding:18px}.toolbar{position:absolute;top:14px;left:14px;display:flex;gap:6px;flex-wrap:wrap}button,select{font:inherit;background:white;border:1px solid #c5cec6;border-radius:6px;padding:7px 10px;color:#253c40;cursor:pointer}button.on{background:#294d4b;color:white}.bottom{position:absolute;bottom:15px;left:18px;right:18px;background:#ffffffde;padding:10px;border-radius:8px}input{width:100%}.tag{padding:5px 10px;background:#fff0d9;color:#8f5635;border-radius:6px}.parts{padding:0;list-style:none}.parts li{padding:5px;cursor:pointer;display:flex;gap:8px;align-items:center}.parts li:hover{background:#f1f3ec}.sw{width:13px;height:13px;border-radius:3px}.hint{font-size:12px;color:#6f7971}.info{padding-top:12px;border-top:1px solid #ddd}h2{font-size:16px}@media(max-width:900px){header{display:block}.grid{grid-template-columns:1fr}.view{height:65vh}}</style>
<header><div><h1 id="title"></h1><p>实际实体网格 · 十零件概念装配</p></div><span class="tag">仅建模预览，尚未运行实验</span></header>
<main class="grid"><section class="view"><canvas id="cv"></canvas><div class="toolbar"><select id="model"><option value="0">方案一：交错榫卯门架</option><option value="1">方案二：斗拱层叠支架</option></select><button data-mode="assembled" class="on">完成态</button><button data-mode="exploded">爆炸图</button><button data-mode="steps">示意装配</button><button id="reset">复位</button></div><div class="bottom"><div id="caption"></div><input id="step" type="range" min="0" max="10" value="10"><div class="hint">拖动旋转 · 滚轮缩放 · 点击零件高亮。示意装配顺序尚未验证。</div></div></section><aside><h2>结构说明</h2><p id="desc"></p><ul class="parts" id="parts"></ul><div class="info" id="info">点击零件查看它的设计支撑关系。</div><p class="hint">榫头、凹槽、开窗均为真实几何。这里只检查实体质量与最终穿透，不代表机器人能完成装配。</p></aside></main>
<script>__SCRIPT__</script></html>'''


if __name__=='__main__':main()
