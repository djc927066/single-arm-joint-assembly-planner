"""Render the exact VISION-10 collision geometry and an offline interactive viewer."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np


def render(model, out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    from .common import SITE

    plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'DejaVu Sans']
    plt.rcParams['axes.unicode_minus'] = False
    bg = '#f1f4f8'
    fig = plt.figure(figsize=(16, 9), facecolor=bg)
    fig.text(.045, .935, 'VISION / 10', fontsize=31, weight='bold', color='#142f43')
    fig.text(.045, .89, '微型龙门视觉检测台', fontsize=18, color='#39576b')
    fig.text(.955, .935, '10 个可装配模块 + 固定底座', ha='right', fontsize=14, color='#39576b')
    fig.text(.955, .898, '240 × 240 × 152 mm', ha='right', fontsize=15, color='#e47427')
    light = np.array([.25, .5, 1.0]); light /= np.linalg.norm(light)
    eye = np.array([np.cos(np.deg2rad(52))*np.cos(np.deg2rad(25)),
                    np.sin(np.deg2rad(52))*np.cos(np.deg2rad(25)), np.sin(np.deg2rad(25))])
    # Different branches keep their own vertical spacing in the exploded view.
    level = dict(gantry_left=0, gantry_right=0, gantry_bridge=1, camera_mount=2,
                 camera_body=3, stage_riser=0, linear_guide=1, slide_carriage=2,
                 fixture_nest=3, inspection_coupon=4)
    for panel, exploded in enumerate((False, True)):
        ax = fig.add_axes([.01 + panel * .49, .12, .50, .75], projection='3d', facecolor=bg)
        tri, colors = [], []
        for p in model.all:
            md = model.mesh(p.pid)
            vertices = (md.vertices + model.goal[p.pid][:3, 3] - SITE) * 1000
            if exploded and p.pid != 'base':
                vertices[:, 2] += 24 + level[p.pid] * 26
            faces = vertices[md.faces]
            normal = np.cross(faces[:, 1] - faces[:, 0], faces[:, 2] - faces[:, 0])
            normal /= np.linalg.norm(normal, axis=1)[:, None]
            shade = .55 + .45 * np.maximum(normal @ light, 0)
            col = np.clip(np.asarray(p.color)[None] * shade[:, None] + .05, 0, 1)
            visible = normal @ eye > 1e-9
            tri.extend(faces[visible]); colors.extend(col[visible])
        # One collection permits correct triangle-level ordering between all parts.
        ax.add_collection3d(Poly3DCollection(tri, facecolors=colors, edgecolors='none',
                                            linewidths=0, antialiased=False, zsort='average'))
        top = 285 if exploded else 170
        ax.set(xlim=(-126,126), ylim=(-126,126), zlim=(0,top))
        ax.set_box_aspect((252,252,top))
        ax.set_proj_type('ortho')
        ax.view_init(elev=25, azim=52)
        ax.set_axis_off()
        fig.text(.25 + panel*.49, .13, '装配完成态' if not exploded else '分层爆炸图',
                 ha='center', fontsize=17, weight='bold', color='#1a394d')
    fig.text(.05, .055, '开窗立柱 · 开槽横梁 · 相机壳体 · 直线导轨 · 工件定位夹具',
             fontsize=13, color='#39576b')
    fig.text(.95, .055, '原创简化装配模型 / 图中几何参与规划与碰撞检查',
             ha='right', fontsize=10, color='#6b7c88')
    fig.savefig(out/'presentation.png', dpi=150, facecolor=bg)
    plt.close(fig)


def viewer(model, out, order, result=None):
    from .common import SITE
    data = []
    for p in model.all:
        md = model.mesh(p.pid)
        vertices = ((md.vertices + model.goal[p.pid][:3, 3] - SITE)*1000).round(5)
        data.append(dict(id=p.pid, name=p.name, color=p.color, v=vertices.tolist(),
                         f=md.faces.tolist(), supports=list(p.supports)))
    status = '几何与插入顺序检查通过；机器人全流程尚未确认'
    if result is not None:
        status = '机器人全流程验证通过' if result['validated']['passed'] else '机器人全流程验证未通过'
    payload = json.dumps(dict(parts=data, order=order, status=status), ensure_ascii=False).replace('<','\\u003c')
    page = HTML.replace('__DATA__', payload)
    (out/'viewer.html').write_text(page, encoding='utf-8')


HTML = r'''<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>VISION-10 · 微型龙门视觉检测台</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#eef3f7;color:#17364b;font:15px/1.6 'Microsoft YaHei',sans-serif}
header{padding:24px 32px 12px;display:flex;justify-content:space-between;align-items:center}h1{margin:0;font-size:30px;letter-spacing:2px}header p{margin:2px 0;color:#567081}
.layout{display:grid;grid-template-columns:1fr 340px;gap:18px;padding:8px 28px 28px}.view,aside{background:#fff;border:1px solid #d6e0e7;border-radius:16px;overflow:hidden}
.view{position:relative;height:76vh;min-height:520px}canvas{width:100%;height:100%;display:block;touch-action:none;cursor:grab}
.tools{position:absolute;left:16px;top:16px;display:flex;gap:7px;flex-wrap:wrap}button{border:1px solid #ccd8e1;border-radius:7px;padding:8px 12px;background:white;color:#17364b;cursor:pointer}button.on{background:#17364b;color:white}
.bottom{position:absolute;bottom:16px;left:20px;right:20px;background:#ffffffdd;padding:10px 14px;border-radius:10px}.bottom input{width:100%}.hint{font-size:12px;color:#6b8190}
aside{padding:20px}h2{font-size:17px;margin:4px 0 8px}.parts{list-style:none;padding:0;margin:12px 0}.parts li{padding:6px;border-radius:6px;cursor:pointer;display:flex;gap:9px;align-items:center}.parts li:hover{background:#edf4f8}.sw{width:14px;height:14px;border-radius:3px;flex-shrink:0}.tag{background:#eef5f8;border-radius:6px;padding:5px 9px;font-size:12px}.desc{font-size:13px;color:#526b7b}.info{border-top:1px solid #dce5eb;padding-top:12px;font-size:13px}
@media(max-width:900px){.layout{grid-template-columns:1fr}.view{height:65vh}header{display:block}}
</style><header><div><h1>VISION / 10</h1><p>微型龙门视觉检测台 · 10 个可装配模块</p></div><div class="tag" id="status"></div></header>
<main class="layout"><section class="view"><canvas id="cv"></canvas><div class="tools"><button data-mode="assembled" class="on">完成态</button><button data-mode="exploded">爆炸图</button><button data-mode="steps">装配步骤</button><button id="reset">复位视角</button></div><div class="bottom"><div id="caption"></div><input id="step" type="range" min="0" max="10" value="10"><div class="hint">拖动旋转 · 滚轮缩放 · 点选右侧零件查看说明。步骤展示离散装配状态，不是运动轨迹回放。</div></div></section><aside><h2>一个小型工业检测工位</h2><p class="desc">龙门相机模块与直线滑台模块共用定位底板。开槽、凹腔、减重窗口和安装法兰均来自实际建模几何。</p><div class="tag">240 × 240 × 152 mm · 底座固定</div><ul id="parts" class="parts"></ul><div id="info" class="info">选择一个零件，查看安装依赖。</div><p class="hint">原创简化模型。未模拟螺钉、线缆、驱动与光学功能；深色镜头开口为几何凹腔。</p></aside></main>
<script>
const D=__DATA__,cv=document.getElementById('cv'),ctx=cv.getContext('2d'),step=document.getElementById('step');
document.getElementById('status').textContent=D.status;
const names=Object.fromEntries(D.parts.map(p=>[p.id,p.name]));
const levels={gantry_left:0,gantry_right:0,gantry_bridge:1,camera_mount:2,camera_body:3,stage_riser:0,linear_guide:1,slide_carriage:2,fixture_nest:3,inspection_coupon:4};
let mode='assembled',yaw=.9,pitch=.48,zoom=1,selected=null,drag=null;
function color(c,k=1){return `rgb(${c.map(v=>Math.round(Math.min(1,v*k+.04)*255)).join(',')})`}
for(const p of D.parts){const li=document.createElement('li');li.innerHTML=`<span class="sw" style="background:${color(p.color)}"></span><span>${p.name}${p.id==='base'?'（固定）':''}</span>`;li.onclick=()=>{selected=p.id;document.getElementById('info').textContent=p.name+'：'+(p.supports.length?'需要先安装 '+p.supports.map(x=>names[x]).join('、'):(p.id==='base'?'固定参考底座':'安装在底座的定位位置'));draw()};document.getElementById('parts').appendChild(li)}
const cross=(a,b)=>[a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]];
function draw(){const r=cv.getBoundingClientRect(),dpr=window.devicePixelRatio||1;cv.width=r.width*dpr;cv.height=r.height*dpr;ctx.scale(dpr,dpr);const w=r.width,h=r.height;ctx.fillStyle='#f5f8fb';ctx.fillRect(0,0,w,h);
 const cy=Math.cos(yaw),sy=Math.sin(yaw),cp=Math.cos(pitch),sp=Math.sin(pitch),sc=Math.min(w/390,h/(mode==='exploded'?470:360))*zoom,zc=mode==='exploded'?125:65;
 const proj=([x,y,z])=>{const u=-sy*x+cy*y,t=cy*x+sy*y;return [w/2+u*sc,h*.51+(sp*t-cp*(z-zc))*sc,cp*t+sp*(z-zc)]};let tris=[];
 for(const p of D.parts){if(mode==='steps'&&p.id!=='base'&&D.order.indexOf(p.id)>=+step.value)continue;const dz=mode==='exploded'&&p.id!=='base'?24+26*levels[p.id]:0;const vv=p.v.map(v=>[v[0],v[1],v[2]+dz]),pv=vv.map(proj);
 for(const f of p.f){const a=vv[f[0]],b=vv[f[1]],c=vv[f[2]],n=cross(b.map((v,i)=>v-a[i]),c.map((v,i)=>v-a[i])),len=Math.hypot(...n);if((n[0]*cp*cy+n[1]*cp*sy+n[2]*sp)<=0)continue;const shade=.53+.47*Math.max(0,(n[0]*.2+n[1]*.4+n[2]*.89)/len);tris.push({v:f.map(i=>pv[i]),z:f.reduce((s,i)=>s+pv[i][2],0)/3,c:color(p.color,selected&&selected!==p.id?.52:shade),sel:selected===p.id})}}
 tris.sort((a,b)=>a.z-b.z);for(const t of tris){ctx.beginPath();ctx.moveTo(t.v[0][0],t.v[0][1]);ctx.lineTo(t.v[1][0],t.v[1][1]);ctx.lineTo(t.v[2][0],t.v[2][1]);ctx.closePath();ctx.fillStyle=t.c;ctx.fill();ctx.strokeStyle=t.c;ctx.lineWidth=.4;ctx.stroke()}
 document.getElementById('caption').textContent=mode==='steps'?`第 ${step.value}/10 步：${+step.value?names[D.order[+step.value-1]]:'固定底座'}`:mode==='exploded'?'沿装配方向分层展开，查看十个模块。':'装配完成态';step.style.display=mode==='steps'?'block':'none';}
document.querySelectorAll('[data-mode]').forEach(b=>b.onclick=()=>{mode=b.dataset.mode;selected=null;document.querySelectorAll('[data-mode]').forEach(x=>x.classList.toggle('on',x===b));draw()});
document.getElementById('reset').onclick=()=>{yaw=.9;pitch=.48;zoom=1;selected=null;draw()};step.oninput=draw;
cv.onpointerdown=e=>{drag=[e.clientX,e.clientY];cv.setPointerCapture(e.pointerId)};cv.onpointermove=e=>{if(!drag)return;yaw-=(e.clientX-drag[0])*.007;pitch=Math.max(.08,Math.min(1.45,pitch+(e.clientY-drag[1])*.006));drag=[e.clientX,e.clientY];draw()};cv.onpointerup=()=>drag=null;cv.onpointercancel=()=>drag=null;cv.onwheel=e=>{e.preventDefault();zoom=Math.max(.45,Math.min(2.5,zoom*Math.exp(-e.deltaY*.001)));draw()};window.onresize=draw;draw();
</script></html>'''


if __name__ == '__main__':
    import argparse
    from .common import Model
    from .vision10 import spec
    ap = argparse.ArgumentParser(); ap.add_argument('--result', type=Path)
    args = ap.parse_args()
    model = Model(spec()); out = Path(__file__).with_name('vision10')
    task = json.loads((out/'task.json').read_text(encoding='utf-8'))
    result = json.loads(args.result.read_text(encoding='utf-8')) if args.result else None
    render(model, out)
    viewer(model, out, result['order'] if result else task['example_orders'][0], result)
