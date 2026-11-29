"""Side-by-side replay: Euclidean-optimal plan (old) vs joint-time-optimal plan (new), same clock.

    python -X utf8 -m experiments.spacetime_conflict.anim_compare export --model castle10 --cache <dir>   (GPU)
    python -X utf8 -m experiments.spacetime_conflict.anim_compare page --model castle10                  (offline)
export: both plans of _out/<model>_time.json executed on cuRobo paths only (curobo_exec.run_once), mesh-checked, then
        lattice_joint.validated_replay.export (unchanged) -> _out/anim_<model>/{euclid,time}/replay_data.json + its
        single-plan assembly_animation.html.
page:   _out/anim_<model>/compare.html, two WebGL views on one clock + a timeline of both executions.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

OUT = Path(__file__).resolve().parent / "_out"


def export(model, cache):
    from lattice_joint.merged.pipeline import build_instance
    from lattice_joint.validated_replay import export as replay
    from lazy_cost.refine import CuroboRefiner
    from .curobo_exec import run_once
    inst = build_instance(model, Path(cache))[0]
    pb = inst.pb
    d = json.loads((OUT / f"{model}_time.json").read_text(encoding="utf-8"))
    ref = CuroboRefiner(pb.chk, detax=False, fast=None)
    for p in pb.ids:
        ref.fit(p)
    for name in ("euclid", "time"):
        plan = [(q, int(x)) for q, x in d[name]["plan"]]
        keep = {}
        res = run_once(pb, inst, plan, ref, seed=0, keep=keep)
        assert res["ok"], name
        out = OUT / f"anim_{model}" / name
        out.mkdir(parents=True, exist_ok=True)
        U = d["euclid"]["U"] if name == "euclid" else d["time"]["U"]
        replay(keep["val"], keep["node"], keep["accepted"], dict(wall_s=0.0, U=U), out)
        print(f"{name}: executed {res['time']:.3f} s -> {out}", flush=True)


def page(model):
    root = OUT / f"anim_{model}"
    D = {n: json.loads((root / n / "replay_data.json").read_text(encoding="utf-8")) for n in ("euclid", "time")}
    meshes, views = {}, {}
    for n, d in D.items():
        ids = []
        for b in d["bodies"]:
            meshes.setdefault(b["id"], dict(v=b["v"], f=b["f"], color=b["color"]))
            ids.append(b["id"])
        statics = []
        for s in d["statics"]:
            meshes.setdefault("static_" + s["id"], dict(v=s["v"], f=s["f"], color=s["color"]))
            statics.append(dict(id="static_" + s["id"], pose=s["pose"]))
        views[n] = dict(ids=ids, statics=statics, poses=d["poses"], fingers=d["fingers"], finger_idx=d["finger_idx"],
                        timestamps=d["timestamps"], duration=d["duration"], events=d["events"], names=d["names"],
                        plan=[p["part"] for p in d["plan"]], execution=d["execution_time_s"],
                        dwell=d["jaw_display_dwell_s"], jaw_open=d.get("jaw_open", .085),
                        contact_offset=d.get("contact_offset", 0.0))
    data = dict(model=model, title=D["euclid"]["title"], meshes=meshes, views=views)
    html = HTML.replace("__DATA__", json.dumps(data, ensure_ascii=False).replace("<", "\\u003c"))
    f = root / "compare.html"
    f.write_text(html, encoding="utf-8")
    print(f"-> {f} ({f.stat().st_size / 1e6:.1f} MB)")


HTML = r'''<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>布局对比回放</title><style>
:root{--surface:#fcfcfb;--page:#f3f3f1;--ink:#0b0b0b;--ink2:#52514e;--muted:#8a8984;--line:#dedcd6;
--c1:#2a78d6;--c2:#eb6834;--c3:#1baf7a;--c4:#eda100}
@media (prefers-color-scheme:dark){:root:not([data-theme="light"]){--surface:#1a1a19;--page:#121211;--ink:#f0efec;--ink2:#c3c2b7;--muted:#8f8e86;--line:#383835;--c1:#3987e5;--c2:#d95926;--c3:#199e70;--c4:#c98500}}
*{box-sizing:border-box}body{margin:0;background:var(--page);color:var(--ink);font:14px/1.5 "Microsoft YaHei","PingFang SC",sans-serif}
header{padding:16px 20px 6px}h1{font-size:20px;margin:0 0 2px}.sub{color:var(--ink2);font-size:13px}
.views{display:grid;grid-template-columns:1fr 1fr;gap:12px;padding:10px 20px}
.card{background:var(--surface);border:1px solid var(--line);border-radius:10px;overflow:hidden;position:relative}
.view{height:min(56vh,560px);min-height:320px}canvas{width:100%;height:100%;display:block;touch-action:none}
.hud{position:absolute;top:10px;left:12px;right:12px;pointer-events:none}
.hud .name{font-weight:700;font-size:15px}.hud .phase{color:var(--ink2);font-size:13px}
.badge{position:absolute;top:10px;right:12px;font-size:13px;padding:3px 9px;border-radius:12px;background:var(--page);color:var(--ink2)}
.badge.done{color:var(--ink);font-weight:700}
.controls{display:flex;gap:8px;align-items:center;flex-wrap:wrap;padding:4px 20px}
button,select{font:inherit;border:1px solid var(--line);background:var(--surface);color:var(--ink);padding:5px 12px;border-radius:6px;cursor:pointer}
#clock{font-variant-numeric:tabular-nums;color:var(--ink2);margin-left:6px}
.tl{margin:8px 20px 4px;background:var(--surface);border:1px solid var(--line);border-radius:10px;padding:12px 14px 10px}
.lane{display:grid;grid-template-columns:120px 1fr 92px;align-items:center;gap:10px;margin:6px 0}
.lane .lab{font-size:13px;color:var(--ink2)}.lane .val{font-size:13px;font-variant-numeric:tabular-nums;text-align:right}
.bar{position:relative;height:26px;cursor:pointer}.seg{position:absolute;top:0;bottom:0;border-radius:2px}
.head{position:absolute;top:-4px;bottom:-4px;width:2px;background:var(--ink);pointer-events:none}
.axis{position:relative;height:16px;margin-left:130px;margin-right:102px;color:var(--muted);font-size:11px}
.axis span{position:absolute;transform:translateX(-50%)}
.legend{display:flex;gap:16px;flex-wrap:wrap;font-size:12px;color:var(--ink2);margin-top:6px}
.legend i{display:inline-block;width:12px;height:12px;border-radius:2px;margin-right:5px;vertical-align:-2px}
.tip{position:fixed;pointer-events:none;background:var(--surface);border:1px solid var(--line);border-radius:6px;padding:5px 8px;font-size:12px;display:none;box-shadow:0 2px 8px #0002;z-index:5}
table{border-collapse:collapse;margin:6px 20px 20px;background:var(--surface);border:1px solid var(--line);border-radius:10px;overflow:hidden;font-size:13px}
th,td{padding:6px 14px;text-align:right;border-bottom:1px solid var(--line)}th:first-child,td:first-child{text-align:left}
th{color:var(--ink2);font-weight:400}tr:last-child td{border-bottom:none;font-weight:700}
.note{color:var(--muted);font-size:12px;padding:0 20px 18px;max-width:1100px}
@media(max-width:820px){.views{grid-template-columns:1fr}.lane{grid-template-columns:80px 1fr 70px}.axis{margin-left:90px;margin-right:80px}table{margin:6px 16px 16px}}
</style></head><body>
<header><h1 id="title"></h1><div class="sub">同一时钟回放。两边都是全程 cuRobo 路径（每个空手、搬运、回 HOME 段都由 cuRobo 规划），并通过整个执行过程的网格碰撞检查。</div></header>
<div class="views">
 <div class="card view"><canvas id="cv_euclid"></canvas><div class="hud"><div class="name">原方法：欧氏最优布局 + 事后选抓取</div><div class="phase" id="ph_euclid"></div></div><div class="badge" id="bd_euclid"></div></div>
 <div class="card view"><canvas id="cv_time"></canvas><div class="hud"><div class="name">新方法：关节时间最优（顺序 × 布局 × 抓取）</div><div class="phase" id="ph_time"></div></div><div class="badge" id="bd_time"></div></div>
</div>
<div class="controls"><button id="play">播放</button><button id="reset">从头</button><select id="speed"><option value="0.5">0.5×</option><option value="1" selected>1×</option><option value="2">2×</option><option value="4">4×</option></select><button id="cam">复位视角</button><span id="clock"></span></div>
<div class="tl"><div id="lanes"></div><div class="axis" id="axis"></div>
<div class="legend"><span><i style="background:var(--c1)"></i>空手移动（含回 HOME）</span><span><i style="background:var(--c2)"></i>搬运</span><span><i style="background:var(--c3)"></i>取放固定动作（下降、抬起、插入、撤离）</span><span><i style="background:var(--c4)"></i>夹爪开合显示停顿（不计入执行时间）</span></div></div>
<table id="tab"></table>
<div class="note">回放只读取验证通过的关节路径，不重新规划。每次夹紧、松开各加 0.4 s 显示停顿，两边相同，不计入执行时间。拖动画面旋转视角（两边同步），滚轮缩放，点击时间条跳转。</div>
<div class="tip" id="tip"></div>
<script>
const D=__DATA__;
const NAMES={euclid:'原方法',time:'新方法'};
const CAT={transit:'c1',return:'c1',transfer:'c2',descent:'c3',lift:'c3',insert:'c3',retreat:'c3',grasp:'c4',release:'c4'};
const CATNAME={c1:'空手移动',c2:'搬运',c3:'取放固定动作',c4:'夹爪显示停顿'};
const decode=(s,T)=>{const b=atob(s),a=new Uint8Array(b.length);for(let i=0;i<b.length;i++)a[i]=b.charCodeAt(i);return new T(a.buffer)};
const cross=(a,b)=>[a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]];
let t=0,playing=false,yaw=-.85,pitch=.53,zoom=1,last=performance.now();
const T=Math.max(D.views.euclid.duration,D.views.time.duration);
document.getElementById('title').textContent=D.title+'：原方法与新方法布局的装配回放';
function View(key){
 const V=D.views[key],cv=document.getElementById('cv_'+key),gl=cv.getContext('webgl',{antialias:true,alpha:false});
 const sh=(ty,src)=>{const s=gl.createShader(ty);gl.shaderSource(s,src);gl.compileShader(s);return s};
 const pg=gl.createProgram();
 gl.attachShader(pg,sh(gl.VERTEX_SHADER,`attribute vec3 pos;attribute vec3 normal;uniform vec3 translation;uniform vec4 rotation;uniform vec3 center;uniform vec2 angles;uniform vec2 viewport;uniform float scale;uniform vec3 color;varying vec3 lit;
vec3 rotate(vec3 p){return p+2.0*cross(rotation.xyz,cross(rotation.xyz,p)+rotation.w*p);}
void main(){vec3 p=rotate(pos)+translation-center;vec3 n=rotate(normal);float cy=cos(angles.x),sy=sin(angles.x),cp=cos(angles.y),sp=sin(angles.y);
float r=cy*p.x+sy*p.y;float u=-sy*p.x+cy*p.y;float v=cp*p.z-sp*r;float depth=cp*r+sp*p.z;
gl_Position=vec4(u*scale*2.0/viewport.x,v*scale*2.0/viewport.y,-depth/2.0,1.0);
float l=.52+.48*max(0.0,dot(n,normalize(vec3(.3,-.4,1.0))));lit=min(color*l+vec3(.04),vec3(1.0));}`));
 gl.attachShader(pg,sh(gl.FRAGMENT_SHADER,`precision mediump float;varying vec3 lit;void main(){gl_FragColor=vec4(lit,1.0);}`));
 gl.linkProgram(pg);gl.useProgram(pg);gl.enable(gl.DEPTH_TEST);gl.enable(gl.CULL_FACE);
 const dark=matchMedia('(prefers-color-scheme: dark)').matches;dark?gl.clearColor(.10,.10,.098,1):gl.clearColor(.988,.988,.984,1);
 const U=Object.fromEntries(['translation','rotation','center','angles','viewport','scale','color'].map(n=>[n,gl.getUniformLocation(pg,n)]));
 const lp=gl.getAttribLocation(pg,'pos'),ln=gl.getAttribLocation(pg,'normal');gl.enableVertexAttribArray(lp);gl.enableVertexAttribArray(ln);
 const cache={};
 function mesh(id){if(cache[id])return cache[id];const b=D.meshes[id],v=decode(b.v,Float32Array),f=decode(b.f,Uint32Array),out=new Float32Array(f.length*6);let k=0;
  for(let i=0;i<f.length;i+=3){const a=[...v.slice(f[i]*3,f[i]*3+3)],bb=[...v.slice(f[i+1]*3,f[i+1]*3+3)],c=[...v.slice(f[i+2]*3,f[i+2]*3+3)],n=cross(bb.map((x,j)=>x-a[j]),c.map((x,j)=>x-a[j])),L=Math.hypot(...n)||1;for(const p of [a,bb,c]){out.set(p,k);out.set(n.map(x=>x/L),k+3);k+=6}}
  const buf=gl.createBuffer();gl.bindBuffer(gl.ARRAY_BUFFER,buf);gl.bufferData(gl.ARRAY_BUFFER,out,gl.STATIC_DRAW);return cache[id]={buf,count:f.length,color:b.color}}
 const bodies=V.ids.map(mesh),statics=V.statics.map(s=>({m:mesh(s.id),pose:s.pose})),poses=decode(V.poses,Float32Array),fingers=decode(V.fingers,Float32Array),nb=bodies.length;
 function frameAt(x){let lo=0,hi=V.timestamps.length-1;while(lo<hi){const m=Math.ceil((lo+hi)/2);if(V.timestamps[m]<=x)lo=m;else hi=m-1}return lo}
 function body(m,p,q){gl.bindBuffer(gl.ARRAY_BUFFER,m.buf);gl.vertexAttribPointer(lp,3,gl.FLOAT,false,24,0);gl.vertexAttribPointer(ln,3,gl.FLOAT,false,24,12);gl.uniform3fv(U.translation,p);gl.uniform4fv(U.rotation,q);gl.uniform3fv(U.color,m.color);gl.drawArrays(gl.TRIANGLES,0,m.count)}
 function draw(){const r=cv.getBoundingClientRect(),dpr=Math.min(devicePixelRatio||1,2);if(cv.width!==Math.round(r.width*dpr)||cv.height!==Math.round(r.height*dpr)){cv.width=Math.round(r.width*dpr);cv.height=Math.round(r.height*dpr)}
  gl.viewport(0,0,cv.width,cv.height);gl.clear(gl.COLOR_BUFFER_BIT|gl.DEPTH_BUFFER_BIT);gl.uniform3f(U.center,.24,0,.12);gl.uniform2f(U.angles,yaw,pitch);gl.uniform2f(U.viewport,r.width,r.height);gl.uniform1f(U.scale,Math.min(r.width/.96,r.height/.80)*zoom);
  for(const s of statics){const M=s.pose;body(s.m,[M[0][3],M[1][3],M[2][3]],[0,0,0,1])}
  const tt=Math.min(t,V.duration),fr=frameAt(tt),o5=fr*5,closed=fingers[o5],target=Math.max(0,Math.min(V.jaw_open,fingers[o5+1]-2*V.contact_offset)),shift=closed*(V.jaw_open-target)/2;
  for(let j=0;j<nb;j++){const o=(fr*nb+j)*7,p=[...poses.slice(o,o+3)],fi=V.finger_idx.indexOf(j);if(fi>=0){const s=fi===0?1:-1;for(let k=0;k<3;k++)p[k]-=s*shift*fingers[o5+2+k]}body(bodies[j],p,poses.slice(o+3,o+7))}
  const e=V.events.find(e=>tt>=e.t0&&tt<e.t1)||V.events[V.events.length-1];
  const done=t>=V.duration;
  document.getElementById('ph_'+key).textContent=done?'装配完成':(e.part?`第 ${e.step}/${V.plan.length} 步 · ${V.names[e.part]} · ${e.label}`:e.label);
  const bd=document.getElementById('bd_'+key);bd.textContent=done?`完成 · 执行 ${V.execution.toFixed(2)} s`:`执行 ${V.execution.toFixed(2)} s`;bd.classList.toggle('done',done)}
 return {draw,cv,V};
}
const views=[View('euclid'),View('time')];
const draw=()=>{views.forEach(v=>v.draw());document.getElementById('clock').textContent=`${t.toFixed(2)} / ${T.toFixed(2)} s（回放时间，含夹爪显示停顿）`;heads.forEach(h=>h.style.left=(100*t/T)+'%')};
// timeline
const lanes=document.getElementById('lanes'),heads=[],tip=document.getElementById('tip');
for(const key of ['euclid','time']){const V=D.views[key],row=document.createElement('div');row.className='lane';
 row.innerHTML=`<div class="lab">${NAMES[key]}</div><div class="bar"></div><div class="val">${V.execution.toFixed(2)} s</div>`;
 const bar=row.querySelector('.bar');
 for(const e of V.events){const s=document.createElement('div');s.className='seg';const c=CAT[e.kind]||'c1';s.style.background=`var(--${c})`;
  s.style.left=(100*e.t0/T)+'%';s.style.width=`calc(${100*(e.t1-e.t0)/T}% - 1px)`;
  s.onmousemove=ev=>{tip.style.display='block';tip.style.left=ev.clientX+12+'px';tip.style.top=ev.clientY+12+'px';tip.textContent=`${e.part?V.names[e.part]+' · ':''}${e.label} · ${(e.t1-e.t0).toFixed(2)} s${e.how==='planned'?' · cuRobo 路径':''}`};
  s.onmouseleave=()=>tip.style.display='none';bar.appendChild(s)}
 const h=document.createElement('div');h.className='head';bar.appendChild(h);heads.push(h);
 bar.onclick=ev=>{const r=bar.getBoundingClientRect();t=Math.max(0,Math.min(T,(ev.clientX-r.left)/r.width*T));draw()};
 lanes.appendChild(row)}
const ax=document.getElementById('axis');for(let s=0;s<=T;s+=5){const sp=document.createElement('span');sp.style.left=(100*s/T)+'%';sp.textContent=s+' s';ax.appendChild(sp)}
// table: execution time by category
const sum=(V,c)=>V.events.filter(e=>(CAT[e.kind]||'c1')===c).reduce((a,e)=>a+e.t1-e.t0,0);
let h='<tr><th>执行时间（秒）</th><th>原方法</th><th>新方法</th><th>缩短</th></tr>';
for(const c of ['c1','c2','c3']){const a=sum(D.views.euclid,c),b=sum(D.views.time,c);h+=`<tr><td>${CATNAME[c]}</td><td>${a.toFixed(2)}</td><td>${b.toFixed(2)}</td><td>${(a-b).toFixed(2)}（${(100*(a-b)/a).toFixed(0)}%）</td></tr>`}
const a=D.views.euclid.execution,b=D.views.time.execution;h+=`<tr><td>合计</td><td>${a.toFixed(2)}</td><td>${b.toFixed(2)}</td><td>${(a-b).toFixed(2)}（${(100*(a-b)/a).toFixed(1)}%）</td></tr>`;
document.getElementById('tab').innerHTML=h;
// controls
const play=document.getElementById('play'),speed=document.getElementById('speed');
play.onclick=()=>{if(t>=T)t=0;playing=!playing;play.textContent=playing?'暂停':'播放'};
document.getElementById('reset').onclick=()=>{t=0;playing=false;play.textContent='播放';draw()};
document.getElementById('cam').onclick=()=>{yaw=-.85;pitch=.53;zoom=1;draw()};
for(const v of views){let drag=null;v.cv.onpointerdown=e=>{drag=[e.clientX,e.clientY];v.cv.setPointerCapture(e.pointerId)};
 v.cv.onpointermove=e=>{if(!drag)return;yaw-=(e.clientX-drag[0])*.007;pitch=Math.max(.08,Math.min(1.45,pitch+(e.clientY-drag[1])*.006));drag=[e.clientX,e.clientY];draw()};
 v.cv.onpointerup=()=>drag=null;v.cv.onwheel=e=>{e.preventDefault();zoom=Math.max(.45,Math.min(3,zoom*Math.exp(-e.deltaY*.001)));draw()}}
window.onresize=draw;
function loop(now){const dt=Math.min((now-last)/1000,.15);last=now;if(playing){t=Math.min(T,t+dt*+speed.value);if(t>=T){playing=false;play.textContent='播放'}draw()}requestAnimationFrame(loop)}
draw();requestAnimationFrame(loop);
</script></body></html>'''


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=("export", "page"))
    ap.add_argument("--model", default="castle10")
    ap.add_argument("--cache")
    a = ap.parse_args()
    if a.what == "export":
        export(a.model, a.cache)
    page(a.model)


if __name__ == "__main__":
    main()
