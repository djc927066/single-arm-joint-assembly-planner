"""Offline replay of the exact geometric paths accepted by Validator.

No IK/trajectory re-planning is performed here. Free segments use the recorded
accepted path selection; fixed segments match Validator.full_check. Timings are
display resampling of the accepted paths, with explicit extra jaw dwell times.
"""
from __future__ import annotations

import base64
import json
from pathlib import Path

import numpy as np


def b64(a,dtype):
    return base64.b64encode(np.ascontiguousarray(a,dtype=dtype).tobytes()).decode()


def accepted_free_path(val,segment,row):
    """Select only the path already accepted; never plan or fall back after failure."""
    how=row['how']
    if how=='straight':path=np.stack([segment['a'],segment['b']])
    elif how=='planned':path=np.asarray(val.paths[val._key(segment)],float)
    else:raise ValueError(f'Unsupported accepted path kind: {how}')
    if path.ndim!=2 or path.shape[1]!=6 or not np.isfinite(path).all():
        raise ValueError('Invalid accepted joint path')
    if np.max(np.abs(path[0]-segment['a']))>=.01 or np.max(np.abs(path[-1]-segment['b']))>=.01:
        raise ValueError('Accepted path endpoints differ from the validated segment')
    if not np.isfinite(row['value']) or row['value']<0:
        raise ValueError('Invalid accepted segment time')
    return path


def export(val,node,accepted,result,out,fps=25):
    import trimesh
    import torch
    from scipy.spatial.transform import Rotation
    from curobo_bridge.runtime import ASSET_DIR
    from curobo_bridge.export_model import load_chain,fk_frames
    from joint_search.validate import forward_steps
    from joint_search.problem import t_acc
    from lazy_cost.timing import topp

    assert accepted[0] and all(r['ok'] for r in accepted[3])
    pb=val.pb;sc=pb.scene;cat=pb.cat;steps=list(node.suffix)
    rowmap={(r['kind'],r['part']):r for r in accepted[2]}
    segmap={(s['kind'],s['part']):s for s in forward_steps(pb,node)}
    pieces=[]
    def free(kind,p):
        s=segmap[kind,p];r=rowmap[kind,p]
        path=accepted_free_path(val,s,r)
        pieces.append(dict(kind=kind,part=p,path=path,how=r['how'],duration=float(r['value']),
                           held=p if kind=='transfer' else None))
    def fixed(kind,p,a,b,held=None,duration=None):
        pieces.append(dict(kind=kind,part=p,path=np.stack([a,b]),how='fixed',held=held,
                           duration=float(t_acc(a,b)) if duration is None else duration))
    for p,x,g in steps:
        e,v=cat['pick'][p][x][g],cat['goal'][p][g]
        free('transit',p)
        fixed('descent',p,e['hover'],e['pick'])
        fixed('grasp',p,e['pick'],e['pick'],duration=.4)
        fixed('lift',p,e['pick'],e['lift'],p)
        free('transfer',p)
        fixed('insert',p,v['preins'],v['ins'],p)
        fixed('release',p,v['ins'],v['ins'],p,duration=.4)
        fixed('retreat',p,v['ins'],v['retreat'])
    free('return',None)
    motion=sum(s['duration'] for s in pieces if s['kind'] not in ('grasp','release'))
    assert abs(motion-accepted[1])<1e-5,(motion,accepted[1])
    # Persist the accepted paths before optional display-mesh processing so a
    # rendering error cannot discard the successful validation evidence.
    raw=dict(model=sc.name,validated=True,execution_time_s=accepted[1],
             scope='Exact accepted joint polylines. Jaw display dwell is additional.',
             pieces=[dict(s,path=s['path'].tolist()) for s in pieces],checks=accepted[3])
    (out/'accepted_paths.json').write_text(json.dumps(raw,ensure_ascii=False,indent=2),encoding='utf-8')

    chain=load_chain(ASSET_DIR/'panthera_full');links=chain['collision_links']
    parent={'base_link':-1,'link1':0,'link2':1,'link3':2,'link4':3,'link5':4,
            'gripper_palm':5,'finger_left':5,'finger_right':5}
    base=np.asarray(chain['base']);tcp_rel=np.asarray(chain['tcp'])
    qs=np.stack([cat['pick'][p][x][g]['pick'] for p,x,g in steps])
    _,_,pt=pb.chk.kinematics(torch.as_tensor(qs,dtype=torch.float32,device=pb.chk.device))
    error=max(np.max(np.abs((fk_frames(chain,q)[5]@tcp_rel)[:3,3]-pt[i].cpu().numpy())) for i,q in enumerate(qs))
    assert error<.001,f'Robot display FK mismatch: {error} m'
    order=[p for p,x,g in steps]
    init={p:sc.pose[p][x] for p,x,g in steps}
    invG={p:np.linalg.inv(sc.grasps()[p][g][0]) for p,x,g in steps}
    jaw={p:float(pb.jaw[p][g]) for p,x,g in steps}
    poses=[];times=[];fingers=[];events=[];done=set();t=0.
    label=dict(transit='空手接近',descent='下降至抓取点',grasp='夹紧',lift='抬升',
               transfer='搬运',insert='装配插入',release='松开',retreat='撤离',return_='回到 HOME')
    for s in pieces:
        p=s['part'];kind=s['kind'];P=s['path'];dur=s['duration']
        if kind in ('grasp','release') or np.max(np.abs(P[-1]-P[0]))<1e-10:
            dense=P;ts=np.array([0.,max(dur,1e-9)])
        else:
            dense,ts=topp(P)
            ts=ts*(dur/ts[-1]) if ts[-1]>0 else ts
        n=max(2,int(np.ceil(dur*fps))+1);tt=np.linspace(0,dur,n)
        Q=np.stack([np.interp(tt,ts,dense[:,j]) for j in range(6)],axis=1)
        events.append(dict(t0=t,t1=t+dur,kind=kind,label=label.get(kind,'回到 HOME'),
                           part=p,step=order.index(p)+1 if p else len(order)+1,how=s['how']))
        for i,q in enumerate(Q[:-1]):
            fr=fk_frames(chain,q);tcp=fr[5]@tcp_rel
            frame=[base if parent[nm]<0 else fr[parent[nm]] for nm in links]
            for qid in order:
                frame.append(sc.goal[qid] if qid in done else tcp@invG[qid] if qid==s['held'] else init[qid])
            poses.append(frame);times.append(t+tt[i])
            fraction=i/max(n-2,1)
            closed=fraction if kind=='grasp' else 1-fraction if kind=='release' else float(s['held'] is not None)
            fingers.append([closed,jaw[p] if p else .085,*tcp[:3,1]])
        if kind=='release':done.add(p)
        t+=dur
    fr=fk_frames(chain,pieces[-1]['path'][-1]);tcp=fr[5]@tcp_rel
    poses.append([base if parent[nm]<0 else fr[parent[nm]] for nm in links]+[sc.goal[p] for p in order])
    times.append(t);fingers.append([0.,.085,*tcp[:3,1]])
    mats=np.asarray(poses);arr=np.zeros((*mats.shape[:2],7),np.float32)
    arr[:,:,:3]=mats[:,:,:3,3]
    arr[:,:,3:]=Rotation.from_matrix(mats[:,:,:3,:3].reshape(-1,3,3)).as_quat().reshape(*mats.shape[:2],4)
    assert np.all(np.diff(times)>=0) and np.isfinite(arr).all()
    def meshdata(m):return dict(v=b64(m.vertices,'<f4'),f=b64(m.faces,'<u4'))
    bodies=[]
    for nm in links:
        m=trimesh.load(ASSET_DIR/'panthera_full'/'meshes'/f'{nm}.stl',force='mesh')
        if len(m.faces)>6000:
            try:
                import open3d as o3d
                om=o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(m.vertices),o3d.utility.Vector3iVector(m.faces))
                om=om.simplify_quadric_decimation(6000)
                m=trimesh.Trimesh(np.asarray(om.vertices),np.asarray(om.triangles),process=False)
            except ImportError:pass
        bodies.append(dict(id=nm,name=nm,color=[.60,.65,.69],kind='robot',**meshdata(m)))
    model=sc.model
    for p in order:
        bodies.append(dict(id=p,name=model.by[p].name,color=model.by[p].color,kind='part',**meshdata(sc.meshes[p])))
    statics=[dict(id='base',color=model.by['base'].color,pose=sc.goal['base'].tolist(),**meshdata(sc.meshes['base']))]
    table=trimesh.creation.box(extents=sc.table_size)
    T=np.eye(4);T[:3,3]=sc.table_center
    statics.append(dict(id='table',color=[.83,.79,.71],pose=T.tolist(),**meshdata(table)))
    data=dict(model=sc.name,title=model.spec.title,bodies=bodies,statics=statics,
        poses=b64(arr,'<f4'),timestamps=times,frames=len(times),duration=t,
        jaw_open=.085,contact_offset=.01,
        fingers=b64(fingers,'<f4'),finger_idx=[links.index('finger_left'),links.index('finger_right')],
        events=events,execution_time_s=accepted[1],jaw_display_dwell_s=.8*len(steps),
        pipeline_wall_s=result['wall_s'],objective=result['U'],validated=True,
        fk_max_error_mm=float(error*1000),names={p:model.by[p].name for p in order},
        plan=[dict(part=p,pose=x,grasp=int(g),initial=init[p].tolist(),goal=sc.goal[p].tolist()) for p,x,g in steps])
    (out/'replay_data.json').write_text(json.dumps(data,ensure_ascii=False),encoding='utf-8')
    script=Path(__file__).with_name('validated_replay.js').read_text(encoding='utf-8')
    html=HTML.replace('__SCRIPT__',script).replace('__DATA__',json.dumps(data,ensure_ascii=False).replace('<','\\u003c'))
    path=out/'assembly_animation.html';path.write_text(html,encoding='utf-8')
    print(f'Validated replay: {len(times)} frames, {accepted[1]:.3f}s motion + {data["jaw_display_dwell_s"]:.1f}s jaw display -> {path}',flush=True)
    return dict(html=str(path.resolve()),paths=str((out/'accepted_paths.json').resolve()),
                data=str((out/'replay_data.json').resolve()),frames=len(times),fk_error_mm=data['fk_max_error_mm'])


HTML='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>榫卯装配全过程回放</title><style>
*{box-sizing:border-box}body{margin:0;background:#eff3f5;color:#213c48;font:14px/1.55 'Microsoft YaHei',sans-serif}header{padding:18px 25px 8px;display:flex;align-items:center;justify-content:space-between}h1{font-size:23px;margin:0}.tag{background:#def0e3;color:#24623b;padding:5px 10px;border-radius:6px}.layout{display:grid;grid-template-columns:1fr 330px;gap:14px;padding:8px 22px 22px}.view,aside{background:white;border:1px solid #d7e1e5;border-radius:12px}.view{height:78vh;min-height:530px;position:relative;overflow:hidden}canvas{width:100%;height:100%;display:block;touch-action:none}.hud{position:absolute;top:15px;left:18px;background:#ffffffde;padding:8px 12px;border-radius:8px}.controls{position:absolute;left:16px;right:16px;bottom:14px;background:#ffffffed;border-radius:9px;padding:12px}button,select{font:inherit;border:1px solid #cad6da;background:white;color:#213c48;padding:5px 10px;border-radius:5px;cursor:pointer}input{width:100%}.hint{font-size:12px;color:#667e87}aside{padding:18px;overflow:auto;max-height:78vh}h2{font-size:15px;margin:12px 0 5px}.num{font-size:25px;font-weight:700}.plan{padding-left:25px}.plan li{padding:6px;cursor:pointer;border-radius:5px}.plan li.on{background:#e7f0f4}.plan li.done{color:#357d48}.row{display:flex;gap:8px;align-items:center;flex-wrap:wrap}.sep{border-top:1px solid #dce4e8;margin-top:14px;padding-top:10px}@media(max-width:900px){.layout{grid-template-columns:1fr}.view{height:65vh}aside{max-height:none}}
</style><header><h1 id="title"></h1><span class="tag">实际方案 · 最终运动验证通过</span></header><main class="layout"><section class="view"><canvas id="cv"></canvas><div class="hud"><b id="phase"></b><div id="path" class="hint"></div></div><div class="controls"><div class="row"><button id="play">播放</button><button id="reset">从头开始</button><button id="end">看完成态</button><select id="speed"><option value="0.25">0.25×</option><option value="0.5">0.5×</option><option value="1" selected>1×</option><option value="2">2×</option></select><button id="camera">复位视角</button><span id="clock"></span></div><input id="seek" type="range" min="0" max="1000" value="0"><div class="hint">拖动旋转 · 滚轮缩放 · 点击右侧零件跳转到该装配步骤</div></div></section><aside><h2>验证后机器人运动时间</h2><div id="motion" class="num"></div><div id="timing" class="hint"></div><h2>主线全流程计算耗时</h2><div id="compute"></div><h2>夹爪显示</h2><select id="jaw"><option value="contact" selected>贴住零件（接触展示）</option><option value="plan">规划记录宽度（留有间隙）</option></select><div id="jawWidth" class="hint"></div><div class="hint">接触展示扣除两侧各 10 mm 的抓取采样间隙，仅调整手指显示；运动验证使用原始规划宽度。</div><h2>实际装配顺序</h2><ol id="plan" class="plan"></ol><div class="sep hint">回放读取本次验证通过的关节路径，没有重新规划替代轨迹。夹爪开合各加 0.4 秒显示停顿，回放总时长因此略长。几何路径对应实际检查；画面采样不代表实机控制器的速度指令。</div></aside></main><script>__SCRIPT__</script></html>'''
