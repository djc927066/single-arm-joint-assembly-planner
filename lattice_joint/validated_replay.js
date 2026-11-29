// Offline WebGL playback. All mesh and accepted-pose data is embedded in the HTML.
const D=__DATA__,cv=document.getElementById('cv'),gl=cv.getContext('webgl',{antialias:true,alpha:false});
if(!gl)throw new Error('WebGL is required for the assembly replay.');
const decode=(s,T)=>{const b=atob(s),a=new Uint8Array(b.length);for(let i=0;i<b.length;i++)a[i]=b.charCodeAt(i);return new T(a.buffer)};
function shader(t,s){let a=gl.createShader(t);gl.shaderSource(a,s);gl.compileShader(a);if(!gl.getShaderParameter(a,gl.COMPILE_STATUS))throw new Error(gl.getShaderInfoLog(a));return a}
const pg=gl.createProgram();gl.attachShader(pg,shader(gl.VERTEX_SHADER,`
attribute vec3 pos;attribute vec3 normal;uniform vec3 translation;uniform vec4 rotation;
uniform vec3 center;uniform vec2 angles;uniform vec2 viewport;uniform float scale;
uniform vec3 color;varying vec3 lit;
vec3 rotate(vec3 p){return p+2.0*cross(rotation.xyz,cross(rotation.xyz,p)+rotation.w*p);}
void main(){vec3 p=rotate(pos)+translation-center;vec3 n=rotate(normal);
float cy=cos(angles.x),sy=sin(angles.x),cp=cos(angles.y),sp=sin(angles.y);
float r=cy*p.x+sy*p.y;float u=-sy*p.x+cy*p.y;float v=cp*p.z-sp*r;float depth=cp*r+sp*p.z;
gl_Position=vec4(u*scale*2.0/viewport.x,v*scale*2.0/viewport.y,-depth/2.0,1.0);
float l=.52+.48*max(0.0,dot(n,normalize(vec3(.3,-.4,1.0))));lit=min(color*l+vec3(.04),vec3(1.0));}`));
gl.attachShader(pg,shader(gl.FRAGMENT_SHADER,`precision mediump float;varying vec3 lit;void main(){gl_FragColor=vec4(lit,1.0);}`));gl.linkProgram(pg);if(!gl.getProgramParameter(pg,gl.LINK_STATUS))throw new Error(gl.getProgramInfoLog(pg));gl.useProgram(pg);gl.enable(gl.DEPTH_TEST);gl.enable(gl.CULL_FACE);gl.clearColor(.95,.97,.98,1);
const U=Object.fromEntries(['translation','rotation','center','angles','viewport','scale','color'].map(n=>[n,gl.getUniformLocation(pg,n)]));
const locPos=gl.getAttribLocation(pg,'pos'),locNormal=gl.getAttribLocation(pg,'normal');gl.enableVertexAttribArray(locPos);gl.enableVertexAttribArray(locNormal);
const cross=(a,b)=>[a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]];
function mesh(b){const v=decode(b.v,Float32Array),f=decode(b.f,Uint32Array),out=new Float32Array(f.length*6);let k=0;
for(let i=0;i<f.length;i+=3){const a=Array.from(v.slice(f[i]*3,f[i]*3+3)),bb=Array.from(v.slice(f[i+1]*3,f[i+1]*3+3)),c=Array.from(v.slice(f[i+2]*3,f[i+2]*3+3)),n=cross(bb.map((x,j)=>x-a[j]),c.map((x,j)=>x-a[j])),len=Math.hypot(...n)||1;for(const point of [a,bb,c]){out.set(point,k);out.set(n.map(x=>x/len),k+3);k+=6}}
const buf=gl.createBuffer();gl.bindBuffer(gl.ARRAY_BUFFER,buf);gl.bufferData(gl.ARRAY_BUFFER,out,gl.STATIC_DRAW);return{...b,buf,count:f.length}}
const bodies=D.bodies.map(mesh),statics=D.statics.map(mesh),poses=decode(D.poses,Float32Array),fingers=decode(D.fingers,Float32Array),nb=bodies.length;
let t=0,playing=false,yaw=-.85,pitch=.53,zoom=1,drag=null,last=performance.now();
const seek=document.getElementById('seek'),play=document.getElementById('play'),speed=document.getElementById('speed');
const jawMode=document.getElementById('jaw');
const jawOpen=D.jaw_open??.085,contactOffset=D.contact_offset??0;
function jawDisplay(fr){
  const o=fr*5,closed=fingers[o];
  const target=Math.max(0,Math.min(jawOpen,fingers[o+1]-(jawMode.value==='contact'?2*contactOffset:0)));
  const shift=closed*(jawOpen-target)/2;
  return {shift,width:jawOpen-2*shift};
}
document.getElementById('title').textContent=D.title+' · 机器人装配回放';
document.getElementById('motion').textContent=D.execution_time_s.toFixed(3)+' s';
document.getElementById('timing').textContent=`回放含 ${D.jaw_display_dwell_s.toFixed(1)} s 夹爪显示停顿；合计 ${D.duration.toFixed(3)} s。`;
document.getElementById('compute').textContent=D.pipeline_wall_s.toFixed(2)+' s（含 S/G/A、IK、搜索和验证）';
for(let i=0;i<D.plan.length;i++){const p=D.plan[i],li=document.createElement('li');li.textContent=D.names[p.part]||p.part;li.id='part'+(i+1);li.onclick=()=>{t=D.events.find(e=>e.part===p.part).t0;playing=false;play.textContent='播放';draw()};document.getElementById('plan').appendChild(li)}
function frameAt(time){let lo=0,hi=D.timestamps.length-1;while(lo<hi){const m=Math.ceil((lo+hi)/2);if(D.timestamps[m]<=time)lo=m;else hi=m-1}return lo}
function body(m,pos,q){gl.bindBuffer(gl.ARRAY_BUFFER,m.buf);gl.vertexAttribPointer(locPos,3,gl.FLOAT,false,24,0);gl.vertexAttribPointer(locNormal,3,gl.FLOAT,false,24,12);gl.uniform3fv(U.translation,pos);gl.uniform4fv(U.rotation,q);gl.uniform3fv(U.color,m.color);gl.drawArrays(gl.TRIANGLES,0,m.count)}
function draw(){const r=cv.getBoundingClientRect(),dpr=Math.min(devicePixelRatio||1,2);if(cv.width!==Math.round(r.width*dpr)||cv.height!==Math.round(r.height*dpr)){cv.width=Math.round(r.width*dpr);cv.height=Math.round(r.height*dpr)}gl.viewport(0,0,cv.width,cv.height);gl.clear(gl.COLOR_BUFFER_BIT|gl.DEPTH_BUFFER_BIT);gl.uniform3f(U.center,.24,0,.12);gl.uniform2f(U.angles,yaw,pitch);gl.uniform2f(U.viewport,r.width,r.height);gl.uniform1f(U.scale,Math.min(r.width/.96,r.height/.80)*zoom);
for(const m of statics){const M=m.pose;body(m,[M[0][3],M[1][3],M[2][3]],[0,0,0,1])}
const fr=frameAt(t),f=fr*5,{shift,width}=jawDisplay(fr);
document.getElementById('jawWidth').textContent=`当前开口 ${(width*1000).toFixed(1)} mm`;
for(let j=0;j<nb;j++){let o=(fr*nb+j)*7,p=Array.from(poses.slice(o,o+3));const finger=D.finger_idx.indexOf(j);if(finger>=0){const sign=finger===0?1:-1;for(let k=0;k<3;k++)p[k]-=sign*shift*fingers[f+2+k]}body(bodies[j],p,poses.slice(o+3,o+7))}
const e=D.events.find(e=>t>=e.t0&&t<e.t1)||D.events[D.events.length-1];document.getElementById('phase').textContent=e.part?`第 ${e.step}/10 步 · ${D.names[e.part]} · ${e.label}`:e.label;
document.getElementById('path').textContent=e.how==='planned'?'本次验证通过的 cuRobo 路径':e.how==='straight'?'本次验证通过的关节直线路径':'抓取、装配关键动作';
document.getElementById('clock').textContent=`${t.toFixed(2)} / ${D.duration.toFixed(2)} s`;seek.value=Math.round(t/D.duration*1000);
for(let i=1;i<=D.plan.length;i++){let li=document.getElementById('part'+i);li.classList.toggle('on',i===e.step);li.classList.toggle('done',i<e.step)}}
play.onclick=()=>{if(t>=D.duration)t=0;playing=!playing;play.textContent=playing?'暂停':'播放'};
jawMode.onchange=draw;
document.getElementById('reset').onclick=()=>{t=0;playing=false;play.textContent='播放';draw()};document.getElementById('end').onclick=()=>{t=D.duration;playing=false;play.textContent='播放';draw()};document.getElementById('camera').onclick=()=>{yaw=-.85;pitch=.53;zoom=1;draw()};seek.oninput=()=>{t=+seek.value/1000*D.duration;draw()};
cv.onpointerdown=e=>{drag=[e.clientX,e.clientY];cv.setPointerCapture(e.pointerId)};cv.onpointermove=e=>{if(!drag)return;yaw-=(e.clientX-drag[0])*.007;pitch=Math.max(.08,Math.min(1.45,pitch+(e.clientY-drag[1])*.006));drag=[e.clientX,e.clientY];draw()};cv.onpointerup=()=>drag=null;cv.onpointercancel=()=>drag=null;cv.onwheel=e=>{e.preventDefault();zoom=Math.max(.45,Math.min(3,zoom*Math.exp(-e.deltaY*.001)));draw()};window.onresize=draw;
function loop(now){const dt=Math.min((now-last)/1000,.15);last=now;if(playing){t=Math.min(D.duration,t+dt*+speed.value);if(t>=D.duration){playing=false;play.textContent='播放'}draw()}requestAnimationFrame(loop)}draw();requestAnimationFrame(loop);
