// Embedded into viewer.html at export time; no external library or network request.
const MODELS=__DATA__,cv=document.getElementById('cv'),step=document.getElementById('step');
const gl=cv.getContext('webgl',{antialias:true,alpha:false});
if(!gl)throw new Error('This preview needs a browser with WebGL enabled.');
function shader(type,source){const s=gl.createShader(type);gl.shaderSource(s,source);gl.compileShader(s);if(!gl.getShaderParameter(s,gl.COMPILE_STATUS))throw new Error(gl.getShaderInfoLog(s));return s}
const program=gl.createProgram();
gl.attachShader(program,shader(gl.VERTEX_SHADER,`
attribute vec3 pos; attribute vec3 normal; attribute vec3 color; attribute vec2 meta;
uniform vec2 viewport; uniform vec2 angles; uniform float scale; uniform float centerZ;
uniform float exploded; uniform float selected; varying vec3 litColor;
void main(){
 vec3 p=pos; if(meta.x>=0.0)p.z+=exploded*(22.0+26.0*meta.x);
 float cy=cos(angles.x),sy=sin(angles.x),cp=cos(angles.y),sp=sin(angles.y);
 float t=cy*p.x+sy*p.y;float u=-sy*p.x+cy*p.y;
 float v=cp*(p.z-centerZ)-sp*t;float d=cp*t+sp*(p.z-centerZ);
 gl_Position=vec4(2.0*u*scale/viewport.x,2.0*v*scale/viewport.y-.02,-d/1000.0,1.0);
 float shade=.56+.44*max(0.0,dot(normal,normalize(vec3(.25,-.45,1.0))));
 if(selected>=0.0&&abs(selected-meta.y)>.1)shade=.40;
 litColor=min(color*shade+vec3(.045),vec3(1.0));
}`));
gl.attachShader(program,shader(gl.FRAGMENT_SHADER,`precision mediump float;varying vec3 litColor;void main(){gl_FragColor=vec4(litColor,1.0);}`));
gl.linkProgram(program);if(!gl.getProgramParameter(program,gl.LINK_STATUS))throw new Error(gl.getProgramInfoLog(program));
gl.useProgram(program);gl.enable(gl.DEPTH_TEST);gl.enable(gl.CULL_FACE);gl.clearColor(247/255,244/255,238/255,1);
const uniforms=Object.fromEntries(['viewport','angles','scale','centerZ','exploded','selected'].map(k=>[k,gl.getUniformLocation(program,k)]));
const buffer=gl.createBuffer();gl.bindBuffer(gl.ARRAY_BUFFER,buffer);
for(const [name,size,offset] of [['pos',3,0],['normal',3,3],['color',3,6],['meta',2,9]]){const a=gl.getAttribLocation(program,name);gl.enableVertexAttribArray(a);gl.vertexAttribPointer(a,size,gl.FLOAT,false,44,offset*4)}
let D=MODELS[0],mode='assembled',yaw=-.9,pitch=.48,zoom=1,selected=-1,drag=null,ranges=[];
const rgb=c=>`rgb(${c.map(v=>Math.round(v*255)).join(',')})`;
const cross=(a,b)=>[a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]];
function load(){
 document.getElementById('title').textContent=D.title;
 document.getElementById('desc').textContent=D.description.slice(0,3).join(' ');
 document.getElementById('info').textContent='点击零件查看它的设计支撑关系。';
 const ul=document.getElementById('parts');ul.innerHTML='';
 const names=Object.fromEntries(D.parts.map(p=>[p.id,p.name]));let vertices=[];ranges=[];
 for(const p of D.parts){
  let li=document.createElement('li');li.innerHTML=`<span class="sw" style="background:${rgb(p.color)}"></span><span>${p.number?String(p.number).padStart(2,'0'):'—'} ${p.name}</span>`;
  li.onclick=()=>{selected=selected===p.number?-1:p.number;document.getElementById('info').textContent=p.name+'：'+(p.id==='base'?'固定参考底座':p.supports.length?'设计承托：'+p.supports.map(s=>names[s]).join('、'):'落入底座定位凹槽');draw()};ul.appendChild(li);
  const first=vertices.length/11;
  for(const f of p.f){const a=p.v[f[0]],b=p.v[f[1]],c=p.v[f[2]],n=cross(b.map((x,i)=>x-a[i]),c.map((x,i)=>x-a[i])),l=Math.hypot(...n);for(const i of f)vertices.push(...p.v[i],...n.map(x=>x/l),...p.color,p.level,p.number)}
  ranges.push({first,count:vertices.length/11-first,rank:D.order.indexOf(p.id),id:p.id});
 }
 gl.bufferData(gl.ARRAY_BUFFER,new Float32Array(vertices),gl.STATIC_DRAW);draw();
}
function draw(){
 const r=cv.getBoundingClientRect(),dpr=Math.min(window.devicePixelRatio||1,2),w=r.width,h=r.height;
 if(cv.width!==Math.round(w*dpr)||cv.height!==Math.round(h*dpr)){cv.width=Math.round(w*dpr);cv.height=Math.round(h*dpr)}
 gl.viewport(0,0,cv.width,cv.height);gl.clear(gl.COLOR_BUFFER_BIT|gl.DEPTH_BUFFER_BIT);
 gl.uniform2f(uniforms.viewport,w,h);gl.uniform2f(uniforms.angles,yaw,pitch);
 gl.uniform1f(uniforms.scale,Math.min(w/335,h/(mode==='exploded'?470:345))*zoom);
 gl.uniform1f(uniforms.centerZ,mode==='exploded'?153:80);gl.uniform1f(uniforms.exploded,mode==='exploded'?1:0);gl.uniform1f(uniforms.selected,selected);
 for(const r of ranges){if(mode==='steps'&&r.id!=='base'&&r.rank>=+step.value)continue;gl.drawArrays(gl.TRIANGLES,r.first,r.count)}
 const p=D.parts.find(p=>p.id===D.order[+step.value-1]);
 document.getElementById('caption').textContent=mode==='steps'?`示意 ${step.value}/10：${p?p.name:'固定底座'}（未做可行性验证）`:mode==='exploded'?'按设计层级展开，检查榫头、槽口与承托关系。':'装配完成态 · 10 个可动件 + 固定底座';
 step.style.display=mode==='steps'?'block':'none';
}
document.getElementById('model').onchange=e=>{D=MODELS[+e.target.value];selected=-1;zoom=1;load()};
document.querySelectorAll('[data-mode]').forEach(b=>b.onclick=()=>{mode=b.dataset.mode;selected=-1;document.querySelectorAll('[data-mode]').forEach(x=>x.classList.toggle('on',x===b));draw()});
document.getElementById('reset').onclick=()=>{yaw=-.9;pitch=.48;zoom=1;selected=-1;draw()};step.oninput=draw;
cv.onpointerdown=e=>{drag=[e.clientX,e.clientY];cv.setPointerCapture(e.pointerId)};
cv.onpointermove=e=>{if(!drag)return;yaw-=(e.clientX-drag[0])*.007;pitch=Math.max(.08,Math.min(1.45,pitch+(e.clientY-drag[1])*.006));drag=[e.clientX,e.clientY];draw()};
cv.onpointerup=()=>drag=null;cv.onpointercancel=()=>drag=null;
cv.onwheel=e=>{e.preventDefault();zoom=Math.max(.45,Math.min(2.5,zoom*Math.exp(-e.deltaY*.001)));draw()};window.onresize=draw;load();
