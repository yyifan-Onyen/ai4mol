const rgba=(c,a)=>c+Math.round(255*a).toString(16).padStart(2,"0");
function draw(){
 const box=scene.getBoundingClientRect(),w=box.width,h=box.height;if(!w||!h)return;
 const scale=Math.min(devicePixelRatio||1,2);
 const xp=Math.round(w*scale),yp=Math.round(h*scale);
 if(scene.width!==xp||scene.height!==yp){scene.width=xp;scene.height=yp}
 ctx.setTransform(scale,0,0,scale,0,0);ctx.clearRect(0,0,w,h);
 const cloud=[ref,/*PAIR*/];
 const a=Math.cos(yaw),b=Math.sin(yaw),c=Math.cos(pitch),s=Math.sin(pitch);
 const rot=([p,q,r])=>{
  const x=p-center[0],y=q-center[1],z=r-center[2],u=z*a-x*b;
  return [x*a+z*b,y*c-u*s,y*s+u*c];
 };
 const rotated=cloud.map(m=>m.xyz.map(rot));
 const radius=Math.max(10,...rotated.flat().map(p=>Math.hypot(...p)));
 const unit=Math.min(w-21,h-36)*zoom/(2*radius);
 const project=([x,y,z])=>[w*.5+x*unit,h*.5-y*unit,z];
 const lines=[],atoms=[],base=get("core").checked;
 const grad=ctx.createRadialGradient(w/2,h/2,0,w/2,h/2,w*.61);grad.addColorStop(0,"#193c50");grad.addColorStop(1,"#0f2231");ctx.fillStyle=grad;ctx.fillRect(0,0,w,h);
 for(let i=0;i<3;i++){
   if(!get(toggles[i]).checked)continue;
   const mol=cloud[i],pts=rotated[i].map(project),core=new Set(mol.core),color=colors[i];
   for(const [p,q] of mol.edges){
     if(base&&(!core.has(p)||!core.has(q)))continue;
     const p0=pts[p],p1=pts[q],z=(p0[2]+p1[2])/2;
     lines.push({z,color,p0,p1,layer:i});
   }
   pts.forEach(([x,y,z],idx)=>{if(!base||core.has(idx))atoms.push({x,y,z,color,layer:i,extra:!core.has(idx)})});
 }
 const stroke=(p,q,color,width)=>{ctx.beginPath();ctx.moveTo(...p);ctx.lineTo(...q);ctx.lineWidth=width;ctx.strokeStyle=color;ctx.stroke()};
 ctx.lineCap="round";
 const order=(a,b)=>a.z-b.z||a.layer-b.layer;
 const width=Math.max(1.7,Math.min(4.4,unit*.24));
 for(const l of lines.sort(order)){
  const depth=.86+.19*l.z/radius,opacity=l.layer?.94:.68;
  stroke(l.p0,l.p1,rgba("#071521",.55),width*depth+1.7);
  stroke(l.p0,l.p1,rgba(l.color,opacity),width*depth);
 }
 for(const p of atoms.sort(order)){
   const r=width*(.88+.22*p.z/radius);
   ctx.beginPath();ctx.arc(p.x,p.y,r,0,Math.PI*2);ctx.fillStyle=rgba(p.color,p.layer?.92:.75);ctx.fill();
   if(p.extra){ctx.beginPath();ctx.arc(p.x,p.y,r+2.3,0,Math.PI*2);ctx.lineWidth=1;ctx.strokeStyle=p.color;ctx.stroke()}
 }
 ctx.font="12px system-ui";ctx.fillStyle="#d7e4ee";ctx.textAlign="left";
 const length=unit>27?2:5;
 stroke([17,h-19],[17+unit*length,h-19],"#c9d9e8",1.5);
 ctx.fillText(length+" Å",17,h-27);ctx.textAlign="right";ctx.fillText(cid+"   /   "+Math.round(zoom*100)+"%",w-16,h-16);
}
function setZoom(k){zoom=Math.min(2.8,Math.max(.6,zoom*k));draw()}
function turn(dx,dy){yaw+=dx;pitch+=dy;draw()}
scene.onpointerdown=e=>{if(!e.isPrimary)return;drag=[e.clientX,e.clientY];scene.setPointerCapture(e.pointerId)};
scene.onpointermove=e=>{if(!drag||!e.isPrimary)return;turn((e.clientX-drag[0])*.012,(e.clientY-drag[1])*.012);drag=[e.clientX,e.clientY]};
scene.onpointerup=scene.onpointercancel=scene.onlostpointercapture=()=>{drag=null};
scene.onkeydown=e=>{
 const step={ArrowRight:[.2,0],ArrowLeft:[-.2,0],ArrowUp:[0,-.2],ArrowDown:[0,.2]}[e.key];
 if(step){e.preventDefault();turn(...step)}else if(["+","=","-"].includes(e.key)){e.preventDefault();setZoom(e.key==="-"?.83:1.2)}
};
for(const t of toggles)get(t).onchange=()=>{if(!toggles.some(k=>get(k).checked))get(t).checked=true;draw()};
get("core").onchange=draw;get("in").onclick=()=>setZoom(1.2);get("out").onclick=()=>setZoom(1/1.2);
get("reset").onclick=()=>{zoom=1;yaw=0;pitch=0;draw()};
