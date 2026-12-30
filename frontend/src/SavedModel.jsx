import React, { useEffect, useMemo, useRef, useState } from "react";

export const colors = { 1: [255, 174, 67], 2: [45, 212, 191], 4: [255, 82, 126] };
const side = 560;
const initial = { yaw: -.55, tilt: .34, zoom: 1 };

// Extract the outer voxels of the signal or reference mask in physical proportions.
function surface(data, shape, spacing, mask) {
  if (!data) return null;
  const [d,h,w] = shape;
  const stride = w*h;
  const scale = side * .93 / Math.max(w,h,d*spacing);
  let peak = 0;
  for (let i=0; i<data.length; i++) if (data[i]>peak) peak=data[i];
  const cutoff = mask ? 0 : peak * .055;
  const points = [];
  for (let z=0,i=0; z<d; z++) for (let y=0; y<h; y++) for (let x=0; x<w; x++,i++) {
    if (!(data[i]>cutoff)) continue;
    if (x && y && z && x<w-1 && y<h-1 && z<d-1 &&
        data[i-1]>cutoff && data[i+1]>cutoff && data[i-w]>cutoff &&
        data[i+w]>cutoff && data[i-stride]>cutoff && data[i+stride]>cutoff) continue;
    points.push((w/2-x)*scale,(h/2-y)*scale,(z-d/2)*scale*spacing,mask ? data[i] : data[i]/peak);
  }
  return new Float32Array(points);
}

// Orthographic splatting with independent depth buffers so the internal mask
// remains visible through the translucent outer surface, even without WebGL.
function renderLayer(image, points, camera, opacity, mask, spacing) {
  if (!points || !opacity) return;
  const {yaw, tilt, zoom} = camera;
  const cy=Math.cos(yaw), sy=Math.sin(yaw), ct=Math.cos(tilt), st=Math.sin(tilt);
  const depth = new Float32Array(side*side).fill(-Infinity);
  const value = new Float32Array(side*side);
  const radius = Math.ceil(1.65*zoom*Math.max(1,spacing*.72));
  for (let i=0; i<points.length; i+=4) {
    const x=points[i], y=points[i+1], z=points[i+2];
    const front=sy*x+cy*y;
    const u=Math.round(side/2+zoom*(cy*x-sy*y));
    const v=Math.round(side/2+zoom*(st*front-ct*z));
    const dist=ct*front+st*z;
    for (let row=Math.max(0,v-radius); row<=Math.min(side-1,v+radius); row++) {
      const end=row*side+Math.min(side-1,u+radius);
      for (let j=row*side+Math.max(0,u-radius); j<=end; j++) {
        if (dist>depth[j]) { depth[j]=dist; value[j]=points[i+3]; }
      }
    }
  }
  const pixels=image.data;
  for (let i=0; i<depth.length; i++) {
    const z=depth[i];
    if (!Number.isFinite(z)) continue;
    const dx=depth[i+5]-depth[i-5], dy=depth[i+5*side]-depth[i-5*side];
    const light=Number.isFinite(dx+dy) ? Math.max(0,(8+dx*.36+dy*.48)/Math.hypot(10,dx,dy)) : .12;
    const shade=mask ? .62+.5*light : (.28+.68*light+.26*Math.sqrt(value[i]))*(.84+z*.0015);
    const rgb=mask ? colors[value[i]] || [255,115,135] : [161,210,244];
    for(let c=0;c<3;c++) pixels[4*i+c]=pixels[4*i+c]*(1-opacity)+rgb[c]*shade*opacity;
    pixels[4*i+3]=255;
  }
}

export default function SavedModel({volume, labels, shape, spacing}) {
  const canvas=useRef(null);
  const drag=useRef(null);
  const [camera,setCamera]=useState(initial);
  const [opacity,setOpacity]=useState(.85);
  const brain=useMemo(()=>surface(volume,shape,spacing,false),[volume,shape,spacing]);
  const mask=useMemo(()=>surface(labels,shape,spacing,true),[labels,shape,spacing]);
  useEffect(()=>{
    const frame=requestAnimationFrame(()=>{
      const ctx=canvas.current.getContext("2d");
      const image=ctx.createImageData(side,side);
      renderLayer(image,brain,camera,opacity,false,spacing);
      renderLayer(image,mask,camera,.92,true,spacing);
      ctx.putImageData(image,0,0);
    });
    return ()=>cancelAnimationFrame(frame);
  },[brain,mask,camera,opacity,spacing]);
  function rotate(dx,dy) {
    setCamera(c=>({...c,yaw:c.yaw+dx,tilt:Math.max(-1.57,Math.min(1.57,c.tilt+dy))}));
  }
  return <>
    <canvas ref={canvas} className="bp-orbit" tabIndex={0} width={side} height={side}
      aria-label="3D model. Drag or use arrow keys to rotate."
      onPointerDown={e=>{e.currentTarget.setPointerCapture(e.pointerId); drag.current=[e.clientX,e.clientY];}}
      onLostPointerCapture={()=>{drag.current=null;}}
      onPointerMove={e=>{
        if (!drag.current) return;
        rotate((e.clientX-drag.current[0])*.012,(e.clientY-drag.current[1])*.012);
        drag.current=[e.clientX,e.clientY];
      }}
      onKeyDown={e=>{
        const delta={ArrowRight:[.15,0],ArrowLeft:[-.15,0],ArrowUp:[0,-.15],ArrowDown:[0,.15]}[e.key];
        if(delta){e.preventDefault();rotate(...delta);}
      }}/>
    <div className="bp-model-controls">
      <label>Zoom <input type="range" min=".6" max="2.5" step=".05" value={camera.zoom} onChange={e=>setCamera({...camera,zoom:+e.target.value})}/></label>
      <label>Brain opacity <input type="range" min={labels ? 0 : .1} max="1" step=".05" value={opacity} onChange={e=>setOpacity(+e.target.value)}/></label>
      <button className="bp-link" onClick={()=>{setCamera(initial);setOpacity(.85);}}>Reset view</button>
    </div>
    <small>Drag to rotate · Signal surface preview{labels && " · Labels visible through surface"}</small>
  </>;
}
