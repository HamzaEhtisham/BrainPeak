import SavedModel, { colors } from "./SavedModel.jsx";
import React, { useEffect, useMemo, useRef, useState } from "react";

// Keep the files and the catalog pinned to the same published dataset.
const root = "https://raw.githubusercontent.com/HamzaEhtisham/BrainPeak/585d60bb918c611160562db07b3525c251a356b4/data/raw/";

async function loadVolume(path, shape, signal) {
  const response = await fetch(root + path, { signal });
  if (!response.ok) throw new Error("Scan download failed (" + response.status + ")");
  const bytes = await response.arrayBuffer();
  const data = new DataView(bytes).getUint16(0) === 0x1f8b
    ? await new Response(new Blob([bytes]).stream().pipeThrough(new DecompressionStream("gzip"))).arrayBuffer()
    : bytes;
  const header = new DataView(data);
  const type = { 2: Uint8Array, 4: Int16Array, 16: Float32Array, 512: Uint16Array }[header.getUint16(70, true)];
  if (!type || header.getInt32(0, true) !== 348 ||
      shape.some((size, i) => header.getUint16(46 - 2 * i, true) !== size)) {
    throw new Error("Unexpected NIfTI format or volume dimensions.");
  }
  return {
    volume: new type(data, header.getFloat32(108, true), shape.reduce((a,b) => a*b)),
    spacing: header.getFloat32(88,true) / header.getFloat32(80,true),
  };
}

function useVolume(path, shape) {
  const [result,setResult]=useState({});
  const [attempt,setAttempt]=useState(0);
  useEffect(()=>{
    if (!path) return;
    const controller = new AbortController();
    const {signal}=controller;
    loadVolume(path,shape,signal)
      .then(data=>{if (!signal.aborted) setResult({...data,path});})
      .catch(error=>{if (!signal.aborted) setResult({error:error.message,path});});
    return ()=>controller.abort();
  },[path,shape,attempt]);
  return {...(path && result.path===path ? result : {}), retry:()=>{setResult({});setAttempt(n=>n+1);}};
}

function Slices({volume,labels,shape,spacing}) {
  const [plane,setPlane]=useState(0);
  const [indices,setIndices]=useState(()=>shape.map(n=>Math.floor(n/2)));
  const [d,h,w]=shape;
  const width=plane===2?h:w, height=plane===0?h:d;
  const slice=indices[plane];
  const canvas=useRef(null);
  useEffect(()=>{
    const ctx=canvas.current.getContext("2d");
    const image=ctx.createImageData(width,height);
    // Published scans share the same axis-aligned NIfTI orientation.
    const start=slice*[w*h,w,1][plane];
    const stepX=plane===2?w:1, stepY=plane===0?w:w*h;
    let peak=0;
    for(let y=0;y<height;y++) for(let x=0;x<width;x++)
      peak=Math.max(peak,volume[start+y*stepY+x*stepX]);
    for(let y=0;y<height;y++) for(let x=0;x<width;x++){
      const i=start+y*stepY+x*stepX;
      const j=4*((height-1-y)*width+(plane===2?x:width-1-x));
      const gray=peak?volume[i]*255/peak:0;
      const tint=labels && colors[labels[i]];
      for(let c=0;c<3;c++) image.data[j+c]=tint ? .37*gray+.63*tint[c] : gray;
      image.data[j+3]=255;
    }
    ctx.putImageData(image,0,0);
  },[volume,labels,width,height,w,h,plane,slice]);
  return <>
    <div className="bp-model-controls">
      {["Axial","Coronal","Sagittal"].map((name,i)=>
        <button key={name} className="bp-link" aria-pressed={plane===i} onClick={()=>setPlane(i)}>{name}</button>)}
    </div>
    <canvas ref={canvas} width={width} height={height} aria-label="Saved scan slice"
      style={{aspectRatio: width/(height*(plane===0?1:spacing))}}/>
    <label>Slice {slice+1} / {shape[plane]}
      <input type="range" min="0" max={shape[plane]-1} value={slice}
        onChange={e=>setIndices(indices.map((n,i)=>i===plane?+e.target.value:n))}/>
    </label>
  </>;
}

export default function PublishedViewer({ record }) {
  const [mode,setMode]=useState("2D Slices");
  const [sequence,setSequence]=useState("flair");
  const [overlay,setOverlay]=useState(true);
  const [region,setRegion]=useState(0);
  const {paths,volume_shape_zyx:shape}=record;
  const scan=useVolume(paths[sequence],shape);
  const mask=useVolume(paths.seg,shape);
  const labels=useMemo(()=>{
    if (!region || !mask.volume) return mask.volume;
    const filtered=new Uint8Array(mask.volume.length);
    for(let i=0;i<filtered.length;i++) if(mask.volume[i]===region) filtered[i]=region;
    return filtered;
  },[mask.volume,region]);
  const View=mode==="3D Model" ? SavedModel : Slices;
  return <section className="viewer-card bp-saved">
    <div className="viewer-toolbar">
      <div className="glassbox-view-tabs" role="tablist" aria-label="Scan view">
        {["2D Slices","3D Model"].map(name=>
          <button key={name} role="tab" aria-selected={mode===name} className={mode===name?"selected":""}
            onClick={()=>setMode(name)}>{name}</button>)}
      </div>
      {paths.seg && <label><input type="checkbox" checked={overlay} onChange={e=>setOverlay(e.target.checked)}/> Tumor overlay</label>}
      <label className="bp-picker">Sequence
        <select value={sequence} onChange={e=>setSequence(e.target.value)}>
          {Object.keys(paths).filter(k=>k!=="seg").map(k=><option key={k} value={k}>{k.toUpperCase()}</option>)}
        </select>
      </label>
    </div>
    {scan.error ? <p role="alert">{scan.error} <button className="bp-link" onClick={scan.retry}>Retry</button></p>
      : scan.volume ? <View volume={scan.volume} labels={overlay?labels:null} shape={shape} spacing={scan.spacing}/>
      : <p role="status">Loading {sequence.toUpperCase()} volume…</p>}
    {overlay && paths.seg && (mask.error ?
      <p role="alert">Labels unavailable. <button className="bp-link" onClick={mask.retry}>Retry labels</button></p>
      : mask.volume ? <div className="bp-model-controls">
        <button className="bp-link" aria-pressed={!region} onClick={()=>setRegion(0)}>All labels</button>
        {Object.entries(colors).map(([id,rgb])=><button key={id} className="bp-link"
          aria-pressed={region===+id} onClick={()=>setRegion(+id)}
          style={{color:"rgb("+rgb.join(",")+")"}}>● Label {id}</button>)}
        {region>0 && !labels.includes(region) && <small>Label {region} is absent in this scan.</small>}
      </div> : <p role="status">Loading reference labels…</p>)}
    <p className="muted">{record.case_id} · {paths.seg?"Saved MRI":"Estimated depth from one image"} · Research preview only</p>
  </section>;
}
