import React, { useEffect, useRef, useState } from "react";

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
  return new type(data, header.getFloat32(108, true), shape.reduce((a,b) => a*b));
}

export default function PublishedViewer({ record }) {
  const [depth, height, width] = record.volume_shape_zyx;
  const [slice, setSlice] = useState(Math.floor(depth / 2));
  const [sequence, setSequence] = useState("flair");
  const [result, setResult] = useState({});
  const [retry, setRetry] = useState(0);
  const canvas = useRef(null);
  const path = record.paths[sequence];

  useEffect(() => {
    const controller = new AbortController();
    const { signal } = controller;
    setResult({});
    loadVolume(path, record.volume_shape_zyx, signal)
      .then(volume => { if (!signal.aborted) setResult({ volume }); })
      .catch(error => { if (!signal.aborted) setResult({ error: error.message }); });
    return () => controller.abort();
  }, [path, record, retry]);

  useEffect(() => {
    if (!result.volume) return;
    const ctx = canvas.current.getContext("2d");
    const image = ctx.createImageData(width, height);
    const size = width * height;
    const pixels = result.volume.subarray(slice * size, (slice + 1) * size);
    let peak = 0;
    for (const value of pixels) peak = Math.max(peak, value);
    for (let i = 0; i < size; i++) {
      const gray = peak ? pixels[i] * 255 / peak : 0;
      const j = (size - 1 - i) * 4;
      image.data[j] = image.data[j+1] = image.data[j+2] = gray;
      image.data[j+3] = 255;
    }
    ctx.putImageData(image, 0, 0);
  }, [result, slice, height, width]);

  return <section className="viewer-card bp-saved">
    <div className="viewer-toolbar">
      <strong>{record.case_id}</strong>
      <label className="bp-picker">Sequence
        <select value={sequence} onChange={e => setSequence(e.target.value)}>
          {Object.keys(record.paths).map(key => <option key={key} value={key}>{key === "seg" ? "Labels" : key.toUpperCase()}</option>)}
        </select>
      </label>
    </div>
    {result.error ? <p role="alert">{result.error} <button className="bp-link" onClick={() => setRetry(n => n+1)}>Retry</button></p>
      : result.volume ? <canvas ref={canvas} width={width} height={height} aria-label="Saved scan slice"/>
      : <p role="status">Loading {sequence.toUpperCase()} volume…</p>}
    <label>Slice {slice+1} / {depth}
      <input type="range" min={0} max={depth-1} value={slice} onChange={e => setSlice(Number(e.target.value))}/>
    </label>
    <p className="muted">Stored slices · Auto contrast · Research preview only</p>
  </section>;
}
