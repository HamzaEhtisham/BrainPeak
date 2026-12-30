import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";

const DEFAULT_COLOR = "#fb7185";
const MAX_SOFTWARE_TRIANGLES = 24000;

function decodeBase64Array(value, TypedArray) {
  if (!value) return new TypedArray(0);
  const binary = atob(value);
  const bytes = new Uint8Array(binary.length);
  for (let index = 0; index < binary.length; index += 1) bytes[index] = binary.charCodeAt(index);
  if (bytes.byteLength % TypedArray.BYTES_PER_ELEMENT !== 0) throw new Error("Mesh payload has an invalid byte length");
  return new TypedArray(bytes.buffer);
}

function decodeMesh(mesh) {
  if (!mesh) return null;
  return {
    ...mesh,
    positions: decodeBase64Array(mesh.positions_b64, Float32Array),
    normals: decodeBase64Array(mesh.normals_b64, Float32Array),
    indices: decodeBase64Array(mesh.indices_b64, Uint32Array),
  };
}

function regionAlpha(region, layers) {
  const layer = layers[region.label_id];
  return layer?.visible === false ? 0 : (layer?.opacity ?? region.opacity);
}

function composeSlice(slice, layers) {
  if (!slice.url || !slice.bitmap?.width || !slice.regions?.length) return { url: slice.intensityUrl, count: 0 };
  const canvas = document.createElement("canvas");
  canvas.width = slice.bitmap.width;
  canvas.height = slice.bitmap.height;
  const ctx = canvas.getContext("2d");
  ctx.drawImage(slice.bitmap, 0, 0);
  const pixels = ctx.getImageData(0, 0, canvas.width, canvas.height);
  const rgba = pixels.data;
  const alpha = new Map(slice.regions.map((r) => [parseInt(r.color.slice(1), 16), regionAlpha(r, layers)]));
  let count = 0;
  for (let i = 0; i < rgba.length; i += 4) {
    const key = (rgba[i] << 16) | (rgba[i + 1] << 8) | rgba[i + 2];
    rgba[i + 3] = (alpha.get(key) ?? 0) * 255;
    if (rgba[i + 3]) count++;
  }
  ctx.putImageData(pixels, 0, 0);
  ctx.globalCompositeOperation = "destination-over";
  ctx.drawImage(slice.gray, 0, 0);
  return { url: canvas.toDataURL(), count };
}

function decodePayload(payload) {
  try {
    return {
      error: "",
      brain: decodeMesh(payload?.brain_shell),
      predicted: (payload?.viewer_regions ?? []).map((entry) => ({ ...entry, decoded: decodeMesh(entry.mesh) })),
    };
  } catch (error) {
    return { error: error.message, brain: null, predicted: [] };
  }
}

function hexRgb(hex) {
  const normalized = /^#[0-9a-f]{6}$/i.test(hex ?? "") ? hex : DEFAULT_COLOR;
  return [0, 1, 2].map((index) => Number.parseInt(normalized.slice(1 + index * 2, 3 + index * 2), 16) / 255);
}

function compileShader(gl, type, source) {
  const shader = gl.createShader(type);
  if (!shader) throw new Error("WebGL shader allocation failed");
  gl.shaderSource(shader, source);
  gl.compileShader(shader);
  if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) {
    const message = gl.getShaderInfoLog(shader) || "Shader compilation failed";
    gl.deleteShader(shader);
    throw new Error(message);
  }
  return shader;
}

function createProgram(gl, isWebGL2) {
  const vertexSource = isWebGL2 ? `#version 300 es
    in vec3 a_position;
    in vec3 a_normal;
    in vec2 a_texcoord;
    uniform mat4 u_model_view;
    uniform mat4 u_projection;
    out vec3 v_position_eye;
    out vec3 v_normal_eye;
    out vec2 v_texcoord;
    void main() {
      vec4 eye = u_model_view * vec4(a_position, 1.0);
      v_position_eye = eye.xyz;
      v_normal_eye = normalize(mat3(u_model_view) * a_normal);
      v_texcoord = a_texcoord;
      gl_Position = u_projection * eye;
    }
  ` : `
    attribute vec3 a_position;
    attribute vec3 a_normal;
    attribute vec2 a_texcoord;
    uniform mat4 u_model_view;
    uniform mat4 u_projection;
    varying vec3 v_position_eye;
    varying vec3 v_normal_eye;
    varying vec2 v_texcoord;
    void main() {
      vec4 eye = u_model_view * vec4(a_position, 1.0);
      v_position_eye = eye.xyz;
      v_normal_eye = normalize(mat3(u_model_view) * a_normal);
      v_texcoord = a_texcoord;
      gl_Position = u_projection * eye;
    }
  `;
  const textureSample = isWebGL2 ? "texture(u_slice_texture, v_texcoord)" : "texture2D(u_slice_texture, v_texcoord)";
  const fragmentBody = `
    precision mediump float;
    uniform vec3 u_color;
    uniform float u_opacity;
    uniform float u_glass;
    uniform float u_textured;
    uniform sampler2D u_slice_texture;
    vec3 shade_surface(vec3 position_eye, vec3 normal_eye) {
      vec3 n = normalize(normal_eye);
      vec3 view_direction = normalize(-position_eye);
      vec3 key_light = normalize(vec3(-0.42, 0.62, 0.78));
      vec3 fill_light = normalize(vec3(0.72, 0.18, 0.46));
      float diffuse = max(dot(n, key_light), 0.0) * 0.72 + max(dot(n, fill_light), 0.0) * 0.24;
      vec3 half_vector = normalize(key_light + view_direction);
      float specular = pow(max(dot(n, half_vector), 0.0), 34.0) * 0.28;
      float fresnel = pow(1.0 - max(dot(n, view_direction), 0.0), 3.0);
      return u_color * (0.30 + diffuse) + vec3(specular) + vec3(0.22, 0.46, 0.66) * fresnel * u_glass;
    }
  `;
  const fragmentSource = isWebGL2 ? `#version 300 es
    ${fragmentBody}
    in vec3 v_position_eye;
    in vec3 v_normal_eye;
    in vec2 v_texcoord;
    out vec4 out_color;
    void main() {
      if (u_textured > 0.5) {
        vec4 sample_color = ${textureSample};
        out_color = vec4(sample_color.rgb, sample_color.a * u_opacity);
        return;
      }
      vec3 n = normalize(v_normal_eye);
      float fresnel = pow(1.0 - max(dot(n, normalize(-v_position_eye)), 0.0), 3.0);
      float alpha = u_opacity * mix(1.0, 0.48 + fresnel * 0.52, u_glass);
      out_color = vec4(shade_surface(v_position_eye, v_normal_eye), alpha);
    }
  ` : `
    ${fragmentBody}
    varying vec3 v_position_eye;
    varying vec3 v_normal_eye;
    varying vec2 v_texcoord;
    void main() {
      if (u_textured > 0.5) {
        vec4 sample_color = ${textureSample};
        gl_FragColor = vec4(sample_color.rgb, sample_color.a * u_opacity);
        return;
      }
      vec3 n = normalize(v_normal_eye);
      float fresnel = pow(1.0 - max(dot(n, normalize(-v_position_eye)), 0.0), 3.0);
      float alpha = u_opacity * mix(1.0, 0.48 + fresnel * 0.52, u_glass);
      gl_FragColor = vec4(shade_surface(v_position_eye, v_normal_eye), alpha);
    }
  `;
  const vertex = compileShader(gl, gl.VERTEX_SHADER, vertexSource);
  const fragment = compileShader(gl, gl.FRAGMENT_SHADER, fragmentSource);
  const program = gl.createProgram();
  if (!program) throw new Error("WebGL program allocation failed");
  gl.attachShader(program, vertex);
  gl.attachShader(program, fragment);
  gl.linkProgram(program);
  gl.deleteShader(vertex);
  gl.deleteShader(fragment);
  if (!gl.getProgramParameter(program, gl.LINK_STATUS)) {
    const message = gl.getProgramInfoLog(program) || "WebGL program link failed";
    gl.deleteProgram(program);
    throw new Error(message);
  }
  return program;
}

function createGpuMesh(gl, entry, supportsUint32) {
  const mesh = entry.decoded ?? entry;
  if (!mesh || !mesh.positions.length || !mesh.indices.length) return null;
  if (!supportsUint32 && mesh.positions.length / 3 > 65535) throw new Error("This browser lacks 32-bit WebGL indices");
  const positions = gl.createBuffer();
  const normals = gl.createBuffer();
  const indices = gl.createBuffer();
  const edges = gl.createBuffer();
  if (!positions || !normals || !indices || !edges) throw new Error("WebGL buffer allocation failed");
  gl.bindBuffer(gl.ARRAY_BUFFER, positions);
  gl.bufferData(gl.ARRAY_BUFFER, mesh.positions, gl.STATIC_DRAW);
  gl.bindBuffer(gl.ARRAY_BUFFER, normals);
  gl.bufferData(gl.ARRAY_BUFFER, mesh.normals, gl.STATIC_DRAW);
  gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, indices);
  gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, mesh.indices, gl.STATIC_DRAW);
  const edgeIndices = new Uint32Array((mesh.indices.length / 3) * 6);
  for (let index = 0, offset = 0; index < mesh.indices.length; index += 3, offset += 6) {
    const a = mesh.indices[index];
    const b = mesh.indices[index + 1];
    const c = mesh.indices[index + 2];
    edgeIndices.set([a, b, b, c, c, a], offset);
  }
  gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, edges);
  gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, edgeIndices, gl.STATIC_DRAW);
  return { entry, positions, normals, indices, edges, indexCount: mesh.indices.length, edgeCount: edgeIndices.length, mesh };
}

function perspective(fov, aspect, near, far) {
  const f = 1 / Math.tan(fov / 2);
  const out = new Float32Array(16);
  out[0] = f / aspect;
  out[5] = f;
  out[10] = (far + near) / (near - far);
  out[11] = -1;
  out[14] = (2 * far * near) / (near - far);
  return out;
}

function multiply4(a, b) {
  const out = new Float32Array(16);
  for (let column = 0; column < 4; column += 1) {
    for (let row = 0; row < 4; row += 1) {
      out[column * 4 + row] = a[row] * b[column * 4]
        + a[4 + row] * b[column * 4 + 1]
        + a[8 + row] * b[column * 4 + 2]
        + a[12 + row] * b[column * 4 + 3];
    }
  }
  return out;
}

function translate4(x, y, z) {
  const out = new Float32Array([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]);
  out[12] = x;
  out[13] = y;
  out[14] = z;
  return out;
}

function rotateX4(angle) {
  const c = Math.cos(angle);
  const s = Math.sin(angle);
  return new Float32Array([1, 0, 0, 0, 0, c, s, 0, 0, -s, c, 0, 0, 0, 0, 1]);
}

function rotateY4(angle) {
  const c = Math.cos(angle);
  const s = Math.sin(angle);
  return new Float32Array([c, 0, -s, 0, 0, 1, 0, 0, s, 0, c, 0, 0, 0, 0, 1]);
}

function orientPoint(point, camera) {
  const cy = Math.cos(camera.yaw);
  const sy = Math.sin(camera.yaw);
  const cx = Math.cos(camera.pitch);
  const sx = Math.sin(camera.pitch);
  const x = cy * point[0] + sy * point[2];
  const z = -sy * point[0] + cy * point[2];
  return [x, cx * point[1] - sx * z, sx * point[1] + cx * z];
}

function softwareDraw(ctx, canvas, decoded, payload, camera, settings) {
  const width = canvas.width;
  const height = canvas.height;
  ctx.clearRect(0, 0, width, height);
  ctx.fillStyle = "#07101d";
  ctx.fillRect(0, 0, width, height);
  const focal = Math.min(width, height) * 1.05;
  const cameraDistance = camera.distance;
  const projectPoint = (position) => {
    const point = orientPoint(position, camera);
    const depth = cameraDistance - point[2];
    return [width / 2 + ((point[0] + camera.panX) * focal) / depth, height / 2 - ((point[1] + camera.panY) * focal) / depth, depth];
  };
  const groups = [];
  const pushGroup = (entry, alpha, lineOnly = false) => {
    const mesh = entry?.decoded ?? entry;
    if (!mesh?.indices?.length) return;
    const projected = new Array(mesh.positions.length / 3);
    for (let index = 0; index < projected.length; index += 1) {
      projected[index] = projectPoint(mesh.positions.subarray(index * 3, index * 3 + 3));
    }
    const total = mesh.indices.length / 3;
    const stride = Math.max(1, Math.ceil(total / MAX_SOFTWARE_TRIANGLES));
    const triangles = [];
    for (let index = 0; index < mesh.indices.length; index += 3 * stride) {
      const a = mesh.indices[index];
      const b = mesh.indices[index + 1];
      const c = mesh.indices[index + 2];
      const p0 = projected[a];
      const p1 = projected[b];
      const p2 = projected[c];
      if (p0[2] <= 1 || p1[2] <= 1 || p2[2] <= 1) continue;
      triangles.push({ a, b, c, depth: (p0[2] + p1[2] + p2[2]) / 3 });
    }
    triangles.sort((left, right) => right.depth - left.depth);
    groups.push({ mesh, projected, triangles, color: entry.color ?? DEFAULT_COLOR, alpha, lineOnly });
  };

  decoded.predicted.forEach((entry) => {
    const alpha = regionAlpha(entry, settings.layers);
    if (alpha) pushGroup(entry, alpha);
  });
  let brainGroup = null;
  if (settings.showBrain && decoded.brain) {
    pushGroup({ decoded: decoded.brain, color: "#e3edf7" }, settings.brainOpacity);
    brainGroup = groups.pop();
  }

  const drawGroup = (group) => {
    const rgb = hexRgb(group.color).map((value) => Math.round(value * 255));
    for (const triangle of group.triangles) {
      const { a, b, c } = triangle;
      const points = [group.projected[a], group.projected[b], group.projected[c]];
      const normals = group.mesh.normals;
      const normal = [0, 0, 0];
      for (const index of [a, b, c]) {
        const rotated = orientPoint(normals.subarray(index * 3, index * 3 + 3), camera);
        normal[0] += rotated[0] / 3;
        normal[1] += rotated[1] / 3;
        normal[2] += rotated[2] / 3;
      }
      const light = Math.max(0, normal[0] * -0.42 + normal[1] * 0.62 + normal[2] * 0.78);
      const shade = 0.38 + 0.62 * light;
      ctx.beginPath();
      ctx.moveTo(points[0][0], points[0][1]);
      ctx.lineTo(points[1][0], points[1][1]);
      ctx.lineTo(points[2][0], points[2][1]);
      ctx.closePath();
      ctx.globalAlpha = group.alpha * (group.lineOnly ? 0.95 : 1);
      ctx.fillStyle = `rgb(${Math.round(rgb[0] * shade)}, ${Math.round(rgb[1] * shade)}, ${Math.round(rgb[2] * shade)})`;
      ctx.strokeStyle = group.lineOnly ? `rgb(${rgb.join(",")})` : "rgba(2, 9, 18, 0.14)";
      if (group.lineOnly) {
        ctx.lineWidth = Math.max(1, window.devicePixelRatio || 1);
        ctx.stroke();
      } else {
        ctx.fill();
      }
    }
  };
  groups.forEach(drawGroup);
  if (settings.showSlicePlane && payload?.active_slice_z_mm) {
    const info = payload.active_slice_z_mm;
    const axis = info.axis_xyz ?? [0, 0, 1];
    const xAxis = info.x_axis_xyz ?? [1, 0, 0];
    const yAxis = info.y_axis_xyz ?? [0, 1, 0];
    const centerOffset = info.volume_center_offset_xyz ?? [0, 0, 0];
    const delta = (settings.sliceIndex - (info.volume_center_z_voxel ?? 0)) * (info.spacing_z_mm ?? 1);
    const center = centerOffset.map((value, index) => value + axis[index] * delta);
    const corners = [[-1, -1], [1, -1], [1, 1], [-1, 1]].map(([x, y]) => center.map((value, index) => value
      + xAxis[index] * x * (info.x_extent_mm ?? 1) / 2
      + yAxis[index] * y * (info.y_extent_mm ?? 1) / 2));
    const projected = corners.map(projectPoint);
    if (projected.every((point) => point[2] > 1)) {
      ctx.beginPath();
      ctx.moveTo(projected[0][0], projected[0][1]);
      projected.slice(1).forEach((point) => ctx.lineTo(point[0], point[1]));
      ctx.closePath();
      ctx.globalAlpha = 0.18;
      ctx.fillStyle = "#a5f3fc";
      ctx.fill();
      ctx.globalAlpha = 0.72;
      ctx.strokeStyle = "#a5f3fc";
      ctx.stroke();
    }
  }
  if (brainGroup) drawGroup(brainGroup);
  ctx.globalAlpha = 1;
  ctx.fillStyle = "rgba(190, 220, 244, .7)";
  ctx.font = `${Math.max(11, 12 * (window.devicePixelRatio || 1))}px sans-serif`;
  ctx.fillText("Canvas software renderer", 18, height - 18);
}

function downloadFile(filename, blob) {
  const url = URL.createObjectURL(blob);
  const anchor = document.createElement("a");
  anchor.href = url;
  anchor.download = filename;
  anchor.click();
  URL.revokeObjectURL(url);
}

function buildObj(decoded, settings) {
  const groups = [];
  if (settings.showBrain && decoded.brain) groups.push({ name: "brain_shell", mesh: decoded.brain });
  decoded.predicted.forEach((entry) => {
    if (!regionAlpha(entry, settings.layers)) return;
    const name = entry.name.replace(/[^a-z0-9]+/gi, "_");
    groups.push({ name, mesh: entry.decoded });
  });
  const lines = ["# BrainPeak local surface export", "# Coordinates are centered physical millimeters"];
  let vertexOffset = 1;
  for (const group of groups) {
    const mesh = group.mesh;
    if (!mesh?.indices?.length) continue;
    lines.push(`o ${group.name}`);
    for (let index = 0; index < mesh.positions.length; index += 3) lines.push(`v ${mesh.positions[index]} ${mesh.positions[index + 1]} ${mesh.positions[index + 2]}`);
    for (let index = 0; index < mesh.normals.length; index += 3) lines.push(`vn ${mesh.normals[index]} ${mesh.normals[index + 1]} ${mesh.normals[index + 2]}`);
    for (let index = 0; index < mesh.indices.length; index += 3) {
      const a = mesh.indices[index] + vertexOffset;
      const b = mesh.indices[index + 1] + vertexOffset;
      const c = mesh.indices[index + 2] + vertexOffset;
      lines.push(`f ${a}//${a} ${b}//${b} ${c}//${c}`);
    }
    vertexOffset += mesh.positions.length / 3;
  }
  return new Blob([`${lines.join("\n")}\n`], { type: "text/plain" });
}

function orientationPreset(cameraRef, name, viewScale) {
  const camera = cameraRef.current;
  if (name === "Axial (Top)") Object.assign(camera, { yaw: 0, pitch: 0, panX: 0, panY: 0, distance: viewScale * 2.35 });
  else if (name === "Coronal (Front)") Object.assign(camera, { yaw: 0, pitch: Math.PI / 2, panX: 0, panY: 0, distance: viewScale * 2.35 });
  else if (name === "Sagittal (Side)") Object.assign(camera, { yaw: Math.PI / 2, pitch: 0, panX: 0, panY: 0, distance: viewScale * 2.35 });
  else if (name === "Isometric") Object.assign(camera, { yaw: 0.78, pitch: 0.52, panX: 0, panY: 0, distance: viewScale * 2.35 });
  else Object.assign(camera, { yaw: 0.78, pitch: 0.52, panX: 0, panY: 0, distance: viewScale * 2.35 });
}

function formatDetailValue(value, digits = 1) {
  return typeof value === "number" && Number.isFinite(value) ? value.toFixed(digits) : "—";
}


const BASIS_LABELS = {
  measured_mri_mm: "Measured MRI",
  assumed_spacing_2d: "Assumed 2D spacing",
  estimated_depth: "Estimated depth",
};



function TumorBurdenPanel({ burden }) {
  if (!burden) return null;
  if (burden.status !== "ok") {
    return (
      <div className="tumor-detail-subsection tumor-burden">
        <strong>Tumor Burden Level</strong>
        <span>{burden.message ?? "Burden measurement is unavailable."}</span>
      </div>
    );
  }

  const ratio = Number(burden.peak_slice_ratio_pct ?? 0);
  const thresholds = burden.thresholds ?? {};
  const moderate = Number(thresholds.moderate_pct ?? 5);
  const severe = Number(thresholds.severe_pct ?? 15);
  const gaugeMax = Math.max(severe * 1.5, ratio * 1.05, 1);
  const gaugeWidth = Math.min(100, Math.max(0, (ratio / gaugeMax) * 100));
  const volumeRatio = burden.volume_ratio_pct;
  const level = Number(burden.severity_level ?? 0);
  const areaUnit = burden.area_unit ?? "px²";

  return (
    <div className={`tumor-detail-subsection tumor-burden burden-level-${level}`}>
      <div className="burden-heading"><strong>Tumor Core + Enhancing Burden</strong><span className={`burden-tier burden-tier-${level}`}>{burden.severity_label}</span></div>
      <div className="burden-metric-grid">
        <article className="burden-metric-primary"><span>Peak-slice tumor area</span><strong>{formatDetailValue(burden.peak_slice_tumor_area)} {areaUnit}</strong><small>At axial slice {(burden.peak_slice_index ?? 0) + 1}</small></article>
        <article className="burden-metric-primary"><span>Peak-slice area ratio</span><strong>{formatDetailValue(ratio)}%</strong><small>{formatDetailValue(burden.peak_slice_tumor_area)} ÷ {formatDetailValue(burden.peak_slice_head_area)} {areaUnit}</small></article>
        <article><span>Brain area at peak slice</span><strong>{formatDetailValue(burden.peak_slice_head_area)} {areaUnit}</strong><small>Normalization denominator</small></article>
        {typeof volumeRatio === "number" && <article><span>3D volume ratio</span><strong>{formatDetailValue(volumeRatio)}%</strong><small>{Number(burden.tumor_count ?? 0).toLocaleString()} / {Number(burden.head_count ?? 0).toLocaleString()} voxels</small></article>}
      </div>
      <div className="burden-gauge-block">
        <div className="burden-gauge-labels"><span>Peak-slice area ratio</span><strong>{formatDetailValue(ratio)}%</strong></div>
        <div className="burden-gauge" role="meter" aria-label="Peak-slice area ratio" aria-valuemin={0} aria-valuemax={gaugeMax} aria-valuenow={ratio} style={{ "--burden-moderate-stop": `${Math.min(100, (moderate / gaugeMax) * 100)}%`, "--burden-severe-stop": `${Math.min(100, (severe / gaugeMax) * 100)}%` }}>
          <span className={`burden-gauge-fill burden-gauge-fill-${level}`} style={{ width: `${gaugeWidth}%` }} />
        </div>
        <small>Low &lt; {formatDetailValue(moderate)}% · Moderate {formatDetailValue(moderate)}–&lt;{formatDetailValue(severe)}% · High ≥ {formatDetailValue(severe)}%.</small>
      </div>
      <small>{burden.region_definition ?? "Edema is excluded where separate labels are available."}</small>
      <small>Image-derived spatial burden only—not cancer stage, tumor grade, or a clinical diagnosis.</small>
    </div>
  );
}

function TumorDetailsPanel({ state }) {
  if (state.loading) return <section className="viewer-card tumor-details"><div className="viewer-toolbar"><span>Tumor Details</span></div><p className="muted panel-empty">Computing measurements from saved local masks…</p></section>;
  if (state.error) return <section className="viewer-card tumor-details"><div className="viewer-toolbar"><span>Tumor Details</span></div><p className="tumor-details-message" role="status">{state.error}</p></section>;
  const details = state.data;
  if (!details) return null;

  const dimensions = details.dimensions ?? {};
  const location = details.location_and_shape ?? {};

  const burden = details.burden_analysis;
  const composition = details.composition_or_contrast ?? {};
  const volume = dimensions.volume_cm3 ?? {};
  const contrast = composition.intensity_contrast ?? {};
  const isPseudo = details.is_pseudo_3d;
  const pixelsOnly = isPseudo || details.mode === "converted_2d_stack";
  const centroid = location.centroid_mm_lps_xyz;


  return (
    <section className="viewer-card tumor-details">
      <div className="viewer-toolbar"><span>Tumor Details</span><span className="toolbar-tag">{isPseudo ? "Estimated from one 2D image" : "Saved 3D region"}</span></div>
      {!details.region_present ? <p className="tumor-details-message">{isPseudo ? "No bright-region visualization was detected." : "No non-empty saved segmentation region is available."}</p> : <>
        <p className="tumor-region-name">{details.region_name}</p>
        <div className="tumor-detail-grid">
          {pixelsOnly ? <>
            <article><span>Working grid extent</span><strong>{dimensions.width_px} x {dimensions.height_px} px</strong></article>
            <article><span>{isPseudo ? "Simulated slices" : "Stack slices"}</span><strong>{dimensions.slice_span}</strong><small>Physical size unavailable</small></article>
          </> : <>
          {[["Width", dimensions.width_mm, dimensions.measurement_basis?.width], ["Height", dimensions.height_mm, dimensions.measurement_basis?.height], ["Depth", dimensions.depth_mm, dimensions.measurement_basis?.depth]].map(([label, value, basis]) => (
            <article key={label}><span>{label}</span><strong>{formatDetailValue(value)} mm</strong><small>{BASIS_LABELS[basis] ?? "Unavailable basis"}</small></article>
          ))}
          <article><span>Volume</span><strong>{formatDetailValue(volume.value, 3)} cm³</strong><small>{volume.basis === "measured" ? "Measured" : "Estimated"}</small></article>
          </>}
          <article><span>Voxels · slices</span><strong>{Number(dimensions.voxel_count ?? 0).toLocaleString()} · {dimensions.slice_span ?? 0}</strong><small>{formatDetailValue(dimensions.brain_volume_share_pct)}% of brain mask</small></article>
          {!pixelsOnly && <article><span>Shape</span><strong>{location.shape_tag ?? "Unavailable"}</strong><small>Sphericity {formatDetailValue(location.sphericity, 2)} · compactness {formatDetailValue(location.compactness, 2)}</small></article>}
        </div>
        <div className="tumor-detail-subsection">
          <strong>Approximate position</strong>
          <span>{location.side} · {location.front_back} · {location.top_bottom}</span>
          {Array.isArray(centroid) && <small>Centroid LPS (x, y, z): {centroid.map((value) => formatDetailValue(value)).join(", ")} mm</small>}
          <small>{location.image_space_caveat}</small>
          {location.outer_shape && <small>Outer shape: {location.outer_shape}</small>}
        </div>
        {Array.isArray(composition.subregions) && composition.subregions.length > 0 && <div className="tumor-detail-subsection">
          <strong>Region breakdown</strong>
          {composition.subregions.map((item) => <span key={item.label_id}>{item.name}: {formatDetailValue(item.share_pct)}%{item.volume_cm3 != null && ` / ${formatDetailValue(item.volume_cm3, 3)} cm\u00b3`}</span>)}
        </div>}
        {Object.keys(contrast).length > 0 && <div className="tumor-detail-subsection">
          <strong>Intensity contrast</strong>
          {typeof contrast.region_median === "number" ? <span>{composition.contrast_modality}: region {formatDetailValue(contrast.region_median, 2)} · nearby {formatDetailValue(contrast.surrounding_median, 2)} · difference {formatDetailValue(contrast.median_difference, 2)}</span>
            : Object.entries(contrast).map(([modality, values]) => <span key={modality}>{modality.toUpperCase()}: region {formatDetailValue(values.region_median, 2)} · nearby {formatDetailValue(values.surrounding_median, 2)} · difference {formatDetailValue(values.median_difference, 2)}</span>)}
          <small>Normalized intensity units; contrast is descriptive, not diagnostic.</small>
          {typeof composition.silhouette_iou === "number" && <small>2D silhouette match: {formatDetailValue(composition.silhouette_iou * 100)}%</small>}
        </div>}
      </>}
      {!isPseudo && details.region_present && <TumorBurdenPanel burden={burden} />}

    </section>
  );
}

export default function ThreeDViewer({ caseId, caseRecord, children }) {
  const [viewMode, setViewMode] = useState("2d");
  const [detail, setDetail] = useState("medium");
  const [meshState, setMeshState] = useState({ loading: false, payload: null, error: "" });
  const [tumorDetailsState, setTumorDetailsState] = useState({ loading: false, data: null, error: "" });

  const [sliceState, setSliceState] = useState({ index: 0, total: 0, url: "", intensityUrl: "", maskUrl: "", maskAvailable: false, maskPixelCount: 0, maskAreaMm2: 0, maskSource: "none", error: "" });

  const [sliceTextureUrl, setSliceTextureUrl] = useState("");
  const [showBrain, setShowBrain] = useState(true);
  const [brainOpacity, setBrainOpacity] = useState(() => (
    caseRecord?.is_pseudo_3d === true || caseRecord?.source_kind === "pseudo_3d_from_2d" ? 0.38 : 0.35
  ));
  const [layers, setLayers] = useState({});
  const composed = useMemo(() => composeSlice(sliceState, layers), [sliceState, layers]);
  const [selection, setSelection] = useState("auto");
  const [showSlicePlane, setShowSlicePlane] = useState(() => !(
    caseRecord?.is_pseudo_3d === true || caseRecord?.source_kind === "pseudo_3d_from_2d"
  ));
  const [autoRotate, setAutoRotate] = useState(false);

  const [softwareFallback, setSoftwareFallback] = useState(false);
  const [rendererMessage, setRendererMessage] = useState("");
  const glCanvasRef = useRef(null);
  const softwareCanvasRef = useRef(null);
  const viewportRef = useRef(null);
  const cameraRef = useRef({ yaw: 0.78, pitch: 0.52, distance: 250, panX: 0, panY: 0 });
  const settingsRef = useRef({});
  const dragRef = useRef(null);
  const centeredSliceCaseRef = useRef(null);

  const decoded = useMemo(() => decodePayload(meshState.payload), [meshState.payload]);
  const pseudo3d = caseRecord?.is_pseudo_3d === true || caseRecord?.source_kind === "pseudo_3d_from_2d";
  const gridOnly = pseudo3d || caseRecord?.source_kind === "converted_2d_stack";
  const sourceLabel = {
    ground_truth: "Reference mask",
    prediction: selection === "context" ? "T2-assisted prediction" : "Saved prediction",
    preview: "Bright region (estimated depth)",
    none: "No mask available",
  }[sliceState.maskSource];
  const versionMismatch = meshState.payload?.available && sliceState.maskVersion
    && meshState.payload.mask_version !== sliceState.maskVersion;
  const displaySize = meshState.payload?.physical_size_mm_xyz
    ?? meshState.payload?.brain_shell?.bounds_mm?.size_xyz
    ?? [0, 0, 0];
  const brainShellLabel = meshState.payload?.brain_shell_role === "assumed_ellipsoid_envelope"
    ? "Assumed ellipsoid envelope"
    : meshState.payload?.brain_shell_role === "template_guided_reference_envelope"
      ? "Reference brain shape"
      : "Brain shell";
  const viewScale = Math.max(40, ...displaySize.map((value) => Number(value) || 0));

  useEffect(() => {
    centeredSliceCaseRef.current = null;
    setSliceState({ index: 0, total: 0, url: "", intensityUrl: "", maskUrl: "", maskAvailable: false, maskPixelCount: 0, maskAreaMm2: 0, maskSource: "none", error: "" });

    setSliceTextureUrl("");
    setLayers({});
  }, [caseId, selection]);

  useEffect(() => {
    const totalSlices = meshState.payload?.active_slice_z_mm?.total_slices;
    if (!caseId || !pseudo3d || !totalSlices || !showSlicePlane || !composed.url) {
      setSliceTextureUrl("");
      return undefined;
    }
    const controller = new AbortController();
    let objectUrl = "";
    setSliceTextureUrl("");
    const base = `/api/cases/${encodeURIComponent(caseId)}/slice?index=${sliceState.index}`;
    Promise.all([
      fetch(composed.url, { signal: controller.signal }),
      fetch(`${base}&view=brain_mask`, { signal: controller.signal }),
    ])
      .then(async ([intensityResponse, maskResponse]) => {
        if (!intensityResponse.ok || !maskResponse.ok) {
          throw new Error(`Center slice texture requests failed (${intensityResponse.status}/${maskResponse.status})`);
        }
        const [intensityBlob, maskBlob] = await Promise.all([intensityResponse.blob(), maskResponse.blob()]);
        const [intensityBitmap, maskBitmap] = await Promise.all([
          createImageBitmap(intensityBlob),
          createImageBitmap(maskBlob),
        ]);
        try {
          if (intensityBitmap.width !== maskBitmap.width || intensityBitmap.height !== maskBitmap.height) {
            throw new Error("Center slice and brain outline dimensions do not match");
          }
          const textureCanvas = document.createElement("canvas");
          textureCanvas.width = intensityBitmap.width;
          textureCanvas.height = intensityBitmap.height;
          const textureContext = textureCanvas.getContext("2d", { willReadFrequently: true });
          if (!textureContext) throw new Error("Center slice texture could not be prepared");
          textureContext.drawImage(intensityBitmap, 0, 0);
          const colorData = textureContext.getImageData(0, 0, textureCanvas.width, textureCanvas.height);
          const maskCanvas = document.createElement("canvas");
          maskCanvas.width = maskBitmap.width;
          maskCanvas.height = maskBitmap.height;
          const maskContext = maskCanvas.getContext("2d", { willReadFrequently: true });
          if (!maskContext) throw new Error("Brain outline could not be prepared");
          maskContext.drawImage(maskBitmap, 0, 0);
          const maskData = maskContext.getImageData(0, 0, maskCanvas.width, maskCanvas.height).data;
          for (let offset = 0; offset < colorData.data.length; offset += 4) {
            colorData.data[offset + 3] = maskData[offset] > 127 ? 255 : 0;
          }
          textureContext.putImageData(colorData, 0, 0);
          const textureBlob = await new Promise((resolve) => textureCanvas.toBlob(resolve, "image/png"));
          if (!textureBlob) throw new Error("Masked center slice could not be encoded");
          return textureBlob;
        } finally {
          intensityBitmap.close();
          maskBitmap.close();
        }
      })
      .then((blob) => {
        if (controller.signal.aborted) return;
        objectUrl = URL.createObjectURL(blob);
        setSliceTextureUrl(objectUrl);
      })
      .catch((error) => {
        if (error.name !== "AbortError") setSliceTextureUrl("");
      });
    return () => {
      controller.abort();
      if (objectUrl) URL.revokeObjectURL(objectUrl);
    }; 
  }, [caseId, pseudo3d, meshState.payload?.active_slice_z_mm?.total_slices, showSlicePlane, composed.url, sliceState.index]);

  useEffect(() => {
    setBrainOpacity(pseudo3d ? 0.38 : 0.35);
    setShowSlicePlane(!pseudo3d);
  }, [caseId, pseudo3d]);

  useEffect(() => {
    if (!caseId) return undefined;
    const controller = new AbortController();
    const objectUrls = [];
    const bitmaps = [];
    setSliceState((current) => ({ ...current, url: "", intensityUrl: "", maskUrl: "", error: "" }));
    const base = `/api/cases/${encodeURIComponent(caseId)}/slice?index=${sliceState.index}`;
    const loadView = async (view) => {
      const response = await fetch(`${base}&view=${view}&selection=${selection}`, { signal: controller.signal });
      if (!response.ok) {
        const body = await response.json().catch(() => ({}));
        throw new Error(body.detail ?? `Slice request failed (${response.status})`);
      }
      const blob = await response.blob();
      const url = URL.createObjectURL(blob);
      objectUrls.push(url);
      return {
        url,
        total: Number(response.headers.get("X-Total-Slices") ?? 0),
        blob,
        regions: JSON.parse(response.headers.get("X-Viewer-Regions") || "[]"),
        maskAvailable: response.headers.get("X-Mask-Available") === "true",
        maskVersion: response.headers.get("X-Mask-Version"),
        peak: Number(response.headers.get("X-Peak-Slice") ?? -1),
        maskSource: response.headers.get("X-Mask-Source") ?? "none",
        maskPixelCount: Number(response.headers.get("X-Mask-Pixel-Count") ?? 0),
        maskAreaMm2: Number(response.headers.get("X-Mask-Area-Mm2") ?? 0),
      };
    };
    Promise.all([loadView("mask"), loadView("intensity")])
      .then(async ([overlay, intensity]) => {
        if (controller.signal.aborted) return;
        if (!overlay.maskVersion) throw new Error("Refresh the viewer to load the current mask.");
        const initial = overlay.peak >= 0 ? overlay.peak : Math.floor(overlay.total / 2);
        if (
          initial > 0 && sliceState.index === 0
          && overlay.total > 1
          && centeredSliceCaseRef.current !== caseId
        ) {
          centeredSliceCaseRef.current = caseId;
          setSliceState((current) => ({
            ...current,
            index: initial,
            total: overlay.total,
            url: "",
            intensityUrl: "",
            maskUrl: "",
            maskAvailable: false,
            maskPixelCount: 0,
            maskAreaMm2: 0,
            maskSource: "none",
            error: "",
          }));
          return;
        }
        const [bitmap, gray] = await Promise.all([createImageBitmap(overlay.blob), createImageBitmap(intensity.blob)]);
        if (controller.signal.aborted) { bitmap.close(); gray.close(); return; }
        bitmaps.push(bitmap, gray);
        setSliceState((current) => ({
          ...current, bitmap, gray, regions: overlay.regions,
          total: overlay.total,
          url: overlay.url,
          intensityUrl: intensity.url,
          maskUrl: overlay.url,
          maskAvailable: overlay.maskAvailable,
          maskPixelCount: overlay.maskPixelCount,
          maskAreaMm2: overlay.maskAreaMm2,
          maskSource: overlay.maskSource,
          maskVersion: overlay.maskVersion,
          error: "",
        }));
      })
      .catch((error) => {
        if (error.name !== "AbortError") {
          setSliceState((current) => ({ ...current, url: "", intensityUrl: "", maskUrl: "", error: error.message }));
        }
      });
    return () => {
      controller.abort();
      objectUrls.forEach((url) => URL.revokeObjectURL(url));
      bitmaps.forEach((bitmap) => bitmap.close());
    };
  }, [caseId, sliceState.index, selection]);

  useEffect(() => {
    if (viewMode !== "3d" || !caseId) return undefined;
    const controller = new AbortController();
    setMeshState({ loading: true, payload: null, error: "" });
    fetch(`/api/cases/${encodeURIComponent(caseId)}/mesh3d?detail=${detail}&selection=${selection}`, { signal: controller.signal })
      .then(async (response) => {
        const body = await response.json().catch(() => ({}));
        if (!response.ok) throw new Error(body.detail ?? `3D mesh request failed (${response.status})`);
        if (!controller.signal.aborted) setMeshState({ loading: false, payload: body, error: "" });
      })
      .catch((error) => {
        if (error.name !== "AbortError") setMeshState({ loading: false, payload: null, error: error.message });
      });
    return () => controller.abort();
  }, [caseId, detail, viewMode, selection]);

  useEffect(() => {
    if (meshState.payload?.available) {
      orientationPreset(cameraRef, "Reset", viewScale);
      if (pseudo3d) {
        cameraRef.current.pitch = 0.82;
        cameraRef.current.distance = viewScale * 2.15;
      }
    }
  }, [meshState.payload, viewScale, pseudo3d]);

  useEffect(() => {
    if (viewMode !== "3d" || !caseId) {
      setTumorDetailsState({ loading: false, data: null, error: "" });
      return undefined;
    }
    const controller = new AbortController();
    setTumorDetailsState({ loading: true, data: null, error: "" });
    fetch(`/api/cases/${encodeURIComponent(caseId)}/tumor-details?selection=${selection}`, { signal: controller.signal })
      .then(async (response) => {
        const body = await response.json().catch(() => ({}));
        if (!response.ok) throw new Error(body.detail ?? `Tumor details request failed (${response.status})`);
        setTumorDetailsState({ loading: false, data: body, error: "" });
      })
      .catch((error) => {
        if (error.name !== "AbortError") setTumorDetailsState({ loading: false, data: null, error: error.message });
      });
    return () => controller.abort();
  }, [caseId, viewMode, selection]);


  useEffect(() => {
    settingsRef.current = {
      showBrain,
      brainOpacity,
      layers,
      showSlicePlane,
      autoRotate,
      sliceIndex: sliceState.index,
    };
  }, [showBrain, brainOpacity, layers, showSlicePlane, autoRotate, sliceState.index]);

  useEffect(() => {
    const viewport = viewportRef.current;
    if (!viewport) return undefined;
    const canvas = softwareFallback ? softwareCanvasRef.current : glCanvasRef.current;
    if (!canvas) return undefined;
    let animationFrame = 0;
    let observer;
    let lastFrame = performance.now();
    let gl = null;
    let program = null;
    let gpuMeshes = [];
    let planeBuffers = null;
    let planeTexture = null;
    let planeTextureReady = false;
    let planeImage = null;
    let planeSlice = -1;
    let positionLocation;
    let normalLocation;
    let texCoordLocation;
    let modelViewLocation;
    let projectionLocation;
    let colorLocation;
    let opacityLocation;
    let glassLocation;
    let texturedLocation;
    let textureLocation;
    let uintIndexType;
    let contextLost = false;
    let softwareContext = null;

    const resize = () => {
      const ratio = Math.min(window.devicePixelRatio || 1, 2);
      const width = Math.max(1, Math.floor(viewport.clientWidth * ratio));
      const height = Math.max(1, Math.floor(viewport.clientHeight * ratio));
      if (canvas.width !== width || canvas.height !== height) {
        canvas.width = width;
        canvas.height = height;
      }
      if (gl) gl.viewport(0, 0, width, height);
    };

    const setupWebGL = () => {
      gl = canvas.getContext("webgl2", { alpha: false, antialias: true, preserveDrawingBuffer: true })
        || canvas.getContext("webgl", { alpha: false, antialias: true, preserveDrawingBuffer: true });
      if (!gl) return false;
      const isWebGL2 = typeof WebGL2RenderingContext !== "undefined" && gl instanceof WebGL2RenderingContext;
      const extension = isWebGL2 ? true : gl.getExtension("OES_element_index_uint");
      if (!extension) throw new Error("32-bit mesh indices are unavailable in this WebGL context");
      uintIndexType = gl.UNSIGNED_INT;
      program = createProgram(gl, isWebGL2);
      positionLocation = gl.getAttribLocation(program, "a_position");
      normalLocation = gl.getAttribLocation(program, "a_normal");
      texCoordLocation = gl.getAttribLocation(program, "a_texcoord");
      modelViewLocation = gl.getUniformLocation(program, "u_model_view");
      projectionLocation = gl.getUniformLocation(program, "u_projection");
      colorLocation = gl.getUniformLocation(program, "u_color");
      opacityLocation = gl.getUniformLocation(program, "u_opacity");
      glassLocation = gl.getUniformLocation(program, "u_glass");
      texturedLocation = gl.getUniformLocation(program, "u_textured");
      textureLocation = gl.getUniformLocation(program, "u_slice_texture");
      gpuMeshes = [];
      if (decoded.brain) gpuMeshes.push(createGpuMesh(gl, { name: "Brain shell", color: "#e3edf7", decoded: decoded.brain }, true));
      decoded.predicted.forEach((entry) => gpuMeshes.push(createGpuMesh(gl, entry, true)));
      gpuMeshes = gpuMeshes.filter(Boolean);
      planeBuffers = {
        positions: gl.createBuffer(),
        normals: gl.createBuffer(),
        texcoords: gl.createBuffer(),
        indices: gl.createBuffer(),
      };
      if (!planeBuffers.positions || !planeBuffers.normals || !planeBuffers.texcoords || !planeBuffers.indices) throw new Error("Axial plane buffer allocation failed");
      gl.bindBuffer(gl.ARRAY_BUFFER, planeBuffers.texcoords);
      gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([0, 0, 1, 0, 1, 1, 0, 1]), gl.STATIC_DRAW);
      if (pseudo3d && sliceTextureUrl) {
        planeTexture = gl.createTexture();
        if (!planeTexture) throw new Error("Center-slice texture allocation failed");
        planeImage = new Image();
        planeImage.onload = () => {
          if (!gl || !planeTexture) return;
          gl.bindTexture(gl.TEXTURE_2D, planeTexture);
          gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, false);
          gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
          gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
          gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
          gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
          gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, planeImage);
          planeTextureReady = true;
        };
        planeImage.src = sliceTextureUrl;
      }
      gl.enable(gl.DEPTH_TEST);
      gl.depthFunc(gl.LEQUAL);
      gl.enable(gl.BLEND);
      gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
      gl.enable(gl.CULL_FACE);
      gl.cullFace(gl.BACK);
      resize();
      return true;
    };

    const updatePlane = (settings) => {
      if (!gl || !planeBuffers || !meshState.payload) return;
      const info = meshState.payload.active_slice_z_mm;
      const activeSliceIndex = settings.sliceIndex;
      if (planeSlice === activeSliceIndex) return;
      planeSlice = activeSliceIndex;
      const axis = info?.axis_xyz ?? [0, 0, 1];
      const xAxis = info?.x_axis_xyz ?? [1, 0, 0];
      const yAxis = info?.y_axis_xyz ?? [0, 1, 0];
      const centerOffset = info?.volume_center_offset_xyz ?? [0, 0, 0];
      const sliceDelta = (activeSliceIndex - (info?.volume_center_z_voxel ?? 0)) * (info?.spacing_z_mm ?? 1);
      const center = centerOffset.map((value, index) => value + axis[index] * sliceDelta);
      const halfX = (info?.x_extent_mm ?? 1) / 2;
      const halfY = (info?.y_extent_mm ?? 1) / 2;
      const corners = [
        [0, 0], [1, 0], [1, 1], [0, 1],
      ].map(([x, y]) => center.map((value, index) => value
        + xAxis[index] * (x ? halfX : -halfX)
        + yAxis[index] * (y ? halfY : -halfY)));
      const positions = new Float32Array(corners.flat());
      const normals = new Float32Array(12);
      for (let index = 0; index < 4; index += 1) normals.set(axis, index * 3);
      gl.bindBuffer(gl.ARRAY_BUFFER, planeBuffers.positions);
      gl.bufferData(gl.ARRAY_BUFFER, positions, gl.DYNAMIC_DRAW);
      gl.bindBuffer(gl.ARRAY_BUFFER, planeBuffers.normals);
      gl.bufferData(gl.ARRAY_BUFFER, normals, gl.DYNAMIC_DRAW);
      gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, planeBuffers.indices);
      gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, new Uint16Array([0, 1, 2, 0, 2, 3]), gl.STATIC_DRAW);
    };

    const setMeshUniforms = (matrix, projection, color, opacity, glass, textured = false) => {
      gl.uniformMatrix4fv(modelViewLocation, false, matrix);
      gl.uniformMatrix4fv(projectionLocation, false, projection);
      gl.uniform3fv(colorLocation, hexRgb(color));
      gl.uniform1f(opacityLocation, opacity);
      gl.uniform1f(glassLocation, glass);
      gl.uniform1f(texturedLocation, textured ? 1 : 0);
    };

    const drawGpuMesh = (item, matrix, projection, color, opacity, glass, wireframe = false) => {
      setMeshUniforms(matrix, projection, color, opacity, glass);
      gl.bindBuffer(gl.ARRAY_BUFFER, item.positions);
      gl.enableVertexAttribArray(positionLocation);
      gl.vertexAttribPointer(positionLocation, 3, gl.FLOAT, false, 0, 0);
      gl.bindBuffer(gl.ARRAY_BUFFER, item.normals);
      gl.enableVertexAttribArray(normalLocation);
      gl.vertexAttribPointer(normalLocation, 3, gl.FLOAT, false, 0, 0);
      gl.disableVertexAttribArray(texCoordLocation);
      gl.vertexAttrib2f(texCoordLocation, 0, 0);
      gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, wireframe ? item.edges : item.indices);
      gl.drawElements(wireframe ? gl.LINES : gl.TRIANGLES, wireframe ? item.edgeCount : item.indexCount, uintIndexType, 0);
    };

    const drawSlicePlane = (settings, modelView, projection, textured) => {
      updatePlane(settings);
      setMeshUniforms(modelView, projection, "#a5f3fc", textured ? 0.78 : 0.16, 0, textured);
      if (textured && planeTexture) {
        gl.activeTexture(gl.TEXTURE0);
        gl.bindTexture(gl.TEXTURE_2D, planeTexture);
        gl.uniform1i(textureLocation, 0);
      }
      gl.disable(gl.CULL_FACE);
      gl.bindBuffer(gl.ARRAY_BUFFER, planeBuffers.positions);
      gl.enableVertexAttribArray(positionLocation);
      gl.vertexAttribPointer(positionLocation, 3, gl.FLOAT, false, 0, 0);
      gl.bindBuffer(gl.ARRAY_BUFFER, planeBuffers.normals);
      gl.enableVertexAttribArray(normalLocation);
      gl.vertexAttribPointer(normalLocation, 3, gl.FLOAT, false, 0, 0);
      gl.bindBuffer(gl.ARRAY_BUFFER, planeBuffers.texcoords);
      gl.enableVertexAttribArray(texCoordLocation);
      gl.vertexAttribPointer(texCoordLocation, 2, gl.FLOAT, false, 0, 0);
      gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, planeBuffers.indices);
      gl.drawElements(gl.TRIANGLES, 6, gl.UNSIGNED_SHORT, 0);
      gl.enable(gl.CULL_FACE);
    };

    const renderGL = (delta) => {
      if (!gl || !program || contextLost) return;
      const settings = settingsRef.current;
      if (settings.autoRotate) cameraRef.current.yaw += delta * 0.00025;
      resize();
      gl.clearColor(0.018, 0.035, 0.065, 1);
      gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
      gl.useProgram(program);
      const camera = cameraRef.current;
      const model = multiply4(rotateX4(camera.pitch), rotateY4(camera.yaw));
      const modelView = multiply4(translate4(camera.panX, camera.panY, -camera.distance), model);
      const projection = perspective(Math.PI / 4.3, canvas.width / Math.max(1, canvas.height), 0.1, camera.distance * 8 + viewScale * 3);
      const predictionMeshes = gpuMeshes.filter((item) => decoded.predicted.includes(item.entry));
      const pseudoTextureMode = meshState.payload?.source_kind === "pseudo_3d_from_2d"
        && meshState.payload?.is_pseudo_3d === true
        && meshState.payload?.single_channel_replicated === true
        && meshState.payload?.exclude_from_clinical_benchmarks === true;
      const shell = gpuMeshes.find((item) => item.entry.name === "Brain shell");
      const drawRegions = () => {
        for (const item of predictionMeshes) {
          const alpha = regionAlpha(item.entry, settings.layers);
          if (!alpha) continue;
          gl.depthMask(alpha >= 0.99);
          drawGpuMesh(item, modelView, projection, item.entry.color, alpha, 0);
        }
      };
      if (pseudoTextureMode) {
        gl.depthMask(false);
        if (settings.showSlicePlane) {
          drawSlicePlane(settings, modelView, projection, planeTextureReady);
        }
        if (settings.showBrain && decoded.brain && shell) {
          drawGpuMesh(shell, modelView, projection, "#e3edf7", settings.brainOpacity, 1);
        }
        drawRegions();
      } else {
        gl.depthMask(true);
        drawRegions();
        gl.depthMask(false);
        if (settings.showSlicePlane) drawSlicePlane(settings, modelView, projection, false);
        if (settings.showBrain && decoded.brain && shell) {
          drawGpuMesh(shell, modelView, projection, "#e3edf7", settings.brainOpacity, 1);
        }
      }
      gl.depthMask(true);
    };

    const renderSoftware = (delta) => {
      softwareContext = softwareContext ?? canvas.getContext("2d");
      if (!softwareContext) return;
      const settings = settingsRef.current;
      if (settings.autoRotate) cameraRef.current.yaw += delta * 0.00025;
      resize();
      softwareDraw(softwareContext, canvas, decoded, meshState.payload, cameraRef.current, settings);
    };

    const frame = (timestamp) => {
      const delta = Math.min(50, timestamp - lastFrame);
      lastFrame = timestamp;
      if (softwareFallback) renderSoftware(delta);
      else renderGL(delta);
      animationFrame = requestAnimationFrame(frame);
    };

    const handleContextLost = (event) => {
      event.preventDefault();
      contextLost = true;
      setRendererMessage("WebGL context was lost; using the CPU Canvas renderer.");
      setSoftwareFallback(true);
    };
    const handleContextRestored = () => {
      contextLost = false;
      setRendererMessage("");
      setSoftwareFallback(false);
    };

    if (decoded.error) {
      setRendererMessage(decoded.error);
      setSoftwareFallback(true);
    } else if (!softwareFallback) {
      try {
        const initialized = setupWebGL();
        if (!initialized) {
          setRendererMessage("WebGL is unavailable; using the CPU Canvas renderer.");
          setSoftwareFallback(true);
        } else {
          setRendererMessage("");
          canvas.addEventListener("webglcontextlost", handleContextLost, false);
          canvas.addEventListener("webglcontextrestored", handleContextRestored, false);
        }
      } catch (error) {
        setRendererMessage(`${error.message}; using the CPU Canvas renderer.`);
        setSoftwareFallback(true);
      }
    }
    observer = new ResizeObserver(resize);
    observer.observe(viewport);
    resize();
    animationFrame = requestAnimationFrame(frame);

    return () => {
      cancelAnimationFrame(animationFrame);
      observer?.disconnect();
      canvas.removeEventListener("webglcontextlost", handleContextLost);
      canvas.removeEventListener("webglcontextrestored", handleContextRestored);
      if (planeImage) {
        planeImage.onload = null;
        planeImage.src = "";
      }
      if (gl) {
        gpuMeshes.forEach((item) => {
          gl.deleteBuffer(item.positions);
          gl.deleteBuffer(item.normals);
          gl.deleteBuffer(item.indices);
          gl.deleteBuffer(item.edges);
        });
        if (planeBuffers) Object.values(planeBuffers).forEach((buffer) => gl.deleteBuffer(buffer));
        if (planeTexture) gl.deleteTexture(planeTexture);
        if (program) gl.deleteProgram(program);
      }
    };
  }, [viewMode, meshState.payload, decoded, softwareFallback, viewScale, pseudo3d, sliceTextureUrl]);

  const resizeCamera = (name) => {
    orientationPreset(cameraRef, name, viewScale);
    if (pseudo3d && (name === "Isometric" || name === "Reset")) {
      cameraRef.current.pitch = 0.82;
      cameraRef.current.distance = viewScale * 2.15;
    }
  };
  const handlePointerDown = (event) => {
    if (viewMode !== "3d") return;
    event.preventDefault();
    const pan = event.button === 2 || event.shiftKey;
    dragRef.current = { x: event.clientX, y: event.clientY, pan };
    event.currentTarget.setPointerCapture?.(event.pointerId);
  };
  const handlePointerMove = (event) => {
    if (!dragRef.current) return;
    const deltaX = event.clientX - dragRef.current.x;
    const deltaY = event.clientY - dragRef.current.y;
    dragRef.current.x = event.clientX;
    dragRef.current.y = event.clientY;
    const camera = cameraRef.current;
    if (dragRef.current.pan) {
      const scale = camera.distance / Math.max(1, viewportRef.current?.clientHeight ?? 1);
      camera.panX += deltaX * scale;
      camera.panY -= deltaY * scale;
    } else {
      camera.yaw += deltaX * 0.009;
      camera.pitch = Math.max(-Math.PI * 0.49, Math.min(Math.PI * 0.49, camera.pitch + deltaY * 0.009));
    }
  };
  const stopDrag = () => { dragRef.current = null; };
  const handleWheel = (event) => {
    if (viewMode !== "3d") return;
    event.preventDefault();
    cameraRef.current.distance = Math.max(viewScale * 0.65, Math.min(viewScale * 12, cameraRef.current.distance * (event.deltaY > 0 ? 1.08 : 0.92)));
  };
  const downloadSnapshot = () => {
    const canvas = softwareFallback ? softwareCanvasRef.current : glCanvasRef.current;
    try {
      canvas?.toBlob((blob) => { if (blob) downloadFile(`${caseId || "case"}-3d-view.png`, blob); }, "image/png");
    } catch (error) {
      setRendererMessage(`PNG snapshot failed: ${error.message}`);
    }
  };
  const exportObj = () => downloadFile(`${caseId || "case"}-surfaces.obj`, buildObj(decoded, settingsRef.current));
  const totalTriangles = [meshState.payload?.brain_shell, ...(meshState.payload?.viewer_regions ?? []).map((entry) => entry.mesh)]
    .reduce((total, mesh) => total + (mesh?.triangle_count ?? 0), 0);
  const formatSize = (values) => Array.isArray(values) && values.length === 3
    ? values.map((value) => Number(value).toFixed(1)).join(" × ")
    : "—";
  const scrollToPreprocessing = () => {
    setViewMode("2d");
    window.setTimeout(() => document.getElementById("case-preprocessing")?.scrollIntoView({ behavior: "smooth", block: "start" }), 50);
  };

  return (
    <div className="glassbox-viewer">
      <div className="glassbox-view-tabs" role="tablist" aria-label="Scan view">
        <button type="button" role="tab" aria-selected={viewMode === "2d"} className={viewMode === "2d" ? "selected" : ""} onClick={() => setViewMode("2d")}>2D Slices</button>
        <button type="button" role="tab" aria-selected={viewMode === "3d"} className={viewMode === "3d" ? "selected" : ""} onClick={() => setViewMode("3d")}>3D Model</button>
      </div>
      <div className="viewer-toolbar">
        <span>{sourceLabel}</span>
        {!pseudo3d && <label>Mask for all views <select value={selection} onChange={(event) => setSelection(event.target.value)}>
          <option value="auto">Auto (reference first)</option>
          <option value="reference">Reference only</option>
          <option value="saved">Saved prediction only</option>
          {caseRecord?.has_context_mask && <option value="context">T2-assisted prediction</option>}
        </select></label>}
      </div>
      {sliceState.url && sliceState.maskSource === "prediction" && !sliceState.regions?.length &&
        <p className="three-d-inline-message" role="status">This prediction returned an empty mask. It cannot establish that a tumor is absent. Compare with the reference mask if available.</p>}
      {!!sliceState.regions?.length && <section className="region-legend" aria-label="Region colors and opacity">
        {sliceState.regions.map((region) => {
          const id = region.label_id;
          const layer = layers[id] ?? {};
          const opacity = layer.opacity ?? region.opacity;
          const update = (patch) => setLayers((prev) => ({ ...prev, [id]: { ...prev[id], ...patch } }));
          return <div key={id} style={{ "--region": region.color }}>
            <label><input type="checkbox" checked={layer.visible !== false} onChange={(e) => update({ visible: e.target.checked })} />
              <i />{region.name}</label>
            <small>{region.slice_pixels} px on slice
              {region.volume_cm3 != null && ` / ${region.volume_cm3.toFixed(2)} cm³ / ${region.share_pct.toFixed(1)}% of mask`}
            </small>
            <label><input type="range" aria-label={region.name + " opacity"} min="0" max="1" step="0.01"
              value={opacity} disabled={layer.visible === false} onChange={(e) => update({ opacity: Number(e.target.value) })} />
              <output>{Math.round(opacity * 100)}%</output></label>
          </div>;
        })}
      </section>}
      {viewMode === "2d" ? (
        <div className="glassbox-two-d-view">
          <section className="viewer-card axial-slice-card">
            <div className="viewer-toolbar"><span>{pseudo3d ? "Illustrative bright region / estimated depth" : "Axial slice / selected regions"}</span><span className="toolbar-tag">{sliceState.total ? `${sliceState.index + 1} / ${sliceState.total}` : "Preprocessing required"}</span></div>
            {composed.url ? <img className="axial-slice-image" src={composed.url} alt={`Axial MRI slice ${sliceState.index + 1}`} /> : <div className="slice-empty-state">{caseId ? sliceState.error || "Preparing local slice preview…" : "Select a case to inspect its preprocessed axial slices."}{sliceState.error && <button className="bp-link" onClick={scrollToPreprocessing}>Open preprocessing</button>}</div>}
            <div className="slice-controls"><label>Slice index <input type="range" min="0" max={Math.max(0, sliceState.total - 1)} value={Math.min(sliceState.index, Math.max(0, sliceState.total - 1))} onChange={(event) => setSliceState((current) => ({ ...current, index: Number(event.target.value) }))} disabled={!sliceState.total} /></label><span>{sliceState.total ? `Z index ${sliceState.index}${gridOnly ? " / assumed spacing" : ""}` : "No slice metadata"}</span><span>{sliceState.maskAvailable ? `Visible area: ${composed.count} pixels` : sliceState.maskSource === "none" ? "No mask available" : "No highlight on this slice"}</span></div>
          </section>
          {children}
        </div>
      ) : (
        <div className="three-d-workspace">
          {pseudo3d && <section className="three-d-provenance" role="note"><strong>Estimated 3D shape from 1 image — assumed depth, not real MRI anatomy.</strong></section>}
          {!caseId ? <section className="viewer-card three-d-empty"><strong>Select a case first.</strong><span>Choose a case from the library.</span></section>
            : meshState.loading ? <section className="viewer-card three-d-empty"><strong>Building local surface meshes…</strong><span>CPU surface meshing at {detail} detail; no downloads or GPU inference.</span></section>
              : versionMismatch ? <section className="viewer-card three-d-empty">The mask changed. Refresh to reload both views.</section>
              : meshState.error ? <section className="viewer-card three-d-empty"><strong>3D view unavailable</strong><span>{meshState.error}</span><button type="button" onClick={scrollToPreprocessing}>Open Case preprocessing</button></section>
                : meshState.payload?.available === false ? <section className="viewer-card three-d-empty"><strong>Preprocessing required</strong><span>{meshState.payload.message}</span><button type="button" onClick={scrollToPreprocessing}>Open Case preprocessing</button></section>
                  : decoded.error ? <section className="viewer-card three-d-empty"><strong>Mesh payload could not be decoded</strong><span>{decoded.error}</span></section>
                    : <>
                      {meshState.payload?.message && <p className="three-d-inline-message" role="status">{meshState.payload.message}</p>}
                      <div className="three-d-metadata-strip">
                        {gridOnly ? <span><b>Working grid (Z/Y/X)</b>{meshState.payload?.volume_shape_zyx?.join(" x ")}</span>
                          : <span><b>Physical extent</b>{formatSize(meshState.payload?.physical_size_mm_xyz)} mm</span>}
                        <span><b>Triangles</b>{totalTriangles.toLocaleString()}</span>
                        <span><b>Mesher</b>{meshState.payload?.meshing_method ?? "—"}</span>
                        <span><b>Mask</b>{sourceLabel}</span>
                        <span><b>CPU mesh time</b>{Number(meshState.payload?.runtime_ms ?? 0).toFixed(1)} ms</span>
                      </div>
                      <div className="three-d-control-bar">
                        {["Isometric", "Axial (Top)", "Coronal (Front)", "Sagittal (Side)", "Reset"].map((name) => <button type="button" key={name} onClick={() => resizeCamera(name)}>{name}</button>)}
                        <label className="three-d-check"><input type="checkbox" checked={autoRotate} onChange={(event) => setAutoRotate(event.target.checked)} />Auto-Rotate</label>
                      </div>
                      <div className="three-d-layout">
                        <div className="three-d-view-column">
                          <div ref={viewportRef} className="three-d-viewport" onPointerDown={handlePointerDown} onPointerMove={handlePointerMove} onPointerUp={stopDrag} onPointerCancel={stopDrag} onWheel={handleWheel} onContextMenu={(event) => event.preventDefault()}>
                            <canvas ref={glCanvasRef} className="three-d-canvas" style={{ display: softwareFallback ? "none" : "block" }} aria-label="Interactive rotatable 3D brain and tumor surface" />
                            <canvas ref={softwareCanvasRef} className="three-d-canvas" style={{ display: softwareFallback ? "block" : "none" }} aria-label="CPU Canvas 3D surface fallback" />
                            <div className="orientation-gizmo" aria-label="Model coordinate axes"><span className="axis-x">X</span><span className="axis-y">Y</span><span className="axis-z">Z</span><i /></div>
                            <div className="three-d-renderer-tag">{softwareFallback ? "Canvas CPU fallback" : "WebGL · local"}</div>
                          </div>
                          <div className="three-d-help">Drag to orbit · Shift/right-drag to pan · Scroll to zoom · Touch drag supported</div>
                          {rendererMessage && <p className="three-d-renderer-message" role="status">{rendererMessage}</p>}
                        </div>
                        <details className="three-d-controls">
                          <summary>Model controls</summary>
                          <div className="three-d-control-fields">
                            <label className="three-d-layer"><span><input type="checkbox" checked={showBrain} onChange={(event) => setShowBrain(event.target.checked)} />{brainShellLabel}</span><input aria-label={`${brainShellLabel} opacity`} type="range" min="0.05" max="1" step="0.01" value={brainOpacity} onChange={(event) => setBrainOpacity(Number(event.target.value))} /></label>
                            <label className="three-d-layer"><span><input type="checkbox" checked={showSlicePlane} onChange={(event) => setShowSlicePlane(event.target.checked)} />{pseudo3d ? "Show 2D slice" : "Axial slice plane"}</span></label>
                            <label className="three-d-layer">Axial slice · {sliceState.total ? `${sliceState.index + 1} / ${sliceState.total}` : "unavailable"}<input type="range" min="0" max={Math.max(0, sliceState.total - 1)} value={Math.min(sliceState.index, Math.max(0, sliceState.total - 1))} onChange={(event) => setSliceState((current) => ({ ...current, index: Number(event.target.value) }))} disabled={!sliceState.total} /></label>
                            <label className="three-d-quality">Mesh quality<select value={detail} onChange={(event) => setDetail(event.target.value)}><option value="low">Fast</option><option value="medium">Balanced</option><option value="high">Detailed</option></select></label>
                            <div className="three-d-export"><button type="button" onClick={downloadSnapshot}>Save PNG snapshot</button><button type="button" onClick={exportObj}>Export OBJ mesh</button></div>
                            <p>{pseudo3d ? "Bright regions are illustrative. Depth is estimated." : "The model shows all slices. Region totals include hidden layers."}</p>
                          </div>
                        </details>
                      </div>
                      <TumorDetailsPanel state={tumorDetailsState} />
                    </>}
        </div>
      )}
    </div>
  );
}
