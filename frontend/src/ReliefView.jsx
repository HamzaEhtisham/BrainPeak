import React, { useEffect, useRef, useState } from "react";

const RESOLUTIONS = [64, 96, 128];
const SMOOTHING_OPTIONS = [0, 1, 2, 3];
const CAMERA_PRESETS = {
  Isometric: { yaw: -0.72, pitch: 0.72, distance: 2.25, panX: 0, panY: 0 },
  "Top-Down": { yaw: 0, pitch: 0, distance: 1.85, panX: 0, panY: 0 },
  "Side Profile": { yaw: Math.PI / 2, pitch: 0, distance: 1.85, panX: 0, panY: 0 },
  Reset: { yaw: -0.72, pitch: 0.72, distance: 2.25, panX: 0, panY: 0 },
};
const NOTICE =
  "2.5D Intensity Surface Relief — Elevation = pixel intensity I(x, y) — topographic DIP relief map, NOT anatomical 3D depth.";
const MAX_OFFSCREEN_DIMENSION = 128;

function abortError() {
  const error = new Error("Image loading was cancelled.");
  error.name = "AbortError";
  return error;
}

function loadHtmlImage(url, signal, blob = null) {
  return new Promise((resolve, reject) => {
    const image = new Image();
    const objectUrl = blob ? URL.createObjectURL(blob) : null;
    let settled = false;

    const finish = (callback, value) => {
      if (settled) return;
      settled = true;
      image.onload = null;
      image.onerror = null;
      signal?.removeEventListener("abort", onAbort);
      if (objectUrl) URL.revokeObjectURL(objectUrl);
      callback(value);
    };
    const onAbort = () => {
      image.src = "";
      finish(reject, abortError());
    };

    if (signal?.aborted) {
      finish(reject, abortError());
      return;
    }
    signal?.addEventListener("abort", onAbort, { once: true });
    image.onload = () => {
      const width = image.naturalWidth || image.width;
      const height = image.naturalHeight || image.height;
      if (!width || !height) {
        finish(reject, new Error("The image has no readable dimensions."));
        return;
      }
      finish(resolve, {
        source: image,
        width,
        height,
        dispose() {},
      });
    };
    image.onerror = () => finish(reject, new Error("The image could not be decoded."));
    image.src = objectUrl || url;
  });
}

async function decodeImageUrl(url, signal) {
  if (typeof url !== "string" || !url.trim()) {
    throw new Error("An image URL is required.");
  }
  const isInlineImage = url.startsWith("blob:") || url.startsWith("data:");
  if (!isInlineImage && new URL(url, window.location.href).origin !== window.location.origin) {
    throw new Error("Relief images must be local, same-origin files or inline image URLs; external requests are disabled.");
  }

  let blob;
  try {
    const response = await fetch(url, { signal, credentials: "same-origin" });
    if (!response.ok) {
      throw new Error(`Image request failed (${response.status}).`);
    }
    blob = await response.blob();
    if (signal?.aborted) throw abortError();

    if (typeof createImageBitmap === "function") {
      try {
        const bitmap = await createImageBitmap(blob);
        if (signal?.aborted) {
          bitmap.close?.();
          throw abortError();
        }
        return {
          source: bitmap,
          width: bitmap.width,
          height: bitmap.height,
          dispose() {
            bitmap.close?.();
          },
        };
      } catch (error) {
        if (error?.name === "AbortError" || signal?.aborted) throw abortError();
      }
    }
    return await loadHtmlImage(url, signal, blob);
  } catch (error) {
    if (error?.name === "AbortError" || signal?.aborted) throw abortError();
    try {
      return await loadHtmlImage(url, signal);
    } catch (fallbackError) {
      if (fallbackError?.name === "AbortError") throw fallbackError;
      throw new Error(
        `Unable to decode image URL. Check that it is reachable and permits image access${error?.message ? ` (${error.message})` : ""}.`,
      );
    }
  }
}

function boundedGridSize(width, height, resolution) {
  const aspect = width / height;
  if (aspect >= 1) {
    return {
      width: Math.min(MAX_OFFSCREEN_DIMENSION, resolution),
      height: Math.max(2, Math.min(MAX_OFFSCREEN_DIMENSION, Math.round(resolution / aspect))),
    };
  }
  return {
    width: Math.max(2, Math.min(MAX_OFFSCREEN_DIMENSION, Math.round(resolution * aspect))),
    height: Math.min(MAX_OFFSCREEN_DIMENSION, resolution),
  };
}

function sampleIntensity(image, width, height) {
  const canvas = document.createElement("canvas");
  canvas.width = width;
  canvas.height = height;
  const context = canvas.getContext("2d", { willReadFrequently: true });
  if (!context) throw new Error("A 2D canvas is required to sample the image.");
  context.drawImage(image.source, 0, 0, width, height);
  const pixels = context.getImageData(0, 0, width, height).data;
  const values = new Float32Array(width * height);
  for (let i = 0, pixel = 0; i < values.length; i += 1, pixel += 4) {
    const luminance =
      (0.2126 * pixels[pixel] + 0.7152 * pixels[pixel + 1] + 0.0722 * pixels[pixel + 2]) /
      255;
    values[i] = luminance * (pixels[pixel + 3] / 255);
  }
  return values;
}

function sampleMask(image, width, height) {
  const values = new Float32Array(width * height * 4);
  if (!image) return values;
  const canvas = document.createElement("canvas");
  canvas.width = width;
  canvas.height = height;
  const context = canvas.getContext("2d", { willReadFrequently: true });
  if (!context) throw new Error("A 2D canvas is required to sample the mask.");
  context.imageSmoothingEnabled = false;
  context.drawImage(image.source, 0, 0, width, height);
  const pixels = context.getImageData(0, 0, width, height).data;
  for (let i = 0; i < pixels.length; i += 4) {
    const [r, g, b, a] = pixels.subarray(i, i + 4);
    if (!a || !(r || g || b)) continue;
    if (r === g && g === b) values.set([0.984, 0.443, 0.522, 0.72], i);
    else values.set([r / 255, g / 255, b / 255, a / 255], i);
  }
  return values;
}

function smoothIntensity(source, width, height, passes) {
  let current = source;
  for (let pass = 0; pass < passes; pass += 1) {
    const horizontal = new Float32Array(current.length);
    const vertical = new Float32Array(current.length);
    for (let y = 0; y < height; y += 1) {
      const row = y * width;
      for (let x = 0; x < width; x += 1) {
        const left = row + Math.max(0, x - 1);
        const center = row + x;
        const right = row + Math.min(width - 1, x + 1);
        horizontal[center] = current[left] * 0.25 + current[center] * 0.5 + current[right] * 0.25;
      }
    }
    for (let y = 0; y < height; y += 1) {
      const previous = Math.max(0, y - 1) * width;
      const row = y * width;
      const next = Math.min(height - 1, y + 1) * width;
      for (let x = 0; x < width; x += 1) {
        const index = row + x;
        vertical[index] = horizontal[previous + x] * 0.25 + horizontal[index] * 0.5 + horizontal[next + x] * 0.25;
      }
    }
    current = vertical;
  }
  return current;
}

function buildSurface(image, mask, resolution, smoothing, heightScale) {
  const { width, height } = boundedGridSize(image.width, image.height, resolution);
  const intensity = smoothIntensity(sampleIntensity(image, width, height), width, height, smoothing);
  const maskValues = sampleMask(mask, width, height);
  const positions = new Float32Array(width * height * 3);
  const normals = new Float32Array(width * height * 3);
  const aspect = image.width / image.height;
  const worldWidth = aspect >= 1 ? 1 : aspect;
  const worldHeight = aspect >= 1 ? 1 / aspect : 1;

  for (let y = 0; y < height; y += 1) {
    for (let x = 0; x < width; x += 1) {
      const index = y * width + x;
      const offset = index * 3;
      positions[offset] = (x / (width - 1) - 0.5) * worldWidth;
      positions[offset + 1] = (0.5 - y / (height - 1)) * worldHeight;
      positions[offset + 2] = intensity[index] * heightScale;
    }
  }

  const triangleIndices = [];
  const edgeIndices = [];
  for (let y = 0; y < height - 1; y += 1) {
    for (let x = 0; x < width - 1; x += 1) {
      const topLeft = y * width + x;
      const topRight = topLeft + 1;
      const bottomLeft = topLeft + width;
      const bottomRight = bottomLeft + 1;
      triangleIndices.push(topLeft, bottomLeft, topRight, topRight, bottomLeft, bottomRight);
    }
  }
  for (let y = 0; y < height; y += 1) {
    for (let x = 0; x < width; x += 1) {
      const index = y * width + x;
      if (x < width - 1) edgeIndices.push(index, index + 1);
      if (y < height - 1) edgeIndices.push(index, index + width);
    }
  }

  const indices = new Uint16Array(triangleIndices);
  for (let i = 0; i < indices.length; i += 3) {
    const a = indices[i] * 3;
    const b = indices[i + 1] * 3;
    const c = indices[i + 2] * 3;
    const abx = positions[b] - positions[a];
    const aby = positions[b + 1] - positions[a + 1];
    const abz = positions[b + 2] - positions[a + 2];
    const acx = positions[c] - positions[a];
    const acy = positions[c + 1] - positions[a + 1];
    const acz = positions[c + 2] - positions[a + 2];
    const nx = aby * acz - abz * acy;
    const ny = abz * acx - abx * acz;
    const nz = abx * acy - aby * acx;
    for (let corner = 0; corner < 3; corner += 1) {
      const offset = indices[i + corner] * 3;
      normals[offset] += nx;
      normals[offset + 1] += ny;
      normals[offset + 2] += nz;
    }
  }
  for (let i = 0; i < normals.length; i += 3) {
    const length = Math.hypot(normals[i], normals[i + 1], normals[i + 2]) || 1;
    normals[i] /= length;
    normals[i + 1] /= length;
    normals[i + 2] /= length;
  }

  const interleaved = new Float32Array(width * height * 11);
  for (let i = 0; i < width * height; i += 1) {
    const vertex = i * 11;
    const vector = i * 3;
    interleaved.set(positions.subarray(vector, vector + 3), vertex);
    interleaved.set(normals.subarray(vector, vector + 3), vertex + 3);
    interleaved[vertex + 6] = intensity[i];
    interleaved.set(maskValues.subarray(i * 4, i * 4 + 4), vertex + 7);
  }

  return {
    width,
    height,
    positions,
    normals,
    intensity,
    mask: maskValues,
    indices,
    edgeIndices: new Uint16Array(edgeIndices),
    interleaved,
    triangleCount: indices.length / 3,
    aspect: image.width / image.height,
  };
}

function compileShader(gl, type, source) {
  const shader = gl.createShader(type);
  if (!shader) throw new Error("Unable to allocate a WebGL shader.");
  gl.shaderSource(shader, source);
  gl.compileShader(shader);
  if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) {
    const message = gl.getShaderInfoLog(shader) || "Shader compilation failed.";
    gl.deleteShader(shader);
    throw new Error(message);
  }
  return shader;
}

function createReliefProgram(gl) {
  const vertexSource = `
    attribute vec3 a_position;
    attribute vec3 a_normal;
    attribute float a_intensity;
    attribute vec4 a_mask;
    uniform mat4 u_projection;
    uniform mat4 u_view;
    uniform vec2 u_pan;
    varying vec3 v_normal;
    varying float v_intensity;
    varying vec4 v_mask;
    void main() {
      vec4 clip = u_projection * u_view * vec4(a_position, 1.0);
      clip.xy += u_pan * clip.w;
      gl_Position = clip;
      v_normal = (u_view * vec4(a_normal, 0.0)).xyz;
      v_intensity = a_intensity;
      v_mask = a_mask;
    }
  `;
  const fragmentSource = `
    precision mediump float;
    uniform float u_color_map;
    uniform float u_highlight_mask;
    uniform float u_wire_pass;
    varying vec3 v_normal;
    varying float v_intensity;
    varying vec4 v_mask;
    vec3 ramp(float t) {
      if (u_color_map < 0.5) return vec3(t);
      if (u_color_map < 1.5) {
        if (t < 0.33) return mix(vec3(0.015, 0.04, 0.15), vec3(0.02, 0.56, 0.78), t / 0.33);
        if (t < 0.68) return mix(vec3(0.02, 0.56, 0.78), vec3(0.64, 0.9, 0.96), (t - 0.33) / 0.35);
        return mix(vec3(0.64, 0.9, 0.96), vec3(1.0, 0.96, 0.84), (t - 0.68) / 0.32);
      }
      if (t < 0.25) return mix(vec3(0.025, 0.015, 0.1), vec3(0.62, 0.04, 0.16), t / 0.25);
      if (t < 0.55) return mix(vec3(0.62, 0.04, 0.16), vec3(1.0, 0.34, 0.04), (t - 0.25) / 0.3);
      if (t < 0.8) return mix(vec3(1.0, 0.34, 0.04), vec3(1.0, 0.86, 0.12), (t - 0.55) / 0.25);
      return mix(vec3(1.0, 0.86, 0.12), vec3(1.0, 0.98, 0.83), (t - 0.8) / 0.2);
    }
    void main() {
      if (u_wire_pass > 0.5) {
        gl_FragColor = vec4(0.36, 0.91, 0.82, 0.82);
        return;
      }
      vec3 normal = normalize(v_normal);
      vec3 light = normalize(vec3(-0.38, 0.55, 0.88));
      float diffuse = max(dot(normal, light), 0.0);
      float shade = 0.35 + 0.65 * diffuse;
      vec3 color = ramp(v_intensity) * shade;
      if (u_highlight_mask > 0.5 && v_mask.a > 0.0) {
        color = mix(color, v_mask.rgb, v_mask.a);
      }
      gl_FragColor = vec4(color, 1.0);
    }
  `;
  const vertex = compileShader(gl, gl.VERTEX_SHADER, vertexSource);
  const fragment = compileShader(gl, gl.FRAGMENT_SHADER, fragmentSource);
  const program = gl.createProgram();
  if (!program) throw new Error("Unable to allocate a WebGL program.");
  gl.attachShader(program, vertex);
  gl.attachShader(program, fragment);
  gl.linkProgram(program);
  gl.deleteShader(vertex);
  gl.deleteShader(fragment);
  if (!gl.getProgramParameter(program, gl.LINK_STATUS)) {
    const message = gl.getProgramInfoLog(program) || "WebGL program linking failed.";
    gl.deleteProgram(program);
    throw new Error(message);
  }
  return program;
}

function multiply4(a, b) {
  const result = new Float32Array(16);
  for (let column = 0; column < 4; column += 1) {
    for (let row = 0; row < 4; row += 1) {
      result[column * 4 + row] =
        a[row] * b[column * 4] +
        a[4 + row] * b[column * 4 + 1] +
        a[8 + row] * b[column * 4 + 2] +
        a[12 + row] * b[column * 4 + 3];
    }
  }
  return result;
}

function viewMatrix(camera) {
  const cy = Math.cos(camera.yaw);
  const sy = Math.sin(camera.yaw);
  const cx = Math.cos(camera.pitch);
  const sx = Math.sin(camera.pitch);
  const rotateY = new Float32Array([cy, 0, -sy, 0, 0, 1, 0, 0, sy, 0, cy, 0, 0, 0, 0, 1]);
  const rotateX = new Float32Array([1, 0, 0, 0, 0, cx, sx, 0, 0, -sx, cx, 0, 0, 0, 0, 1]);
  const translate = new Float32Array([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, -camera.distance, 1]);
  return multiply4(translate, multiply4(rotateX, rotateY));
}

function projectionMatrix(aspect) {
  const f = 1 / Math.tan((38 * Math.PI) / 360);
  const near = 0.01;
  const far = 100;
  return new Float32Array([
    f / Math.max(aspect, 0.001), 0, 0, 0,
    0, f, 0, 0,
    0, 0, (far + near) / (near - far), -1,
    0, 0, (2 * far * near) / (near - far), 0,
  ]);
}

function uploadSurface(gl, surface) {
  const vertexBuffer = gl.createBuffer();
  const triangleBuffer = gl.createBuffer();
  const edgeBuffer = gl.createBuffer();
  if (!vertexBuffer || !triangleBuffer || !edgeBuffer) {
    if (vertexBuffer) gl.deleteBuffer(vertexBuffer);
    if (triangleBuffer) gl.deleteBuffer(triangleBuffer);
    if (edgeBuffer) gl.deleteBuffer(edgeBuffer);
    throw new Error("Unable to allocate WebGL surface buffers.");
  }
  gl.bindBuffer(gl.ARRAY_BUFFER, vertexBuffer);
  gl.bufferData(gl.ARRAY_BUFFER, surface.interleaved, gl.STATIC_DRAW);
  gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, triangleBuffer);
  gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, surface.indices, gl.STATIC_DRAW);
  gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, edgeBuffer);
  gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, surface.edgeIndices, gl.STATIC_DRAW);
  return {
    vertexBuffer,
    triangleBuffer,
    edgeBuffer,
    triangleCount: surface.indices.length,
    edgeCount: surface.edgeIndices.length,
  };
}

function colorRamp(value, colorMap) {
  const t = Math.max(0, Math.min(1, value));
  const stops = colorMap === "Grayscale"
    ? [[0, [0, 0, 0]], [1, [255, 255, 255]]]
    : colorMap === "Radiology Ice"
      ? [[0, [4, 10, 38]], [0.33, [5, 143, 199]], [0.68, [163, 230, 245]], [1, [255, 245, 214]]]
      : [[0, [7, 4, 26]], [0.25, [158, 10, 41]], [0.55, [255, 87, 10]], [0.8, [255, 219, 31]], [1, [255, 250, 214]]];
  let index = 0;
  while (index < stops.length - 2 && t > stops[index + 1][0]) index += 1;
  const [start, first] = stops[index];
  const [end, second] = stops[index + 1];
  const amount = (t - start) / (end - start || 1);
  return first.map((component, i) => Math.round(component + (second[i] - component) * amount));
}

function shadedColor(intensity, normal, camera, colorMap, masked, highlightMask) {
  const [nx, ny, nz] = normal;
  const cy = Math.cos(camera.yaw);
  const sy = Math.sin(camera.yaw);
  const cx = Math.cos(camera.pitch);
  const sx = Math.sin(camera.pitch);
  const rotatedX = nx * cy + nz * sy;
  const rotatedZ = -nx * sy + nz * cy;
  const rotatedY = ny * cx - rotatedZ * sx;
  const rotatedNormalZ = ny * sx + rotatedZ * cx;
  const lightLength = Math.hypot(-0.38, 0.55, 0.88);
  const diffuse = Math.max(0, (rotatedX * -0.38 + rotatedY * 0.55 + rotatedNormalZ * 0.88) / lightLength);
  const shade = 0.35 + 0.65 * diffuse;
  const color = colorRamp(intensity, colorMap).map((channel) => Math.round(channel * shade));
  if (highlightMask && masked?.[3]) {
    for (let i = 0; i < 3; i += 1) color[i] = Math.round(color[i] * (1 - masked[3]) + 255 * masked[i] * masked[3]);
  }
  return `rgb(${color[0]}, ${color[1]}, ${color[2]})`;
}

function transformVertex(positions, index, camera) {
  const offset = index * 3;
  const x = positions[offset];
  const y = positions[offset + 1];
  const z = positions[offset + 2];
  const cy = Math.cos(camera.yaw);
  const sy = Math.sin(camera.yaw);
  const cx = Math.cos(camera.pitch);
  const sx = Math.sin(camera.pitch);
  const rotatedX = x * cy + z * sy;
  const rotatedZ = -x * sy + z * cy;
  const rotatedY = y * cx - rotatedZ * sx;
  const rotatedDepth = y * sx + rotatedZ * cx;
  return { x: rotatedX, y: rotatedY, depth: camera.distance - rotatedDepth };
}

function drawCanvasSurface(canvas, surface, camera, mode, colorMap, highlightMask) {
  const context = canvas.getContext("2d");
  if (!context) return;
  const ratio = Math.min(window.devicePixelRatio || 1, 2);
  const width = canvas.width / ratio;
  const height = canvas.height / ratio;
  context.setTransform(ratio, 0, 0, ratio, 0, 0);
  context.clearRect(0, 0, width, height);
  const backdrop = context.createRadialGradient(
    width * 0.5,
    height * 0.44,
    0,
    width * 0.5,
    height * 0.44,
    Math.max(width, height) * 0.72,
  );
  backdrop.addColorStop(0, "#19314a");
  backdrop.addColorStop(0.65, "#0b1626");
  backdrop.addColorStop(1, "#09111e");
  context.fillStyle = backdrop;
  context.fillRect(0, 0, width, height);
  context.save();
  context.strokeStyle = "rgba(125, 211, 252, 0.09)";
  context.lineWidth = 1;
  for (let x = 0; x <= width; x += 32) {
    context.beginPath();
    context.moveTo(x, 0);
    context.lineTo(x, height);
    context.stroke();
  }
  for (let y = 0; y <= height; y += 32) {
    context.beginPath();
    context.moveTo(0, y);
    context.lineTo(width, y);
    context.stroke();
  }
  context.restore();
  if (!surface) return;

  const focal = height / (2 * Math.tan((38 * Math.PI) / 360));
  const projected = new Array(surface.positions.length / 3);
  for (let i = 0; i < projected.length; i += 1) {
    const point = transformVertex(surface.positions, i, camera);
    const depth = Math.max(0.01, point.depth);
    projected[i] = {
      x: width / 2 + camera.panX * width / 2 + (point.x * focal) / depth,
      y: height / 2 - camera.panY * height / 2 - (point.y * focal) / depth,
      depth,
    };
  }

  if (mode !== "Wireframe") {
    const triangles = new Array(surface.indices.length / 3);
    for (let i = 0; i < surface.indices.length; i += 3) {
      const a = surface.indices[i];
      const b = surface.indices[i + 1];
      const c = surface.indices[i + 2];
      triangles[i / 3] = {
        a,
        b,
        c,
        depth: (projected[a].depth + projected[b].depth + projected[c].depth) / 3,
        intensity: (surface.intensity[a] + surface.intensity[b] + surface.intensity[c]) / 3,
        masked: surface.mask.subarray(a * 4, a * 4 + 4),
        normal: [
          (surface.normals[a * 3] + surface.normals[b * 3] + surface.normals[c * 3]) / 3,
          (surface.normals[a * 3 + 1] + surface.normals[b * 3 + 1] + surface.normals[c * 3 + 1]) / 3,
          (surface.normals[a * 3 + 2] + surface.normals[b * 3 + 2] + surface.normals[c * 3 + 2]) / 3,
        ],
      };
    }
    triangles.sort((a, b) => b.depth - a.depth);
    for (const triangle of triangles) {
      const p0 = projected[triangle.a];
      const p1 = projected[triangle.b];
      const p2 = projected[triangle.c];
      context.beginPath();
      context.moveTo(p0.x, p0.y);
      context.lineTo(p1.x, p1.y);
      context.lineTo(p2.x, p2.y);
      context.closePath();
      context.fillStyle = shadedColor(
        triangle.intensity,
        triangle.normal,
        camera,
        colorMap,
        triangle.masked,
        highlightMask,
      );
      context.fill();
    }
  }

  if (mode !== "Solid") {
    context.beginPath();
    for (let y = 0; y < surface.height; y += 1) {
      for (let x = 0; x < surface.width; x += 1) {
        const index = y * surface.width + x;
        const point = projected[index];
        if (x < surface.width - 1) {
          const next = projected[index + 1];
          context.moveTo(point.x, point.y);
          context.lineTo(next.x, next.y);
        }
        if (y < surface.height - 1) {
          const next = projected[index + surface.width];
          context.moveTo(point.x, point.y);
          context.lineTo(next.x, next.y);
        }
      }
    }
    context.strokeStyle = "rgba(103, 240, 218, 0.76)";
    context.lineWidth = 0.8;
    context.stroke();
  }
}

function drawWebGLSurface(engine, surface, camera, mode, colorMap, highlightMask, width, height) {
  if (!engine) return;
  const { gl, program } = engine;
  if (!gl || gl.isContextLost()) return;
  gl.viewport(0, 0, gl.canvas.width, gl.canvas.height);
  gl.clearColor(0.035, 0.067, 0.118, 0);
  gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
  if (!surface || !engine.mesh) return;

  const mesh = engine.mesh;
  const locations = engine.locations;
  gl.useProgram(program);
  gl.bindBuffer(gl.ARRAY_BUFFER, mesh.vertexBuffer);
  const stride = 11 * Float32Array.BYTES_PER_ELEMENT;
  gl.enableVertexAttribArray(locations.position);
  gl.vertexAttribPointer(locations.position, 3, gl.FLOAT, false, stride, 0);
  gl.enableVertexAttribArray(locations.normal);
  gl.vertexAttribPointer(locations.normal, 3, gl.FLOAT, false, stride, 3 * Float32Array.BYTES_PER_ELEMENT);
  gl.enableVertexAttribArray(locations.intensity);
  gl.vertexAttribPointer(locations.intensity, 1, gl.FLOAT, false, stride, 6 * Float32Array.BYTES_PER_ELEMENT);
  gl.enableVertexAttribArray(locations.mask);
  gl.vertexAttribPointer(locations.mask, 4, gl.FLOAT, false, stride, 7 * Float32Array.BYTES_PER_ELEMENT);

  gl.uniformMatrix4fv(locations.projection, false, projectionMatrix(width / Math.max(height, 1)));
  gl.uniformMatrix4fv(locations.view, false, viewMatrix(camera));
  gl.uniform2f(locations.pan, camera.panX, camera.panY);
  gl.uniform1f(locations.colorMap, colorMap === "Grayscale" ? 0 : colorMap === "Radiology Ice" ? 1 : 2);
  gl.uniform1f(locations.highlightMask, highlightMask ? 1 : 0);
  gl.enable(gl.DEPTH_TEST);
  gl.depthFunc(gl.LEQUAL);
  gl.enable(gl.BLEND);
  gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
  gl.lineWidth(1);

  if (mode !== "Wireframe") {
    gl.uniform1f(locations.wirePass, 0);
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, mesh.triangleBuffer);
    gl.drawElements(gl.TRIANGLES, mesh.triangleCount, gl.UNSIGNED_SHORT, 0);
  }
  if (mode !== "Solid") {
    gl.uniform1f(locations.wirePass, 1);
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, mesh.edgeBuffer);
    gl.drawElements(gl.LINES, mesh.edgeCount, gl.UNSIGNED_SHORT, 0);
  }
}

function disposeMesh(gl, mesh) {
  if (!gl || !mesh) return;
  gl.deleteBuffer(mesh.vertexBuffer);
  gl.deleteBuffer(mesh.triangleBuffer);
  gl.deleteBuffer(mesh.edgeBuffer);
}

function downloadBlob(blob, filename) {
  const url = URL.createObjectURL(blob);
  const anchor = document.createElement("a");
  anchor.href = url;
  anchor.download = filename;
  document.body.appendChild(anchor);
  anchor.click();
  anchor.remove();
  window.setTimeout(() => URL.revokeObjectURL(url), 1000);
}

function buildObj(surface) {
  const lines = ["# 2.5D intensity surface relief", "o intensity_relief"];
  for (let i = 0; i < surface.positions.length; i += 3) {
    lines.push(`v ${surface.positions[i].toFixed(6)} ${surface.positions[i + 1].toFixed(6)} ${surface.positions[i + 2].toFixed(6)}`);
  }
  for (let i = 0; i < surface.normals.length; i += 3) {
    lines.push(`vn ${surface.normals[i].toFixed(6)} ${surface.normals[i + 1].toFixed(6)} ${surface.normals[i + 2].toFixed(6)}`);
  }
  for (let i = 0; i < surface.indices.length; i += 3) {
    const a = surface.indices[i] + 1;
    const b = surface.indices[i + 1] + 1;
    const c = surface.indices[i + 2] + 1;
    lines.push(`f ${a}//${a} ${b}//${b} ${c}//${c}`);
  }
  return `${lines.join("\n")}\n`;
}

const controlStyle = {
  display: "grid",
  gap: 6,
  minWidth: 132,
  color: "#aebed2",
  fontSize: 12,
};
const inputStyle = {
  minHeight: 36,
  padding: "7px 10px",
  border: "1px solid rgba(148, 163, 184, 0.24)",
  borderRadius: 9,
  background: "#101d31",
  color: "#e5edf8",
  font: "inherit",
};
const buttonStyle = {
  minHeight: 34,
  padding: "7px 10px",
  border: "1px solid rgba(94, 234, 212, 0.28)",
  borderRadius: 9,
  background: "rgba(94, 234, 212, 0.07)",
  color: "#b9e8e1",
  font: "inherit",
  fontSize: 12,
  cursor: "pointer",
};

export default function ReliefView({ imageUrl, maskUrl = null, title, subtitle }) {
  const viewportRef = useRef(null);
  const glCanvasRef = useRef(null);
  const painterCanvasRef = useRef(null);
  const engineRef = useRef(null);
  const cameraRef = useRef({ ...CAMERA_PRESETS.Isometric });
  const dragRef = useRef(null);
  const drawRef = useRef(null);
  const [resolution, setResolution] = useState(96);
  const [smoothing, setSmoothing] = useState(0);
  const [heightScale, setHeightScale] = useState(0.45);
  const [renderMode, setRenderMode] = useState("Solid");
  const [colorMap, setColorMap] = useState("Radiology Ice");
  const [highlightMask, setHighlightMask] = useState(true);
  const [autoRotate, setAutoRotate] = useState(false);
  const [renderer, setRenderer] = useState("Starting");
  const [loading, setLoading] = useState(Boolean(imageUrl));
  const [loadError, setLoadError] = useState("");
  const [maskWarning, setMaskWarning] = useState("");
  const [decoded, setDecoded] = useState(null);
  const [surface, setSurface] = useState(null);

  useEffect(() => {
    if (!imageUrl) {
      setDecoded(null);
      setSurface(null);
      setLoadError("Provide an image URL to build a relief surface.");
      setLoading(false);
      return undefined;
    }

    let cancelled = false;
    let ownedImages = null;
    const controller = new AbortController();
    setDecoded(null);
    setSurface(null);
    setLoadError("");
    setMaskWarning("");
    setLoading(true);

    const imagePromise = decodeImageUrl(imageUrl, controller.signal);
    const maskPromise = maskUrl ? decodeImageUrl(maskUrl, controller.signal) : Promise.resolve(null);
    Promise.allSettled([imagePromise, maskPromise]).then((results) => {
      const imageResult = results[0];
      const maskResult = results[1];
      if (cancelled) {
        if (imageResult.status === "fulfilled") imageResult.value.dispose();
        if (maskResult.status === "fulfilled" && maskResult.value) maskResult.value.dispose();
        return;
      }
      if (imageResult.status === "rejected") {
        if (maskResult.status === "fulfilled" && maskResult.value) maskResult.value.dispose();
        if (imageResult.reason?.name !== "AbortError") {
          setLoadError(imageResult.reason?.message || "Unable to decode the image.");
        }
        setLoading(false);
        return;
      }
      const mask = maskResult.status === "fulfilled" ? maskResult.value : null;
      ownedImages = { image: imageResult.value, mask };
      if (maskUrl && maskResult.status === "rejected") {
        setMaskWarning(`Mask unavailable: ${maskResult.reason?.message || "unable to decode."}`);
      }
      setDecoded(ownedImages);
      setLoading(false);
    });

    return () => {
      cancelled = true;
      controller.abort();
      ownedImages?.image?.dispose();
      ownedImages?.mask?.dispose();
    };
  }, [imageUrl, maskUrl]);

  useEffect(() => {
    if (!decoded) {
      setSurface(null);
      return;
    }
    try {
      setSurface(buildSurface(decoded.image, decoded.mask, resolution, smoothing, heightScale));
    } catch (error) {
      setSurface(null);
      setLoadError(error?.message || "Unable to sample the image for a relief surface.");
    }
  }, [decoded, resolution, smoothing, heightScale]);

  useEffect(() => {
    const canvas = glCanvasRef.current;
    if (!canvas) return undefined;
    let observer;
    let disposed = false;

    const resize = () => {
      const viewport = viewportRef.current;
      if (!viewport) return;
      const bounds = viewport.getBoundingClientRect();
      const ratio = Math.min(window.devicePixelRatio || 1, 2);
      const width = Math.max(1, Math.round(bounds.width * ratio));
      const height = Math.max(1, Math.round(bounds.height * ratio));
      for (const target of [glCanvasRef.current, painterCanvasRef.current]) {
        if (!target) continue;
        if (target.width !== width) target.width = width;
        if (target.height !== height) target.height = height;
      }
      drawRef.current?.();
    };

    const handleContextLost = (event) => {
      event.preventDefault();
      if (disposed) return;
      const previous = engineRef.current;
      engineRef.current = null;
      if (previous?.gl && previous.program) previous.gl.deleteProgram(previous.program);
      setRenderer("Canvas2D fallback");
    };
    canvas.addEventListener("webglcontextlost", handleContextLost, false);

    try {
      const gl = canvas.getContext("webgl", {
        alpha: true,
        antialias: true,
        preserveDrawingBuffer: true,
        premultipliedAlpha: false,
      });
      if (!gl) throw new Error("WebGL is unavailable in this browser.");
      const program = createReliefProgram(gl);
      engineRef.current = {
        gl,
        program,
        mesh: null,
        locations: {
          position: gl.getAttribLocation(program, "a_position"),
          normal: gl.getAttribLocation(program, "a_normal"),
          intensity: gl.getAttribLocation(program, "a_intensity"),
          mask: gl.getAttribLocation(program, "a_mask"),
          projection: gl.getUniformLocation(program, "u_projection"),
          view: gl.getUniformLocation(program, "u_view"),
          pan: gl.getUniformLocation(program, "u_pan"),
          colorMap: gl.getUniformLocation(program, "u_color_map"),
          highlightMask: gl.getUniformLocation(program, "u_highlight_mask"),
          wirePass: gl.getUniformLocation(program, "u_wire_pass"),
        },
      };
      setRenderer("WebGL");
    } catch {
      engineRef.current = null;
      setRenderer("Canvas2D fallback");
    }

    resize();
    if (typeof ResizeObserver !== "undefined") {
      observer = new ResizeObserver(resize);
      if (viewportRef.current) observer.observe(viewportRef.current);
    }
    window.addEventListener("resize", resize);

    return () => {
      disposed = true;
      observer?.disconnect();
      window.removeEventListener("resize", resize);
      canvas.removeEventListener("webglcontextlost", handleContextLost, false);
      const engine = engineRef.current;
      if (engine?.gl) {
        disposeMesh(engine.gl, engine.mesh);
        engine.gl.deleteProgram(engine.program);
      }
      engineRef.current = null;
    };
  }, []);

  useEffect(() => {
    const engine = engineRef.current;
    if (renderer !== "WebGL" || !engine?.gl) return;
    disposeMesh(engine.gl, engine.mesh);
    engine.mesh = surface ? uploadSurface(engine.gl, surface) : null;
    drawRef.current?.();
  }, [surface, renderer]);

  drawRef.current = () => {
    const viewport = viewportRef.current;
    if (!viewport) return;
    const bounds = viewport.getBoundingClientRect();
    if (bounds.width <= 0 || bounds.height <= 0) return;
    if (renderer === "WebGL") {
      drawWebGLSurface(
        engineRef.current,
        surface,
        cameraRef.current,
        renderMode,
        colorMap,
        highlightMask,
        bounds.width,
        bounds.height,
      );
    } else if (renderer === "Canvas2D fallback") {
      drawCanvasSurface(
        painterCanvasRef.current,
        surface,
        cameraRef.current,
        renderMode,
        colorMap,
        highlightMask,
      );
    }
  };

  useEffect(() => {
    const frame = window.requestAnimationFrame(() => drawRef.current?.());
    return () => window.cancelAnimationFrame(frame);
  }, [surface, renderMode, colorMap, highlightMask, renderer]);

  useEffect(() => {
    if (!autoRotate) return undefined;
    let frame;
    let previous = 0;
    const tick = (time) => {
      if (previous) cameraRef.current.yaw += Math.min(time - previous, 50) * 0.00045;
      previous = time;
      drawRef.current?.();
      frame = window.requestAnimationFrame(tick);
    };
    frame = window.requestAnimationFrame(tick);
    return () => window.cancelAnimationFrame(frame);
  }, [autoRotate]);

  const setPreset = (name) => {
    cameraRef.current = { ...CAMERA_PRESETS[name] };
    drawRef.current?.();
  };
  const handlePointerDown = (event) => {
    if (!surface) return;
    const pan = event.button !== 0 || event.shiftKey;
    dragRef.current = {
      id: event.pointerId,
      x: event.clientX,
      y: event.clientY,
      pan,
    };
    event.currentTarget.setPointerCapture(event.pointerId);
  };
  const handlePointerMove = (event) => {
    const drag = dragRef.current;
    if (!drag || drag.id !== event.pointerId) return;
    const dx = event.clientX - drag.x;
    const dy = event.clientY - drag.y;
    drag.x = event.clientX;
    drag.y = event.clientY;
    if (drag.pan) {
      const bounds = viewportRef.current?.getBoundingClientRect();
      if (bounds?.width && bounds?.height) {
        cameraRef.current.panX += (dx * 2) / bounds.width;
        cameraRef.current.panY -= (dy * 2) / bounds.height;
      }
    } else {
      cameraRef.current.yaw += dx * 0.008;
      cameraRef.current.pitch = Math.max(-1.48, Math.min(1.48, cameraRef.current.pitch + dy * 0.008));
    }
    drawRef.current?.();
  };
  const stopDragging = (event) => {
    if (dragRef.current?.id === event.pointerId) dragRef.current = null;
  };
  const handleWheel = (event) => {
    event.preventDefault();
    cameraRef.current.distance = Math.max(
      1.05,
      Math.min(7, cameraRef.current.distance * Math.exp(event.deltaY * 0.001)),
    );
    drawRef.current?.();
  };
  const downloadSnapshot = () => {
    const canvas = renderer === "WebGL" ? glCanvasRef.current : painterCanvasRef.current;
    if (!canvas) return;
    canvas.toBlob((blob) => {
      if (blob) downloadBlob(blob, "intensity-relief.png");
      else setLoadError("The current browser could not export a PNG snapshot.");
    }, "image/png");
  };
  const downloadObj = () => {
    if (!surface) return;
    downloadBlob(new Blob([buildObj(surface)], { type: "text/plain;charset=utf-8" }), "intensity-relief.obj");
  };

  const panelStyle = {
    display: "grid",
    gap: 14,
    padding: "clamp(16px, 3vw, 26px)",
    border: "1px solid rgba(148, 163, 184, 0.16)",
    borderRadius: 18,
    background: "rgba(13, 26, 44, 0.88)",
    color: "#e5edf8",
    boxShadow: "0 18px 55px rgba(0, 0, 0, 0.2)",
    fontFamily: "Inter, ui-sans-serif, system-ui, sans-serif",
  };
  const controlRowStyle = { display: "flex", flexWrap: "wrap", alignItems: "end", gap: 12 };
  const actionButton = { ...buttonStyle, minWidth: 78, borderColor: "rgba(94, 234, 212, 0.38)", color: "#a7f3d0" };

  return (
    <section className="intensity-relief" style={panelStyle} aria-label="Intensity surface relief viewer">
      <header style={{ display: "grid", gap: 7 }}>
        <span style={{ color: "#7fa6bb", fontSize: 10, letterSpacing: "0.16em", textTransform: "uppercase" }}>
          Intensity surface viewer
        </span>
        <h2 style={{ margin: 0, color: "#edf5fc", fontSize: "clamp(21px, 3vw, 30px)", letterSpacing: "-0.035em" }}>
          {title || "2.5D Intensity Relief"}
        </h2>
        {subtitle ? <p style={{ margin: 0, color: "#9cafc6", fontSize: 13, lineHeight: 1.55 }}>{subtitle}</p> : null}
      </header>

      <aside
        role="note"
        style={{ padding: "12px 14px", border: "1px solid rgba(125, 211, 252, 0.23)", borderRadius: 11, background: "rgba(30, 58, 87, 0.28)", color: "#c3d9e8", fontSize: 12, lineHeight: 1.6 }}
      >
        {NOTICE}
      </aside>

      <details className="relief-advanced-controls">
        <summary>Display controls</summary>
        <div className="relief-controls-grid">
        <label style={controlStyle}>
          Grid resolution
          <select style={inputStyle} value={resolution} onChange={(event) => setResolution(Number(event.target.value))}>
            {RESOLUTIONS.map((value) => (
              <option key={value} value={value}>{value === 64 ? "Fast 64" : value === 96 ? "Balanced 96" : "Detailed 128"}</option>
            ))}
          </select>
        </label>
        <label style={controlStyle}>
          Smoothing passes
          <select style={inputStyle} value={smoothing} onChange={(event) => setSmoothing(Number(event.target.value))}>
            {SMOOTHING_OPTIONS.map((value) => <option key={value} value={value}>{value} {value === 1 ? "pass" : "passes"}</option>)}
          </select>
        </label>
        <label style={{ ...controlStyle, minWidth: 160 }}>
          Height scale <span style={{ color: "#d7e7f4" }}>{heightScale.toFixed(2)}</span>
          <input
            aria-label="Height scale"
            type="range"
            min="0.05"
            max="1.20"
            step="0.01"
            value={heightScale}
            onChange={(event) => setHeightScale(Number(event.target.value))}
            style={{ width: "100%", accentColor: "#5eead4" }}
          />
        </label>
        <label style={controlStyle}>
          Render mode
          <select style={inputStyle} value={renderMode} onChange={(event) => setRenderMode(event.target.value)}>
            <option>Solid</option><option>Wireframe</option><option>Solid + Wire</option>
          </select>
        </label>
        <label style={controlStyle}>
          Color map
          <select style={inputStyle} value={colorMap} onChange={(event) => setColorMap(event.target.value)}>
            <option>Grayscale</option><option>Radiology Ice</option><option>Heat-Elevation</option>
          </select>
        </label>
        {maskUrl ? (
          <label style={{ display: "flex", alignItems: "center", gap: 8, minHeight: 36, color: "#b8c8db", fontSize: 12 }}>
            <input type="checkbox" checked={highlightMask} onChange={(event) => setHighlightMask(event.target.checked)} style={{ accentColor: "#5eead4" }} />
            Highlight mask
          </label>
        ) : null}
      </div>

      <div style={controlRowStyle}>
        <div style={{ display: "flex", flexWrap: "wrap", gap: 7 }} aria-label="Camera presets">
          {Object.keys(CAMERA_PRESETS).map((name) => (
            <button key={name} type="button" style={buttonStyle} onClick={() => setPreset(name)}>{name}</button>
          ))}
        </div>
        <label style={{ display: "flex", alignItems: "center", gap: 8, minHeight: 36, color: "#b8c8db", fontSize: 12 }}>
          <input type="checkbox" checked={autoRotate} onChange={(event) => setAutoRotate(event.target.checked)} style={{ accentColor: "#5eead4" }} />
          Auto-rotate
        </label>
        <button type="button" style={actionButton} disabled={!surface} onClick={downloadSnapshot}>PNG snapshot</button>
        <button type="button" style={actionButton} disabled={!surface} onClick={downloadObj}>Download OBJ</button>
        </div>
      </details>

      {loadError ? (
        <div role="alert" style={{ padding: "10px 13px", border: "1px solid rgba(251, 113, 133, 0.38)", borderRadius: 10, background: "rgba(127, 29, 29, 0.18)", color: "#fecdd3", fontSize: 12, lineHeight: 1.5 }}>
          {loadError}
        </div>
      ) : null}
      {maskWarning ? (
        <div role="status" style={{ color: "#fcdba1", fontSize: 12 }}>{maskWarning}</div>
      ) : null}

      <div
        ref={viewportRef}
        onPointerDown={handlePointerDown}
        onPointerMove={handlePointerMove}
        onPointerUp={stopDragging}
        onPointerCancel={stopDragging}
        onWheel={handleWheel}
        onContextMenu={(event) => event.preventDefault()}
        style={{ position: "relative", height: "clamp(340px, 58vw, 580px)", minHeight: 340, overflow: "hidden", border: "1px solid rgba(94, 234, 212, 0.18)", borderRadius: 15, background: "radial-gradient(ellipse at 50% 44%, rgba(25, 49, 74, 0.9) 0%, rgba(11, 22, 38, 0.95) 65%, #09111e 100%), repeating-linear-gradient(0deg, transparent 0 31px, rgba(125, 211, 252, 0.075) 32px), repeating-linear-gradient(90deg, transparent 0 31px, rgba(125, 211, 252, 0.075) 32px)", backgroundSize: "auto, 32px 32px, 32px 32px", touchAction: "none", cursor: surface ? "grab" : "default" }}
        aria-label="Relief surface. Drag to orbit, shift-drag or right-drag to pan, scroll to zoom."
      >
        <canvas
          ref={glCanvasRef}
          aria-label="WebGL relief surface"
          style={{ position: "absolute", inset: 0, width: "100%", height: "100%", display: renderer === "WebGL" ? "block" : "none" }}
        />
        <canvas
          ref={painterCanvasRef}
          aria-label="Canvas2D relief surface"
          style={{ position: "absolute", inset: 0, width: "100%", height: "100%", display: renderer === "Canvas2D fallback" ? "block" : "none" }}
        />
        {loading || renderer === "Starting" || !surface ? (
          <div style={{ position: "absolute", inset: 0, display: "grid", placeItems: "center", padding: 24, color: "#91a5bd", textAlign: "center", fontSize: 13, pointerEvents: "none" }}>
            {loading ? "Decoding image and building surface…" : renderer === "Starting" ? "Preparing renderer…" : loadError || "Relief surface unavailable."}
          </div>
        ) : null}
        <div style={{ position: "absolute", left: 12, bottom: 11, padding: "6px 9px", border: "1px solid rgba(148, 163, 184, 0.16)", borderRadius: 8, background: "rgba(5, 12, 21, 0.72)", color: "#abc0d3", fontSize: 10, letterSpacing: "0.04em", pointerEvents: "none" }}>
          {renderer === "WebGL" ? "Native WebGL" : renderer === "Canvas2D fallback" ? "Canvas2D fallback" : "Starting renderer"}
          {surface ? ` · ${surface.width} × ${surface.height} vertices · ${surface.triangleCount.toLocaleString()} triangles` : ""}
        </div>
        <div style={{ position: "absolute", right: 12, bottom: 11, color: "#7890aa", fontSize: 10, pointerEvents: "none" }}>
          Drag: orbit · Shift/right-drag: pan · Scroll: zoom
        </div>
      </div>
    </section>
  );
}
