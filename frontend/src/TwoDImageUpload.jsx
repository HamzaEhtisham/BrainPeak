import React, { useEffect, useMemo, useState } from "react";
import ReliefView from "./ReliefView.jsx";

const DISCLAIMER = "Single 2D image analysis only (pixel space). Physical voxel spacing (mm), 3D volume (cm³), and RANO 2.0 measurements require multi-slice volumetric scans (NIfTI, NRRD, or DICOM).";
const RESTART_BACKEND_MESSAGE = "The backend is out of date or missing the 2D upload API/config. Run .\\stop.bat, then .\\start.bat, and reopen this tab.";

const ARTIFACT_LABELS = {
  original: "Original",
  preprocessed: "Preprocessed",
  baseline_mask: "Baseline 2012 Mask",
  upgraded_mask: "Upgraded 2D Mask",
  overlay: "Overlay",
  relief_preview: "Intensity Relief (Visual Only)",
};

async function apiJson(path, options) {
  const response = await fetch(path, options);
  const body = await response.json().catch(() => ({}));
  if (!response.ok) {
    if (response.status === 404 && (path.startsWith("/api/2d/") || path === "/api/config") && body.detail === "Not Found") {
      throw new Error(RESTART_BACKEND_MESSAGE);
    }
    throw new Error(body.detail ?? `Request failed (${response.status})`);
  }
  return body;
}

function formatPercent(value) {
  return value == null ? "—" : `${Number(value).toFixed(2)}%`;
}

function formatIntensity(value) {
  if (!value) return "—";
  return `mean ${value.mean?.toFixed(2) ?? "—"} · SD ${value.std?.toFixed(2) ?? "—"} · min ${value.min ?? "—"} · max ${value.max ?? "—"}`;
}

function formatBox(value) {
  return value ? `x ${value.x}, y ${value.y}, w ${value.w}, h ${value.h} px` : "—";
}

function formatCentroid(value) {
  return value ? `x ${value.cx.toFixed(1)}, y ${value.cy.toFixed(1)} px` : "—";
}

export default function TwoDImageUpload({ onSendTo3D }) {
  const [file, setFile] = useState(null);
  const [dragging, setDragging] = useState(false);
  const [runBaseline, setRunBaseline] = useState(true);
  const [generateRelief, setGenerateRelief] = useState(false);
  const [maxUploadMb, setMaxUploadMb] = useState(null);
  const [maxInputPixels, setMaxInputPixels] = useState(null);
  const [maxWorkingSidePx, setMaxWorkingSidePx] = useState(null);
  const [configStatus, setConfigStatus] = useState("checking");
  const [uploads, setUploads] = useState([]);
  const [result, setResult] = useState(null);
  const [selectedArtifact, setSelectedArtifact] = useState("overlay");
  const [resultView, setResultView] = useState("overlay");
  const [compare, setCompare] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");

  const artifactNames = useMemo(() => Object.keys(result?.artifacts ?? {}), [result]);

  async function refreshUploads() {
    const payload = await apiJson("/api/2d/uploads");
    setUploads(payload.uploads ?? []);
  }

  useEffect(() => {
    apiJson("/api/config")
      .then((config) => {
        const uploadLimit = config.image_2d?.max_upload_size_mb;
        const inputPixelLimit = config.image_2d?.max_input_pixels;
        const workingSideLimit = config.image_2d?.max_working_side_px;
        if (!Number.isInteger(uploadLimit) || uploadLimit < 1 || !Number.isInteger(inputPixelLimit) || inputPixelLimit < 1 || !Number.isInteger(workingSideLimit) || workingSideLimit < 32) {
          throw new Error(RESTART_BACKEND_MESSAGE);
        }
        setMaxUploadMb(uploadLimit);
        setMaxInputPixels(inputPixelLimit);
        setMaxWorkingSidePx(workingSideLimit);
        setConfigStatus("ready");
      })
      .catch((requestError) => {
        setConfigStatus("error");
        setError(requestError.message);
      });
    refreshUploads().catch((requestError) => setError(requestError.message));
  }, []);

  function chooseFile(candidate) {
    setError("");
    if (!candidate) return;
    if (!/\.(jpe?g|png)$/i.test(candidate.name)) {
      setFile(null);
      setError("Choose a .jpg, .jpeg, or .png image.");
      return;
    }
    if (maxUploadMb != null && candidate.size > maxUploadMb * 1024 * 1024) {
      setFile(null);
      setError(`Image exceeds the ${maxUploadMb} MB upload limit.`);
      return;
    }
    setFile(candidate);
  }

  async function analyzeImage(event) {
    event.preventDefault();
    if (configStatus !== "ready") {
      setError(RESTART_BACKEND_MESSAGE);
      return;
    }
    if (!file) {
      setError("Choose or drop a JPG/PNG image first.");
      return;
    }
    setBusy(true);
    setError("");
    try {
      if (typeof createImageBitmap === "function") {
        const bitmap = await createImageBitmap(file);
        const pixelCount = bitmap.width * bitmap.height;
        bitmap.close();
        if (pixelCount > maxInputPixels) {
          setError(`Image contains ${pixelCount} pixels; the configured maximum is ${maxInputPixels}.`);
          return;
        }
      }
      const form = new FormData();
      form.append("file", file, file.name);
      form.append("run_baseline", String(runBaseline));
      form.append("generate_relief", String(generateRelief));
      const analysis = await apiJson("/api/2d/upload", { method: "POST", body: form });
      setResult(analysis);
      setSelectedArtifact(analysis.artifacts.overlay ? "overlay" : "preprocessed");
      setResultView("overlay");
      setCompare(false);
      await refreshUploads();
    } catch (requestError) {
      setError(requestError.message);
    } finally {
      setBusy(false);
    }
  }

  async function loadUpload(uploadId) {
    setError("");
    try {
      const loaded = await apiJson(`/api/2d/uploads/${encodeURIComponent(uploadId)}`);
      setResult(loaded);
      setSelectedArtifact(loaded.artifacts.overlay ? "overlay" : "preprocessed");
      setResultView("overlay");
      setCompare(false);
    } catch (requestError) {
      setError(requestError.message);
    }
  }

  async function deleteUpload(uploadId) {
    setError("");
    try {
      await apiJson(`/api/2d/uploads/${encodeURIComponent(uploadId)}`, { method: "DELETE" });
      if (result?.upload_id === uploadId) setResult(null);
      await refreshUploads();
    } catch (requestError) {
      setError(requestError.message);
    }
  }

  async function sendAnalyzedResultTo3D() {
    if (!result?.artifacts?.original || !onSendTo3D) return;
    setError("");
    try {
      const response = await fetch(result.artifacts.original);
      if (!response.ok) throw new Error(`Could not reload the saved 2D image (${response.status}).`);
      const blob = await response.blob();
      const file = new File([blob], result.original_filename, { type: blob.type || "image/png" });
      onSendTo3D(file);
    } catch (requestError) {
      setError(requestError.message);
    }
  }

  function onDrop(event) {
    event.preventDefault();
    setDragging(false);
    chooseFile(event.dataTransfer.files?.[0]);
  }

  const methods = result?.methods ?? {};
  const baseline = methods.baseline_2012?.available ? methods.baseline_2012 : null;
  const upgraded = methods.upgraded_2d?.available ? methods.upgraded_2d : null;

  return (
    <section className="two-d-workspace">
      <section className="viewer-card two-d-banner" role="note">
        <p className="eyebrow">Separate from 3D scans</p>
        <h3>2D Photo</h3>
        <p>Analyze one JPG/PNG slice offline; measurements stay in pixels with no 3D volume or RANO result.</p>
        <div className="two-d-badges"><span>2D Only</span><span>Offline CPU</span></div>
        <details className="technical-details"><summary>Technical details</summary><p>{DISCLAIMER}</p><p>mode: {`"2d_image_only"`} · volumetric_reconstruction: false · volume_cm3: null · rano_diameters_mm: null</p></details>
      </section>

      {error && <div className="error-banner" role="alert"><strong>2D upload request failed</strong><pre>{error}</pre></div>}

      <div className="two-d-layout">
        <div className="two-d-main-column">
          <section className="viewer-card">
            <div className="viewer-toolbar"><span>Upload a 2D image</span><span className="toolbar-tag">JPG · JPEG · PNG</span></div>
            <form onSubmit={analyzeImage}>
              <label
                className={`drop-zone${dragging ? " dragging" : ""}`}
                onDragOver={(event) => { event.preventDefault(); setDragging(true); }}
                onDragLeave={() => setDragging(false)}
                onDrop={onDrop}
              >
                <strong>Drag an image here or choose a file</strong>
                <span>2D slice only{configStatus === "checking" ? " · checking upload limit…" : configStatus === "ready" ? ` · max ${maxUploadMb} MB · analysis resized to ${maxWorkingSidePx}px per side; original kept` : " · upload limit unavailable; restart the backend"}</span>
                <input type="file" accept=".jpg,.jpeg,.png,image/jpeg,image/png" onChange={(event) => chooseFile(event.target.files?.[0])} />
                {file && <small>Selected: {file.name} · {(file.size / (1024 * 1024)).toFixed(2)} MB</small>}
              </label>
              <details className="technical-details two-d-optional-processing">
                <summary>Optional processing</summary>
                <div className="two-d-options">
                  <label><input type="checkbox" checked={runBaseline} onChange={(event) => setRunBaseline(event.target.checked)} /> Compare with 2012 baseline</label>
                  <label><input type="checkbox" checked={generateRelief} onChange={(event) => setGenerateRelief(event.target.checked)} /> Save intensity-relief preview</label>
                </div>
              </details>
              <div className="two-d-actions"><button className="primary-action" type="submit" disabled={busy || !file || configStatus !== "ready"}>{busy ? "Analyzing…" : "Analyze Image"}</button>{file && onSendTo3D && <button className="two-d-handoff" type="button" onClick={() => onSendTo3D(file)}>Send to Image → 3D</button>}<span className="muted">Images are processed and stored locally.</span></div>
            </form>
          </section>

          <section className="viewer-card two-d-results">
            <div className="viewer-toolbar"><span>2D Analysis Results</span><span className="toolbar-tag">Pixel measurements only</span></div>
            {!result ? <p className="muted panel-empty">Choose an image to see its 2D-only results here.</p> : <>
              <div className="two-d-result-meta">
                <strong>{result.original_filename}</strong>
                {onSendTo3D && <button className="two-d-handoff" type="button" onClick={sendAnalyzedResultTo3D}>Send to Image → 3D</button>}
                <span>{result.dimensions.width_px} × {result.dimensions.height_px} analysis px · {result.original_format}{result.downsampled_for_cpu && result.original_dimensions ? ` · resized from ${result.original_dimensions.width_px} × ${result.original_dimensions.height_px} px` : ""}</span>
                <p className="two-d-short-notice">Pixel-space analysis only. No physical volume or RANO measurement.</p>
                <details className="technical-details"><summary>Technical details</summary><p>{result.disclaimer}</p><p>mode: {result.mode} · volumetric_reconstruction: {String(result.volumetric_reconstruction)} · volume_cm3: {String(result.volume_cm3)} · rano_diameters_mm: {String(result.rano_diameters_mm)}</p>{result.relief_preview_title && <p>{result.relief_preview_title}</p>}</details>
              </div>
              <div className="two-d-stage-switcher" role="group" aria-label="2D image and relief view">
                <button className={resultView === "overlay" ? "selected" : ""} onClick={() => setResultView("overlay")}>2D Overlay</button>
                <button className={resultView === "relief" ? "selected" : ""} title="Pixel brightness is shown as topographic height, not anatomical depth." onClick={() => setResultView("relief")}>Brightness 3D</button>
              </div>
              {resultView === "relief" ? <ReliefView
                imageUrl={result.artifacts.preprocessed ?? result.artifacts.original}
                maskUrl={(selectedArtifact === "baseline_mask" ? result.artifacts.baseline_mask : result.artifacts.upgraded_mask) ?? null}
                title="2D Image Mode · 2.5D Intensity Surface Relief"
                subtitle="Height follows pixel brightness; this remains a 2D-only analysis."
              /> : <>
                <details className="technical-details two-d-more-stages">
                  <summary>More result images</summary>
                  <div className="two-d-stage-switcher" role="group" aria-label="2D result image stage">
                    {artifactNames.map((name) => <button key={name} className={selectedArtifact === name ? "selected" : ""} onClick={() => { setSelectedArtifact(name); setCompare(false); }}>{ARTIFACT_LABELS[name] ?? name}</button>)}
                  </div>
                </details>
                <div className="two-d-preview">
                  {compare && baseline ? <div className="two-d-comparison">
                    <figure><figcaption>Mustaqeem 2012 Baseline Mask · pixels</figcaption><img src={result.artifacts.baseline_mask} alt="2012 baseline binary mask in pixel space" /></figure>
                    <figure><figcaption>Upgraded 2D Candidate Mask · pixels</figcaption><img src={result.artifacts.upgraded_mask} alt="Upgraded 2D candidate mask in pixel space" /></figure>
                  </div> : result.artifacts[selectedArtifact] ? <img src={result.artifacts[selectedArtifact]} alt={`${ARTIFACT_LABELS[selectedArtifact] ?? selectedArtifact} 2D image artifact`} /> : <p className="muted">This artifact was not generated for this upload.</p>}
                </div>
                {baseline && <button className="compare-button" onClick={() => setCompare((value) => !value)}>{compare ? "Show selected stage" : "Compare baseline and upgraded masks"}</button>}
              </>}
              <details className="two-d-metric-wrap">
                <summary>Pixel measurements</summary>
                <h4>Pixel-space metrics (no physical units)</h4>
                <div className="two-d-table-scroll"><table className="two-d-metrics"><thead><tr><th>Metric</th><th>Mustaqeem 2012 Baseline</th><th>Upgraded 2D</th></tr></thead><tbody>
                  <MetricRow label="Detected regions" baseline={baseline?.detected_region_count} upgraded={upgraded?.detected_region_count} />
                  <MetricRow label="Mask area (px)" baseline={baseline?.area_px} upgraded={upgraded?.area_px} />
                  <MetricRow label="Image area (%)" baseline={formatPercent(baseline?.image_area_pct)} upgraded={formatPercent(upgraded?.image_area_pct)} />
                  <MetricRow label="Foreground area (%)" baseline={formatPercent(baseline?.foreground_area_pct)} upgraded={formatPercent(upgraded?.foreground_area_pct)} />
                  <MetricRow label="Largest bounding box" baseline={formatBox(baseline?.largest_region_bbox_px)} upgraded={formatBox(upgraded?.largest_region_bbox_px)} />
                  <MetricRow label="Largest centroid" baseline={formatCentroid(baseline?.largest_region_centroid_px)} upgraded={formatCentroid(upgraded?.largest_region_centroid_px)} />
                  <MetricRow label="Inside-mask intensity (0–255)" baseline={formatIntensity(baseline?.intensity_inside_mask_0_255)} upgraded={formatIntensity(upgraded?.intensity_inside_mask_0_255)} />
                  <MetricRow label="Outside-mask intensity (0–255)" baseline={formatIntensity(baseline?.intensity_outside_mask_0_255)} upgraded={formatIntensity(upgraded?.intensity_outside_mask_0_255)} />
                  <MetricRow label="Runtime (ms)" baseline={baseline?.runtime_ms?.toFixed(2) ?? "—"} upgraded={upgraded?.runtime_ms?.toFixed(2) ?? "—"} />
                </tbody></table></div>
                <p className="muted">The upgraded mask is a deterministic intensity-threshold candidate, not a tumor diagnosis. These measurements are pixels only.</p>
              </details>
            </>}
          </section>
        </div>

        <aside className="viewer-card recent-uploads">
          <div className="viewer-toolbar"><span>Recent 2D Uploads</span><span className="toolbar-tag">Local only</span></div>
          {uploads.length ? <ul>{uploads.map((item) => <li key={item.upload_id}>
            <button className="upload-name" onClick={() => loadUpload(item.upload_id)}><strong>{item.original_filename}</strong><small>{item.dimensions.width_px} × {item.dimensions.height_px} analysis px{item.downsampled_for_cpu && item.original_dimensions ? ` · from ${item.original_dimensions.width_px} × ${item.original_dimensions.height_px}` : ""} · {new Date(item.created_at).toLocaleString()}</small><small>2D analysis · pixel space only</small></button>
            <button className="delete-upload" onClick={() => deleteUpload(item.upload_id)} aria-label={`Delete ${item.original_filename}`}>Delete</button>
          </li>)}</ul> : <p className="muted panel-empty">No 2D uploads saved yet.</p>}

        </aside>
      </div>
    </section>
  );
}

function MetricRow({ label, baseline, upgraded }) {
  return <tr><th scope="row">{label}</th><td>{baseline ?? "—"}</td><td>{upgraded ?? "—"}</td></tr>;
}
