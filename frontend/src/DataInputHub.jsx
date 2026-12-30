import React, { useCallback, useEffect, useMemo, useState } from "react";
import { Box, Layers, Images, Image, CloudUpload } from "lucide-react";
import TwoDImageUpload from "./TwoDImageUpload.jsx";

const TABS = [
  { id: "nifti", Icon: Box, label: "NIfTI scan" },
  { id: "nrrd-dicom", Icon: Layers, label: "NRRD / DICOM" },
  { id: "convert", Icon: Images, label: "Image to 3D" },
  { id: "two-d", Icon: Image, label: "2D photo" },
];
const SEQUENCES = [
  { id: "t1", label: "T1" },
  { id: "t1ce", label: "T1ce" },
  { id: "t2", label: "T2" },
  { id: "flair", label: "T2-FLAIR" },
];
const IMAGE_EXTENSIONS = [".jpg", ".jpeg", ".png"];
const DEFAULT_VOLUME_EXTENSIONS = [".nii", ".nii.gz", ".nrrd", ".dcm"];
const CASE_ID_PATTERN = /^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$/;

function inferSequenceSlot(filename) {
  const stem = filename.toLowerCase().replace(/\.nii(?:\.gz)?$/i, "");
  const tokens = stem.split(/[^a-z0-9]+/).filter(Boolean);
  if (tokens.includes("seg")) return "seg";
  if (["t2f", "flair", "t2flair"].some((token) => tokens.includes(token))) return "flair";
  if (["t1ce", "t1c", "t1gd"].some((token) => tokens.includes(token))) return "t1ce";
  if (["t1n", "t1"].some((token) => tokens.includes(token))) return "t1";
  if (["t2w", "t2"].some((token) => tokens.includes(token))) return "t2";
  return "skip";
}

function naturalFilenameOrder(left, right) {
  return left.name.localeCompare(right.name, undefined, { numeric: true, sensitivity: "base" });
}

async function apiJson(path, options) {
  const response = await fetch(path, options);
  const body = await response.json().catch(() => ({}));
  if (!response.ok) throw new Error(body.detail ?? `Request failed (${response.status})`);
  return body;
}

function caseRecord(item) {
  return typeof item === "string" ? { case_id: item } : (item ?? {});
}

function caseIdentifier(item) {
  const record = caseRecord(item);
  return String(record.case_id ?? record.id ?? "");
}

function normalizeExtension(extension) {
  const value = String(extension).trim().toLowerCase();
  return value && value.startsWith(".") ? value : `.${value}`;
}

function hasExtension(file, extensions) {
  const name = file.name.toLowerCase();
  return extensions.some((extension) => name.endsWith(normalizeExtension(extension)));
}

function formatMb(value) {
  return Number.isFinite(Number(value)) ? `${Number(value)} MB` : "—";
}

function defaultSpacingValues(value) {
  if (Array.isArray(value)) return { x: value[0], y: value[1], z: value[2] };
  if (value && typeof value === "object") {
    return {
      x: value.x ?? value.spacing_x_mm ?? value.spacing_x,
      y: value.y ?? value.spacing_y_mm ?? value.spacing_y,
      z: value.z ?? value.spacing_z_mm ?? value.spacing_z,
    };
  }
  if (value != null) return { x: value, y: value, z: value };
  return {};
}

function FileSummary({ file }) {
  if (!file) return null;
  return <small className="data-file-summary">{file.name} · {(file.size / (1024 * 1024)).toFixed(2)} MB</small>;
}

export default function DataInputHub({ onPrefillGlassBox, onCasesChanged }) {
  const [activeTab, setActiveTab] = useState("nifti");
  const [config, setConfig] = useState(null);
  const [configError, setConfigError] = useState("");
  const [cases, setCases] = useState([]);
  const [casesLoading, setCasesLoading] = useState(true);
  const [error, setError] = useState("");
  const [success, setSuccess] = useState("");
  const [busy, setBusy] = useState(false);
  const [busyCase, setBusyCase] = useState("");
  const [confirmDelete, setConfirmDelete] = useState("");
  const [inspection, setInspection] = useState(null);
  const [segSchema, setSegSchema] = useState("generic");
  const [uploadCaseId, setUploadCaseId] = useState("");
  const [scanFormat, setScanFormat] = useState("nrrd");
  const [autoPreprocess, setAutoPreprocess] = useState(false);
  const [volumeFiles, setVolumeFiles] = useState({ t1: null, t1ce: null, t2: null, flair: null, seg: null });
  const [mappingCandidates, setMappingCandidates] = useState([]);
  const [multiFileDragging, setMultiFileDragging] = useState(false);
  const [dicomFiles, setDicomFiles] = useState({ t1: [], t1ce: [], t2: [], flair: [] });
  const [conversionForm, setConversionForm] = useState({
    case_id: "",
    conversion_mode: "single_image_pseudo_3d",
    spacing_x_mm: "1.0",
    spacing_y_mm: "1.0",
    spacing_z_mm: "1.0",
    depth_slices: "21",
    extrusion_mode: "template_brain",
    depth_mode: "auto_isotropic",
  });
  const [conversionImage, setConversionImage] = useState(null);
  const [conversionSlices, setConversionSlices] = useState([]);
  const [conversionModalityImages, setConversionModalityImages] = useState({ t1: null, t1ce: null, t2: null, flair: null });
  const [useSeparateModalityImages, setUseSeparateModalityImages] = useState(false);
  const [lastSubmission, setLastSubmission] = useState(null);

  const uploadConfig = config?.upload_3d;
  const convertConfig = config?.convert_2d_to_3d;
  const supportedExtensions = useMemo(() => {
    const configured = uploadConfig?.supported_extensions;
    return Array.isArray(configured) && configured.length
      ? configured.map(normalizeExtension)
      : DEFAULT_VOLUME_EXTENSIONS;
  }, [uploadConfig]);
  const spacingDefaults = useMemo(() => defaultSpacingValues(convertConfig?.default_spacing_mm), [convertConfig]);

  const refreshCases = useCallback(async () => {
    setCasesLoading(true);
    try {
      const payload = await apiJson("/api/cases");
      const listedCases = Array.isArray(payload.cases) ? payload.cases : [];
      setCases(listedCases.filter((item) => CASE_ID_PATTERN.test(caseIdentifier(item))));
    } finally {
      setCasesLoading(false);
    }
  }, []);

  useEffect(() => {
    let active = true;
    apiJson("/api/config")
      .then((payload) => {
        if (active) setConfig(payload);
      })
      .catch((requestError) => {
        if (active) setConfigError(requestError.message);
      });
    refreshCases().catch((requestError) => {
      if (active) setError(requestError.message);
    });
    return () => { active = false; };
  }, [refreshCases]);

  useEffect(() => {
    if (!convertConfig) return;
    setConversionForm((current) => ({
      ...current,
      spacing_x_mm: current.spacing_x_mm || (spacingDefaults.x == null ? "" : String(spacingDefaults.x)),
      spacing_y_mm: current.spacing_y_mm || (spacingDefaults.y == null ? "" : String(spacingDefaults.y)),
      spacing_z_mm: current.spacing_z_mm || (spacingDefaults.z == null ? "" : String(spacingDefaults.z)),
      depth_slices: current.depth_slices || (convertConfig.default_depth_slices == null ? "" : String(convertConfig.default_depth_slices)),
    }));
  }, [convertConfig, spacingDefaults]);

  const clearNotices = () => {
    setError("");
    setSuccess("");
  };

  function updateVolumeFile(sequence, file) {
    setVolumeFiles((current) => ({ ...current, [sequence]: file ?? null }));
  }

  function mapMultipleVolumeFiles(files) {
    const selected = Array.from(files ?? []);
    const invalid = selected.find((file) => !hasExtension(file, [".nii", ".nii.gz"]));
    if (invalid) {
      setError(`${invalid.name} is not a NIfTI file; multi-file auto-mapping accepts .nii and .nii.gz only.`);
      return;
    }
    const candidates = selected.map((file) => ({ file, slot: inferSequenceSlot(file.name) }));
    setMappingCandidates(candidates);
    setVolumeFiles((current) => {
      const next = { ...current };
      const assigned = new Set();
      for (const candidate of candidates) {
        if (candidate.slot !== "skip" && !next[candidate.slot] && !assigned.has(candidate.slot)) {
          next[candidate.slot] = candidate.file;
          assigned.add(candidate.slot);
        }
      }
      return next;
    });
    if (!candidates.length) setError("Drop or choose NIfTI files to suggest sequence mappings.");
    else setError("");
  }

  function changeCandidateSlot(index, nextSlot) {
    const candidate = mappingCandidates[index];
    if (!candidate) return;
    setVolumeFiles((current) => {
      const next = { ...current };
      if (candidate.slot !== "skip" && next[candidate.slot] === candidate.file) next[candidate.slot] = null;
      if (nextSlot !== "skip") next[nextSlot] = candidate.file;
      return next;
    });
    setMappingCandidates((current) => current.map((item, itemIndex) => itemIndex === index ? { ...item, slot: nextSlot } : item));
  }

  function validateVolumeFiles(files, format) {
    if (!uploadConfig) return "3D upload limits are unavailable. The backend must provide upload_3d in /api/config.";
    const maxFileMb = Number(uploadConfig.max_file_mb);
    const maxTotalMb = Number(uploadConfig.max_case_total_mb);
    if (!Number.isFinite(maxFileMb) || maxFileMb <= 0 || !Number.isFinite(maxTotalMb) || maxTotalMb <= 0) {
      return "The backend returned invalid 3D upload limits.";
    }
    const totalMb = files.reduce((total, file) => total + file.size / (1024 * 1024), 0);
    const oversized = files.find((file) => file.size > maxFileMb * 1024 * 1024);
    if (oversized) return `${oversized.name} exceeds the ${formatMb(maxFileMb)} per-file limit.`;
    if (totalMb > maxTotalMb) return `Selected files total ${totalMb.toFixed(2)} MB; the case limit is ${formatMb(maxTotalMb)}.`;

    const expectedExtensions = format === "nifti" ? [".nii", ".nii.gz"] : format === "nrrd" ? [".nrrd"] : [".dcm"];
    for (const file of files) {
      if (!hasExtension(file, expectedExtensions)) {
        return `${file.name} does not match the selected ${format.toUpperCase()} format.`;
      }
      if (!hasExtension(file, supportedExtensions)) {
        return `${file.name} is not in the configured supported extensions (${supportedExtensions.join(", ")}).`;
      }
    }
    if (format === "dicom") {
      const maxCount = Number(uploadConfig.max_dicom_files_per_sequence);
      if (!Number.isFinite(maxCount) || maxCount < 1) return "The backend returned an invalid DICOM file-count limit.";
      const tooMany = SEQUENCES.find(({ id }) => (dicomFiles[id] ?? []).length > maxCount);
      if (tooMany) return `${tooMany.label} exceeds the ${maxCount}-file-per-sequence limit.`;
    }
    return "";
  }

  async function submitVolumeUpload(event, format) {
    event.preventDefault();
    clearNotices();
    setLastSubmission(null);
    if (!CASE_ID_PATTERN.test(uploadCaseId.trim())) {
      setError("Case ID must start with a letter or digit and contain only letters, digits, underscore, or hyphen (maximum 64 characters).");
      return;
    }
    const files = format === "dicom"
      ? SEQUENCES.flatMap(({ id }) => dicomFiles[id] ?? [])
      : [...SEQUENCES.map(({ id }) => volumeFiles[id]), volumeFiles.seg].filter(Boolean);
    if (SEQUENCES.some(({ id }) => format === "dicom" ? !(dicomFiles[id]?.length) : !volumeFiles[id])) {
      setError("Provide all four required MRI sequences: T1, T1ce, T2, and T2-FLAIR.");
      return;
    }
    const validationError = validateVolumeFiles(files, format);
    if (validationError) {
      setError(validationError);
      return;
    }
    const form = new FormData();
    form.append("case_id", uploadCaseId.trim());
    form.append("scan_format", format);
    form.append("auto_preprocess", String(autoPreprocess));
    if (format === "dicom") {
      SEQUENCES.forEach(({ id }) => (dicomFiles[id] ?? []).forEach((file) => form.append(`${id}_files`, file, file.name)));
    } else {
      SEQUENCES.forEach(({ id }) => form.append(id, volumeFiles[id], volumeFiles[id].name));
      if (volumeFiles.seg) {
        form.append("seg", volumeFiles.seg, volumeFiles.seg.name);
        form.append("segmentation_schema", segSchema);
      }
    }
    setBusy(true);
    try {
      const result = await apiJson("/api/cases/upload", { method: "POST", body: form });
      setLastSubmission({ kind: "upload", result });
      setSuccess(`Uploaded case ${result.case_id ?? uploadCaseId.trim()}. Provenance: ${result.source_kind}; benchmark exclusion: ${String(result.exclude_from_clinical_benchmarks)}.`);
      await refreshCases();
      await onCasesChanged?.();
    } catch (requestError) {
      setError(requestError.message);
    } finally {
      setBusy(false);
    }
  }

  function updateConversionField(name, value) {
    setConversionForm((current) => ({ ...current, [name]: value }));
  }

  function receiveTwoDImage(file) {
    if (!file) return;
    setConversionImage(file);
    setUseSeparateModalityImages(false);
    setConversionForm((current) => ({
      ...current,
      conversion_mode: "single_image_pseudo_3d",
      case_id: current.case_id || file.name.replace(/\.[^.]+$/, "").replace(/[^a-zA-Z0-9_-]+/g, "_").replace(/^_+|_+$/g, "").slice(0, 64),
    }));
    setActiveTab("convert");
    clearNotices();
    setSuccess("Image ready in Image → 3D. Review the settings if needed.");
  }

  async function submitConversion(event) {
    event.preventDefault();
    clearNotices();
    setLastSubmission(null);
    if (!convertConfig) {
      setError("2D-to-3D conversion limits are unavailable. The backend must provide convert_2d_to_3d in /api/config.");
      return;
    }
    const effectiveCaseId = conversionForm.case_id.trim() || `scan_${Date.now()}`;
    if (!CASE_ID_PATTERN.test(effectiveCaseId)) {
      setError("Use letters, digits, underscore, or hyphen for the case name (maximum 64 characters).");
      return;
    }
    const isStack = conversionForm.conversion_mode === "multi_slice_stack";
    const isSeparateModalities = !isStack && useSeparateModalityImages;
    const files = isStack
      ? [...conversionSlices].sort(naturalFilenameOrder)
      : isSeparateModalities
        ? SEQUENCES.map(({ id }) => conversionModalityImages[id]).filter(Boolean)
        : (conversionImage ? [conversionImage] : []);
    if (isSeparateModalities && SEQUENCES.some(({ id }) => !conversionModalityImages[id])) {
      setError("Choose one image for each of T1, T1ce, T2, and T2-FLAIR, or switch to a single image.");
      return;
    }
    if (!files.length) {
      setError(isStack ? "Choose an ordered stack of image slices." : "Choose a JPG, JPEG, or PNG image.");
      return;
    }
    const maxImageMb = Number(convertConfig.max_image_mb);
    const maxTotalMb = Number(convertConfig.max_case_total_mb ?? uploadConfig?.max_case_total_mb);
    if (!Number.isFinite(maxImageMb) || maxImageMb <= 0 || !Number.isFinite(maxTotalMb) || maxTotalMb <= 0) {
      setError("The backend returned invalid conversion upload limits.");
      return;
    }
    const oversized = files.find((file) => file.size > maxImageMb * 1024 * 1024);
    if (oversized) {
      setError(`${oversized.name} exceeds the ${formatMb(maxImageMb)} conversion image limit.`);
      return;
    }
    const totalMb = files.reduce((total, file) => total + file.size / (1024 * 1024), 0);
    if (totalMb > maxTotalMb) {
      setError(`Selected images total ${totalMb.toFixed(2)} MB; the case limit is ${formatMb(maxTotalMb)}.`);
      return;
    }
    const invalidImage = files.find((file) => !hasExtension(file, IMAGE_EXTENSIONS));
    if (invalidImage) {
      setError(`${invalidImage.name} is not a supported JPG, JPEG, or PNG image.`);
      return;
    }
    if (isStack) {
      const minSlices = Number(convertConfig.min_stack_slices);
      const maxSlices = Number(convertConfig.max_stack_slices);
      if (files.length < minSlices || files.length > maxSlices) {
        setError(`A slice stack requires ${minSlices} to ${maxSlices} images.`);
        return;
      }
    }
    const maximumPixels = Number(convertConfig.max_pixels);
    if (!Number.isFinite(maximumPixels) || maximumPixels < 1) {
      setError("The backend returned an invalid conversion pixel limit.");
      return;
    }
    const minimumDimension = Number(convertConfig.min_dimension_px);
    if (Number.isFinite(minimumDimension) && minimumDimension > 0 && typeof createImageBitmap === "function") {
      try {
        for (const file of files) {
          const bitmap = await createImageBitmap(file);
          const shortDimension = Math.min(bitmap.width, bitmap.height);
          const pixelCount = bitmap.width * bitmap.height;
          bitmap.close();
          if (shortDimension < minimumDimension) {
            setError(`${file.name} is smaller than the configured ${minimumDimension} px minimum dimension.`);
            return;
          }
          if (pixelCount > maximumPixels) {
            setError(`${file.name} contains ${pixelCount} pixels; the configured maximum is ${maximumPixels}.`);
            return;
          }
        }
      } catch {
        setError("One or more selected images could not be read for dimension validation.");
        return;
      }
    }
    const minSpacing = Number(convertConfig.min_spacing_mm ?? 0.05);
    const maxSpacing = Number(convertConfig.max_spacing_mm ?? 20);
    const spacingFields = ["spacing_x_mm", "spacing_y_mm", "spacing_z_mm"];
    if (spacingFields.some((name) => {
      const value = Number(conversionForm[name]);
      return !Number.isFinite(value) || value < minSpacing || value > maxSpacing;
    })) {
      setError(`Assumed spacing must be within ${minSpacing}–${maxSpacing} mm on each axis.`);
      return;
    }
    const selectedDepthMode = ["ellipsoidal_prior", "template_brain"].includes(conversionForm.extrusion_mode)
      ? conversionForm.depth_mode
      : "manual";
    if (!isStack && selectedDepthMode === "manual") {
      const depth = Number(conversionForm.depth_slices);
      const minDepth = Number(convertConfig.min_depth_slices);
      const maxDepth = Number(convertConfig.max_depth_slices);
      if (!Number.isInteger(depth) || depth < minDepth || depth > maxDepth || depth % 2 !== 1) {
        setError(`Pseudo-depth must be an odd integer between ${minDepth} and ${maxDepth} slices.`);
        return;
      }
    }
    const form = new FormData();
    form.append("case_id", effectiveCaseId);
    form.append("conversion_mode", conversionForm.conversion_mode);
    for (const field of spacingFields) form.append(field, conversionForm[field]);
    if (!isStack) {
      form.append("extrusion_mode", conversionForm.extrusion_mode);
      form.append("depth_mode", selectedDepthMode);
      if (selectedDepthMode === "manual") form.append("depth_slices", conversionForm.depth_slices);
    }
    form.append("auto_preprocess", String(autoPreprocess));
    if (isStack) {
      files.forEach((file) => form.append("slices", file, file.name));
    } else if (isSeparateModalities) {
      SEQUENCES.forEach(({ id }) => form.append(id, conversionModalityImages[id], conversionModalityImages[id].name));
    } else {
      form.append("image", conversionImage, conversionImage.name);
    }
    setBusy(true);
    try {
      const result = await apiJson("/api/cases/convert-2d-to-3d", { method: "POST", body: form });
      setLastSubmission({ kind: "conversion", result });
      setSuccess(`Created ${result.case_id ?? effectiveCaseId}. ${result.exclude_from_clinical_benchmarks ? "This estimated volume is excluded from clinical benchmarks." : ""}`);
      await refreshCases();
      await onCasesChanged?.();
    } catch (requestError) {
      setError(requestError.message);
    } finally {
      setBusy(false);
    }
  }

  async function inspectManifest(item) {
    const caseId = caseIdentifier(item);
    if (!caseId) return;
    clearNotices();
    setBusyCase(caseId);
    try {
      const [manifestResult, stagesResult] = await Promise.allSettled([
        apiJson(`/api/cases/${encodeURIComponent(caseId)}/manifest`),
        apiJson(`/api/cases/${encodeURIComponent(caseId)}/stages`),
      ]);
      if (manifestResult.status === "rejected") throw manifestResult.reason;
      const response = manifestResult.value;
      const manifest = response.manifest ?? response;
      const stages = stagesResult.status === "fulfilled" ? stagesResult.value.stages ?? [] : [];
      setInspection({
        caseId,
        manifest,
        stages,
        stagesError: stagesResult.status === "rejected" ? stagesResult.reason.message : "",
      });
      onPrefillGlassBox?.(caseId, manifest);
      setSuccess(`Loaded ${caseId} manifest and opened viewer with available inputs prefilled.`);
    } catch (requestError) {
      setError(requestError.message);
    } finally {
      setBusyCase("");
    }
  }

  async function deleteCase(caseId) {
    clearNotices();
    setBusyCase(caseId);
    try {
      await apiJson(`/api/cases/${encodeURIComponent(caseId)}?confirm=true`, { method: "DELETE" });
      setConfirmDelete("");
      if (inspection?.caseId === caseId) setInspection(null);
      setSuccess(`Deleted case ${caseId}.`);
      await refreshCases();
      await onCasesChanged?.(caseId);
    } catch (requestError) {
      setError(requestError.message);
    } finally {
      setBusyCase("");
    }
  }

  const uploadLimitText = uploadConfig
    ? `${formatMb(uploadConfig.max_file_mb)} per file · ${formatMb(uploadConfig.max_case_total_mb)} per case · ${supportedExtensions.join(", ")}`
    : "3D upload configuration unavailable";
  const schemaPicker = volumeFiles.seg && <label className="data-field">Mask labels
    <select value={segSchema} onChange={(event) => setSegSchema(event.target.value)}>
      <option value="generic">Generic / unknown labels</option>
      <option value="brats_2020">BraTS 2020 (1 core, 2 edema, 4 enhancing)</option>
    </select>
  </label>;
  const uploadCaseIdValid = !uploadCaseId || CASE_ID_PATTERN.test(uploadCaseId);
  const conversionCaseIdValid = !conversionForm.case_id || CASE_ID_PATTERN.test(conversionForm.case_id);

  return (
    <section className="data-hub">
      <div className="bp-title"><h2>Upload scan</h2><p>Choose a format to import scans or analyze an image on this device.</p></div>
      {(error || configError) && <div className="error-banner" role="alert"><strong>{error ? "Data input request failed" : "Configuration unavailable"}</strong><pre>{error || configError}</pre></div>}
      {success && <div className="data-hub-success" role="status">{success}</div>}
      {lastSubmission?.result?.seg_unique_labels && <p className="data-hub-note">Observed non-zero segmentation label IDs: [{lastSubmission.result.seg_unique_labels.join(", ")}].</p>}
      {lastSubmission?.result?.benchmark_command_template && <section className="data-benchmark-command"><strong>Local benchmark CLI template (not executed)</strong><p>Replace the prediction path with your independently generated prediction. Pseudo-3D cases are refused by the benchmark CLI.</p><pre>{lastSubmission.result.benchmark_command_template}</pre></section>}
      {!config && !configError && <p className="data-hub-note" role="status">Loading upload configuration…</p>}
      {config && (!uploadConfig || !convertConfig) && <p className="data-hub-note">The current API config does not yet include all unified upload settings. The corresponding forms will remain unavailable until the backend provides them.</p>}

      <div className="data-hub-tabs" role="tablist" aria-label="Data input methods">
        {TABS.map((tab) => (
          <button
            key={tab.id}
            id={`data-tab-${tab.id}`}
            type="button"
            role="tab"
            aria-selected={activeTab === tab.id}
            aria-controls={`data-panel-${tab.id}`}
            className={activeTab === tab.id ? "data-hub-tab active" : "data-hub-tab"}
            onClick={() => { setActiveTab(tab.id); clearNotices(); }}
          ><tab.Icon size={19}/>{tab.label}</button>
        ))}
      </div>

      <div id={`data-panel-${activeTab}`} role="tabpanel" aria-labelledby={`data-tab-${activeTab}`} className="data-hub-panel">
        {activeTab === "nifti" && <section className="viewer-card data-form-card">
          <div className="viewer-toolbar"><span>NIfTI sequences</span><span className="toolbar-tag">{uploadLimitText}</span></div>
          <p className="data-form-intro">Choose the four MRI sequences and optional segmentation; BraTS scans are typically pre-aligned at 1 mm³, so verify the source metadata.</p>
          <form onSubmit={(event) => submitVolumeUpload(event, "nifti")}>
            <div className={`data-multi-drop-zone${multiFileDragging ? " dragging" : ""}`} onDragOver={(event) => { event.preventDefault(); setMultiFileDragging(true); }} onDragLeave={() => setMultiFileDragging(false)} onDrop={(event) => { event.preventDefault(); setMultiFileDragging(false); mapMultipleVolumeFiles(event.dataTransfer.files); }}>
              <CloudUpload size={30}/><strong>Drop NIfTI files here</strong>
              <span>Review the suggested sequence for each file before uploading.</span>
              <label className="bp-browse">Browse files<input type="file" accept=".nii,.nii.gz" multiple onChange={(event) => mapMultipleVolumeFiles(event.target.files)} /></label>
            </div>
            {mappingCandidates.length > 0 && <div className="data-mapping-list" aria-label="Editable filename mapping suggestions">{mappingCandidates.map((candidate, index) => <label key={`${candidate.file.name}-${index}`}><span>{candidate.file.name}</span><select value={candidate.slot} onChange={(event) => changeCandidateSlot(index, event.target.value)}><option value="skip">Do not map</option><option value="t1">T1</option><option value="t1ce">T1ce</option><option value="t2">T2</option><option value="flair">T2-FLAIR</option><option value="seg">Segmentation mask</option></select></label>)}</div>}
            <div className="data-form-grid">
              <label className="data-field">Case ID<input value={uploadCaseId} onChange={(event) => setUploadCaseId(event.target.value)} placeholder="e.g. BraTS_001" pattern="[A-Za-z0-9][A-Za-z0-9_-]{0,63}" maxLength={64} required />{uploadCaseId && <small className={uploadCaseIdValid ? "data-valid" : "data-invalid"}>{uploadCaseIdValid ? "Valid local case ID" : "Use letters/digits first, then letters, digits, _ or - (max 64)."}</small>}</label>
              {SEQUENCES.map(({ id, label }) => <label className="data-field" key={id}>{label} volume<input type="file" accept=".nii,.nii.gz" onChange={(event) => updateVolumeFile(id, event.target.files?.[0])} required={!volumeFiles[id]} /><FileSummary file={volumeFiles[id]} /></label>)}
              <label className="data-field">Optional segmentation<input type="file" accept=".nii,.nii.gz" onChange={(event) => updateVolumeFile("seg", event.target.files?.[0])} /><FileSummary file={volumeFiles.seg} /></label>
              {schemaPicker}
            </div>
            <AutoPreprocess value={autoPreprocess} onChange={setAutoPreprocess} />
            <div className="data-form-actions"><button className="primary-action" type="submit" disabled={busy || !uploadConfig}>{busy ? "Uploading…" : "Upload NIfTI case"}</button><span>{uploadConfig ? `Maximum ${Number(uploadConfig.max_file_mb)} MB per file.` : "Waiting for 3D upload configuration."}</span></div>
          </form>
        </section>}

        {activeTab === "nrrd-dicom" && <section className="viewer-card data-form-card">
          <div className="viewer-toolbar"><span>NRRD or single-series DICOM</span><span className="toolbar-tag">{uploadLimitText}</span></div>
          <p className="data-form-intro">NRRD requires mm and LPS/RAS headers; DICOM must be single-series, single-frame, and uncompressed.</p>
          <div className="data-format-switch" role="group" aria-label="Input format">
            <button type="button" className={scanFormat === "nrrd" ? "selected" : ""} onClick={() => setScanFormat("nrrd")}>NRRD volumes</button>
            <button type="button" className={scanFormat === "dicom" ? "selected" : ""} onClick={() => setScanFormat("dicom")}>DICOM series</button>
          </div>
          <form onSubmit={(event) => submitVolumeUpload(event, scanFormat)}>
            <div className="data-form-grid">
              <label className="data-field">Case ID<input value={uploadCaseId} onChange={(event) => setUploadCaseId(event.target.value)} placeholder="e.g. local_case_001" pattern="[A-Za-z0-9][A-Za-z0-9_-]{0,63}" maxLength={64} required />{uploadCaseId && <small className={uploadCaseIdValid ? "data-valid" : "data-invalid"}>{uploadCaseIdValid ? "Valid local case ID" : "Use letters/digits first, then letters, digits, _ or - (max 64)."}</small>}</label>
              {SEQUENCES.map(({ id, label }) => <label className="data-field" key={id}>{label} {scanFormat === "dicom" ? "single-series sequence" : "NRRD volume"}
                {scanFormat === "dicom" ? <>
                  <small>Folder picker (one sequence folder):</small>
                  <input type="file" accept=".dcm,application/dicom" multiple webkitdirectory="" directory="" onChange={(event) => setDicomFiles((current) => ({ ...current, [id]: Array.from(event.target.files ?? []) }))} />
                  <small>Or use the multi-file fallback:</small>
                  <input type="file" accept=".dcm,application/dicom" multiple onChange={(event) => setDicomFiles((current) => ({ ...current, [id]: Array.from(event.target.files ?? []) }))} />
                  <small className="data-file-summary">{dicomFiles[id].length ? `${dicomFiles[id].length} files · ${(dicomFiles[id].reduce((sum, file) => sum + file.size, 0) / (1024 * 1024)).toFixed(2)} MB` : "No DICOM files selected"}{uploadConfig?.max_dicom_files_per_sequence ? ` · max ${uploadConfig.max_dicom_files_per_sequence}` : ""}</small>
                </> : <><input type="file" accept=".nrrd" onChange={(event) => updateVolumeFile(id, event.target.files?.[0])} required /><FileSummary file={volumeFiles[id]} /></>}
              </label>)}
              {scanFormat === "nrrd" && <label className="data-field">Optional segmentation<input type="file" accept=".nrrd" onChange={(event) => updateVolumeFile("seg", event.target.files?.[0])} /><FileSummary file={volumeFiles.seg} /></label>}
              {scanFormat === "nrrd" && schemaPicker}
            </div>
            <AutoPreprocess value={autoPreprocess} onChange={setAutoPreprocess} />
            <div className="data-form-actions"><button className="primary-action" type="submit" disabled={busy || !uploadConfig}>{busy ? "Uploading…" : `Upload ${scanFormat === "dicom" ? "DICOM" : "NRRD"} case`}</button><span>{scanFormat === "dicom" && uploadConfig?.max_dicom_files_per_sequence ? `Single-series, single-frame, uncompressed DICOM only · max ${uploadConfig.max_dicom_files_per_sequence} files per sequence.` : scanFormat === "nrrd" ? "Strict mm units + LPS/RAS orientation header validation is enforced." : "Each modality is stored as a separate sequence."}</span></div>
          </form>
        </section>}

        {activeTab === "convert" && <section className="viewer-card data-form-card conversion-card">
          <div className="viewer-toolbar"><span>{conversionForm.conversion_mode === "single_image_pseudo_3d" ? "Single Image → 3D" : "Image Stack → 3D"}</span><span className="toolbar-tag">{conversionForm.conversion_mode === "single_image_pseudo_3d" ? "Estimated shape" : "Stack conversion"}</span></div>
          <form onSubmit={submitConversion}>
            <div className="data-format-switch" role="group" aria-label="Conversion source mode">
              <button type="button" className={conversionForm.conversion_mode === "single_image_pseudo_3d" ? "selected" : ""} onClick={() => updateConversionField("conversion_mode", "single_image_pseudo_3d")}>Single Image → 3D</button>
              <button type="button" className={conversionForm.conversion_mode === "multi_slice_stack" ? "selected" : ""} onClick={() => updateConversionField("conversion_mode", "multi_slice_stack")}>Image Stack → 3D</button>
            </div>
            <div className="data-form-grid conversion-essential-grid">
              <label className="data-field">Case Name (optional)<input value={conversionForm.case_id} onChange={(event) => updateConversionField("case_id", event.target.value)} placeholder="my_scan_01" pattern="[A-Za-z0-9][A-Za-z0-9_-]{0,63}" maxLength={64} />{conversionForm.case_id && <small className={conversionCaseIdValid ? "data-valid" : "data-invalid"}>{conversionCaseIdValid ? "Looks good" : "Use letters, digits, _ or - (max 64)."}</small>}</label>
              {conversionForm.conversion_mode === "single_image_pseudo_3d" && (useSeparateModalityImages
                ? <div className="data-field"><strong>Four MRI images selected in Advanced Settings</strong><small>Choose T1, T1ce, T2, and FLAIR below.</small></div>
                : <label className="data-field">Choose Image<input type="file" accept=".jpg,.jpeg,.png,image/jpeg,image/png" onChange={(event) => setConversionImage(event.target.files?.[0] ?? null)} /><FileSummary file={conversionImage} /></label>)}
              {conversionForm.conversion_mode === "multi_slice_stack" && <label className="data-field">Choose Image Stack<input type="file" accept=".jpg,.jpeg,.png,image/jpeg,image/png" multiple onChange={(event) => setConversionSlices(Array.from(event.target.files ?? []).sort(naturalFilenameOrder))} /><small>{conversionSlices.length ? `${conversionSlices.length} images selected` : "Select sequential image slices."}</small></label>}
            </div>
            <p className="conversion-honesty-note">{conversionForm.conversion_mode === "single_image_pseudo_3d" ? (conversionForm.extrusion_mode === "template_brain" ? "Reference 3D brain shape aligned to your 2D image — depth is estimated, not real patient MRI." : "Builds an estimated 3D preview from one image (not a real MRI scan).") : "Builds a 3D volume from ordered 2D slices using assumed spacing."}</p>
            <p className="conversion-resize-note">Large 2D inputs are resized to a maximum {convertConfig?.max_working_side_px ?? 256}px side for CPU safety; originals are kept and assumed in-plane spacing is adjusted.</p>
            <details className="data-advanced-settings">
              <summary>▸ Advanced Settings</summary>
              <div className="data-advanced-grid">
                {conversionForm.conversion_mode === "single_image_pseudo_3d" && <label className="data-checkbox"><input type="checkbox" checked={useSeparateModalityImages} onChange={(event) => setUseSeparateModalityImages(event.target.checked)} />Use 4 separate MRI images (T1, T1ce, T2, FLAIR)</label>}
                {conversionForm.conversion_mode === "single_image_pseudo_3d" && useSeparateModalityImages && SEQUENCES.map(({ id, label }) => <label className="data-field" key={id}>{label}<input type="file" accept=".jpg,.jpeg,.png,image/jpeg,image/png" onChange={(event) => setConversionModalityImages((current) => ({ ...current, [id]: event.target.files?.[0] ?? null }))} /><FileSummary file={conversionModalityImages[id]} /></label>)}
                {[["spacing_x_mm", "X spacing (mm)"], ["spacing_y_mm", "Y spacing (mm)"], ["spacing_z_mm", "Z spacing (mm)"]].map(([key, label]) => <label className="data-field" key={key}>{label}<input type="number" min={convertConfig?.min_spacing_mm ?? 0.05} max={convertConfig?.max_spacing_mm ?? 20} step="any" value={conversionForm[key]} onChange={(event) => updateConversionField(key, event.target.value)} required /><small>Assumed spacing; default 1.0 mm.</small></label>)}
                {conversionForm.conversion_mode === "single_image_pseudo_3d" && ["ellipsoidal_prior", "template_brain"].includes(conversionForm.extrusion_mode) && <label className="data-checkbox"><input type="checkbox" checked={conversionForm.depth_mode === "auto_isotropic"} onChange={(event) => updateConversionField("depth_mode", event.target.checked ? "auto_isotropic" : "manual")} />Auto-match depth to brain size</label>}
                {conversionForm.conversion_mode === "single_image_pseudo_3d" && !(["ellipsoidal_prior", "template_brain"].includes(conversionForm.extrusion_mode) && conversionForm.depth_mode === "auto_isotropic") && <label className="data-field">Slice count<input type="number" min={convertConfig?.min_depth_slices ?? 9} max={convertConfig?.max_depth_slices ?? 63} step="2" value={conversionForm.depth_slices} onChange={(event) => updateConversionField("depth_slices", event.target.value)} required /><small>Use an odd number of slices.</small></label>}
                {conversionForm.conversion_mode === "single_image_pseudo_3d" && <label className="data-field">3D Shape<select value={conversionForm.extrusion_mode} onChange={(event) => updateConversionField("extrusion_mode", event.target.value)} required><option value="template_brain">3D Brain Template (Recommended)</option><option value="ellipsoidal_prior">Rounded Dome</option><option value="gaussian_taper">Soft Fade</option><option value="constant_slab">Flat Stack</option></select></label>}
                <AutoPreprocess value={autoPreprocess} onChange={setAutoPreprocess} />
                {convertConfig && <p className="data-advanced-note">Image limit {formatMb(convertConfig.max_image_mb)} · stacks {convertConfig.min_stack_slices}–{convertConfig.max_stack_slices} images · spacing {convertConfig.min_spacing_mm}–{convertConfig.max_spacing_mm} mm.</p>}
              </div>
            </details>
            <div className="data-form-actions conversion-actions"><button className="primary-action" type="submit" disabled={busy || !convertConfig}>{busy ? "Converting…" : "Convert to 3D"}</button></div>
          </form>
        </section>}

        {activeTab === "two-d" && <TwoDImageUpload onSendTo3D={receiveTwoDImage} />}
      </div>

      <details className="bp-history"><summary>Manage local cases ({cases.length})</summary>
      <section className="viewer-card data-inventory">
        <div className="viewer-toolbar"><span>Case inventory & provenance</span><span className="toolbar-tag">{casesLoading ? "Refreshing…" : `${cases.length} local cases`}</span></div>
        <p className="data-form-intro">Source type, pseudo-3D status, format, and benchmark eligibility come from the case inventory API. Review a manifest before starting preprocessing.</p>
        {cases.length ? <div className="data-case-list">{cases.map((item) => {
          const record = caseRecord(item);
          const caseId = caseIdentifier(item);
          const deleting = confirmDelete === caseId;
          return <article className="data-case-row" key={caseId}>
            <div className="data-case-main"><strong>{caseId || "Unnamed case"}</strong><span>Source: {record.source_kind ?? "Not reported"}</span><span>Format: {record.format ?? "Not reported"}</span><span>Dimensions (z × y × x): {Array.isArray(record.volume_shape_zyx) ? record.volume_shape_zyx.join(" × ") : "Not reported"}</span></div>
            <div className="data-case-badges"><span>{record.source_kind === "real_3d" ? "REAL 3D" : record.source_kind === "converted_2d_stack" ? "2D STACK" : record.source_kind === "pseudo_3d_from_2d" || record.is_pseudo_3d === true ? "PSEUDO-3D · NON-CLINICAL" : "Dimensionality unknown"}</span><span>{record.exclude_from_clinical_benchmarks === true ? "Excluded from clinical benchmarks" : record.exclude_from_clinical_benchmarks === false ? "Benchmark eligible" : "Benchmark status unknown"}</span></div>
            <div className="data-case-actions"><button type="button" className="data-secondary-action" disabled={busyCase === caseId} onClick={() => inspectManifest(item)}>{busyCase === caseId ? "Loading…" : "Open in viewer"}</button>
              {deleting ? <div className="data-delete-confirm" role="alertdialog" aria-label={`Confirm deletion of ${caseId}`}><span>Delete this case and its local artifacts?</span><button type="button" disabled={busyCase === caseId} onClick={() => deleteCase(caseId)}>Confirm delete</button><button type="button" onClick={() => setConfirmDelete("")}>Cancel</button></div> : <button type="button" className="data-delete-action" onClick={() => setConfirmDelete(caseId)}>Delete…</button>}
            </div>
          </article>;
        })}</div> : <p className="muted panel-empty">{casesLoading ? "Loading local cases…" : "No cases are registered yet."}</p>}
        {inspection && <div className="data-manifest-preview"><div className="viewer-toolbar"><span>{inspection.caseId} · manifest and stages</span><button type="button" className="data-close-button" onClick={() => setInspection(null)}>Close</button></div><p>{inspection.stages.length} stage results loaded{inspection.stagesError ? ` · stages unavailable: ${inspection.stagesError}` : ""}</p><details><summary>View manifest JSON</summary><pre>{JSON.stringify(inspection.manifest, null, 2)}</pre></details></div>}
      </section></details>
    </section>
  );
}

function AutoPreprocess({ value, onChange }) {
  return <label className="data-checkbox"><input type="checkbox" checked={value} onChange={(event) => onChange(event.target.checked)} /> Automatically run preprocessing after upload or conversion</label>;
}
