import React, { useCallback, useEffect, useRef, useState } from "react";
import { createRoot } from "react-dom/client";
import "./styles.css";
import DataInputHub from "./DataInputHub.jsx";

import ThreeDViewer from "./ThreeDViewer.jsx";

import { LayoutGrid, UploadCloud, ScanLine, Plus, ChevronRight, ShieldCheck, Monitor, FolderOpen, ArrowLeft } from "lucide-react";
import CaseLibrary, { caseInfo } from "./CaseLibrary.jsx";
import "./brainpeak.css";

import PublishedViewer from "./PublishedViewer.jsx";
import publishedCases from "./publishedCases.json";

const published = window.location.hostname.endsWith(".workers.dev") || import.meta.env.VITE_PUBLISHED_LIBRARY === "true";
const PANELS = [
  { id: "Dashboard", label: "Overview", Icon: LayoutGrid },
  { id: "Data Input / Upload", label: "Upload scan", Icon: UploadCloud },
  { id: "GlassBox Viewer", label: "Viewer", Icon: ScanLine },
].filter(panel => !published || panel.id !== "Data Input / Upload");
const INITIAL_COORDINATES = { z: 0, y: 0, x: 0 };
const PREPROCESS_POLL_INTERVAL_MS = 1000;
const PREPROCESS_POLL_MAX_ATTEMPTS = 30 * 60;

async function apiGet(path) {
  const response = await fetch(path);
  const body = await response.json().catch(() => ({}));
  if (!response.ok) throw new Error(body.detail ?? `Request failed (${response.status})`);
  return body;
}

function getCaseId(item) {
  return typeof item === "string" ? item : String(item?.case_id ?? item?.id ?? "");
}

function manifestSequencePaths(manifest) {
  const aliases = {
    t1: new Set(["t1", "t1path", "t1input", "t1filepath"]),
    t1ce: new Set(["t1ce", "t1cepath", "t1ceinput", "t1cefilepath"]),
    t2: new Set(["t2", "t2path", "t2input", "t2filepath"]),
    t2_flair: new Set(["flair", "t2flair", "t2flairpath", "t2flairinput", "t2flairfilepath"]),
  };
  const result = {};
  const normalize = (value) => String(value).toLowerCase().replace(/[^a-z0-9]/g, "");
  const pathFrom = (value) => {
    if (typeof value === "string") return value;
    if (!value || typeof value !== "object") return "";
    for (const key of ["input_path", "file_path", "relative_path", "source_path", "path", "filename"]) {
      if (typeof value[key] === "string") return value[key];
    }
    return "";
  };
  const visit = (value) => {
    if (Array.isArray(value)) {
      value.forEach(visit);
      return;
    }
    if (!value || typeof value !== "object") return;
    const sequence = normalize(value.sequence ?? value.modality ?? value.sequence_name ?? "");
    const sequenceKey = Object.keys(aliases).find((key) => aliases[key].has(sequence));
    if (sequenceKey && !result[sequenceKey]) result[sequenceKey] = pathFrom(value);
    Object.entries(value).forEach(([key, child]) => {
      const normalizedKey = normalize(key);
      const aliasKey = Object.keys(aliases).find((name) => aliases[name].has(normalizedKey));
      if (aliasKey && !result[aliasKey]) result[aliasKey] = pathFrom(child);
      if (child && typeof child === "object") visit(child);
    });
  };
  visit(manifest);
  return result;
}

function App() {
  const [activePanel, setActivePanel] = useState("Dashboard");
  const [health, setHealth] = useState({ status: "checking", offline_only: true });
  const [cases, setCases] = useState([]);
  const [caseId, setCaseId] = useState("");
  const [stages, setStages] = useState([]);


  const [coordinates, setCoordinates] = useState(INITIAL_COORDINATES);
  const [fusionScoreArtifact, setFusionScoreArtifact] = useState("");
  const [brainMaskArtifact, setBrainMaskArtifact] = useState("");
  const [preprocessInputs, setPreprocessInputs] = useState({ t1_path: "", t1ce_path: "", t2_path: "", t2_flair_path: "" });
  const [manifestPrefillNotice, setManifestPrefillNotice] = useState("");
  const [job, setJob] = useState(null);
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);
  const manifestRequestRef = useRef(0);

  const refreshCases = useCallback(async () => {
    const payload = await apiGet("/api/cases");
    setCases(payload.cases ?? []);
  }, []);

  function prefillGlassBoxFromManifest(selectedCase, manifest, navigateToViewer = true) {
    const paths = manifestSequencePaths(manifest);
    setCaseId(selectedCase);
    setPreprocessInputs({
      t1_path: paths.t1 || "",
      t1ce_path: paths.t1ce || "",
      t2_path: paths.t2 || "",
      t2_flair_path: paths.t2_flair || "",
    });
    const count = Object.values(paths).filter(Boolean).length;
    setManifestPrefillNotice(`Loaded ${count} of 4 sequence paths for ${selectedCase}. Verify paths before processing.`);
    if (navigateToViewer) setActivePanel("GlassBox Viewer");
  }

  async function handleCaseSelection(selectedCase) {
    const requestId = ++manifestRequestRef.current;
    setCaseId(selectedCase);
    setJob(null);
    setError("");
    setManifestPrefillNotice("");
    setPreprocessInputs({ t1_path: "", t1ce_path: "", t2_path: "", t2_flair_path: "" });
    if (!selectedCase || published) return;

    const entry = cases.find((item) => getCaseId(item) === selectedCase);
    if (!entry || typeof entry === "string" || entry.manifest_error) return;
    try {
      const payload = await apiGet(`/api/cases/${encodeURIComponent(selectedCase)}/manifest`);
      if (requestId === manifestRequestRef.current) {
        prefillGlassBoxFromManifest(selectedCase, payload.manifest ?? payload, false);
      }
    } catch (requestError) {
      if (requestId === manifestRequestRef.current) setError(`Could not load ${selectedCase} input manifest: ${requestError.message}`);
    }
  }

  async function handleDataCasesChanged(deletedCaseId) {
    if (deletedCaseId && caseId === deletedCaseId) {
      setCaseId("");
      setStages([]);
    }
    try {
      await refreshCases();
    } catch (requestError) {
      setError(requestError.message);
    }
  }

  const refreshStages = useCallback(async (selectedCase) => {
    if (!selectedCase) {
      setStages([]);
      return;
    }
    const payload = await apiGet(`/api/cases/${encodeURIComponent(selectedCase)}/stages`);
    setStages(payload.stages ?? []);
  }, []);

  useEffect(() => {
    if (published) {
      setCases(publishedCases);
      setHealth({ status: "ok" });
      return;
    }
    Promise.all([apiGet("/api/health"), apiGet("/api/cases")])
      .then(([healthPayload, casePayload]) => {
        setHealth(healthPayload);
        setCases(casePayload.cases ?? []);
      })
      .catch((requestError) => {
        setHealth({ status: "offline", offline_only: true });
        setError(requestError.message);
      });
  }, []);

  useEffect(() => {
    setError("");
  }, [activePanel, caseId]);

  useEffect(() => {
    if (published) return;
    let active = true;
    refreshStages(caseId).catch((requestError) => {
      if (active) setError(requestError.message);
    });
    return () => { active = false; };
  }, [caseId, refreshStages]);

  useEffect(() => {
    if (published || !caseId) {
      setJob(null);
      return undefined;
    }
    let active = true;
    apiGet(`/api/cases/${encodeURIComponent(caseId)}/jobs`)
      .then((payload) => {
        const latest = (payload.jobs ?? [])
          .filter((item) => item.job_type === "case_preprocessing")
          .sort((left, right) => String(right.created_at ?? "").localeCompare(String(left.created_at ?? "")))[0];
        if (active) setJob(latest ?? null);
      })
      .catch(() => {});
    return () => { active = false; };
  }, [caseId]);


  async function submitPrompt(event) {
    event.preventDefault();
    if (!caseId) {
      setError("Select a local case before submitting a prompt.");
      return;
    }
    setBusy(true);
    setError("");
    setJob(null);
    try {
      const response = await fetch(`/api/cases/${encodeURIComponent(caseId)}/interactive/prompt`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          marker_voxels_zyx: [[Number(coordinates.z), Number(coordinates.y), Number(coordinates.x)]],
          fusion_score_artifact: fusionScoreArtifact.trim() || null,
          brain_mask_artifact: brainMaskArtifact.trim() || null,
        }),
      });
      const result = await response.json();
      if (!response.ok) throw new Error(result.detail ?? `Prompt submission failed (${response.status})`);
      let status = await apiGet(result.status_url);
      setJob(status);
      let pollCount = 0;
      while (status.status === "queued" || status.status === "running") {
        if (pollCount >= 120) throw new Error("Job status polling timed out after 30 seconds.");
        await new Promise((resolve) => window.setTimeout(resolve, 250));
        status = await apiGet(result.status_url);
        setJob(status);
        pollCount += 1;
      }
      if (status.status === "failed") {
        throw new Error(`${status.error}\n${status.traceback ?? ""}`);
      }
      await refreshStages(caseId);
      await refreshCases();
    } catch (requestError) {
      setError(requestError.message);
    } finally {
      setBusy(false);
    }
  }

  async function refreshPreprocessingStatus() {
    if (!caseId || job?.job_type !== "case_preprocessing" || !job.job_id) return;
    try {
      const status = await apiGet(`/api/cases/${encodeURIComponent(caseId)}/jobs/${encodeURIComponent(job.job_id)}`);
      setJob(status);
      if (status.status === "succeeded") {
        setError("");
        await refreshStages(caseId);
        await refreshCases();
      }
    } catch (requestError) {
      setError(requestError.message);
    }
  }

  async function submitPreprocess(event) {
    event.preventDefault();
    if (!caseId) {
      setError("Select a local case before preprocessing.");
      return;
    }
    setBusy(true);
    setError("");
    setJob(null);
    try {
      const response = await fetch(`/api/cases/${encodeURIComponent(caseId)}/preprocess`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(Object.fromEntries(
          Object.entries(preprocessInputs).map(([key, value]) => [key, value.trim()]),
        )),
      });
      const result = await response.json();
      if (!response.ok) throw new Error(result.detail ?? `Preprocessing submission failed (${response.status})`);
      let status = await apiGet(result.status_url);
      setJob(status);
      let pollCount = 0;
      while (status.status === "queued" || status.status === "running") {
        if (pollCount >= PREPROCESS_POLL_MAX_ATTEMPTS) {
          throw new Error("Preprocessing is still running after 30 minutes. The backend job may continue; check its status before retrying.");
        }
        await new Promise((resolve) => window.setTimeout(resolve, PREPROCESS_POLL_INTERVAL_MS));
        status = await apiGet(result.status_url);
        setJob(status);
        pollCount += 1;
      }
      if (status.status === "failed") throw new Error(`${status.error}\n${status.traceback ?? ""}`);
      await refreshStages(caseId);
      await refreshCases();
    } catch (requestError) {
      setError(requestError.message);
    } finally {
      setBusy(false);
    }
  }

  const current = PANELS.find(panel => panel.id === activePanel);
  const ready = cases.filter(item => item?.viewer_ready).slice(0, 5).map(caseInfo);
  function openCase(id) {
    handleCaseSelection(id);
    setActivePanel("GlassBox Viewer");
    window.scrollTo(0, 0);
  }
  useEffect(() => {
    document.title = "BrainPeak | " + current.label;
    window.scrollTo(0, 0);
  }, [current]);

  const artifactLinks = stages.flatMap((stage) =>
    (stage.artifacts ?? []).map((item) => ({ ...item, stage_name: stage.stage_name })),
  );

  const selectedCaseRecord = cases.map((item) => typeof item === "string" ? { case_id: item } : item)
    .find((item) => String(item?.case_id ?? item?.id ?? "") === caseId);
  const hasConvertedProvenance = selectedCaseRecord?.is_pseudo_3d === true
    || ["pseudo_3d_from_2d", "converted_2d_stack"].includes(selectedCaseRecord?.source_kind);
  const showProvenanceBanner = hasConvertedProvenance
    && activePanel === "GlassBox Viewer";

  return (
    <main className="workspace-shell">
      <aside className="sidebar">
        <button className="bp-brand" onClick={() => setActivePanel("Dashboard")} aria-label="BrainPeak overview">
          <img src="/brainpeak.svg" alt="" width="38" height="38"/><span>Brain<b>Peak</b></span>
        </button>
        <div className="bp-nav-group"><p className="bp-small">Workspace</p>
          <nav aria-label="Workspace">{PANELS.map(({id, label, Icon}) =>
            <button className={activePanel === id ? "nav-item active" : "nav-item"} aria-current={activePanel === id ? "page" : undefined} key={id} onClick={() => setActivePanel(id)}>
              <Icon size={19}/>{label}
            </button>)}</nav>
        </div>
        {!!ready.length && <section className="bp-quick">
          <p className="bp-small">Quick access</p>
          {ready.map(({id, Icon}) => (
            <button key={id} title={id} aria-label={id} className={caseId === id ? "chosen" : ""} onClick={() => openCase(id)}>
              <Icon size={16}/><span>{id.length > 16 ? id.slice(0, 7) + "…" + id.slice(-7) : id}</span>
            </button>
          ))}
        </section>}
        <div className="sidebar-footnote">
          <ShieldCheck size={19}/><div><strong>{published ? "Public library" : "Local workspace"}</strong><p>{published ? "Read-only access" : "Data stays on this device"}</p></div>
        </div>
      </aside>
      <section className="content">
        <header className="topbar">
          <div className="bp-breadcrumb"><Monitor size={16}/>Workspace<ChevronRight size={14}/><strong>{current.label}</strong></div>
          <div className="bp-actions">
            <span className={"bp-health " + health.status}><i/>{published ? "Saved library" : health.status === "ok" ? "System online" : health.status === "checking" ? "Connecting" : "Disconnected"}</span>
            {!published && activePanel !== "Data Input / Upload" && <button className="bp-primary" onClick={() => setActivePanel("Data Input / Upload")}><Plus size={17}/>Upload scan</button>}
          </div>
        </header>
        <div className="bp-page">
        {activePanel === "GlassBox Viewer" && <div className="bp-view-head">
          <button className="bp-link" onClick={() => setActivePanel("Dashboard")}><ArrowLeft size={16}/>Case library</button>
          <label className="bp-picker"><FolderOpen size={19}/><select aria-label="Active case" value={caseId} onChange={event => openCase(event.target.value)}>
            <option value="">Select a case</option>
            {cases.map(item => <option key={getCaseId(item)} value={getCaseId(item)}>{getCaseId(item)}</option>)}
          </select></label>
        </div>}
        {error && <div className="error-banner" role="alert"><strong>Request failed</strong><pre>{error}</pre></div>}
        {showProvenanceBanner && <section className="provenance-banner" role="note">
          <strong>{selectedCaseRecord.source_kind === "pseudo_3d_from_2d" ? "ESTIMATED 3D FROM ONE IMAGE" : "CONVERTED 2D STACK"}</strong>
          <span>{selectedCaseRecord.source_kind === "pseudo_3d_from_2d"
            ? "Estimated depth is not real anatomy; this case is excluded from clinical benchmarks."
            : "User-assumed spacing and source image bit-depth caveats apply; verify before interpretation."}</span>
          <details className="technical-details"><summary>Technical details</summary><span>source_kind: {selectedCaseRecord.source_kind} · is_pseudo_3d: {String(selectedCaseRecord.is_pseudo_3d)} · exclude_from_clinical_benchmarks: {String(selectedCaseRecord.exclude_from_clinical_benchmarks)}</span></details>
        </section>}
        {activePanel === "Dashboard" && <>
          <CaseLibrary published={published} cases={cases} onOpen={openCase} loading={health.status === "checking"} offline={health.status === "offline"}/>
          {!published && caseId && <details className="bp-history"><summary>Processing history / {caseId}</summary><StageList stages={stages}/></details>}
        </>}
        {activePanel === "GlassBox Viewer" && !caseId && <section className="bp-empty viewer-card">
          <ScanLine size={40}/><h3>Choose a scan to review</h3>
          <p>Select a case above or browse the library to find a prepared scan.</p>
          <button className="bp-primary" onClick={() => setActivePanel("Dashboard")}>Browse cases<ChevronRight size={16}/></button>
        </section>}
        {published && activePanel === "GlassBox Viewer" && selectedCaseRecord && <PublishedViewer key={caseId} record={selectedCaseRecord}/>}
        {!published && activePanel === "GlassBox Viewer" && caseId && <ThreeDViewer key={caseId} caseId={caseId} caseRecord={selectedCaseRecord}>
          <>

          <details className="bp-history"><summary>Case files and marker tools</summary>
          <section className="viewer-card"><div className="viewer-toolbar"><span>Case files</span><span className="toolbar-tag">{caseId || "No case selected"}</span></div>

            <div className="artifact-list">{artifactLinks.length ? artifactLinks.map((item) => <a key={`${item.stage_name}-${item.path}`} href={`/api/cases/${encodeURIComponent(caseId)}/artifacts/${item.path}`}><span>{item.name}</span><small>{item.stage_name} · {item.kind}</small></a>) : <p className="muted">No artifacts are persisted for this case yet.</p>}</div>
          </section>
          <section className="viewer-card prompt-card"><div className="viewer-toolbar"><span>Interactive marker edit</span><span className="toolbar-tag">Persists locally</span></div>
            <form onSubmit={submitPrompt} className="prompt-form">{["z", "y", "x"].map((axis) => <label key={axis}>{axis.toUpperCase()} voxel<input type="number" value={coordinates[axis]} onChange={(event) => setCoordinates({ ...coordinates, [axis]: event.target.value })} /></label>)}<label>Fusion score NPZ (case-relative)<input value={fusionScoreArtifact} onChange={(event) => setFusionScoreArtifact(event.target.value)} placeholder="inputs/fusion_score.npz" /></label><label>Brain mask NPZ (case-relative)<input value={brainMaskArtifact} onChange={(event) => setBrainMaskArtifact(event.target.value)} placeholder="inputs/brain_mask.npz" /></label><button disabled={busy || !caseId}>{busy ? "Processing…" : "Run seed edit"}</button></form>
            <p className="muted">Provide both workspace-relative NPZ paths to rerun seeded watershed. Leave both blank to persist prompt geometry only. N4 and registration are not run by this interactive endpoint.</p>
            {job && job.job_type !== "case_preprocessing" && <div className="job-status"><strong>Job {job.status}</strong><span>{job.segmentation_artifact ? `Seeded watershed cache: ${job.stage_cache_hits?.interactive_seeded_watershed ? "hit" : "miss"}` : `Prompt cache: ${job.cache_hit ? "hit" : "miss"}`}</span>{job.segmentation_artifact && <a href={`/api/cases/${encodeURIComponent(caseId)}/artifacts/${job.segmentation_artifact}`}>Download segmentation labels</a>}{job.upstream_stage_disposition && <p>Bias correction / registration: not run for this interactive edit.</p>}{job.error && <pre>{job.error}{job.traceback}</pre>}</div>}
          </section>
          </details>
          <section id="case-preprocessing" className="viewer-card prompt-card"><div className="viewer-toolbar"><span>Case preprocessing</span><span className="toolbar-tag">Four explicit sequences</span></div>
            {manifestPrefillNotice && <p className="muted" role="status">{manifestPrefillNotice}</p>}
            <form onSubmit={submitPreprocess} className="prompt-form sequence-form">{[["t1_path", "T1"], ["t1ce_path", "T1ce"], ["t2_path", "T2"], ["t2_flair_path", "T2-FLAIR"]].map(([key, label]) => <label key={key}>{label} input path under data/raw<input value={preprocessInputs[key]} onChange={(event) => setPreprocessInputs({ ...preprocessInputs, [key]: event.target.value })} placeholder={`relative/path/to/${label.replace("-", "_")}`} required /></label>)}<button disabled={busy || !caseId || (job?.job_type === "case_preprocessing" && (job.status === "queued" || job.status === "running"))}>{busy || job?.status === "running" ? "Preprocessing…" : "Run preprocessing"}</button></form>
            <p className="muted">Each path is relative to the configured data/raw root and may identify NIfTI, NRRD, or a single-series DICOM directory. This route runs quality checks, N4, registration to T2-FLAIR, skull stripping, and normalization; it does not alter interactive seed edits.</p>
            {job?.job_type === "case_preprocessing" && <div className={`job-status${job.status === "succeeded" ? " job-status-success" : job.status === "failed" ? " job-status-failed" : ""}`} role={job.status === "succeeded" ? "status" : "region"}>
              <strong>{job.status === "succeeded" ? "Preprocessing complete ✓" : job.status === "failed" ? "Preprocessing failed" : `Preprocessing ${job.status}`}</strong>
              <span>{job.finished_at ? `Finished ${new Date(job.finished_at).toLocaleString()}` : job.cache_hit ? "Cache hit" : "CPU pipeline running"}</span>
              {(job.status === "queued" || job.status === "running") && <button type="button" disabled={busy} onClick={refreshPreprocessingStatus}>Refresh status</button>}
              {job.artifacts?.map((artifact) => <a key={artifact.path} href={`/api/cases/${encodeURIComponent(caseId)}/artifacts/${artifact.path}`}>{artifact.name}</a>)}
              {job.error && <pre>{job.error}{job.traceback}</pre>}
            </div>}
          </section>
          <StageList stages={stages} />
          </>
        </ThreeDViewer>}

        {activePanel === "Data Input / Upload" && <DataInputHub onPrefillGlassBox={prefillGlassBoxFromManifest} onCasesChanged={handleDataCasesChanged} />}
        </div>
      </section>
    </main>
  );
}

function StageList({ stages }) {
  if (!stages.length) return <section className="viewer-card panel-empty"><p className="muted">No persisted stage results for this case.</p></section>;
  return <section className="stage-list">{stages.map((stage) => <article className="info-card stage-card" key={stage.stage_name}><div><span className="card-kicker">{stage.stage_name}</span><strong>{stage.status}</strong></div><p>Source: {stage.data_source}</p><p>fallback_used: {String(Boolean(stage.fallback_used))}</p>{stage.fallback_used && <p className="fallback-note">Fallback reason: {stage.fallback_reason}</p>}<details><summary>Metrics and warnings</summary><pre>{JSON.stringify({ metrics: stage.metrics, warnings: stage.warnings }, null, 2)}</pre></details></article>)}</section>;
}


createRoot(document.getElementById("root")).render(<App />);
