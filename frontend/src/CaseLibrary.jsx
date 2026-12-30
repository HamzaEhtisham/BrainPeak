import React, { useState } from "react";
import { ArrowUpRight, Box, ChevronLeft, ChevronRight, CircleCheck, Clock3, Database, Image, Layers, ScanLine, Search, SlidersHorizontal, X } from "lucide-react";

export function caseInfo(item) {
  const record = typeof item === "string" ? { case_id: item } : item;
  const estimated = record.is_pseudo_3d || record.source_kind === "pseudo_3d_from_2d";
  const stack = record.source_kind === "converted_2d_stack";
  return {
    id: record.case_id ?? record.id,
    type: estimated ? "Estimated 3D" : stack ? "Image stack" : record.source_kind === "real_3d" ? "3D MRI" : "Other",
    Icon: estimated ? Image : stack ? Layers : Box,
    grid: record.volume_shape_zyx?.join(" × ") || "—",
    status: record.manifest_error ? "Review required" : record.viewer_ready === true ? "Ready" : record.viewer_ready === false ? "Needs processing" : "Unknown",
  };
}

const PAGE_SIZE = 8;

export default function CaseLibrary({ published, cases, onOpen, loading, offline }) {
  const [query, setQuery] = useState("");
  const [status, setStatus] = useState("");
  const [type, setType] = useState("");
  const [page, setPage] = useState(0);
  const records = cases.map(caseInfo);
  const filtered = records.filter(row =>
    (!status || row.status === status) && (!type || row.type === type) &&
    row.id.toLowerCase().includes(query.trim().toLowerCase()))
    .sort((a,b) => Number(b.status === "Ready") - Number(a.status === "Ready"));
  const lastPage = Math.max(0, Math.ceil(filtered.length / PAGE_SIZE) - 1);
  const current = Math.min(page, lastPage);
  const start = current * PAGE_SIZE;
  const options = field => [...new Set(records.map(r => r[field]))];
  const change = setter => event => { setter(event.target.value); setPage(0); };
  const reset = () => { setQuery(""); setType(""); setStatus(""); setPage(0); };
  const metrics = [
    [Database, published ? "Saved cases" : "Local cases", cases.length, ""],
    [CircleCheck, "Viewer ready", records.filter(r => r.status === "Ready").length, "ready"],
    published ? [Layers, "With labels", cases.filter(item => item.paths.seg).length, ""] : [Clock3, "Need processing", records.filter(r => r.status === "Needs processing").length, "pending"]
  ];

  return <>
    <section className="bp-overview">
      <div className="bp-overview-copy">
        <h2>Workspace overview</h2>
        <p>{published ? "Browse saved MRI slices and labels. Uploads and processing require the local app." : "Search local cases, prepare scans and review segmentations."}</p>
        <div className="bp-totals">
          {metrics.map(([Icon, label, value, tone]) => <div key={label} className={tone}>
            <span><Icon size={16} />{label}</span>
            <strong>{loading || offline ? "—" : value.toLocaleString()}</strong>
          </div>)}
        </div>
      </div>
    </section>
    <section className="bp-library" aria-label="Case library">
      <div className="bp-library-bar">
        <h3>Case library</h3>
        <div className="bp-filters">
          <label className="bp-search"><Search size={17}/><input aria-label="Search case IDs" placeholder="Search case ID" value={query} onChange={change(setQuery)}/>{query && <button aria-label="Clear search" onClick={() => { setQuery(""); setPage(0); }}><X size={15}/></button>}</label>
          <label className="bp-select"><SlidersHorizontal size={15}/><select aria-label="Filter by status" value={status} onChange={change(setStatus)}><option value="">All statuses</option>{options("status").map(s => <option key={s}>{s}</option>)}</select></label>
          <label className="bp-select"><select aria-label="Filter by scan type" value={type} onChange={change(setType)}><option value="">All types</option>{options("type").map(t => <option key={t}>{t}</option>)}</select></label>
        </div>
      </div>
      <div className="bp-columns" aria-hidden="true"><span>Case ID</span><span>Scan type</span><span>Dimensions (Z × Y × X)</span><span>Status</span><span/></div>
      {filtered.slice(start, start + PAGE_SIZE).map(({id, Icon, type, grid, status}) =>
        <button className="bp-case" key={id} onClick={() => onOpen(id)} aria-label={`Open ${id}, ${type}, ${status}`}>
          <span className="bp-case-name"><i><Icon size={17}/></i>{id}</span>
          <span className="bp-type">{type}</span><span className="bp-grid">{grid}</span>
          <span className={"bp-badge " + (status === "Ready" ? "ready" : status === "Needs processing" ? "pending" : "")}><i/>{status}</span>
          <ArrowUpRight size={17}/>
        </button>)}
      {!filtered.length && <div className="bp-empty" role="status"><ScanLine size={32}/>{loading ? "Loading local cases…" : offline ? "Unable to load cases. Check the local server." : cases.length ? "No cases match these filters." : "Upload a scan to add your first case."}
        {!!cases.length && <button className="bp-link" onClick={reset}>Clear filters</button>}</div>}
      {!!filtered.length && <div className="bp-pagination">
        <span aria-live="polite">{start + 1}–{Math.min(start + PAGE_SIZE, filtered.length)} of {filtered.length} cases</span>
        <button disabled={!current} aria-label="Previous page" onClick={() => setPage(current - 1)}><ChevronLeft size={16}/></button>
        <span>Page {current + 1} of {lastPage + 1}</span>
        <button disabled={current === lastPage} aria-label="Next page" onClick={() => setPage(current + 1)}><ChevronRight size={16}/></button>
      </div>}
    </section>
  </>;
}
