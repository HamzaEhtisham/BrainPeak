"""Offline structured PDF export with a minimal writer fallback."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from collections.abc import Mapping
from textwrap import wrap

from src.core.schemas import DataSource, StageResult


@dataclass(slots=True)
class ReportResult:
    output_path: Path
    stage_result: StageResult


def _pdf_escape(value: str) -> str:
    return value.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


def _minimal_pdf(lines: list[str]) -> bytes:
    visible_lines = lines[:45]
    commands = ["BT", "/F1 10 Tf", "50 760 Td"]
    for index, line in enumerate(visible_lines):
        if index:
            commands.append("0 -15 Td")
        commands.append(f"({_pdf_escape(line[:120])}) Tj")
    commands.append("ET")
    content = "\n".join(commands).encode("latin-1", errors="replace")
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Resources << /Font << /F1 5 0 R >> >> /Contents 4 0 R >>",
        b"<< /Length " + str(len(content)).encode("ascii") + b" >>\nstream\n" + content + b"\nendstream",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    document = bytearray(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")
    offsets = [0]
    for index, obj in enumerate(objects, start=1):
        offsets.append(len(document))
        document.extend(f"{index} 0 obj\n".encode("ascii"))
        document.extend(obj)
        document.extend(b"\nendobj\n")
    xref_offset = len(document)
    document.extend(f"xref\n0 {len(objects) + 1}\n".encode("ascii"))
    document.extend(b"0000000000 65535 f \n")
    for offset in offsets[1:]:
        document.extend(f"{offset:010d} 00000 n \n".encode("ascii"))
    document.extend(
        f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref_offset}\n%%EOF\n".encode(
            "ascii"
        )
    )
    return bytes(document)


def export_clinical_summary_pdf(
    output_path: str | Path,
    summary: Mapping[str, object],
    *,
    data_source: DataSource,
) -> ReportResult:
    """Write a valid local PDF containing a structured key/value summary."""

    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    nested_provenance = summary.get("provenance")
    provenance = nested_provenance if isinstance(nested_provenance, Mapping) else summary
    source_kind = provenance.get("source_kind")
    is_pseudo_3d = provenance.get("is_pseudo_3d") is True or source_kind == "pseudo_3d_from_2d"
    provenance_banner = None
    footer_disclaimer = None
    if is_pseudo_3d or source_kind == "pseudo_3d_from_2d":
        extrusion_mode = provenance.get("extrusion_mode")
        mode_note = f" Extrusion mode: {extrusion_mode}." if extrusion_mode else ""
        provenance_banner = (
            "SYNTHETIC PSEUDO-3D FROM SINGLE 2D IMAGE — PIPELINE DEMO ONLY. "
            "Volume (cm³) and RANO (mm) values derive from assumed extrusion and spacing, NOT real 3D anatomy."
            f"{mode_note}"
        )
        footer_disclaimer = (
            "Pseudo-3D demo only. Volume (cm³) and RANO (mm) are based on assumed extrusion/spacing, not real anatomy."
        )
    elif source_kind == "converted_2d_stack":
        provenance_banner = (
            "CONVERTED FROM 2D IMAGE STACK — User-assumed spacing / image bit-depth caveats apply."
        )
        footer_disclaimer = "Converted 2D image stack; user-assumed spacing and image bit-depth caveats apply."
    provenance_warnings = provenance.get("warnings")
    lines = ["BrainPeak Clinical Summary", f"data_source={data_source}", ""]
    if provenance_banner:
        lines.extend([f"PROVENANCE NOTICE: {provenance_banner}", f"FOOTER DISCLAIMER: {footer_disclaimer}", ""])
    if isinstance(provenance_warnings, (list, tuple)):
        lines.extend(f"PROVENANCE WARNING: {warning}" for warning in provenance_warnings)
        if provenance_warnings:
            lines.append("")
    lines.extend(f"{key}: {value}" for key, value in sorted(summary.items()))
    try:
        from reportlab.lib.pagesizes import letter
        from reportlab.pdfgen.canvas import Canvas
    except ImportError:
        destination.write_bytes(_minimal_pdf(lines))
        fallback_used = True
        fallback_reason = "ReportLab is unavailable; the minimal structured PDF writer was used."
        generator = "minimal_pdf"
    else:
        page_width, page_height = letter
        pdf = Canvas(str(destination), pagesize=letter, pdfVersion=(1, 4), invariant=1, pageCompression=0)
        pdf.setTitle("BrainPeak Clinical Summary")
        y_position = page_height - 40
        if provenance_banner:
            if is_pseudo_3d:
                pdf.setFillColorRGB(0.45, 0.08, 0.10)
            else:
                pdf.setFillColorRGB(0.08, 0.24, 0.38)
            pdf.roundRect(34, page_height - 94, page_width - 68, 46, 7, fill=1, stroke=0)
            pdf.setFillColorRGB(1, 1, 1)
            pdf.setFont("Helvetica-Bold", 8)
            for index, line in enumerate(wrap(provenance_banner, 112)[:3]):
                pdf.drawString(44, page_height - 64 - index * 10, line.encode("latin-1", errors="replace").decode("latin-1"))
            y_position = page_height - 112
        def draw_footer() -> None:
            if not footer_disclaimer:
                return
            if is_pseudo_3d:
                pdf.setFillColorRGB(0.45, 0.08, 0.10)
            else:
                pdf.setFillColorRGB(0.08, 0.24, 0.38)
            pdf.setFont("Helvetica", 7)
            pdf.drawCentredString(
                page_width / 2,
                22,
                footer_disclaimer[:145].encode("latin-1", errors="replace").decode("latin-1"),
            )

        pdf.setFont("Helvetica", 10)
        for line in lines:
            if y_position < 48:
                draw_footer()
                pdf.showPage()
                y_position = page_height - 40
                pdf.setFont("Helvetica", 10)
            safe_line = line[:120].encode("latin-1", errors="replace").decode("latin-1")
            pdf.drawString(40, y_position, safe_line)
            y_position -= 15
        draw_footer()
        pdf.save()
        fallback_used = False
        fallback_reason = None
        generator = "reportlab"
    stage_result = StageResult(
        stage_name="report_pdf",
        status="succeeded",
        data_source=data_source,
        fallback_used=fallback_used,
        fallback_reason=fallback_reason,
        metrics={
            "line_count": len(lines),
            "bytes_written": destination.stat().st_size,
            "generator": generator,
            "pdf_version": "1.4",
            "source_kind": str(source_kind) if source_kind is not None else None,
            "is_pseudo_3d": is_pseudo_3d,
            "single_channel_replicated": provenance.get("single_channel_replicated"),
            "exclude_from_clinical_benchmarks": provenance.get("exclude_from_clinical_benchmarks"),
        },
        warnings=[
            "PDF is a structured summary export, not a validated clinical report template.",
            *([provenance_banner] if provenance_banner else []),
            *([str(item) for item in provenance_warnings] if isinstance(provenance_warnings, (list, tuple)) else []),
        ],
    ).complete()
    return ReportResult(output_path=destination, stage_result=stage_result)
