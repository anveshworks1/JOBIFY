"""Resume extraction (PDF & DOCX), ATS formatting inspection, and structured parsing."""

from __future__ import annotations

import io
import logging
import re
import zipfile
from dataclasses import dataclass, field
from typing import Literal

import docx
import pymupdf

from src.config import MAX_PDF_SIZE_MB
from src.pdf_processor import extract_text_from_pdf
from src.resume_improver import parse_resume_sections
from src.skill_extractor import extract_skills
from src.utils import clean_extracted_text, count_words

logger = logging.getLogger(__name__)

_EMAIL_RE = re.compile(r"[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}")
_PHONE_RE = re.compile(r"(?:\+?\d[\d\s\-()]{7,}\d)")
_URL_RE = re.compile(r"(?:https?://[^\s|,;]+|(?:www\.)?[A-Za-z0-9.\-]+\.[A-Za-z]{2,}/[^\s|,;]+)", re.IGNORECASE)
_BULLET_PREFIX_RE = re.compile(r"^(?:[-•●▪◦‣⁃*]|\d+[.)])\s*")
_NON_ASCII_GLYPH_RE = re.compile(r"[^\x00-\x7F]+")
_DATE_OR_PIPE_RE = re.compile(
    r"(?:\||\b(?:jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)[a-z]*\s+\d{4}\b|"
    r"\b(?:19|20)\d{2}\s*[-–—]\s*(?:(?:19|20)\d{2}|present|current)\b)",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class ResumeDocumentResult:
    """Extraction outcome and ATS formatting audit for an uploaded PDF or DOCX resume."""

    success: bool
    file_type: Literal["pdf", "docx", "unknown"] = "unknown"
    text: str = ""
    page_count: int = 0
    word_count: int = 0
    char_count: int = 0
    formatting_issues: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    error_message: str | None = None


@dataclass
class ResumeExperienceEntry:
    """Editable work or internship experience entry."""

    role: str = ""
    organization: str = ""
    period: str = ""
    bullets: list[str] = field(default_factory=list)


@dataclass
class ResumeProjectEntry:
    """Editable technical or academic project entry."""

    name: str = ""
    technologies: str = ""
    bullets: list[str] = field(default_factory=list)


@dataclass
class StructuredResume:
    """Editable, section-structured representation of a candidate's resume."""

    full_name: str = ""
    target_role: str = ""
    email: str = ""
    phone: str = ""
    location: str = ""
    links: str = ""
    summary: str = ""
    skills: list[str] = field(default_factory=list)
    experience: list[ResumeExperienceEntry] = field(default_factory=list)
    projects: list[ResumeProjectEntry] = field(default_factory=list)
    education: list[str] = field(default_factory=list)
    certifications: list[str] = field(default_factory=list)


def _inspect_pdf_formatting(pdf_bytes: bytes, raw_text: str) -> list[str]:
    """Detect common ATS-unfriendly PDF layout traits using PyMuPDF block geometry."""
    issues: list[str] = []
    try:
        with pymupdf.open(stream=pdf_bytes, filetype="pdf") as doc:
            image_count = 0
            multi_column_pages = 0
            table_or_graphic_pages = 0

            for page in doc:
                image_count += len(page.get_images(full=False))
                drawings = page.get_drawings()
                if len(drawings) > 25:
                    table_or_graphic_pages += 1

                # Estimate distinct left-margin columns from substantial text blocks.
                left_margins: list[float] = []
                page_width = max(float(page.rect.width), 1.0)
                for block in page.get_text("blocks"):
                    x0, _y0, x1, _y1, btext, *_rest = block
                    if len(str(btext).strip()) >= 25 and (x1 - x0) < page_width * 0.58:
                        left_margins.append(round(float(x0), -1))
                distinct_cols = {
                    x for x in left_margins if any(abs(x - other) >= 140 for other in left_margins)
                }
                if len(distinct_cols) >= 2:
                    multi_column_pages += 1

            if multi_column_pages:
                issues.append(
                    "Multi-column PDF layout detected; single-column templates parse more reliably in legacy ATS."
                )
            if image_count > 0:
                issues.append(
                    f"Embedded image(s) detected ({image_count}); ATS parsers ignore icons, photos, and skill-rating graphics."
                )
            if table_or_graphic_pages > 0:
                issues.append(
                    "Heavy vector shapes or table grid lines detected; replace visual boxes with plain text sections."
                )
    except Exception:
        logger.debug("Non-fatal error inspecting PDF layout geometry", exc_info=True)

    non_ascii_hits = [tok for tok in _NON_ASCII_GLYPH_RE.findall(raw_text) if len(tok.strip()) > 0]
    if len(non_ascii_hits) >= 8:
        issues.append(
            "Multiple decorative Unicode symbols detected; replace custom icons with standard hyphen/bullet characters."
        )
    return issues


def extract_text_from_docx(
    docx_bytes: bytes,
    filename: str = "resume.docx",
    max_size_mb: int = MAX_PDF_SIZE_MB,
) -> ResumeDocumentResult:
    """Validate and extract readable text + ATS formatting signals from a DOCX resume."""
    if not docx_bytes:
        return ResumeDocumentResult(
            success=False,
            file_type="docx",
            error_message="This DOCX file is empty. Please upload a valid resume.",
        )

    if len(docx_bytes) > max_size_mb * 1024 * 1024:
        return ResumeDocumentResult(
            success=False,
            file_type="docx",
            error_message=f"File is larger than {max_size_mb} MB.",
        )

    if not zipfile.is_zipfile(io.BytesIO(docx_bytes)):
        return ResumeDocumentResult(
            success=False,
            file_type="docx",
            error_message="Please upload a valid DOCX or PDF file.",
        )

    formatting_issues: list[str] = []
    warnings: list[str] = []
    lines: list[str] = []

    try:
        document = docx.Document(io.BytesIO(docx_bytes))

        # Check headers/footers because ATS tools often skip header/footer contact blocks.
        header_has_text = any(
            p.text.strip()
            for sec in document.sections
            for p in (sec.header.paragraphs + sec.footer.paragraphs)
        )
        if header_has_text:
            formatting_issues.append(
                "Text inside Word header/footer detected; move contact details into the main document body for ATS visibility."
            )

        for para in document.paragraphs:
            text = para.text.strip()
            if text:
                lines.append(text)

        if document.tables:
            formatting_issues.append(
                f"Word table layout detected ({len(document.tables)} table(s)); avoid layout tables so ATS reads lines in order."
            )
            for table in document.tables:
                for row in table.rows:
                    row_cells = [cell.text.strip() for cell in row.cells if cell.text.strip()]
                    if row_cells:
                        # Deduplicate merged Word cells that python-docx repeats horizontally.
                        unique_cells = list(dict.fromkeys(row_cells))
                        lines.append(" | ".join(unique_cells))

        # Detect floating Word textboxes / drawings inside body XML.
        body_xml = document.element.body.xml
        if "w:txbxContent" in body_xml:
            formatting_issues.append(
                "Floating text box detected in DOCX; many ATS parsers skip text placed inside Word text boxes."
            )
        if "w:drawing" in body_xml or "w:pict" in body_xml:
            formatting_issues.append(
                "Embedded image or shape detected in DOCX; remove graphics for cleaner ATS parsing."
            )

    except Exception:
        logger.exception("Failed to parse DOCX file '%s'", filename)
        return ResumeDocumentResult(
            success=False,
            file_type="docx",
            error_message="Unable to read this DOCX file. Please ensure it is an uncorrupted .docx document.",
        )

    combined = clean_extracted_text("\n".join(lines))
    if not combined or len(combined) < 15:
        return ResumeDocumentResult(
            success=False,
            file_type="docx",
            error_message="This DOCX file has no readable resume text.",
        )

    return ResumeDocumentResult(
        success=True,
        file_type="docx",
        text=combined,
        page_count=max(1, round(count_words(combined) / 380) or 1),
        word_count=count_words(combined),
        char_count=len(combined),
        formatting_issues=formatting_issues,
        warnings=warnings,
    )


def extract_resume_document(
    file_bytes: bytes,
    filename: str = "resume.pdf",
    max_size_mb: int = MAX_PDF_SIZE_MB,
) -> ResumeDocumentResult:
    """Extract clean text and ATS layout signals from either a PDF or DOCX upload."""
    lower_name = filename.lower().strip()
    is_docx = lower_name.endswith(".docx") or (
        zipfile.is_zipfile(io.BytesIO(file_bytes)) if file_bytes else False
    )
    if lower_name.endswith(".doc") and not lower_name.endswith(".docx"):
        return ResumeDocumentResult(
            success=False,
            error_message="Legacy .doc files are not supported. Please save as .docx or text-based .pdf.",
        )

    if is_docx:
        return extract_text_from_docx(file_bytes, filename=filename, max_size_mb=max_size_mb)

    pdf_res = extract_text_from_pdf(file_bytes, filename=filename, max_size_mb=max_size_mb)
    if not pdf_res.success:
        error_msg = pdf_res.error_message or "Failed to extract text from resume file."
        if error_msg == "Please upload a PDF file.":
            error_msg = "Please upload a valid PDF or DOCX resume file."
        return ResumeDocumentResult(
            success=False,
            file_type="pdf",
            page_count=pdf_res.page_count,
            warnings=list(pdf_res.warnings),
            error_message=error_msg,
        )

    formatting_issues = _inspect_pdf_formatting(file_bytes, pdf_res.text)
    return ResumeDocumentResult(
        success=True,
        file_type="pdf",
        text=pdf_res.text,
        page_count=pdf_res.page_count,
        word_count=pdf_res.word_count,
        char_count=pdf_res.char_count,
        formatting_issues=formatting_issues,
        warnings=list(pdf_res.warnings),
    )


def _split_csv_or_pipe_skills(lines: list[str]) -> list[str]:
    """Parse skills lines (e.g. 'Languages: Python, SQL | Git') without inventing entries."""
    items: list[str] = []
    seen: set[str] = set()
    for line in lines:
        cleaned = _BULLET_PREFIX_RE.sub("", line.strip())
        if ":" in cleaned:
            prefix, remainder = cleaned.split(":", 1)
            if len(prefix.split()) <= 3:
                cleaned = remainder.strip()
        for token in re.split(r"[,|;/•·]+", cleaned):
            item = token.strip(" -•*.").strip()
            if not item or len(item) > 45:
                continue
            key = item.lower()
            if key not in seen:
                seen.add(key)
                items.append(item)
    return items


def _group_experience_entries(lines: list[str]) -> list[ResumeExperienceEntry]:
    """Group raw Experience/Internships lines into structured entries."""
    entries: list[ResumeExperienceEntry] = []
    current: ResumeExperienceEntry | None = None

    for raw in lines:
        stripped = raw.strip()
        if not stripped:
            continue
        is_bullet = bool(_BULLET_PREFIX_RE.match(stripped))
        clean_line = _BULLET_PREFIX_RE.sub("", stripped).strip()

        if not is_bullet and (_DATE_OR_PIPE_RE.search(clean_line) or len(clean_line.split()) <= 10):
            if current is not None and (current.role or current.bullets):
                entries.append(current)
            parts = [p.strip() for p in re.split(r"\s*[|–—]\s*|\s+@\s+|\s+at\s+", clean_line) if p.strip()]
            role = parts[0] if parts else clean_line
            org = parts[1] if len(parts) >= 2 else ""
            period = parts[2] if len(parts) >= 3 else ""
            date_match = _DATE_OR_PIPE_RE.search(clean_line)
            if not period and date_match and date_match.group(0) not in role:
                period = date_match.group(0).strip()
            current = ResumeExperienceEntry(role=role, organization=org, period=period, bullets=[])
        else:
            if current is None:
                current = ResumeExperienceEntry(role="Experience", bullets=[])
            current.bullets.append(clean_line)

    if current is not None and (current.role or current.bullets):
        entries.append(current)
    return entries


def _group_project_entries(lines: list[str]) -> list[ResumeProjectEntry]:
    """Group raw Projects lines into structured project entries."""
    entries: list[ResumeProjectEntry] = []
    current: ResumeProjectEntry | None = None

    for raw in lines:
        stripped = raw.strip()
        if not stripped:
            continue
        is_bullet = bool(_BULLET_PREFIX_RE.match(stripped))
        clean_line = _BULLET_PREFIX_RE.sub("", stripped).strip()

        looks_like_title = (
            not is_bullet
            and len(clean_line.split()) <= 11
            and not clean_line.endswith(".")
        )
        if looks_like_title:
            if current is not None and (current.name or current.bullets):
                entries.append(current)
            if "|" in clean_line:
                name_part, tech_part = [p.strip() for p in clean_line.split("|", 1)]
                current = ResumeProjectEntry(name=name_part, technologies=tech_part, bullets=[])
            else:
                current = ResumeProjectEntry(name=clean_line, bullets=[])
        else:
            if current is None:
                current = ResumeProjectEntry(name="Project", bullets=[])
            current.bullets.append(clean_line)

    if current is not None and (current.name or current.bullets):
        entries.append(current)
    return entries


def parse_structured_resume(raw_text: str) -> StructuredResume:
    """Convert raw extracted resume text into editable structured resume fields."""
    if not raw_text or not raw_text.strip():
        return StructuredResume()

    sections = parse_resume_sections(raw_text)
    header_lines = sections.get("Header / Uncategorized", [])

    full_name = ""
    target_role = ""
    email = ""
    phone = ""
    location = ""
    links_list: list[str] = []

    header_blob = "\n".join(header_lines)
    email_match = _EMAIL_RE.search(header_blob) or _EMAIL_RE.search(raw_text)
    if email_match:
        email = email_match.group(0).strip()

    phone_match = _PHONE_RE.search(header_blob)
    if phone_match:
        phone = phone_match.group(0).strip()

    for url in _URL_RE.findall(header_blob):
        if "@" not in url and url not in links_list:
            links_list.append(url.strip().rstrip("."))

    for line in header_lines:
        clean_line = line.strip(" -|•").strip()
        if not clean_line:
            continue
        has_contact = bool(
            _EMAIL_RE.search(clean_line) or _PHONE_RE.search(clean_line) or _URL_RE.search(clean_line)
        )
        if not full_name:
            # First line often reads "Riya Sharma - CS Undergraduate" or "Riya Sharma | Email".
            first_seg = re.split(r"\s*[|]\s*|\s+-\s+", clean_line, maxsplit=1)
            candidate_name = first_seg[0].strip()
            if not _EMAIL_RE.search(candidate_name) and len(candidate_name.split()) <= 5:
                full_name = candidate_name
                if len(first_seg) > 1 and not _EMAIL_RE.search(first_seg[1]) and not _PHONE_RE.search(first_seg[1]):
                    target_role = first_seg[1].strip()
                continue
        if not has_contact and not target_role and len(clean_line.split()) <= 10:
            target_role = clean_line
        elif not has_contact and not location and "," in clean_line and len(clean_line.split()) <= 5:
            location = clean_line

    summary = " ".join(
        _BULLET_PREFIX_RE.sub("", l.strip()) for l in sections.get("Summary / Objective", [])
    ).strip()

    parsed_skills = _split_csv_or_pipe_skills(sections.get("Skills", []))
    extracted_canonical = [s.name for s in extract_skills(raw_text)]
    merged_skills = list(parsed_skills)
    lower_existing = {s.lower() for s in merged_skills}
    for skill in extracted_canonical:
        if skill.lower() not in lower_existing:
            merged_skills.append(skill)
            lower_existing.add(skill.lower())

    exp_lines = sections.get("Experience", []) + sections.get("Internships", [])
    experience = _group_experience_entries(exp_lines)
    projects = _group_project_entries(sections.get("Projects", []))

    education = [
        _BULLET_PREFIX_RE.sub("", line.strip())
        for line in sections.get("Education", [])
        if line.strip()
    ]
    certifications = [
        _BULLET_PREFIX_RE.sub("", line.strip())
        for line in sections.get("Certifications / Achievements", [])
        if line.strip()
    ]

    return StructuredResume(
        full_name=full_name or "Candidate Name",
        target_role=target_role,
        email=email,
        phone=phone,
        location=location,
        links=" | ".join(links_list),
        summary=summary,
        skills=merged_skills,
        experience=experience,
        projects=projects,
        education=education,
        certifications=certifications,
    )


def render_structured_resume_text(resume: StructuredResume) -> str:
    """Serialize a StructuredResume back into clean single-column plain text for ATS analysis."""
    parts: list[str] = []
    header = resume.full_name.strip()
    if resume.target_role.strip():
        header = f"{header} - {resume.target_role.strip()}" if header else resume.target_role.strip()
    if header:
        parts.append(header)

    contact_bits = [
        bit.strip()
        for bit in (resume.email, resume.phone, resume.location, resume.links)
        if bit and bit.strip()
    ]
    if contact_bits:
        parts.append(" | ".join(contact_bits))

    if resume.summary.strip():
        parts.append("\nSummary\n" + resume.summary.strip())

    if resume.skills:
        parts.append("\nTechnical Skills\n" + ", ".join(s.strip() for s in resume.skills if s.strip()))

    if resume.experience:
        exp_lines = ["\nExperience"]
        for entry in resume.experience:
            meta = " | ".join(p.strip() for p in (entry.role, entry.organization, entry.period) if p.strip())
            if meta:
                exp_lines.append(meta)
            for bullet in entry.bullets:
                if bullet.strip():
                    exp_lines.append(f"- {bullet.strip()}")
        parts.append("\n".join(exp_lines))

    if resume.projects:
        proj_lines = ["\nProjects"]
        for proj in resume.projects:
            meta = " | ".join(p.strip() for p in (proj.name, proj.technologies) if p.strip())
            if meta:
                proj_lines.append(meta)
            for bullet in proj.bullets:
                if bullet.strip():
                    proj_lines.append(f"- {bullet.strip()}")
        parts.append("\n".join(proj_lines))

    if resume.education:
        parts.append("\nEducation\n" + "\n".join(f"- {line.strip()}" for line in resume.education if line.strip()))

    if resume.certifications:
        parts.append(
            "\nCertifications & Achievements\n"
            + "\n".join(f"- {line.strip()}" for line in resume.certifications if line.strip())
        )

    return clean_extracted_text("\n".join(parts))
