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
from src.skill_extractor import extract_skills, get_taxonomy_map
from src.utils import clean_extracted_text, count_words

logger = logging.getLogger(__name__)

_EMAIL_RE = re.compile(r"[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}")
_PHONE_RE = re.compile(r"(?:\+?\d[\d\s\-()]{7,}\d)")
_URL_RE = re.compile(
    r"(?:https?://[^\s|,;]+|(?:www\.)?[A-Za-z0-9.\-]+\.[A-Za-z]{2,}/[^\s|,;]+|"
    r"\b(?:linkedin\.com|github\.com)/[^\s|,;]+)",
    re.IGNORECASE,
)
_BULLET_PREFIX_RE = re.compile(r"^(?:[-•●▪◦‣⁃*]|\d+[.)])\s*")
_NON_ASCII_GLYPH_RE = re.compile(r"[^\x00-\x7F]+")
_DATE_OR_PIPE_RE = re.compile(
    r"(?:\||\b(?:jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)[a-z]*\s+\d{4}\b|"
    r"\b(?:19|20)\d{2}\s*[-–—]\s*(?:(?:19|20)\d{2}|present|current)\b)",
    re.IGNORECASE,
)
_ARTIFACT_LINE_RE = re.compile(
    r"^(?:page\s+\d+\s+of\s+\d+|[-_=]{3,}|sample\s+preview|"
    r".*?\bsample\s+resume\b.*fictional.*|"
    r".*?\ball\s+names,\s+contact\s+details.*fictional.*|"
    r"generated\s+by\s+(?:jobify|gemini|offline).*|"
    r"ats\s+score\s+notice:.*|disclaimer:.*)$",
    re.IGNORECASE,
)
_LOCATION_PREFIX_RE = re.compile(r"^(?:location|address|city|based\s+in)\s*:\s*(.+)$", re.IGNORECASE)
_COMMON_ROLE_WORD_RE = re.compile(
    r"\b(?:engineer|developer|intern|analyst|scientist|architect|student|undergraduate|"
    r"graduate|designer|manager|consultant|specialist|fresher|lead|associate)\b",
    re.IGNORECASE,
)

# Dedicated section heading matcher including Additional Information so headings never bleed across sections.
_BUILDER_SECTION_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "Summary / Objective",
        re.compile(r"^(?:professional\s+)?(?:summary|profile|career\s+objective|objective|about\s+me)\b", re.IGNORECASE),
    ),
    (
        "Skills",
        re.compile(r"^(?:technical\s+|core\s+)?(?:skills|competencies|tech\s+stack|technologies)\b", re.IGNORECASE),
    ),
    (
        "Internships",
        re.compile(r"^internships?(?:\s+(?:experience|summary|projects?))?\b", re.IGNORECASE),
    ),
    (
        "Experience",
        re.compile(r"^(?:work\s+|professional\s+|industry\s+|relevant\s+)?experience\b|^employment(?:\s+history)?\b", re.IGNORECASE),
    ),
    (
        "Projects",
        re.compile(r"^(?:academic\s+|personal\s+|key\s+|selected\s+|technical\s+)?projects?\b", re.IGNORECASE),
    ),
    (
        "Education",
        re.compile(r"^education(?:al)?(?:\s+(?:details|background|qualifications?))?\b", re.IGNORECASE),
    ),
    (
        "Certifications / Achievements",
        re.compile(
            r"^(?:certifications?(?:\s*(?:&|and)\s*(?:achievements?|courses?|licenses?))?|"
            r"licenses?|achievements?|awards?(?:\s*(?:&|and)\s*achievements?)?|honors?)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "Strengths",
        re.compile(r"^(?:key\s+|core\s+|personal\s+)?strengths?\b", re.IGNORECASE),
    ),
    (
        "Languages",
        re.compile(r"^(?:spoken\s+|known\s+)?languages(?:\s+known)?\b", re.IGNORECASE),
    ),
    (
        "Portfolio",
        re.compile(r"^(?:portfolio|links|online\s+profiles?)\b", re.IGNORECASE),
    ),
    (
        "Additional Information",
        re.compile(
            r"^(?:additional\s+information|other\s+information|extra[\-\s]?curricular(?:\s+activities)?|"
            r"activities|interests|hobbies|personal\s+details|volunteer(?:ing)?|references?)\b",
            re.IGNORECASE,
        ),
    ),
)

_TAXONOMY_TO_RESUME_CATEGORY: dict[str, str] = {
    "Programming Languages": "Languages",
    "Frontend & UI": "Frontend",
    "Web & Backend": "Backend",
    "Databases": "Databases",
    "Cloud & DevOps": "Tools & Cloud",
    "Version Control & Collaboration": "Tools & Cloud",
    "Testing & Quality": "Tools & Cloud",
    "Data & AI": "Data & AI",
    "Core CS & Engineering": "Core CS & Practices",
}


@dataclass(frozen=True)
class ResumeDocumentResult:
    """Extraction outcome and ATS formatting audit for an uploaded PDF or DOCX resume."""

    success: bool
    file_type: Literal["pdf", "docx", "unknown"] = "unknown"
    text: str = ""
    page_count: int = 0
    word_count: int = 0
    char_count: int = 0
    file_size_bytes: int = 0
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
    skill_categories: dict[str, list[str]] = field(default_factory=dict)
    experience: list[ResumeExperienceEntry] = field(default_factory=list)
    projects: list[ResumeProjectEntry] = field(default_factory=list)
    education: list[str] = field(default_factory=list)
    certifications: list[str] = field(default_factory=list)
    additional_info: list[str] = field(default_factory=list)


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
                    "Multi-column PDF layout detected; single-column templates parse more reliably in ATS."
                )
            if image_count > 0:
                issues.append(
                    f"Embedded image(s) detected ({image_count}); ATS parsers ignore photos, icons, and rating bars."
                )
            if table_or_graphic_pages > 0:
                issues.append(
                    "Heavy vector shapes or table grid lines detected; plain single-column text improves parser fidelity."
                )
    except Exception:
        logger.debug("Non-fatal PDF geometry inspection issue", exc_info=True)

    non_ascii_hits = [tok for tok in _NON_ASCII_GLYPH_RE.findall(raw_text) if len(tok.strip()) > 0]
    if len(non_ascii_hits) >= 8:
        issues.append(
            "Multiple decorative Unicode symbols detected; standard bullet punctuation ensures clean extraction."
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
                f"Word table layout detected ({len(document.tables)} table(s)); avoid layout tables so ATS reads lines sequentially."
            )
            for table in document.tables:
                for row in table.rows:
                    row_cells = [cell.text.strip() for cell in row.cells if cell.text.strip()]
                    if row_cells:
                        unique_cells = list(dict.fromkeys(row_cells))
                        lines.append(" | ".join(unique_cells))

        body_xml = document.element.body.xml
        if "w:txbxContent" in body_xml:
            formatting_issues.append(
                "Floating text box detected in DOCX; many ATS parsers skip text inside Word text boxes."
            )
        if "w:drawing" in body_xml or "w:pict" in body_xml:
            formatting_issues.append(
                "Embedded image or shape detected in DOCX; remove graphics for cleaner ATS parsing."
            )

    except Exception:
        logger.warning("Failed to parse uploaded DOCX file")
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
        page_count=max(1, round(count_words(combined) / 420) or 1),
        word_count=count_words(combined),
        char_count=len(combined),
        file_size_bytes=len(docx_bytes),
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
        file_size_bytes=len(file_bytes),
        formatting_issues=formatting_issues,
        warnings=list(pdf_res.warnings),
    )


def _match_builder_heading(line: str) -> str | None:
    """Match a standalone section heading for structured resume parsing."""
    stripped = line.strip()
    # Inline "Label: item1, item2" lines (e.g. "Languages: Python, SQL") stay inside the active section.
    if ":" in stripped and stripped.split(":", 1)[1].strip():
        return None
    clean_heading = stripped.strip(":-•●▪◦*#\t ").strip()
    if not clean_heading or len(clean_heading) > 48 or len(clean_heading.split()) > 6:
        return None
    for section_name, pattern in _BUILDER_SECTION_PATTERNS:
        if pattern.match(clean_heading):
            return section_name
    return None


def _clean_artifact_line(line: str) -> str:
    """Clean bullet prefix and strip parsing/sample artifacts; return empty if line is noise."""
    cleaned = _BULLET_PREFIX_RE.sub("", line.strip()).strip()
    cleaned = re.sub(r"\s*\[add verified metric\]", "", cleaned, flags=re.IGNORECASE).strip()
    if not cleaned or _ARTIFACT_LINE_RE.match(cleaned):
        return ""
    if _match_builder_heading(cleaned) is not None:
        return ""
    return cleaned


def _parse_builder_sections(resume_text: str) -> dict[str, list[str]]:
    """Group resume lines under standard sections including Additional Information."""
    sections: dict[str, list[str]] = {"Header / Uncategorized": []}
    current_section = "Header / Uncategorized"

    for raw_line in resume_text.splitlines():
        line = raw_line.strip()
        if not line or _ARTIFACT_LINE_RE.match(line):
            continue

        matched_section = _match_builder_heading(line)
        if matched_section:
            current_section = matched_section
            sections.setdefault(current_section, [])
        else:
            sections.setdefault(current_section, []).append(line)

    return {k: v for k, v in sections.items() if v or k != "Header / Uncategorized"}


def categorize_skills_list(flat_skills: list[str]) -> dict[str, list[str]]:
    """Group an uncategorized list of skills using JOBIFY's skill taxonomy categories."""
    taxonomy_map = get_taxonomy_map()
    grouped: dict[str, list[str]] = {}
    seen: set[str] = set()

    for raw in flat_skills:
        item = raw.strip()
        if not item:
            continue
        key = item.lower()
        if key in seen:
            continue
        seen.add(key)

        skill_def = taxonomy_map.get(key)
        if skill_def is not None:
            cat = _TAXONOMY_TO_RESUME_CATEGORY.get(skill_def.category, "Core Technical Skills")
        else:
            cat = "Additional Tools & Skills"
        grouped.setdefault(cat, []).append(item)

    preferred_order = [
        "Languages",
        "Frontend",
        "Backend",
        "Databases",
        "Data & AI",
        "Tools & Cloud",
        "Core CS & Practices",
        "Core Technical Skills",
        "Additional Tools & Skills",
    ]
    ordered: dict[str, list[str]] = {}
    for cat in preferred_order:
        if cat in grouped:
            ordered[cat] = grouped.pop(cat)
    for cat, vals in grouped.items():
        ordered[cat] = vals
    return ordered


def flatten_skill_categories(skill_categories: dict[str, list[str]]) -> list[str]:
    """Flatten categorized skills dict into a deduplicated ordered skill list."""
    flat: list[str] = []
    seen: set[str] = set()
    for items in skill_categories.values():
        for skill in items:
            cleaned = skill.strip()
            if cleaned and cleaned.lower() not in seen:
                seen.add(cleaned.lower())
                flat.append(cleaned)
    return flat


def _parse_skill_categories_and_flat(lines: list[str], raw_text: str) -> tuple[dict[str, list[str]], list[str]]:
    """Preserve explicit skill categories (e.g. 'Languages: ...') and merge taxonomy hits cleanly."""
    explicit_categories: dict[str, list[str]] = {}
    uncategorized: list[str] = []
    seen_all: set[str] = set()

    for line in lines:
        cleaned = _clean_artifact_line(line)
        if not cleaned:
            continue
        if ":" in cleaned:
            prefix, remainder = cleaned.split(":", 1)
            cat_label = prefix.strip(" -•*").strip()
            if cat_label and len(cat_label.split()) <= 4 and remainder.strip():
                bucket = explicit_categories.setdefault(cat_label, [])
                for token in re.split(r"[,|;/•·]+", remainder):
                    item = token.strip(" -•*.").strip()
                    if item and len(item) <= 45 and item.lower() not in seen_all:
                        bucket.append(item)
                        seen_all.add(item.lower())
                continue

        for token in re.split(r"[,|;/•·]+", cleaned):
            item = token.strip(" -•*.").strip()
            if item and len(item) <= 45 and item.lower() not in seen_all:
                uncategorized.append(item)
                seen_all.add(item.lower())

    # Include canonical skills detected in Projects/Experience not already listed under Skills.
    for extracted in extract_skills(raw_text):
        if extracted.name.lower() not in seen_all:
            uncategorized.append(extracted.name)
            seen_all.add(extracted.name.lower())

    if explicit_categories:
        if uncategorized:
            auto_grouped = categorize_skills_list(uncategorized)
            for cat, vals in auto_grouped.items():
                target_bucket = explicit_categories.setdefault(cat, [])
                existing_bucket_lower = {v.lower() for v in target_bucket}
                for v in vals:
                    if v.lower() not in existing_bucket_lower:
                        target_bucket.append(v)
        categories = {k: v for k, v in explicit_categories.items() if v}
    else:
        categories = categorize_skills_list(uncategorized)

    return categories, flatten_skill_categories(categories)


def _looks_like_location(segment: str) -> bool:
    """Identify city/state/country/remote strings without mistaking job titles for locations."""
    s = segment.strip()
    if not s or len(s.split()) > 6:
        return False
    if _EMAIL_RE.search(s) or _URL_RE.search(s) or _PHONE_RE.search(s):
        return False
    if _LOCATION_PREFIX_RE.match(s):
        return True
    if _COMMON_ROLE_WORD_RE.search(s):
        return False
    if "," in s and not any(ch in s for ch in ("(", ")", ";")):
        return True
    if re.search(
        r"\b(?:remote|hybrid|india|usa|uk|canada|bengaluru|bangalore|hyderabad|pune|mumbai|delhi|chennai|noida|gurgaon|kolkata)\b",
        s,
        re.IGNORECASE,
    ):
        return True
    return False


def _extract_header_metadata(
    header_lines: list[str], raw_text: str
) -> tuple[str, str, str, str, str, str]:
    """Extract (full_name, target_role, email, phone, location, links) preserving inline locations."""
    header_blob = "\n".join(header_lines)
    email = ""
    email_match = _EMAIL_RE.search(header_blob) or _EMAIL_RE.search(raw_text)
    if email_match:
        email = email_match.group(0).strip()

    phone = ""
    phone_match = _PHONE_RE.search(header_blob)
    if phone_match:
        phone = phone_match.group(0).strip()

    links_list: list[str] = []
    for url in _URL_RE.findall(header_blob):
        cleaned_url = url.strip().rstrip(".")
        if "@" not in cleaned_url and cleaned_url not in links_list:
            links_list.append(cleaned_url)

    full_name = ""
    target_role = ""
    location = ""

    for line in header_lines:
        # Split inline pipe/bullet/dash contact lines so inline locations like "Bengaluru, India" are never dropped.
        raw_segments = [
            seg.strip(" -|•·").strip()
            for seg in re.split(r"\s*[|•·]\s*", line)
            if seg.strip(" -|•·").strip()
        ]
        for seg in raw_segments:
            loc_pref = _LOCATION_PREFIX_RE.match(seg)
            if loc_pref and not location:
                location = loc_pref.group(1).strip()
                continue

            if _EMAIL_RE.search(seg) or _PHONE_RE.search(seg) or _URL_RE.search(seg):
                # Strip known contact tokens in case location was separated only by spaces/comma before email.
                residual = _EMAIL_RE.sub("", seg)
                residual = _PHONE_RE.sub("", residual)
                residual = _URL_RE.sub("", residual).strip(" ,-|•·")
                if residual and not location and _looks_like_location(residual):
                    location = residual
                continue

            if not full_name:
                first_parts = [p.strip() for p in re.split(r"\s+[-–—]\s+", seg, maxsplit=1) if p.strip()]
                candidate_name = first_parts[0] if first_parts else seg
                if len(candidate_name.split()) <= 5 and not _looks_like_location(candidate_name):
                    full_name = candidate_name
                    if len(first_parts) > 1:
                        second = first_parts[1]
                        if _looks_like_location(second) and not location:
                            location = second
                        elif not target_role and len(second.split()) <= 10:
                            target_role = second
                    continue

            if not location and _looks_like_location(seg):
                location = seg
            elif not target_role and len(seg.split()) <= 10:
                target_role = seg

    return full_name or "Candidate Name", target_role, email, phone, location, " | ".join(links_list)


def _group_experience_entries(lines: list[str]) -> list[ResumeExperienceEntry]:
    """Group raw Experience/Internships lines into structured entries."""
    entries: list[ResumeExperienceEntry] = []
    current: ResumeExperienceEntry | None = None

    for raw in lines:
        stripped = raw.strip()
        if not stripped:
            continue
        is_bullet = bool(_BULLET_PREFIX_RE.match(stripped))
        clean_line = _clean_artifact_line(stripped)
        if not clean_line:
            continue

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
        clean_line = _clean_artifact_line(stripped)
        if not clean_line:
            continue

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

    sections = _parse_builder_sections(raw_text)
    header_lines = sections.get("Header / Uncategorized", [])

    full_name, target_role, email, phone, location, links = _extract_header_metadata(
        header_lines, raw_text
    )

    summary = " ".join(
        line
        for line in (_clean_artifact_line(l) for l in sections.get("Summary / Objective", []))
        if line
    ).strip()

    skill_categories, flat_skills = _parse_skill_categories_and_flat(
        sections.get("Skills", []), raw_text
    )

    exp_lines = sections.get("Experience", []) + sections.get("Internships", [])
    experience = _group_experience_entries(exp_lines)
    projects = _group_project_entries(sections.get("Projects", []))

    education = list(
        dict.fromkeys(
            line
            for line in (_clean_artifact_line(l) for l in sections.get("Education", []))
            if line
        )
    )
    certifications = list(
        dict.fromkeys(
            line
            for line in (_clean_artifact_line(l) for l in sections.get("Certifications / Achievements", []))
            if line
        )
    )
    additional_info = list(
        dict.fromkeys(
            line
            for line in (_clean_artifact_line(l) for l in sections.get("Additional Information", []))
            if line
        )
    )

    # Preserve Strengths, spoken Languages, and Portfolio links instead of discarding them.
    strength_lines = [l for l in (_clean_artifact_line(x) for x in sections.get("Strengths", [])) if l]
    if strength_lines:
        strength_val = "; ".join(strength_lines)
        entry = strength_val if strength_val.lower().startswith("strength") else f"Strengths: {strength_val}"
        if entry not in additional_info:
            additional_info.append(entry)

    lang_lines = [l for l in (_clean_artifact_line(x) for x in sections.get("Languages", [])) if l]
    if lang_lines:
        lang_blob = ", ".join(lang_lines)
        if any(s.category == "Programming Languages" for s in extract_skills(lang_blob)):
            bucket = skill_categories.setdefault("Languages", [])
            for token in re.split(r"[,|;/]+", lang_blob):
                tok = token.strip()
                if tok and tok.lower() not in {x.lower() for x in bucket}:
                    bucket.append(tok)
            flat_skills = flatten_skill_categories(skill_categories)
        else:
            entry = lang_blob if lang_blob.lower().startswith("language") else f"Languages: {lang_blob}"
            if entry not in additional_info:
                additional_info.append(entry)

    portfolio_lines = [l for l in (_clean_artifact_line(x) for x in sections.get("Portfolio", [])) if l]
    if portfolio_lines:
        link_tokens = [x.strip() for x in links.split("|") if x.strip()] if links else []
        for pline in portfolio_lines:
            found_urls = _URL_RE.findall(pline)
            if found_urls:
                for u in found_urls:
                    if u not in link_tokens:
                        link_tokens.append(u)
            else:
                entry = pline if pline.lower().startswith("portfolio") else f"Portfolio: {pline}"
                if entry not in additional_info:
                    additional_info.append(entry)
        links = " | ".join(link_tokens)

    return StructuredResume(
        full_name=full_name,
        target_role=target_role,
        email=email,
        phone=phone,
        location=location,
        links=links,
        summary=summary,
        skills=flat_skills,
        skill_categories=skill_categories,
        experience=experience,
        projects=projects,
        education=education,
        certifications=certifications,
        additional_info=additional_info,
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

    if resume.skill_categories:
        skill_lines = ["\nTechnical Skills"]
        for cat, items in resume.skill_categories.items():
            clean_items = [s.strip() for s in items if s.strip()]
            if clean_items:
                skill_lines.append(f"{cat}: {', '.join(clean_items)}")
        if len(skill_lines) > 1:
            parts.append("\n".join(skill_lines))
    elif resume.skills:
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

    if resume.additional_info:
        parts.append(
            "\nAdditional Information\n"
            + "\n".join(f"- {line.strip()}" for line in resume.additional_info if line.strip())
        )

    return clean_extracted_text("\n".join(parts))
