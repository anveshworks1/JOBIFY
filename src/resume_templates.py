"""Three ATS-friendly single-column resume templates for preview and PDF generation."""

from __future__ import annotations

import html
from typing import Literal

from src.resume_parser import StructuredResume

TemplateName = Literal["Professional", "Minimal", "Technical"]

TEMPLATE_METADATA: dict[TemplateName, dict[str, str]] = {
    "Professional": {
        "audience": "Corporate, Consulting & General Roles",
        "description": "Classic centered header, structured section dividers, and clear chronological hierarchy.",
        "ats_note": "Standard Helvetica/Times hierarchy, zero tables or multi-column text boxes.",
    },
    "Minimal": {
        "audience": "All Industries & Early-Career Roles",
        "description": "Ultra-clean single-column sans-serif layout with generous whitespace and subtle hairline rules.",
        "ats_note": "Maximum parser compatibility with minimal decorative styling.",
    },
    "Technical": {
        "audience": "Software Engineers, Data & IT Roles",
        "description": "Highlights Technical Skills right below Summary, followed by Experience and Projects with tech stacks.",
        "ats_note": "Single-column engineering flow with explicit stack tags and clean links.",
    },
}


def _template_css(template_name: TemplateName, for_pdf: bool = False) -> str:
    """Return shared CSS for either the live Streamlit preview or PyMuPDF Story PDF."""
    if template_name == "Professional":
        font_family = "Times, 'Times New Roman', Georgia, serif" if for_pdf else "'Georgia', 'Times New Roman', serif"
        heading_color = "#1E293B"
        accent = "#1E3A8A"
        header_align = "center"
        border_style = "1.5px solid #1E3A8A"
        name_size = "19pt" if for_pdf else "1.5rem"
    elif template_name == "Technical":
        font_family = "Helvetica, Arial, sans-serif" if for_pdf else "'Inter', Arial, sans-serif"
        heading_color = "#0F172A"
        accent = "#0F766E"
        header_align = "left"
        border_style = "1.5px solid #0F766E"
        name_size = "18pt" if for_pdf else "1.45rem"
    else:  # Minimal
        font_family = "Helvetica, Arial, sans-serif" if for_pdf else "'Inter', Arial, sans-serif"
        heading_color = "#111827"
        accent = "#374151"
        header_align = "left"
        border_style = "1px solid #D1D5DB"
        name_size = "18pt" if for_pdf else "1.42rem"

    body_size = "10pt" if for_pdf else "0.9rem"
    h2_size = "10.5pt" if for_pdf else "0.86rem"
    page_pad = "0" if for_pdf else "28px 32px"

    return (
        f".ats-doc {{ font-family: {font_family}; color: #111827; line-height: 1.42; font-size: {body_size}; padding: {page_pad}; }}"
        f".ats-header {{ text-align: {header_align}; margin-bottom: 10px; padding-bottom: 8px; border-bottom: {border_style}; }}"
        f".ats-name {{ font-size: {name_size}; font-weight: 700; color: {heading_color}; margin: 0 0 2px 0; }}"
        ".ats-role { font-size: 0.95em; font-weight: 600; color: #334155; margin: 0 0 4px 0; }"
        ".ats-contact { font-size: 0.88em; color: #374151; margin: 0; }"
        f".ats-section-title {{ font-size: {h2_size}; font-weight: 700; text-transform: uppercase; letter-spacing: 0.06em; color: {accent}; border-bottom: 1px solid #E5E7EB; margin: 12px 0 6px 0; padding-bottom: 2px; }}"
        ".ats-summary { margin: 0 0 6px 0; color: #1F2937; }"
        ".ats-skills { margin: 0 0 6px 0; color: #1F2937; }"
        ".ats-entry { margin: 0 0 8px 0; }"
        ".ats-entry-head { font-weight: 700; color: #111827; margin: 0 0 2px 0; }"
        ".ats-entry-sub { font-weight: 500; color: #4B5563; }"
        ".ats-tech-tag { font-weight: 600; color: #334155; font-size: 0.92em; }"
        ".ats-list { margin: 2px 0 4px 18px; padding: 0; }"
        ".ats-list li { margin: 0 0 2.5px 0; color: #1F2937; }"
    )


def _render_section(title: str, inner_html: str) -> str:
    if not inner_html:
        return ""
    return f'<div class="ats-section-title">{html.escape(title)}</div>{inner_html}'


def build_resume_html_document(
    resume: StructuredResume,
    template_name: TemplateName = "Professional",
    for_pdf: bool = False,
) -> str:
    """Build single-column, ATS-readable HTML for preview or PDF Story generation."""
    css = _template_css(template_name, for_pdf=for_pdf)

    name_html = f'<div class="ats-name">{html.escape(resume.full_name or "Candidate Name")}</div>'
    role_html = (
        f'<div class="ats-role">{html.escape(resume.target_role)}</div>'
        if resume.target_role.strip()
        else ""
    )
    contact_parts = [
        html.escape(part.strip())
        for part in (resume.email, resume.phone, resume.location, resume.links)
        if part and part.strip()
    ]
    contact_html = (
        f'<div class="ats-contact">{" &nbsp;|&nbsp; ".join(contact_parts)}</div>'
        if contact_parts
        else ""
    )

    sections_html: list[str] = []

    if resume.summary.strip():
        sections_html.append(
            _render_section(
                "Professional Summary",
                f'<p class="ats-summary">{html.escape(resume.summary.strip())}</p>',
            )
        )

    def _skills_block() -> str:
        if not resume.skills:
            return ""
        skills_text = ", ".join(s.strip() for s in resume.skills if s.strip())
        if template_name == "Technical":
            body = f'<p class="ats-skills"><strong>Core Technologies &amp; Skills:</strong> {html.escape(skills_text)}</p>'
        else:
            body = f'<p class="ats-skills">{html.escape(skills_text)}</p>'
        return _render_section("Technical Skills" if template_name == "Technical" else "Skills", body)

    def _experience_block() -> str:
        if not resume.experience:
            return ""
        blocks: list[str] = []
        for entry in resume.experience:
            title_txt = html.escape(entry.role or "Role")
            sub_bits = [html.escape(b) for b in (entry.organization, entry.period) if b.strip()]
            sub_html = (
                f' <span class="ats-entry-sub">— {" · ".join(sub_bits)}</span>'
                if sub_bits
                else ""
            )
            bullets_html = "".join(
                f"<li>{html.escape(b.strip())}</li>" for b in entry.bullets if b.strip()
            )
            ul_html = f'<ul class="ats-list">{bullets_html}</ul>' if bullets_html else ""
            blocks.append(
                f'<div class="ats-entry"><div class="ats-entry-head">{title_txt}{sub_html}</div>{ul_html}</div>'
            )
        return _render_section("Experience", "".join(blocks))

    def _projects_block() -> str:
        if not resume.projects:
            return ""
        blocks: list[str] = []
        for proj in resume.projects:
            name_txt = html.escape(proj.name or "Project")
            tech_html = (
                f' <span class="ats-tech-tag">[{html.escape(proj.technologies.strip())}]</span>'
                if proj.technologies.strip()
                else ""
            )
            bullets_html = "".join(
                f"<li>{html.escape(b.strip())}</li>" for b in proj.bullets if b.strip()
            )
            ul_html = f'<ul class="ats-list">{bullets_html}</ul>' if bullets_html else ""
            blocks.append(
                f'<div class="ats-entry"><div class="ats-entry-head">{name_txt}{tech_html}</div>{ul_html}</div>'
            )
        return _render_section("Projects", "".join(blocks))

    def _education_block() -> str:
        items = [e.strip() for e in resume.education if e.strip()]
        if not items:
            return ""
        lis = "".join(f"<li>{html.escape(item)}</li>" for item in items)
        return _render_section("Education", f'<ul class="ats-list">{lis}</ul>')

    def _cert_block() -> str:
        items = [c.strip() for c in resume.certifications if c.strip()]
        if not items:
            return ""
        lis = "".join(f"<li>{html.escape(item)}</li>" for item in items)
        return _render_section("Certifications & Achievements", f'<ul class="ats-list">{lis}</ul>')

    if template_name == "Technical":
        ordered_blocks = [_skills_block(), _experience_block(), _projects_block(), _education_block(), _cert_block()]
    elif template_name == "Minimal":
        ordered_blocks = [_experience_block(), _projects_block(), _skills_block(), _education_block(), _cert_block()]
    else:  # Professional
        ordered_blocks = [_skills_block(), _experience_block(), _projects_block(), _education_block(), _cert_block()]

    sections_html.extend(b for b in ordered_blocks if b)

    body = (
        f'<div class="ats-doc ats-template-{template_name.lower()}">'
        f'<div class="ats-header">{name_html}{role_html}{contact_html}</div>'
        f'{"".join(sections_html)}'
        f"</div>"
    )
    if for_pdf:
        return f"<!DOCTYPE html><html><head><meta charset='utf-8'><style>{css}</style></head><body>{body}</body></html>"
    return f'<div class="jobify-resume-paper">{body}</div>'
