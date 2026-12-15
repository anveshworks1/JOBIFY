"""Three ATS-friendly single-column resume templates for preview and A4 PDF generation."""

from __future__ import annotations

import html
from typing import Literal

from src.resume_parser import StructuredResume

TemplateName = Literal["Professional", "Minimal", "Technical"]

TEMPLATE_METADATA: dict[TemplateName, dict[str, str]] = {
    "Professional": {
        "audience": "Corporate, Consulting & General Roles",
        "description": "Classic centered header, structured section dividers, and clear chronological hierarchy.",
        "ats_note": "Standard Times hierarchy, A4 single-column, categorized skills, zero tables.",
    },
    "Minimal": {
        "audience": "All Industries & Early-Career Roles",
        "description": "Ultra-clean single-column sans-serif layout prioritizing Experience/Projects before Skills.",
        "ats_note": "Standard Helvetica hierarchy, A4 single-column, maximum legacy ATS parser clarity.",
    },
    "Technical": {
        "audience": "Software Engineers, Data & IT Roles",
        "description": "Highlights categorized Technical Skills up front, followed by Experience and Projects.",
        "ats_note": "Standard Helvetica hierarchy, explicit Languages/Frontend/Backend/DB/Tools rows.",
    },
}


def get_template_section_order(template_name: TemplateName) -> list[str]:
    """Return canonical section ordering shared identically across preview, PDF, and DOCX."""
    if template_name == "Minimal":
        return [
            "Summary",
            "Experience",
            "Projects",
            "Skills",
            "Education",
            "Certifications",
            "Additional Information",
        ]
    if template_name == "Technical":
        return [
            "Summary",
            "Skills",
            "Projects",
            "Experience",
            "Education",
            "Certifications",
            "Additional Information",
        ]
    return [
        "Summary",
        "Skills",
        "Experience",
        "Projects",
        "Education",
        "Certifications",
        "Additional Information",
    ]


def _template_css(template_name: TemplateName, for_pdf: bool = False) -> str:
    """Return clean single-column CSS tuned for A4 1-page fit and anti-orphan headings."""
    if template_name == "Professional":
        font_family = "Times, 'Times New Roman', Georgia, serif" if for_pdf else "'Georgia', 'Times New Roman', serif"
        heading_color = "#1E293B"
        accent = "#1E3A8A"
        header_align = "center"
        border_style = "1.5px solid #1E3A8A"
        name_size = "16.5pt" if for_pdf else "1.48rem"
    elif template_name == "Technical":
        font_family = "Helvetica, Arial, sans-serif" if for_pdf else "'Inter', Arial, sans-serif"
        heading_color = "#0F172A"
        accent = "#0F766E"
        header_align = "left"
        border_style = "1.5px solid #0F766E"
        name_size = "16pt" if for_pdf else "1.45rem"
    else:  # Minimal
        font_family = "Helvetica, Arial, sans-serif" if for_pdf else "'Inter', Arial, sans-serif"
        heading_color = "#111827"
        accent = "#374151"
        header_align = "left"
        border_style = "1px solid #D1D5DB"
        name_size = "16pt" if for_pdf else "1.42rem"

    body_size = "9pt" if for_pdf else "0.9rem"
    h2_size = "9.5pt" if for_pdf else "0.84rem"
    line_height = "1.28" if for_pdf else "1.42"
    sec_margin_top = "7pt" if for_pdf else "12px"
    entry_margin_bottom = "4.5pt" if for_pdf else "8px"

    return (
        f".ats-doc {{ font-family: {font_family}; color: #111827; line-height: {line_height}; font-size: {body_size}; }}"
        f".ats-header {{ text-align: {header_align}; margin-bottom: 6pt; padding-bottom: 5pt; border-bottom: {border_style}; page-break-inside: avoid; break-inside: avoid; }}"
        f".ats-name {{ font-size: {name_size}; font-weight: 700; color: {heading_color}; margin: 0 0 1.5pt 0; }}"
        ".ats-role { font-size: 0.95em; font-weight: 600; color: #334155; margin: 0 0 2pt 0; }"
        ".ats-contact { font-size: 0.88em; color: #374151; margin: 0; }"
        f".ats-section-title {{ font-size: {h2_size}; font-weight: 700; text-transform: uppercase; letter-spacing: 0.05em; color: {accent}; border-bottom: 0.75pt solid #D1D5DB; margin: {sec_margin_top} 0 3.5pt 0; padding-bottom: 1.5pt; page-break-after: avoid; break-after: avoid; }}"
        ".ats-summary { margin: 0 0 3.5pt 0; color: #1F2937; page-break-inside: avoid; break-inside: avoid; }"
        ".ats-skill-line { margin: 0 0 2pt 0; color: #1F2937; page-break-inside: avoid; break-inside: avoid; }"
        f".ats-entry {{ margin: 0 0 {entry_margin_bottom} 0; page-break-inside: avoid; break-inside: avoid; }}"
        ".ats-entry-head { font-weight: 700; color: #111827; margin: 0 0 1.5pt 0; page-break-after: avoid; break-after: avoid; }"
        ".ats-entry-sub { font-weight: 500; color: #4B5563; }"
        ".ats-tech-tag { font-weight: 600; color: #334155; font-size: 0.92em; }"
        ".ats-list { margin: 1.5pt 0 2.5pt 15pt; padding: 0; }"
        ".ats-list li { margin: 0 0 1.5pt 0; color: #1F2937; }"
    )


def _render_section(title: str, inner_html: str) -> str:
    if not inner_html:
        return ""
    return f'<div class="ats-section-title">{html.escape(title)}</div>{inner_html}'


def _format_contact_item_html(raw: str) -> str:
    """Turn email and web URLs into clean clickable hyperlinks inside PDF and HTML preview."""
    item = raw.strip()
    if not item:
        return ""
    if "@" in item and " " not in item and not item.startswith(("http://", "https://")):
        esc = html.escape(item)
        return f'<a href="mailto:{esc}" style="color:#1E3A8A; text-decoration:none;">{esc}</a>'
    if "/" in item or "." in item and " " not in item:
        href = item if item.startswith(("http://", "https://")) else f"https://{item}"
        return f'<a href="{html.escape(href)}" style="color:#1E3A8A; text-decoration:none;">{html.escape(item)}</a>'
    return html.escape(item)


def build_resume_html_document(
    resume: StructuredResume,
    template_name: TemplateName = "Professional",
    for_pdf: bool = False,
) -> str:
    """Build single-column, ATS-readable HTML matching DOCX section order for preview or A4 PDF."""
    css = _template_css(template_name, for_pdf=for_pdf)

    name_html = f'<div class="ats-name">{html.escape(resume.full_name or "Candidate Name")}</div>'
    role_html = (
        f'<div class="ats-role">{html.escape(resume.target_role)}</div>'
        if resume.target_role.strip()
        else ""
    )
    raw_contact_tokens: list[str] = []
    for part in (resume.email, resume.phone, resume.location):
        if part and part.strip():
            raw_contact_tokens.append(part.strip())
    if resume.links and resume.links.strip():
        for link_tok in resume.links.split("|"):
            if link_tok.strip():
                raw_contact_tokens.append(link_tok.strip())
    contact_parts = [_format_contact_item_html(tok) for tok in raw_contact_tokens]
    contact_html = (
        f'<div class="ats-contact">{" &nbsp;|&nbsp; ".join(contact_parts)}</div>'
        if contact_parts
        else ""
    )

    def _summary_block() -> str:
        if not resume.summary.strip():
            return ""
        return _render_section(
            "Professional Summary",
            f'<p class="ats-summary">{html.escape(resume.summary.strip())}</p>',
        )

    def _skills_block() -> str:
        title = "Technical Skills" if template_name == "Technical" else "Skills"
        if resume.skill_categories:
            lines: list[str] = []
            for cat, items in resume.skill_categories.items():
                clean_items = [s.strip() for s in items if s.strip()]
                if clean_items:
                    lines.append(
                        f'<p class="ats-skill-line"><strong>{html.escape(cat)}:</strong> '
                        f'{html.escape(", ".join(clean_items))}</p>'
                    )
            if lines:
                return _render_section(title, "".join(lines))
        if resume.skills:
            skills_text = ", ".join(s.strip() for s in resume.skills if s.strip())
            return _render_section(title, f'<p class="ats-skill-line">{html.escape(skills_text)}</p>')
        return ""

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

    def _additional_block() -> str:
        items = [a.strip() for a in resume.additional_info if a.strip()]
        if not items:
            return ""
        lis = "".join(f"<li>{html.escape(item)}</li>" for item in items)
        return _render_section("Additional Information", f'<ul class="ats-list">{lis}</ul>')

    block_map = {
        "Summary": _summary_block,
        "Skills": _skills_block,
        "Experience": _experience_block,
        "Projects": _projects_block,
        "Education": _education_block,
        "Certifications": _cert_block,
        "Additional Information": _additional_block,
    }
    sections_html = [
        rendered
        for sec_name in get_template_section_order(template_name)
        if (rendered := block_map[sec_name]())
    ]

    body = (
        f'<div class="ats-doc ats-template-{template_name.lower()}">'
        f'<div class="ats-header">{name_html}{role_html}{contact_html}</div>'
        f'{"".join(sections_html)}'
        f"</div>"
    )
    if for_pdf:
        return f"<!DOCTYPE html><html><head><meta charset='utf-8'><style>{css}</style></head><body>{body}</body></html>"
    return f'<div class="jobify-resume-paper">{body}</div>'
