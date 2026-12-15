"""ATS-readable PDF and DOCX export generators for StructuredResume templates."""

from __future__ import annotations

import io

import docx
import pymupdf
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor

from src.resume_parser import StructuredResume
from src.resume_templates import TemplateName, build_resume_html_document


def _add_bottom_border(paragraph: docx.text.paragraph.Paragraph, hex_color: str) -> None:
    """Add a clean hairline divider below a DOCX section heading (no layout tables)."""
    p_pr = paragraph._p.get_or_add_pPr()
    p_bdr = OxmlElement("w:pBdr")
    bottom = OxmlElement("w:bottom")
    bottom.set(qn("w:val"), "single")
    bottom.set(qn("w:sz"), "6")
    bottom.set(qn("w:space"), "2")
    bottom.set(qn("w:color"), hex_color.lstrip("#"))
    p_bdr.append(bottom)
    p_pr.append(p_bdr)


def export_resume_to_pdf(
    resume: StructuredResume,
    template_name: TemplateName = "Professional",
) -> bytes:
    """Render an ATS-friendly single-column PDF using PyMuPDF Story and standard PDF fonts."""
    html_doc = build_resume_html_document(resume, template_name=template_name, for_pdf=True)
    story = pymupdf.Story(html=html_doc)

    mediabox = pymupdf.paper_rect("letter")
    margin = 42  # ~0.58 inch balanced margin for clean 1-2 page flow
    where = mediabox + (margin, margin, -margin, -margin)

    pdf_buffer = io.BytesIO()
    writer = pymupdf.DocumentWriter(pdf_buffer)
    try:
        more = True
        while more:
            device = writer.begin_page(mediabox)
            more, _filled = story.place(where)
            story.draw(device, None)
            writer.end_page()
    finally:
        writer.close()

    return pdf_buffer.getvalue()


def export_resume_to_docx(
    resume: StructuredResume,
    template_name: TemplateName = "Professional",
) -> bytes:
    """Generate a single-column, ATS-parseable DOCX resume using standard system fonts."""
    document = docx.Document()

    for section in document.sections:
        section.top_margin = Inches(0.55)
        section.bottom_margin = Inches(0.55)
        section.left_margin = Inches(0.65)
        section.right_margin = Inches(0.65)

    if template_name == "Professional":
        font_name = "Georgia"
        accent_rgb = RGBColor(0x1E, 0x3A, 0x8A)
        accent_hex = "1E3A8A"
        center_header = True
    elif template_name == "Technical":
        font_name = "Calibri"
        accent_rgb = RGBColor(0x0F, 0x76, 0x6E)
        accent_hex = "0F766E"
        center_header = False
    else:  # Minimal
        font_name = "Calibri"
        accent_rgb = RGBColor(0x37, 0x41, 0x51)
        accent_hex = "9CA3AF"
        center_header = False

    normal_style = document.styles["Normal"]
    normal_style.font.name = font_name
    normal_style.font.size = Pt(10.5)
    normal_style.font.color.rgb = RGBColor(0x11, 0x18, 0x27)

    # Header block (always inside body paragraphs, never Word header/footer).
    name_p = document.add_paragraph()
    name_p.paragraph_format.space_before = Pt(0)
    name_p.paragraph_format.space_after = Pt(2)
    if center_header:
        name_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    name_run = name_p.add_run(resume.full_name.strip() or "Candidate Name")
    name_run.bold = True
    name_run.font.name = font_name
    name_run.font.size = Pt(18)
    name_run.font.color.rgb = RGBColor(0x0F, 0x17, 0x2A)

    if resume.target_role.strip():
        role_p = document.add_paragraph()
        role_p.paragraph_format.space_before = Pt(0)
        role_p.paragraph_format.space_after = Pt(2)
        if center_header:
            role_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        role_run = role_p.add_run(resume.target_role.strip())
        role_run.font.name = font_name
        role_run.font.size = Pt(10.5)
        role_run.font.color.rgb = RGBColor(0x33, 0x41, 0x55)

    contact_bits = [
        bit.strip()
        for bit in (resume.email, resume.phone, resume.location, resume.links)
        if bit and bit.strip()
    ]
    if contact_bits:
        contact_p = document.add_paragraph()
        contact_p.paragraph_format.space_before = Pt(0)
        contact_p.paragraph_format.space_after = Pt(6)
        if center_header:
            contact_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        contact_run = contact_p.add_run(" | ".join(contact_bits))
        contact_run.font.name = font_name
        contact_run.font.size = Pt(9.5)
        contact_run.font.color.rgb = RGBColor(0x37, 0x41, 0x51)
        _add_bottom_border(contact_p, accent_hex)

    def _add_section_heading(title: str) -> None:
        h = document.add_paragraph()
        h.paragraph_format.space_before = Pt(9)
        h.paragraph_format.space_after = Pt(3)
        h.paragraph_format.keep_with_next = True
        run = h.add_run(title.upper())
        run.bold = True
        run.font.name = font_name
        run.font.size = Pt(10.5)
        run.font.color.rgb = accent_rgb
        _add_bottom_border(h, "D1D5DB")

    def _add_bullet(text: str) -> None:
        bp = document.add_paragraph(style="List Bullet")
        bp.paragraph_format.space_before = Pt(0)
        bp.paragraph_format.space_after = Pt(2)
        run = bp.add_run(text.strip())
        run.font.name = font_name
        run.font.size = Pt(10)

    def _write_summary() -> None:
        if not resume.summary.strip():
            return
        _add_section_heading("Professional Summary")
        p = document.add_paragraph()
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(4)
        r = p.add_run(resume.summary.strip())
        r.font.name = font_name
        r.font.size = Pt(10)

    def _write_skills() -> None:
        skills = [s.strip() for s in resume.skills if s.strip()]
        if not skills:
            return
        _add_section_heading("Technical Skills" if template_name == "Technical" else "Skills")
        p = document.add_paragraph()
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(4)
        if template_name == "Technical":
            lbl = p.add_run("Core Technologies & Skills: ")
            lbl.bold = True
            lbl.font.name = font_name
            lbl.font.size = Pt(10)
        r = p.add_run(", ".join(skills))
        r.font.name = font_name
        r.font.size = Pt(10)

    def _write_experience() -> None:
        if not resume.experience:
            return
        _add_section_heading("Experience")
        for entry in resume.experience:
            head_p = document.add_paragraph()
            head_p.paragraph_format.space_before = Pt(2)
            head_p.paragraph_format.space_after = Pt(1)
            head_p.paragraph_format.keep_with_next = True
            r_role = head_p.add_run(entry.role.strip() or "Role")
            r_role.bold = True
            r_role.font.name = font_name
            r_role.font.size = Pt(10.5)
            meta = " · ".join(b.strip() for b in (entry.organization, entry.period) if b.strip())
            if meta:
                r_meta = head_p.add_run(f" — {meta}")
                r_meta.font.name = font_name
                r_meta.font.size = Pt(10)
                r_meta.font.color.rgb = RGBColor(0x4B, 0x55, 0x63)
            for bullet in entry.bullets:
                if bullet.strip():
                    _add_bullet(bullet)

    def _write_projects() -> None:
        if not resume.projects:
            return
        _add_section_heading("Projects")
        for proj in resume.projects:
            head_p = document.add_paragraph()
            head_p.paragraph_format.space_before = Pt(2)
            head_p.paragraph_format.space_after = Pt(1)
            head_p.paragraph_format.keep_with_next = True
            r_name = head_p.add_run(proj.name.strip() or "Project")
            r_name.bold = True
            r_name.font.name = font_name
            r_name.font.size = Pt(10.5)
            if proj.technologies.strip():
                r_tech = head_p.add_run(f" [{proj.technologies.strip()}]")
                r_tech.font.name = font_name
                r_tech.font.size = Pt(9.5)
                r_tech.font.color.rgb = RGBColor(0x33, 0x41, 0x55)
            for bullet in proj.bullets:
                if bullet.strip():
                    _add_bullet(bullet)

    def _write_education() -> None:
        items = [e.strip() for e in resume.education if e.strip()]
        if not items:
            return
        _add_section_heading("Education")
        for item in items:
            _add_bullet(item)

    def _write_certifications() -> None:
        items = [c.strip() for c in resume.certifications if c.strip()]
        if not items:
            return
        _add_section_heading("Certifications & Achievements")
        for item in items:
            _add_bullet(item)

    _write_summary()
    if template_name == "Minimal":
        _write_experience()
        _write_projects()
        _write_skills()
    else:
        _write_skills()
        _write_experience()
        _write_projects()
    _write_education()
    _write_certifications()

    out = io.BytesIO()
    document.save(out)
    return out.getvalue()
