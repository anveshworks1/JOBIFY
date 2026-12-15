"""ATS-readable A4 PDF and DOCX export generators with shared template structure."""

from __future__ import annotations

import io
from typing import Literal

import docx
import pymupdf
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.opc.constants import RELATIONSHIP_TYPE
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor

from src.resume_parser import StructuredResume
from src.resume_templates import (
    TemplateName,
    build_resume_html_document,
    get_template_section_order,
)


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


def _add_docx_hyperlink(
    paragraph: docx.text.paragraph.Paragraph,
    url: str,
    text: str,
    font_name: str,
    font_size_pt: float = 9.0,
) -> None:
    """Insert a real clickable Word hyperlink into a paragraph."""
    part = paragraph.part
    r_id = part.relate_to(url, RELATIONSHIP_TYPE.HYPERLINK, is_external=True)

    hyperlink = OxmlElement("w:hyperlink")
    hyperlink.set(qn("r:id"), r_id)

    new_run = OxmlElement("w:r")
    r_pr = OxmlElement("w:rPr")

    r_fonts = OxmlElement("w:rFonts")
    r_fonts.set(qn("w:ascii"), font_name)
    r_fonts.set(qn("w:hAnsi"), font_name)
    r_pr.append(r_fonts)

    sz = OxmlElement("w:sz")
    sz.set(qn("w:val"), str(int(font_size_pt * 2)))
    r_pr.append(sz)

    color = OxmlElement("w:color")
    color.set(qn("w:val"), "1E3A8A")
    r_pr.append(color)

    underline = OxmlElement("w:u")
    underline.set(qn("w:val"), "single")
    r_pr.append(underline)

    new_run.append(r_pr)
    text_el = OxmlElement("w:t")
    text_el.text = text
    new_run.append(text_el)
    hyperlink.append(new_run)
    paragraph._p.append(hyperlink)


def export_resume_to_pdf(
    resume: StructuredResume,
    template_name: TemplateName = "Professional",
) -> bytes:
    """Render an A4 ATS-friendly single-column PDF using PyMuPDF Story."""
    html_doc = build_resume_html_document(resume, template_name=template_name, for_pdf=True)
    story = pymupdf.Story(html=html_doc)

    mediabox = pymupdf.paper_rect("a4")
    margin_x = 34
    margin_y = 28
    where = mediabox + (margin_x, margin_y, -margin_x, -margin_y)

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

    # Embed real clickable PDF URI annotations on email and profile/portfolio links.
    raw_bytes = pdf_buffer.getvalue()
    link_targets: list[tuple[str, str]] = []
    if resume.email and resume.email.strip():
        em = resume.email.strip()
        link_targets.append((em, f"mailto:{em}"))
    if resume.links and resume.links.strip():
        for tok in resume.links.split("|"):
            t = tok.strip()
            if t:
                href = t if t.startswith(("http://", "https://")) else f"https://{t}"
                link_targets.append((t, href))

    if link_targets:
        with pymupdf.open(stream=raw_bytes, filetype="pdf") as pdf_doc:
            if pdf_doc.page_count >= 1:
                page0 = pdf_doc[0]
                for needle, uri in link_targets:
                    for rect in page0.search_for(needle):
                        page0.insert_link({"kind": pymupdf.LINK_URI, "from": rect, "uri": uri})
            raw_bytes = pdf_doc.tobytes(garbage=2, deflate=True)

    pymupdf.TOOLS.store_shrink(100)
    return raw_bytes


def get_pdf_page_count(pdf_bytes: bytes) -> int:
    """Return exact page count of generated PDF bytes."""
    if not pdf_bytes:
        return 0
    with pymupdf.open(stream=pdf_bytes, filetype="pdf") as doc:
        return int(doc.page_count)


def export_resume_to_docx(
    resume: StructuredResume,
    template_name: TemplateName = "Professional",
) -> bytes:
    """Generate an A4 single-column ATS DOCX resume matching PDF sections and order."""
    document = docx.Document()

    # Configure A4 paper dimensions (210mm x 297mm = 8.27in x 11.69in) with balanced margins.
    for section in document.sections:
        section.page_width = Inches(8.27)
        section.page_height = Inches(11.69)
        section.top_margin = Inches(0.45)
        section.bottom_margin = Inches(0.45)
        section.left_margin = Inches(0.55)
        section.right_margin = Inches(0.55)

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
    normal_style.font.size = Pt(9.5)
    normal_style.font.color.rgb = RGBColor(0x11, 0x18, 0x27)

    # Header block inside main body (never Word header/footer)
    name_p = document.add_paragraph()
    name_p.paragraph_format.space_before = Pt(0)
    name_p.paragraph_format.space_after = Pt(1.5)
    if center_header:
        name_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    name_run = name_p.add_run(resume.full_name.strip() or "Candidate Name")
    name_run.bold = True
    name_run.font.name = font_name
    name_run.font.size = Pt(16.5)
    name_run.font.color.rgb = RGBColor(0x0F, 0x17, 0x2A)

    if resume.target_role.strip():
        role_p = document.add_paragraph()
        role_p.paragraph_format.space_before = Pt(0)
        role_p.paragraph_format.space_after = Pt(1.5)
        if center_header:
            role_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        role_run = role_p.add_run(resume.target_role.strip())
        role_run.font.name = font_name
        role_run.font.size = Pt(10)
        role_run.font.color.rgb = RGBColor(0x33, 0x41, 0x55)

    raw_contact_tokens: list[str] = []
    for bit in (resume.email, resume.phone, resume.location):
        if bit and bit.strip():
            raw_contact_tokens.append(bit.strip())
    if resume.links and resume.links.strip():
        for tok in resume.links.split("|"):
            if tok.strip():
                raw_contact_tokens.append(tok.strip())

    if raw_contact_tokens:
        contact_p = document.add_paragraph()
        contact_p.paragraph_format.space_before = Pt(0)
        contact_p.paragraph_format.space_after = Pt(5)
        if center_header:
            contact_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        for idx, tok in enumerate(raw_contact_tokens):
            if idx > 0:
                sep = contact_p.add_run(" | ")
                sep.font.name = font_name
                sep.font.size = Pt(9)
                sep.font.color.rgb = RGBColor(0x37, 0x41, 0x51)
            if "@" in tok and " " not in tok and not tok.startswith(("http://", "https://")):
                _add_docx_hyperlink(contact_p, f"mailto:{tok}", tok, font_name, 9.0)
            elif ("/" in tok or "." in tok) and " " not in tok:
                href = tok if tok.startswith(("http://", "https://")) else f"https://{tok}"
                _add_docx_hyperlink(contact_p, href, tok, font_name, 9.0)
            else:
                contact_run = contact_p.add_run(tok)
                contact_run.font.name = font_name
                contact_run.font.size = Pt(9)
                contact_run.font.color.rgb = RGBColor(0x37, 0x41, 0x51)
        _add_bottom_border(contact_p, accent_hex)

    def _add_section_heading(title: str) -> None:
        h = document.add_paragraph()
        h.paragraph_format.space_before = Pt(7)
        h.paragraph_format.space_after = Pt(2.5)
        h.paragraph_format.keep_with_next = True
        run = h.add_run(title.upper())
        run.bold = True
        run.font.name = font_name
        run.font.size = Pt(9.5)
        run.font.color.rgb = accent_rgb
        _add_bottom_border(h, "D1D5DB")

    def _add_bullet(text: str) -> None:
        bp = document.add_paragraph(style="List Bullet")
        bp.paragraph_format.space_before = Pt(0)
        bp.paragraph_format.space_after = Pt(1.5)
        bp.paragraph_format.keep_together = True
        run = bp.add_run(text.strip())
        run.font.name = font_name
        run.font.size = Pt(9.25)

    def _write_summary() -> None:
        if not resume.summary.strip():
            return
        _add_section_heading("Professional Summary")
        p = document.add_paragraph()
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(3)
        r = p.add_run(resume.summary.strip())
        r.font.name = font_name
        r.font.size = Pt(9.25)

    def _write_skills() -> None:
        heading = "Technical Skills" if template_name == "Technical" else "Skills"
        if resume.skill_categories:
            valid_cats = [(c, [s.strip() for s in items if s.strip()]) for c, items in resume.skill_categories.items()]
            valid_cats = [(c, items) for c, items in valid_cats if items]
            if valid_cats:
                _add_section_heading(heading)
                for cat, items in valid_cats:
                    p = document.add_paragraph()
                    p.paragraph_format.space_before = Pt(0)
                    p.paragraph_format.space_after = Pt(1.5)
                    lbl = p.add_run(f"{cat}: ")
                    lbl.bold = True
                    lbl.font.name = font_name
                    lbl.font.size = Pt(9.25)
                    val = p.add_run(", ".join(items))
                    val.font.name = font_name
                    val.font.size = Pt(9.25)
                return

        skills = [s.strip() for s in resume.skills if s.strip()]
        if not skills:
            return
        _add_section_heading(heading)
        p = document.add_paragraph()
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(3)
        r = p.add_run(", ".join(skills))
        r.font.name = font_name
        r.font.size = Pt(9.25)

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
            r_role.font.size = Pt(9.75)
            meta = " · ".join(b.strip() for b in (entry.organization, entry.period) if b.strip())
            if meta:
                r_meta = head_p.add_run(f" — {meta}")
                r_meta.font.name = font_name
                r_meta.font.size = Pt(9.25)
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
            r_name.font.size = Pt(9.75)
            if proj.technologies.strip():
                r_tech = head_p.add_run(f" [{proj.technologies.strip()}]")
                r_tech.font.name = font_name
                r_tech.font.size = Pt(9)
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

    def _write_additional() -> None:
        items = [a.strip() for a in resume.additional_info if a.strip()]
        if not items:
            return
        _add_section_heading("Additional Information")
        for item in items:
            _add_bullet(item)

    writers = {
        "Summary": _write_summary,
        "Skills": _write_skills,
        "Experience": _write_experience,
        "Projects": _write_projects,
        "Education": _write_education,
        "Certifications": _write_certifications,
        "Additional Information": _write_additional,
    }
    for sec_name in get_template_section_order(template_name):
        writers[sec_name]()

    out = io.BytesIO()
    document.save(out)
    return out.getvalue()


def verify_exported_resume(
    file_bytes: bytes,
    file_type: Literal["pdf", "docx"],
    expected_resume: StructuredResume,
) -> tuple[bool, list[str]]:
    """Verify exported PDF/DOCX is readable, A4-sized, and contains expected sections."""
    issues: list[str] = []
    if not file_bytes:
        return False, ["Exported file is empty."]

    extracted_text = ""
    if file_type == "pdf":
        a4 = pymupdf.paper_rect("a4")
        with pymupdf.open(stream=file_bytes, filetype="pdf") as doc:
            if doc.page_count < 1:
                issues.append("PDF contains 0 pages.")
            else:
                if abs(doc[0].rect.width - a4.width) > 3.0 or abs(doc[0].rect.height - a4.height) > 3.0:
                    issues.append("PDF dimensions do not match A4.")
                extracted_text = "\n".join(page.get_text("text") for page in doc)
    else:
        loaded = docx.Document(io.BytesIO(file_bytes))
        sec = loaded.sections[0]
        if abs(sec.page_width.inches - 8.27) > 0.1 or abs(sec.page_height.inches - 11.69) > 0.1:
            issues.append("DOCX page dimensions do not match A4.")
        # Read both normal runs and XML w:t text (which includes w:hyperlink display text)
        para_texts = ["".join(t.text or "" for t in p._p.iter(qn("w:t"))) for p in loaded.paragraphs]
        extracted_text = "\n".join(t for t in para_texts if t.strip())

    low = extracted_text.lower()
    if expected_resume.full_name.strip() and expected_resume.full_name.strip().lower() not in low:
        issues.append("Candidate name missing in exported text.")
    if (expected_resume.skills or expected_resume.skill_categories) and "skills" not in low:
        issues.append("Skills section missing in exported text.")
    if expected_resume.experience and "experience" not in low:
        issues.append("Experience section missing in exported text.")
    if expected_resume.projects and "projects" not in low:
        issues.append("Projects section missing in exported text.")
    if expected_resume.education and "education" not in low:
        issues.append("Education section missing in exported text.")

    return len(issues) == 0, issues
