"""Tests for ATS Resume Builder parsing, optimization, templates, and PDF/DOCX exports."""

from __future__ import annotations

import io
import unittest
from unittest.mock import patch

import docx
import pymupdf

from src.llm_client import LLMInvocationResult
from src.resume_exporter import export_resume_to_docx, export_resume_to_pdf
from src.resume_optimizer import _GeminiSummaryOutput, optimize_resume_for_jd
from src.resume_parser import (
    extract_resume_document,
    parse_structured_resume,
    render_structured_resume_text,
)
from src.resume_templates import TemplateName, build_resume_html_document


def _make_sample_pdf_bytes(text: str) -> bytes:
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((72, 72), text, fontsize=11)
    out = doc.tobytes()
    doc.close()
    return out


def _make_sample_docx_bytes(include_table_warning: bool = False) -> bytes:
    document = docx.Document()
    document.add_paragraph("Riya Sharma - Python Backend Intern")
    document.add_paragraph("riya@example.com | +91-9876543210 | Bengaluru")
    document.add_paragraph("Skills")
    document.add_paragraph("Python, FastAPI, Git, SQL")
    document.add_paragraph("Experience")
    document.add_paragraph("Software Intern | Acme Labs | Jan 2026 - Present")
    document.add_paragraph("- Worked on REST API endpoints using FastAPI and PostgreSQL.")
    document.add_paragraph("Projects")
    document.add_paragraph("Task Tracker | Python, SQLite")
    document.add_paragraph("- Responsible for database schema and CRUD API routes.")
    document.add_paragraph("Education")
    document.add_paragraph("B.Tech Computer Science, State Engineering College")

    if include_table_warning:
        table = document.add_table(rows=1, cols=2)
        table.cell(0, 0).text = "Leadership"
        table.cell(0, 1).text = "Coding Club Coordinator"

    buf = io.BytesIO()
    document.save(buf)
    return buf.getvalue()


class TestATSResumeBuilder(unittest.TestCase):
    def test_extracts_docx_with_table_warning_and_parses_structured_fields(self) -> None:
        docx_bytes = _make_sample_docx_bytes(include_table_warning=True)
        res = extract_resume_document(docx_bytes, filename="riya.docx")
        self.assertTrue(res.success)
        self.assertEqual(res.file_type, "docx")
        self.assertTrue(any("table layout detected" in msg.lower() for msg in res.formatting_issues))

        parsed = parse_structured_resume(res.text)
        self.assertEqual(parsed.full_name, "Riya Sharma")
        self.assertEqual(parsed.email, "riya@example.com")
        self.assertIn("Python", parsed.skills)
        self.assertGreaterEqual(len(parsed.experience), 1)
        self.assertGreaterEqual(len(parsed.projects), 1)
        self.assertGreaterEqual(len(parsed.education), 1)

    def test_extracts_pdf_and_handles_invalid_files_gracefully(self) -> None:
        pdf_bytes = _make_sample_pdf_bytes(
            "Arjun Rao\narjun@example.com\nSkills\nPython, SQL\nProjects\n- Built web scraper in Python."
        )
        ok_res = extract_resume_document(pdf_bytes, filename="arjun.pdf")
        self.assertTrue(ok_res.success)
        self.assertEqual(ok_res.file_type, "pdf")

        bad_docx = extract_resume_document(b"not a zip archive", filename="broken.docx")
        self.assertFalse(bad_docx.success)
        self.assertIsNotNone(bad_docx.error_message)

        legacy_doc = extract_resume_document(b"1234", filename="old_resume.doc")
        self.assertFalse(legacy_doc.success)
        self.assertIn(".docx", legacy_doc.error_message or "")

    def test_optimizer_is_grounded_and_never_invents_missing_skills_or_metrics(self) -> None:
        docx_bytes = _make_sample_docx_bytes()
        extracted = extract_resume_document(docx_bytes, filename="riya.docx")
        structured = parse_structured_resume(extracted.text)

        jd = (
            "Required Skills:\n"
            "- Strong Python, FastAPI, PostgreSQL, REST API, SQL, and Git.\n"
            "- Experience deploying workloads on Kubernetes and AWS with Terraform.\n"
        )
        opt = optimize_resume_for_jd(
            structured_resume=structured,
            original_raw_text=extracted.text,
            jd_text=jd,
            formatting_issues=extracted.formatting_issues,
            use_gemini=False,
        )

        # Missing unverified skills must NOT be invented into optimized resume
        for unverified in ("Kubernetes", "AWS", "Terraform"):
            self.assertIn(unverified, opt.missing_keywords)
            self.assertNotIn(unverified.lower(), [s.lower() for s in opt.optimized_resume.skills])

        # Weak openers ("Worked on", "Responsible for") rewritten cleanly without bracket placeholders
        rewritten_bullets = [b for e in opt.optimized_resume.experience for b in e.bullets] + [
            b for p in opt.optimized_resume.projects for b in p.bullets
        ]
        self.assertTrue(rewritten_bullets)
        for bullet in rewritten_bullets:
            self.assertNotIn("[add verified metric]", bullet.lower())
            self.assertFalse(bullet.lower().startswith("worked on"))
            self.assertFalse(bullet.lower().startswith("responsible for"))

        # Summary created & optimized score calculated with estimate disclaimer
        self.assertTrue(opt.summary_after.strip())
        self.assertIn("estimate", opt.score_disclaimer.lower())
        self.assertGreaterEqual(opt.optimized_score.ats_score, opt.original_score.ats_score)

    def test_optimizer_gemini_hallucination_guard_falls_back_safely(self) -> None:
        extracted = extract_resume_document(_make_sample_docx_bytes(), filename="riya.docx")
        structured = parse_structured_resume(extracted.text)
        jd = "Required Skills: Python, FastAPI, Docker"

        bad_ai_summary = _GeminiSummaryOutput(
            summary="Senior engineer with 8 years of experience boosting throughput by 450% using Kubernetes."
        )
        with patch(
            "src.resume_optimizer.invoke_structured_gemini",
            return_value=LLMInvocationResult(used_gemini=True, data=bad_ai_summary),
        ):
            opt = optimize_resume_for_jd(
                structured_resume=structured,
                original_raw_text=extracted.text,
                jd_text=jd,
                use_gemini=True,
            )
        self.assertNotIn("450%", opt.summary_after)
        self.assertNotIn("Kubernetes", opt.summary_after)

    def test_all_three_templates_export_valid_pdf_and_docx(self) -> None:
        extracted = extract_resume_document(_make_sample_docx_bytes(), filename="riya.docx")
        structured = parse_structured_resume(extracted.text)
        opt = optimize_resume_for_jd(
            structured_resume=structured,
            original_raw_text=extracted.text,
            jd_text="Python, FastAPI, PostgreSQL, Git",
            use_gemini=False,
        )

        templates: list[TemplateName] = ["Professional", "Minimal", "Technical"]
        for tpl in templates:
            html_preview = build_resume_html_document(opt.optimized_resume, template_name=tpl, for_pdf=False)
            self.assertIn("Riya Sharma", html_preview)
            self.assertIn(f"ats-template-{tpl.lower()}", html_preview)

            pdf_bytes = export_resume_to_pdf(opt.optimized_resume, template_name=tpl)
            self.assertTrue(pdf_bytes.startswith(b"%PDF-"))
            with pymupdf.open(stream=pdf_bytes, filetype="pdf") as pdf_doc:
                self.assertGreaterEqual(pdf_doc.page_count, 1)
                extracted_pdf = "\n".join(page.get_text("text") for page in pdf_doc)
                self.assertIn("Riya Sharma", extracted_pdf)
                self.assertIn("Python", extracted_pdf)

            docx_bytes = export_resume_to_docx(opt.optimized_resume, template_name=tpl)
            loaded_doc = docx.Document(io.BytesIO(docx_bytes))
            docx_text = "\n".join(p.text for p in loaded_doc.paragraphs if p.text.strip())
            self.assertIn("Riya Sharma", docx_text)
            self.assertIn("Python", docx_text)

            serialized = render_structured_resume_text(opt.optimized_resume)
            self.assertIn("Riya Sharma", serialized)


if __name__ == "__main__":
    unittest.main()
