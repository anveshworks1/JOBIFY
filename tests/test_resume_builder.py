"""Tests for upgraded ATS Resume Builder: Gemini optimization, A4 PDF/DOCX, parsing & anti-hallucination."""

from __future__ import annotations

import io
import unittest
from unittest.mock import patch

import docx
import pymupdf

from src.bullet_rewriter import rewrite_resume_bullet
from src.llm_client import LLMInvocationResult, _categorize_gemini_exception, test_gemini_connection
from src.resume_exporter import (
    export_resume_to_docx,
    export_resume_to_pdf,
    get_pdf_page_count,
    verify_exported_resume,
)
from src.resume_optimizer import (
    _GeminiExpEntry,
    _GeminiFullOptimizationOutput,
    _GeminiProjEntry,
    _GeminiSkillCategory,
    build_ats_analysis_report_markdown,
    compute_ats_score_snapshot,
    optimize_resume_for_jd,
    regenerate_resume_section,
    validate_rewritten_bullet,
)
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


def _make_realistic_sample_docx_bytes(include_table_warning: bool = False) -> bytes:
    document = docx.Document()
    document.add_paragraph("Riya Sharma - Python Backend Intern")
    document.add_paragraph("riya@example.com | +91-9876543210 | Bengaluru, India | github.com/riyasharma")
    document.add_paragraph("TECHNICAL SKILLS")
    document.add_paragraph("Languages: Python, SQL")
    document.add_paragraph("Frontend: HTML, CSS, React")
    document.add_paragraph("Backend & Databases: FastAPI, PostgreSQL")
    document.add_paragraph("Tools: Git, Docker")
    document.add_paragraph("EXPERIENCE")
    document.add_paragraph("Software Intern | Acme Labs | Jan 2026 - Present")
    document.add_paragraph("- Worked on REST API endpoints using FastAPI and PostgreSQL.")
    document.add_paragraph("- Helped with unit testing and Git code reviews.")
    document.add_paragraph("PROJECTS")
    document.add_paragraph("Task Tracker | Python, SQLite")
    document.add_paragraph("- Responsible for database schema and CRUD API routes.")
    document.add_paragraph("EDUCATION")
    document.add_paragraph("B.Tech Computer Science, State Engineering College")
    document.add_paragraph("CERTIFICATIONS & ACHIEVEMENTS")
    document.add_paragraph("- AWS Certified Cloud Practitioner")
    document.add_paragraph("ADDITIONAL INFORMATION")
    document.add_paragraph("- Spoken Languages: English, Hindi")
    document.add_paragraph("Page 1 of 1")

    if include_table_warning:
        table = document.add_table(rows=1, cols=2)
        table.cell(0, 0).text = "Leadership"
        table.cell(0, 1).text = "Coding Club Coordinator"

    buf = io.BytesIO()
    document.save(buf)
    return buf.getvalue()


class TestATSResumeBuilder(unittest.TestCase):
    def test_preserves_location_skill_categories_additional_info_and_strips_artifacts(self) -> None:
        docx_bytes = _make_realistic_sample_docx_bytes(include_table_warning=True)
        res = extract_resume_document(docx_bytes, filename="riya.docx")
        self.assertTrue(res.success)
        self.assertEqual(res.file_type, "docx")
        self.assertTrue(any("table layout detected" in msg.lower() for msg in res.formatting_issues))

        parsed = parse_structured_resume(res.text)
        self.assertEqual(parsed.full_name, "Riya Sharma")
        self.assertEqual(parsed.email, "riya@example.com")
        self.assertEqual(parsed.location, "Bengaluru, India")
        self.assertIn("github.com/riyasharma", parsed.links)

        # Skill categories must stay structured rather than flattened
        self.assertIn("Languages", parsed.skill_categories)
        self.assertIn("Frontend", parsed.skill_categories)
        self.assertIn("Python", parsed.skill_categories["Languages"])

        # ADDITIONAL INFORMATION must NOT bleed into certifications
        self.assertIn("AWS Certified Cloud Practitioner", parsed.certifications)
        self.assertFalse(any("ADDITIONAL INFORMATION" in c for c in parsed.certifications))
        self.assertTrue(any("English" in a for a in parsed.additional_info))
        # Page artifacts stripped
        self.assertFalse(any("Page 1 of 1" in a for a in parsed.additional_info))

    def test_extracts_pdf_and_handles_invalid_files_gracefully(self) -> None:
        pdf_bytes = _make_sample_pdf_bytes(
            "Arjun Rao\narjun@example.com | Hyderabad, India\nSkills\nPython, SQL\nProjects\n- Built web scraper in Python."
        )
        ok_res = extract_resume_document(pdf_bytes, filename="arjun.pdf")
        self.assertTrue(ok_res.success)
        self.assertEqual(ok_res.file_type, "pdf")
        parsed = parse_structured_resume(ok_res.text)
        self.assertEqual(parsed.location, "Hyderabad, India")

        bad_docx = extract_resume_document(b"not a zip archive", filename="broken.docx")
        self.assertFalse(bad_docx.success)
        self.assertIsNotNone(bad_docx.error_message)

        legacy_doc = extract_resume_document(b"1234", filename="old_resume.doc")
        self.assertFalse(legacy_doc.success)
        self.assertIn(".docx", legacy_doc.error_message or "")

    def test_separated_scores_never_falsely_show_100_percent(self) -> None:
        parsed = parse_structured_resume(
            "Riya Sharma\nriya@example.com\nSkills\nPython, SQL\nProjects\n- Built API in Python."
        )
        # Empty/unrecognized JD keywords must give 0% JD match, not 100%
        snap_unrec, _ = compute_ats_score_snapshot(
            resume_text=render_structured_resume_text(parsed),
            structured_resume=parsed,
            jd_text="Seeking enthusiastic collaborator with strong teamwork mindset.",
        )
        self.assertEqual(snap_unrec.jd_match_score_pct, 0.0)
        self.assertLess(snap_unrec.section_completeness_score, 100.0)
        self.assertTrue(snap_unrec.jd_match_reason)
        self.assertTrue(snap_unrec.formatting_reason)
        self.assertTrue(snap_unrec.section_completeness_reason)

    def test_offline_optimizer_is_grounded_and_never_invents_missing_skills(self) -> None:
        extracted = extract_resume_document(
            _make_realistic_sample_docx_bytes(include_table_warning=True),
            filename="riya.docx",
        )
        structured = parse_structured_resume(extracted.text)

        jd = (
            "Required Skills:\n"
            "- Strong Python, FastAPI, PostgreSQL, REST API, SQL, and Git.\n"
            "- Experience deploying workloads on Kubernetes and GraphQL with Terraform.\n"
        )
        opt = optimize_resume_for_jd(
            structured_resume=structured,
            original_raw_text=extracted.text,
            jd_text=jd,
            formatting_issues=extracted.formatting_issues,
            use_gemini=False,
        )

        self.assertEqual(opt.mode, "offline")
        self.assertEqual(opt.optimized_resume.location, "Bengaluru, India")
        for unverified in ("Kubernetes", "GraphQL", "Terraform"):
            self.assertIn(unverified, opt.missing_keywords)
            self.assertNotIn(unverified.lower(), [s.lower() for s in opt.optimized_resume.skills])

        rewritten_bullets = [b for e in opt.optimized_resume.experience for b in e.bullets] + [
            b for p in opt.optimized_resume.projects for b in p.bullets
        ]
        self.assertTrue(rewritten_bullets)
        for bullet in rewritten_bullets:
            self.assertNotIn("[add verified metric]", bullet.lower())
            self.assertFalse(bullet.lower().startswith("worked on"))
            self.assertFalse(bullet.lower().startswith("responsible for"))

        self.assertLess(opt.optimized_score.jd_match_score_pct, 100.0)
        self.assertGreater(opt.optimized_score.ats_formatting_score, opt.original_score.ats_formatting_score)

    def test_gemini_full_resume_optimization_and_anti_hallucination_guards(self) -> None:
        extracted = extract_resume_document(_make_realistic_sample_docx_bytes(), filename="riya.docx")
        structured = parse_structured_resume(extracted.text)
        jd = "Required Skills: Python, FastAPI, PostgreSQL, REST API, Docker, Kubernetes"

        # 1. Valid structured Gemini JSON response is accepted & preserves real roles/dates/location
        good_ai = _GeminiFullOptimizationOutput(
            optimized_summary=(
                "Backend Computer Science candidate experienced in Python, FastAPI, and PostgreSQL, "
                "building documented REST API services and relational database workflows."
            ),
            organized_skill_categories=[
                _GeminiSkillCategory(category="Languages", skills=["Python", "SQL"]),
                _GeminiSkillCategory(category="Backend & Databases", skills=["FastAPI", "PostgreSQL", "REST API"]),
                _GeminiSkillCategory(category="Frontend", skills=["React", "HTML", "CSS"]),
                _GeminiSkillCategory(category="Tools", skills=["Git", "Docker"]),
            ],
            improved_experience=[
                _GeminiExpEntry(
                    role="Software Intern",
                    organization="Acme Labs",
                    period="Jan 2026 - Present",
                    bullets=[
                        "Developed REST API endpoints in FastAPI integrated with PostgreSQL.",
                        "Executed unit testing workflows and peer code reviews using Git.",
                    ],
                )
            ],
            improved_projects=[
                _GeminiProjEntry(
                    name="Task Tracker",
                    technologies="Python, SQLite",
                    bullets=["Architected relational database schemas and implemented CRUD API routes in Python."],
                )
            ],
            changes_made=["Tailored Professional Summary for backend engineering focus."],
            recommended_missing_keywords=["Kubernetes"],
            recommended_improvements=["Add deployment scope if applicable."],
            missing_info_questions=[],
        )
        with patch(
            "src.resume_optimizer.invoke_structured_gemini",
            return_value=LLMInvocationResult(used_gemini=True, data=good_ai),
        ):
            opt_ai = optimize_resume_for_jd(
                structured_resume=structured,
                original_raw_text=extracted.text,
                jd_text=jd,
                use_gemini=True,
            )
        self.assertEqual(opt_ai.mode, "gemini")
        self.assertEqual(opt_ai.optimized_resume.location, "Bengaluru, India")
        self.assertIn("Architected relational database schemas", opt_ai.optimized_resume.projects[0].bullets[0])
        self.assertNotIn("Kubernetes", opt_ai.optimized_resume.skills)

        # 2. Hallucinated extra experience entry triggers safe fallback without fabricated company
        bad_ai = _GeminiFullOptimizationOutput(
            optimized_summary=good_ai.optimized_summary,
            organized_skill_categories=good_ai.organized_skill_categories,
            improved_experience=good_ai.improved_experience + [
                _GeminiExpEntry(
                    role="Fake Principal Engineer",
                    organization="Phantom Corp",
                    period="2020 - 2025",
                    bullets=["Scaled Kubernetes clusters by 500%."],
                )
            ],
            improved_projects=good_ai.improved_projects,
        )
        with patch(
            "src.resume_optimizer.invoke_structured_gemini",
            return_value=LLMInvocationResult(used_gemini=True, data=bad_ai),
        ):
            opt_guarded = optimize_resume_for_jd(
                structured_resume=structured,
                original_raw_text=extracted.text,
                jd_text=jd,
                use_gemini=True,
            )
        self.assertEqual(opt_guarded.mode, "offline")
        self.assertNotIn("Phantom Corp", opt_guarded.optimized_text)
        self.assertIsNotNone(opt_guarded.fallback_reason)

    def test_individual_section_regeneration_leaves_other_sections_intact(self) -> None:
        extracted = extract_resume_document(_make_realistic_sample_docx_bytes(), filename="riya.docx")
        structured = parse_structured_resume(extracted.text)
        original_edu = list(structured.education)

        updated, mode, _err = regenerate_resume_section(
            section="Summary",
            structured_resume=structured,
            original_raw_text=extracted.text,
            jd_text="Python, FastAPI, PostgreSQL",
            use_gemini=False,
        )
        self.assertEqual(mode, "offline")
        self.assertTrue(updated.summary.strip())
        self.assertEqual(updated.education, original_edu)
        self.assertEqual(updated.location, "Bengaluru, India")

    def test_all_three_templates_export_single_page_a4_pdf_and_a4_docx(self) -> None:
        extracted = extract_resume_document(_make_realistic_sample_docx_bytes(), filename="riya.docx")
        structured = parse_structured_resume(extracted.text)
        opt = optimize_resume_for_jd(
            structured_resume=structured,
            original_raw_text=extracted.text,
            jd_text="Python, FastAPI, PostgreSQL, Git",
            use_gemini=False,
        )

        a4_rect = pymupdf.paper_rect("a4")
        templates: list[TemplateName] = ["Professional", "Minimal", "Technical"]
        for tpl in templates:
            html_preview = build_resume_html_document(opt.optimized_resume, template_name=tpl, for_pdf=False)
            self.assertIn("Riya Sharma", html_preview)
            self.assertIn("Bengaluru, India", html_preview)
            self.assertIn("Languages:", html_preview)
            self.assertIn("Additional Information", html_preview)

            pdf_bytes = export_resume_to_pdf(opt.optimized_resume, template_name=tpl)
            self.assertTrue(pdf_bytes.startswith(b"%PDF-"))
            with pymupdf.open(stream=pdf_bytes, filetype="pdf") as pdf_doc:
                # Standard sample resume fits crisply onto 1 A4 page instead of spilling a few lines onto page 2.
                self.assertEqual(pdf_doc.page_count, 1)
                page_rect = pdf_doc[0].rect
                self.assertAlmostEqual(page_rect.width, a4_rect.width, delta=2.0)
                self.assertAlmostEqual(page_rect.height, a4_rect.height, delta=2.0)
                extracted_pdf = pdf_doc[0].get_text("text")
                self.assertIn("Riya Sharma", extracted_pdf)
                self.assertIn("Bengaluru, India", extracted_pdf)
                self.assertIn("Languages:", extracted_pdf)

            docx_bytes = export_resume_to_docx(opt.optimized_resume, template_name=tpl)
            loaded_doc = docx.Document(io.BytesIO(docx_bytes))
            self.assertAlmostEqual(loaded_doc.sections[0].page_width.inches, 8.27, delta=0.05)
            self.assertAlmostEqual(loaded_doc.sections[0].page_height.inches, 11.69, delta=0.05)
            from docx.oxml.ns import qn

            docx_text = "\n".join(
                "".join(t.text or "" for t in p._p.iter(qn("w:t")))
                for p in loaded_doc.paragraphs
            )
            self.assertIn("Riya Sharma", docx_text)
            self.assertIn("Bengaluru, India", docx_text)
            self.assertIn("Languages:", docx_text)

            ok_pdf, issues_pdf = verify_exported_resume(pdf_bytes, "pdf", opt.optimized_resume)
            self.assertTrue(ok_pdf, f"PDF verify failed for {tpl}: {issues_pdf}")
            ok_docx, issues_docx = verify_exported_resume(docx_bytes, "docx", opt.optimized_resume)
            self.assertTrue(ok_docx, f"DOCX verify failed for {tpl}: {issues_docx}")

    def test_bullet_quality_no_double_verbs_or_repeated_clauses(self) -> None:
        orig = (
            "Supported developing responsive website pages, implementing core functionality "
            "with HTML, CSS, and JavaScript."
        )
        res = rewrite_resume_bullet(orig, jd_text="HTML, CSS, JavaScript, React", use_gemini=False)
        for alt in res.alternatives:
            self.assertFalse(alt.rewritten_text.lower().startswith("delivered supported"))
            self.assertLessEqual(alt.rewritten_text.lower().count("implementing core functionality"), 1)

        # Delivered fixed UI issues must NOT produce Delivered Delivered or Delivered fixed
        res_fixed = rewrite_resume_bullet("Delivered fixed UI issues with React", jd_text="React", use_gemini=False)
        for alt in res_fixed.alternatives:
            self.assertNotIn("delivered delivered", alt.rewritten_text.lower())
            self.assertNotIn("delivered fixed", alt.rewritten_text.lower())

        # Validation layer reverts double-verb, repeated phrases, off-topic semantic drift, seniority inflation, or empty bullets
        self.assertEqual(
            validate_rewritten_bullet(orig, "Delivered Supported developing pages.", orig),
            orig,
        )
        self.assertEqual(
            validate_rewritten_bullet("Delivered fixed UI issues", "Delivered Delivered fixed UI issues.", "Delivered fixed UI issues"),
            "Delivered fixed UI issues",
        )
        self.assertEqual(
            validate_rewritten_bullet(
                orig,
                "Developed pages with REST API and MongoDB using REST API and MongoDB.",
                orig,
            ),
            orig,
        )
        self.assertEqual(
            validate_rewritten_bullet(
                "Assisted in testing payment modules using Pytest.",
                "Led and managed testing payment modules using Pytest.",
                "Assisted in testing payment modules using Pytest.",
            ),
            "Assisted in testing payment modules using Pytest.",
        )
        self.assertEqual(
            validate_rewritten_bullet(orig, "Coordinated quarterly budget planning spreadsheets.", orig),
            orig,
        )
        self.assertEqual(validate_rewritten_bullet(orig, "", orig), orig)

    def test_extracts_strengths_languages_portfolio_and_strips_sample_disclaimer(self) -> None:
        sample_text = (
            "SAMPLE RESUME – All names, contact details, organizations, and credentials are fictional.\n"
            "Ananya Verma | ananya@example.com | +91 9811122233 | Pune, India\n"
            "Portfolio\n"
            "https://ananyaverma.dev\n"
            "Technical Skills\n"
            "Languages: Python, SQL\n"
            "Projects\n"
            "Campus App | Python, SQL\n"
            "- Built campus event directory using Python and SQL.\n"
            "Certifications\n"
            "- Google Cloud Associate\n"
            "Strengths\n"
            "- Structured problem solving and clear technical documentation\n"
            "Languages\n"
            "- English, Hindi\n"
            "Additional Information\n"
            "- Hackathon Volunteer Mentor\n"
        )
        parsed = parse_structured_resume(sample_text)
        self.assertEqual(parsed.location, "Pune, India")
        self.assertIn("https://ananyaverma.dev", parsed.links)
        self.assertEqual(parsed.certifications, ["Google Cloud Associate"])
        joined_add = " ".join(parsed.additional_info)
        self.assertIn("Strengths:", joined_add)
        self.assertIn("English, Hindi", joined_add)
        self.assertIn("Hackathon Volunteer Mentor", joined_add)
        self.assertNotIn("fictional", rendered_text := render_structured_resume_text(parsed).lower())
        self.assertIn("pune, india", rendered_text)

    def test_gemini_error_classification_quota_auth_network_and_connection_test(self) -> None:
        self.assertEqual(
            _categorize_gemini_exception(RuntimeError("401 API_KEY_INVALID: API key not valid")),
            "auth_error",
        )
        self.assertEqual(
            _categorize_gemini_exception(RuntimeError("You exceeded your current quota, check your plan and billing")),
            "quota_exhausted",
        )
        self.assertEqual(
            _categorize_gemini_exception(RuntimeError("429 Too Many Requests: retry in 4s")),
            "rate_limit",
        )
        self.assertEqual(
            _categorize_gemini_exception(RuntimeError("ConnectTimeout: Failed to resolve host")),
            "network_error",
        )

        # Unconfigured test_gemini_connection reports unconfigured honestly
        with patch("src.llm_client._read_gemini_key", return_value=""):
            conn = test_gemini_connection()
            self.assertFalse(conn.connected)
            self.assertEqual(conn.error_category, "unconfigured")

    def test_long_resume_flows_across_multiple_a4_pages_cleanly(self) -> None:
        from src.resume_parser import ResumeExperienceEntry, StructuredResume

        long_resume = StructuredResume(
            full_name="Devika Nair",
            target_role="Senior Backend Engineer",
            email="devika@example.com",
            phone="+91-9900112233",
            location="Bengaluru, India",
            summary="Experienced software engineer specializing in Python microservices, PostgreSQL, and Docker.",
            skill_categories={
                "Languages": ["Python", "SQL", "TypeScript"],
                "Backend": ["FastAPI", "Django", "REST API"],
                "Databases": ["PostgreSQL", "Redis", "MongoDB"],
                "Tools & Cloud": ["Docker", "Kubernetes", "Git", "CI/CD"],
            },
            skills=["Python", "SQL", "TypeScript", "FastAPI", "Django", "REST API", "PostgreSQL", "Redis", "MongoDB", "Docker", "Kubernetes", "Git", "CI/CD"],
            experience=[
                ResumeExperienceEntry(
                    role=f"Software Engineer {i}",
                    organization=f"TechCorp {i}",
                    period=f"202{i} - 202{i+1}",
                    bullets=[
                        f"Engineered distributed microservice module {j} using Python, FastAPI, PostgreSQL, and Docker for enterprise workflows."
                        for j in range(1, 7)
                    ],
                )
                for i in range(1, 7)
            ],
            education=["B.Tech Computer Science, National Institute of Technology"],
        )
        pdf_bytes = export_resume_to_pdf(long_resume, template_name="Technical")
        self.assertGreaterEqual(get_pdf_page_count(pdf_bytes), 2)
        with pymupdf.open(stream=pdf_bytes, filetype="pdf") as pdf_doc:
            full_text = "\n".join(page.get_text("text") for page in pdf_doc)
            self.assertIn("Software Engineer 6", full_text)
            self.assertIn("National Institute of Technology", full_text)
            # Check email mailto hyperlink annotation is embedded in PDF
            first_page_links = [lnk.get("uri", "") for lnk in pdf_doc[0].get_links()]
            self.assertTrue(any("mailto:devika@example.com" in u for u in first_page_links))

    def test_missing_keyword_insights_audit_and_downloadable_report(self) -> None:
        extracted = extract_resume_document(_make_realistic_sample_docx_bytes(), filename="riya.docx")
        structured = parse_structured_resume(extracted.text)
        jd = (
            "Required Qualifications:\n"
            "- Bachelor in Computer Science.\n"
            "- Experience with Python, FastAPI, Docker, and Kubernetes.\n\n"
            "Preferred / Nice to Have:\n"
            "- Exposure to GraphQL or Redis.\n"
        )
        opt = optimize_resume_for_jd(structured, extracted.text, jd, extracted.formatting_issues, use_gemini=False)
        self.assertTrue(opt.missing_keyword_insights)
        kw_map = {k.keyword: k for k in opt.missing_keyword_insights}
        self.assertIn("Kubernetes", kw_map)
        self.assertEqual(kw_map["Kubernetes"].requirement_type, "Mandatory")
        if "GraphQL" in kw_map:
            self.assertEqual(kw_map["GraphQL"].requirement_type, "Preferred")
        self.assertEqual(len(opt.formatting_audit), 8)
        self.assertIn("Aligned:", opt.education_alignment)
        report_md = build_ats_analysis_report_markdown(opt)
        self.assertIn("Resume–JD Match Score", report_md)
        self.assertIn("Formatting Audit", report_md)


if __name__ == "__main__":
    unittest.main()
