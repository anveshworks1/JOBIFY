"""Streamlit AppTest integration tests for multipage JOBIFY UI."""

from __future__ import annotations

import gc
import unittest
from pathlib import Path
from unittest.mock import patch

import pymupdf
from streamlit.testing.v1 import AppTest

APP_PATH = str(Path(__file__).resolve().parent.parent / "app.py")

ALL_PAGES = [
    "app_pages/overview.py",
    "app_pages/resume_analyzer.py",
    "app_pages/skill_matrix.py",
    "app_pages/resume_coach.py",
    "app_pages/bullet_rewriter.py",
    "app_pages/ats_resume_builder.py",
]

_TEST_JD_TEXT = (
    "We are looking for a Python & AI Backend Intern.\n\n"
    "Required Skills:\n"
    "- Strong fundamentals in Python, SQL, and REST APIs.\n"
    "- Experience with FastAPI, Pandas, PostgreSQL, and Pytest.\n"
    "- Comfort using Git, GitHub, Docker, and Agile workflows.\n"
)


def _sample_resume_pdf_bytes() -> bytes:
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text(
        (72, 72),
        (
            "Riya Sharma - Computer Science Undergraduate\n"
            "Technical Skills: Python, FastAPI, Pandas, PostgreSQL, Git, GitHub, Pytest, React.\n"
            "Projects\n"
            "- Built an internship portal backend using FastAPI and PostgreSQL.\n"
            "- Developed automated unit tests with Pytest and collaborated via Agile sprints."
        ),
        fontsize=11,
    )
    pdf_bytes = doc.tobytes()
    doc.close()
    return pdf_bytes


class TestJobifyApp(unittest.TestCase):
    def tearDown(self) -> None:
        gc.collect()

    def test_initial_overview_and_removed_ui_absent(self) -> None:
        at = AppTest.from_file(APP_PATH, default_timeout=20).run()
        self.assertFalse(at.exception)
        self.assertTrue(any(t.value == "Welcome to JOBIFY" for t in at.title))
        # No fabricated metrics on Overview before real analysis exists
        self.assertEqual(len(at.metric), 0)

        all_text = " ".join(
            [e.value for e in at.title]
            + [e.value for e in at.subheader]
            + [e.value for e in at.caption]
            + [e.value for e in at.markdown]
        )
        self.assertNotIn("AI-Powered Resume Analysis & Job Matching System", all_text)
        self.assertNotIn("Multi-Job Comparison", all_text)
        self.assertNotIn("Advanced Scoring Settings", all_text)
        self.assertNotIn("Inferred Skill Weight", all_text)
        self.assertNotIn("Load demo job description", all_text)
        self.assertFalse(any(b.key == "hero_load_demo_btn" for b in at.button))
        self.assertEqual(len(at.slider), 0)

    def test_all_sidebar_navigation_pages_load_cleanly(self) -> None:
        at = AppTest.from_file(APP_PATH, default_timeout=20).run()
        for page_path in ALL_PAGES:
            at.switch_page(page_path).run()
            self.assertFalse(at.exception, f"Exception on {page_path}: {at.exception}")

    def test_analyze_without_inputs_shows_warning(self) -> None:
        at = AppTest.from_file(APP_PATH, default_timeout=20).run()
        at.switch_page("app_pages/resume_analyzer.py").run()
        jd_area = at.text_area(key="jd_text_input")
        self.assertEqual(
            jd_area.placeholder,
            "Paste the full job description here, including the Required Skills section...",
        )
        at.button(key="analyze_match_btn").click().run()
        self.assertFalse(at.exception)
        self.assertTrue(
            any("Please paste a job description first." in w.value for w in at.warning)
        )

    def test_full_single_job_flow_across_overview_analyzer_matrix_coach_rewriter(self) -> None:
        at = AppTest.from_file(APP_PATH, default_timeout=20).run()

        # Run in offline mode so tests stay deterministic without network
        at.session_state["use_gemini_toggle"] = False

        at.switch_page("app_pages/resume_analyzer.py").run()
        self.assertFalse(any(b.key == "load_sample_jd_btn" for b in at.button))
        at.text_area(key="jd_text_input").set_value(_TEST_JD_TEXT).run()
        self.assertFalse(at.exception)
        self.assertIn("Python", at.session_state["jd_text_input"])

        at.file_uploader(key="resume_pdf_uploader").upload(
            "riya_resume.pdf",
            _sample_resume_pdf_bytes(),
        )
        at.button(key="analyze_match_btn").click().run()
        self.assertFalse(at.exception)
        self.assertTrue(at.session_state["analysis_active"])
        self.assertEqual(len(at.echarts_chart), 3)

        analyzer_md = " ".join(m.value for m in at.markdown)
        self.assertIn("Pages", analyzer_md)
        self.assertIn("Words", analyzer_md)
        self.assertIn("Characters", analyzer_md)
        self.assertIn("Explicit Skills", analyzer_md)
        self.assertIn("Inferred Skills", analyzer_md)
        self.assertIn("Missing Skills", analyzer_md)
        self.assertIn("What this means", analyzer_md)
        self.assertTrue(any(b.key == "toggle_resume_preview_btn" for b in at.button))
        self.assertTrue(any(b.key == "what_means_matrix_btn" for b in at.button))
        self.assertTrue(any("next step" in b.label.lower() for b in at.button))

        # Toggle extracted resume preview button shows text preview
        at.button(key="toggle_resume_preview_btn").click().run()
        self.assertFalse(at.exception)
        self.assertTrue(at.session_state["show_resume_preview"])

        # Ensure scoring formula text is not displayed as an inline caption
        analyzer_captions = " ".join(c.value for c in at.caption)
        self.assertNotIn("Explicit ×", analyzer_captions)

        # Clicking Analyze twice runs cleanly without exceptions
        at.button(key="analyze_match_btn").click().run()
        self.assertFalse(at.exception)
        self.assertTrue(at.session_state["analysis_active"])

        # Technical details expander check
        self.assertTrue(any("technical details" in exp.label.lower() for exp in at.expander))

        # Check Overview reflects real session analysis data with circular match gauge
        at.switch_page("app_pages/overview.py").run()
        self.assertFalse(at.exception)
        self.assertGreaterEqual(len(at.metric), 4)
        self.assertEqual(len(at.echarts_chart), 2)
        self.assertTrue(
            any("advanced settings" in exp.label.lower() for exp in at.sidebar.expander)
        )
        self.assertTrue(
            any("latest match" in m.value.lower() for m in at.sidebar.markdown)
        )

        # Check Skill Matrix displays dataframes and evidence
        at.switch_page("app_pages/skill_matrix.py").run()
        self.assertFalse(at.exception)
        self.assertGreaterEqual(len(at.dataframe), 2)
        self.assertNotIn("Score Contribution", at.dataframe[0].value.columns)

        # Check Resume Coach renders suggestions cleanly and points to Bullet Rewriter
        at.switch_page("app_pages/resume_coach.py").run()
        self.assertFalse(at.exception)
        self.assertTrue(any("ats bullet rewriter" in b.label.lower() for b in at.button))

        # Check Bullet Rewriter ends with Back to Overview (no Next step button)
        at.switch_page("app_pages/bullet_rewriter.py").run()
        self.assertFalse(at.exception)
        self.assertTrue(any("back to overview" in b.label.lower() for b in at.button))
        self.assertFalse(any("next step" in b.label.lower() for b in at.button))

        # Clear JD resets analysis state
        at.switch_page("app_pages/resume_analyzer.py").run()
        at.button(key="clear_jd_btn").click().run()
        self.assertFalse(at.exception)
        self.assertFalse(at.session_state["analysis_active"])
        self.assertIsNone(at.session_state["chroma_index_info"])

        # Hero "Analyze my resume" navigates cleanly to Resume Analyzer
        at.switch_page("app_pages/overview.py").run()
        at.button(key="hero_analyze_btn").click().run()
        self.assertFalse(at.exception)

        # Analyze again then click Clear my data in sidebar -> clears everything & returns to Overview
        at.file_uploader(key="resume_pdf_uploader").upload(
            "riya_resume.pdf",
            _sample_resume_pdf_bytes(),
        )
        at.text_area(key="jd_text_input").set_value(_TEST_JD_TEXT).run()
        at.button(key="analyze_match_btn").click().run()
        self.assertTrue(at.session_state["analysis_active"])
        at.sidebar.button(key="sidebar_clear_data_btn").click().run()
        self.assertFalse(at.exception)
        self.assertIsNone(at.session_state["pdf_result"])
        self.assertFalse(at.session_state["analysis_active"])
        self.assertIsNone(at.session_state["chroma_index_info"])
        self.assertTrue(any("cleared" in s.value.lower() for s in at.success))

    def test_bullet_rewriter_offline_gemini_copy_buttons_and_clear_on_change(self) -> None:
        from src.bullet_rewriter import _GeminiBulletOption, _GeminiBulletRewriteOutput
        from src.config import AppConfig
        from src.llm_client import LLMInvocationResult

        at = AppTest.from_file(APP_PATH, default_timeout=20).run()
        at.session_state["use_gemini_toggle"] = False

        at.switch_page("app_pages/resume_analyzer.py").run()
        at.file_uploader(key="resume_pdf_uploader").upload(
            "riya_resume.pdf",
            _sample_resume_pdf_bytes(),
        )
        at.text_area(key="jd_text_input").set_value(_TEST_JD_TEXT).run()
        at.button(key="analyze_match_btn").click().run()

        # 1. Offline fallback state + 3 copy buttons
        at.switch_page("app_pages/bullet_rewriter.py").run()
        at.button(key="rewrite_bullet_btn").click().run()
        self.assertFalse(at.exception)
        offline_res = at.session_state["selected_bullet_rewrite"]
        self.assertIsNotNone(offline_res)
        self.assertEqual(offline_res.mode, "offline")
        self.assertEqual(len(offline_res.alternatives), 3)
        self.assertEqual(len({a.rewritten_text for a in offline_res.alternatives}), 3)
        self.assertTrue(any("Offline Fallback Suggestion" in m.value for m in at.markdown))
        self.assertIsNotNone(at.get_by_key("copy_rewrite_0"))
        self.assertIsNotNone(at.get_by_key("copy_rewrite_1"))
        self.assertIsNotNone(at.get_by_key("copy_rewrite_2"))

        # 2. Changing selected bullet clears old suggestions
        bullet_select = at.selectbox(key="bullet_rewriter_select")
        self.assertGreaterEqual(len(bullet_select.options), 2)
        bullet_select.select(bullet_select.options[1]).run()
        self.assertFalse(at.exception)
        self.assertIsNone(at.session_state["selected_bullet_rewrite"])

        # 3. Mocked Gemini state renders Gemini AI Suggestion
        mock_ai = _GeminiBulletRewriteOutput(
            alternatives=[
                _GeminiBulletOption(
                    style="1. Action-First",
                    rewritten_text="Engineered automated unit tests using Pytest across Agile sprints.",
                    rationale="Action verb lead.",
                ),
                _GeminiBulletOption(
                    style="2. Skill-Focused",
                    rewritten_text="Applied Pytest and Agile workflows to develop automated unit tests.",
                    rationale="Skill lead.",
                ),
                _GeminiBulletOption(
                    style="3. Impact-Ready",
                    rewritten_text="Strengthened reliability by developing automated unit tests with Pytest [add verified metric].",
                    rationale="Outcome lead.",
                ),
            ]
        )
        fake_cfg = AppConfig(gemini_configured=True)
        with (
            patch("src.config.get_config", return_value=fake_cfg),
            patch(
                "src.bullet_rewriter.invoke_structured_gemini",
                return_value=LLMInvocationResult(used_gemini=True, data=mock_ai),
            ),
        ):
            at.session_state["use_gemini_toggle"] = True
            at.button(key="rewrite_bullet_btn").click().run()
            self.assertFalse(at.exception)
            ai_res = at.session_state["selected_bullet_rewrite"]
            self.assertEqual(ai_res.mode, "gemini")
            self.assertTrue(any("Gemini AI Suggestion" in m.value for m in at.markdown))

    def test_bullet_rewriter_shows_helpful_message_when_only_education_exists(self) -> None:
        doc = pymupdf.open()
        page = doc.new_page()
        page.insert_text(
            (72, 72),
            (
                "Aarav Mehta | aarav@example.com\n"
                "Education\n"
                "- B.Tech in Computer Science, State University, CGPA 8.9\n"
                "Skills\n"
                "- Python, SQL, Git\n"
            ),
            fontsize=11,
        )
        edu_only_pdf = doc.tobytes()
        doc.close()

        at = AppTest.from_file(APP_PATH, default_timeout=20).run()
        at.switch_page("app_pages/resume_analyzer.py").run()
        at.file_uploader(key="resume_pdf_uploader").upload("edu_only.pdf", edu_only_pdf).run()
        at.switch_page("app_pages/bullet_rewriter.py").run()
        self.assertFalse(at.exception)
        self.assertTrue(
            any("add project or work experience details" in msg.value.lower() for msg in at.info)
        )

    def test_qa_edge_cases_second_resume_scanned_pdf_and_non_pdf(self) -> None:
        # Build blank/scanned PDF and a second valid resume
        blank_doc = pymupdf.open()
        blank_doc.new_page()
        blank_pdf = blank_doc.tobytes()
        blank_doc.close()

        second_doc = pymupdf.open()
        page = second_doc.new_page()
        page.insert_text(
            (72, 72),
            "Alex Verma\nSkills: C++, Linux\nProjects\n- Implemented an embedded scheduler in C++.",
            fontsize=11,
        )
        second_pdf = second_doc.tobytes()
        second_doc.close()

        at = AppTest.from_file(APP_PATH, default_timeout=20).run()
        at.switch_page("app_pages/resume_analyzer.py").run()

        # Resume uploaded without JD warns cleanly when Analyze clicked
        at.file_uploader(key="resume_pdf_uploader").upload("riya.pdf", _sample_resume_pdf_bytes()).run()
        at.button(key="analyze_match_btn").click().run()
        self.assertFalse(at.exception)
        self.assertTrue(
            any("Please paste a job description first." in w.value for w in at.warning)
        )
        self.assertFalse(at.session_state["analysis_active"])

        # Complete an analysis for Resume #1
        at.text_area(key="jd_text_input").set_value(_TEST_JD_TEXT).run()
        at.button(key="analyze_match_btn").click().run()
        self.assertTrue(at.session_state["analysis_active"])
        self.assertIsNotNone(at.session_state["chroma_index_info"])

        # Uploading a second, different resume clears stale analysis state
        at.file_uploader(key="resume_pdf_uploader").upload("alex.pdf", second_pdf).run()
        self.assertFalse(at.exception)
        self.assertFalse(at.session_state["analysis_active"])
        self.assertIsNone(at.session_state["chroma_index_info"])

        # Scanned/empty PDF and non-PDF payload handle errors gracefully without crash
        at.file_uploader(key="resume_pdf_uploader").upload("scanned.pdf", blank_pdf).run()
        self.assertFalse(at.exception)
        self.assertTrue(at.error)
        self.assertFalse(at.session_state["analysis_active"])

        at.file_uploader(key="resume_pdf_uploader").upload("bad.pdf", b"not a real pdf").run()
        self.assertFalse(at.exception)
        self.assertTrue(at.error)

    def test_resume_analyzer_zero_explicit_and_many_inferred_chips(self) -> None:
        # Case 1: 0 explicit / many missing skills ("None yet" + "+N more")
        zero_doc = pymupdf.open()
        p1 = zero_doc.new_page()
        p1.insert_text(
            (72, 72),
            "Maya Lin\nSummary\n- Coordinated campus volunteer events and student schedules.",
            fontsize=11,
        )
        zero_pdf = zero_doc.tobytes()
        zero_doc.close()

        at = AppTest.from_file(APP_PATH, default_timeout=20).run()
        at.switch_page("app_pages/resume_analyzer.py").run()
        at.file_uploader(key="resume_pdf_uploader").upload("maya.pdf", zero_pdf).run()
        at.text_area(key="jd_text_input").set_value(
            "Required Skills:\nPython, Docker, AWS, Kubernetes, SQL, React, Git, Linux"
        ).run()
        at.button(key="analyze_match_btn").click().run()
        self.assertFalse(at.exception)
        md_zero = " ".join(m.value for m in at.markdown)
        self.assertIn("None yet", md_zero)
        self.assertIn("more", md_zero)

        # Case 2: many inferred skills (relation phrases without explicit keywords)
        inf_doc = pymupdf.open()
        p2 = inf_doc.new_page()
        p2.insert_text(
            (72, 72),
            (
                "Rohan Das\nProjects\n"
                "- Built responsive web development portals and frontend UI forms for student clubs.\n"
                "- Designed a database-backed timetable tool using version control workflows and automated testing.\n"
            ),
            fontsize=11,
        )
        inf_pdf = inf_doc.tobytes()
        inf_doc.close()

        at.file_uploader(key="resume_pdf_uploader").upload("rohan.pdf", inf_pdf).run()
        at.text_area(key="jd_text_input").set_value(
            "Required Skills:\nHTML, CSS, JavaScript, SQL, Git, Pytest, REST API"
        ).run()
        at.button(key="analyze_match_btn").click().run()
        self.assertFalse(at.exception)
        md_inf = " ".join(m.value for m in at.markdown)
        self.assertIn("Inferred Skills", md_inf)
        self.assertIn("Explicit Skills", md_inf)

    def test_ats_resume_builder_docx_and_pdf_end_to_end(self) -> None:
        import io
        import docx

        doc = docx.Document()
        doc.add_paragraph("Riya Sharma - Backend Developer")
        doc.add_paragraph("riya@example.com | +91-9876543210")
        doc.add_paragraph("Skills")
        doc.add_paragraph("Python, FastAPI, Git")
        doc.add_paragraph("Projects")
        doc.add_paragraph("Student Portal | FastAPI, PostgreSQL")
        doc.add_paragraph("- Worked on backend API routes and SQL queries.")
        doc.add_paragraph("Education")
        doc.add_paragraph("B.Tech Computer Science")
        docx_buf = io.BytesIO()
        doc.save(docx_buf)

        at = AppTest.from_file(APP_PATH, default_timeout=20).run()
        at.session_state["use_gemini_toggle"] = False
        at.switch_page("app_pages/ats_resume_builder.py").run()
        self.assertFalse(at.exception)

        # Upload DOCX resume -> verify sidebar Active Resume stays synchronized immediately!
        at.file_uploader(key="builder_file_uploader").upload("riya.docx", docx_buf.getvalue()).run()
        self.assertFalse(at.exception)
        self.assertIsNotNone(at.session_state["builder_structured_resume"])
        sidebar_md = " ".join(m.value for m in at.sidebar.markdown)
        self.assertIn("riya.docx", sidebar_md)
        self.assertNotIn("No resume uploaded", sidebar_md)

        at.text_area(key="builder_jd_input").set_value(_TEST_JD_TEXT).run()
        at.button(key="builder_optimize_btn").click().run()
        self.assertFalse(at.exception)
        opt_res = at.session_state["builder_optimization_result"]
        self.assertIsNotNone(opt_res)

        builder_md = " ".join(m.value for m in at.markdown)
        self.assertIn("Resume–JD Match Score", builder_md)
        self.assertIn("ATS Formatting Score", builder_md)
        self.assertIn("Section Completeness Score", builder_md)
        self.assertIn("What Was Improved", builder_md)
        self.assertIn("1. Upload Resume", builder_md)
        self.assertIn("ats-template-professional", builder_md)
        self.assertTrue(any("latest match" in m.value.lower() for m in at.sidebar.markdown))

        # Switch template to Technical and confirm preview + download buttons exist
        at.radio(key="builder_template").set_value("Technical").run()
        self.assertFalse(at.exception)
        self.assertTrue(any("ats-template-technical" in m.value for m in at.markdown))
        self.assertIsNotNone(at.get_by_key("builder_download_pdf_btn"))
        self.assertIsNotNone(at.get_by_key("builder_download_docx_btn"))
        self.assertIsNotNone(at.get_by_key("builder_download_report_btn"))
        self.assertIsNotNone(at.get_by_key("builder_regen_full_btn"))

        # Test Step 2 add + delete + undo works cleanly
        orig_proj_cnt = len(at.session_state["builder_structured_resume"].projects)
        at.button(key="bld_add_proj_btn").click().run()
        self.assertEqual(len(at.session_state["builder_structured_resume"].projects), orig_proj_cnt + 1)
        at.button(key="builder_undo_btn").click().run()
        self.assertEqual(len(at.session_state["builder_structured_resume"].projects), orig_proj_cnt)

        # Reject empty JD cleanly with warning
        at.button(key="builder_clear_jd_btn").click().run()
        at.button(key="builder_optimize_btn").click().run()
        self.assertFalse(at.exception)
        self.assertTrue(at.warning)

        # Restore JD and test individual section regeneration without losing edits
        at.text_area(key="builder_jd_input").set_value(_TEST_JD_TEXT).run()
        at.button(key="regen_summary_btn").click().run()
        self.assertFalse(at.exception)

        # Replacing with PDF updates BOTH builder and sidebar cleanly
        at.file_uploader(key="builder_file_uploader").upload(
            "riya.pdf", _sample_resume_pdf_bytes()
        ).run()
        self.assertFalse(at.exception)
        self.assertEqual(at.session_state["builder_doc_result"].file_type, "pdf")
        self.assertTrue(any("riya.pdf" in m.value for m in at.sidebar.markdown))

        # Confirm Reset All clears sidebar and builder completely
        at.button(key="builder_clear_btn").click().run()
        self.assertFalse(at.exception)
        self.assertTrue(any("No resume uploaded" in m.value for m in at.sidebar.markdown))


if __name__ == "__main__":
    unittest.main()
