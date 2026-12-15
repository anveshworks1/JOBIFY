"""Unit tests for Phase 2 JOBIFY modules (Gemini fallback, improver, rewriter, multi-job)."""

from __future__ import annotations

import os
import unittest
from unittest.mock import MagicMock, patch

from pydantic import BaseModel

from src.bullet_rewriter import extract_resume_bullets, rewrite_resume_bullet
from src.llm_client import has_gemini_api_key, invoke_structured_gemini
from src.matcher import match_resume_to_jd
from src.multi_job_comparer import JobTargetInput, compare_resume_across_jobs
from src.resume_improver import analyze_resume_improvements, parse_resume_sections


class _DummySchema(BaseModel):
    answer: str


class TestGeminiClient(unittest.TestCase):
    def test_offline_fallback_without_api_key(self) -> None:
        with patch.dict(os.environ, {"GEMINI_API_KEY": ""}, clear=False):
            self.assertFalse(has_gemini_api_key())
            res = invoke_structured_gemini("sys", "user", _DummySchema)
            self.assertFalse(res.used_gemini)
            self.assertIsNone(res.data)
            self.assertIn("not configured", (res.fallback_reason or "").lower())

    def test_placeholder_api_key_treated_as_unconfigured(self) -> None:
        with patch.dict(os.environ, {"GEMINI_API_KEY": "your_gemini_api_key_here"}, clear=False):
            self.assertFalse(has_gemini_api_key())

    def test_mocked_gemini_success_and_error_fallback(self) -> None:
        mock_llm = MagicMock()
        mock_structured = MagicMock()
        mock_structured.invoke.return_value = _DummySchema(answer="ok")
        mock_llm.with_structured_output.return_value = mock_structured

        with patch.dict(os.environ, {"GEMINI_API_KEY": "test-fake-key-for-unit-test"}, clear=False):
            with patch("src.llm_client.create_gemini_chat_model", return_value=mock_llm):
                res = invoke_structured_gemini("sys", "user", _DummySchema)
                self.assertTrue(res.used_gemini)
                self.assertEqual(res.data, _DummySchema(answer="ok"))

            mock_structured.invoke.side_effect = RuntimeError("429 Quota exceeded")
            with patch("src.llm_client.create_gemini_chat_model", return_value=mock_llm):
                res_quota = invoke_structured_gemini("sys", "user", _DummySchema)
                self.assertFalse(res_quota.used_gemini)
                self.assertIn("quota", (res_quota.fallback_reason or "").lower())

            mock_structured.invoke.side_effect = ValueError(
                "401 API_KEY_INVALID for key=super-secret-dummy-value"
            )
            with patch("src.llm_client.create_gemini_chat_model", return_value=mock_llm):
                res_auth = invoke_structured_gemini("sys", "user", _DummySchema)
                self.assertFalse(res_auth.used_gemini)
                self.assertIn("invalid", (res_auth.fallback_reason or "").lower())
                self.assertNotIn("super-secret-dummy-value", res_auth.fallback_reason or "")

            mock_structured.invoke.side_effect = TimeoutError("Request timed out")
            with patch("src.llm_client.create_gemini_chat_model", return_value=mock_llm):
                res_timeout = invoke_structured_gemini("sys", "user", _DummySchema)
                self.assertFalse(res_timeout.used_gemini)
                self.assertIn("timed out", (res_timeout.fallback_reason or "").lower())

    def test_retired_model_upgrades_to_supported_default(self) -> None:
        from src.config import DEFAULT_GEMINI_MODEL, get_config

        with patch.dict(os.environ, {"GEMINI_MODEL": "gemini-2.5-flash"}, clear=False):
            cfg = get_config()
            self.assertEqual(cfg.gemini_model, DEFAULT_GEMINI_MODEL)

    def test_404_model_not_found_retries_fallback_model(self) -> None:
        first_llm = MagicMock()
        first_structured = MagicMock()
        first_structured.invoke.side_effect = RuntimeError("404 NOT_FOUND: model unavailable")
        first_llm.with_structured_output.return_value = first_structured

        fallback_llm = MagicMock()
        fallback_structured = MagicMock()
        fallback_structured.invoke.return_value = _DummySchema(answer="recovered")
        fallback_llm.with_structured_output.return_value = fallback_structured

        with patch.dict(
            os.environ,
            {"GEMINI_API_KEY": "test-fake-key-for-unit-test", "GEMINI_MODEL": "custom-retired-model"},
            clear=False,
        ):
            with patch(
                "src.llm_client.create_gemini_chat_model",
                side_effect=[first_llm, fallback_llm],
            ) as mock_factory:
                res = invoke_structured_gemini("sys", "user", _DummySchema)
                self.assertTrue(res.used_gemini)
                self.assertEqual(res.data, _DummySchema(answer="recovered"))
                self.assertEqual(mock_factory.call_count, 2)

    def test_503_unavailable_retries_alternate_model(self) -> None:
        first_llm = MagicMock()
        first_structured = MagicMock()
        first_structured.invoke.side_effect = RuntimeError(
            "503 UNAVAILABLE: This model is currently experiencing high demand."
        )
        first_llm.with_structured_output.return_value = first_structured

        fallback_llm = MagicMock()
        fallback_structured = MagicMock()
        fallback_structured.invoke.return_value = _DummySchema(answer="recovered_503")
        fallback_llm.with_structured_output.return_value = fallback_structured

        with patch.dict(
            os.environ,
            {"GEMINI_API_KEY": "test-fake-key-for-unit-test", "GEMINI_MODEL": "gemini-3.5-flash-lite"},
            clear=False,
        ):
            with patch(
                "src.llm_client.create_gemini_chat_model",
                side_effect=[first_llm, fallback_llm],
            ) as mock_factory:
                res = invoke_structured_gemini("sys", "user", _DummySchema)
                self.assertTrue(res.used_gemini)
                self.assertEqual(res.data, _DummySchema(answer="recovered_503"))
                self.assertEqual(mock_factory.call_count, 2)


class TestResumeImprover(unittest.TestCase):
    def test_detects_weak_sections_and_explains_why(self) -> None:
        resume_text = (
            "Jane Doe\n"
            "Projects\n"
            "- Worked on a backend API using FastAPI and PostgreSQL.\n"
            "Education\n"
            "- B.Tech Computer Science"
        )
        jd_text = "Required: Python, SQL, FastAPI, Docker, Pytest"
        report = match_resume_to_jd(resume_text, jd_text)
        sections = parse_resume_sections(resume_text)
        self.assertIn("Projects", sections)
        self.assertNotIn("Skills", sections)

        imp_report = analyze_resume_improvements(resume_text, jd_text, report, use_gemini=False)
        self.assertEqual(imp_report.mode, "offline")
        self.assertIn("Skills", imp_report.missing_sections)
        self.assertTrue(imp_report.improvements)
        for imp in imp_report.improvements:
            self.assertTrue(imp.why_it_matters)
            self.assertTrue(imp.suggestion)

    def test_mocked_gemini_resume_improvements(self) -> None:
        from src.llm_client import LLMInvocationResult
        from src.resume_improver import _GeminiImprovementEntry, _GeminiImprovementOutput

        resume_text = "Projects\n- Built a FastAPI API."
        jd_text = "Required: Python, FastAPI, Docker"
        report = match_resume_to_jd(resume_text, jd_text)

        gemini_payload = _GeminiImprovementOutput(
            improvements=[
                _GeminiImprovementEntry(
                    section="Skills",
                    severity="High",
                    finding="No dedicated Technical Skills section heading detected.",
                    suggestion="Add a Technical Skills section listing Python and FastAPI.",
                    why_it_matters="Improves ATS keyword visibility for required skills.",
                ),
                _GeminiImprovementEntry(
                    section="Projects",
                    severity="Medium",
                    finding="Project bullet lacks scope details.",
                    suggestion="Clarify the endpoints and purpose of the FastAPI API.",
                    why_it_matters="Helps recruiters evaluate backend engineering depth.",
                ),
            ]
        )
        with patch(
            "src.resume_improver.invoke_structured_gemini",
            return_value=LLMInvocationResult(used_gemini=True, data=gemini_payload),
        ):
            ai_report = analyze_resume_improvements(resume_text, jd_text, report, use_gemini=True)
            self.assertEqual(ai_report.mode, "gemini")
            self.assertEqual(len(ai_report.improvements), 2)
            self.assertTrue(all(i.is_ai_generated for i in ai_report.improvements))


class TestBulletRewriter(unittest.TestCase):
    def test_filters_out_education_degrees_colleges_contacts_and_skills(self) -> None:
        resume_text = (
            "Riya Sharma\n"
            "riya@example.com | +91 9876543210 | https://github.com/riyasharma\n"
            "Summary\n"
            "- Motivated Computer Science student seeking software engineering internships.\n"
            "Education\n"
            "- B.Tech in Computer Science and Engineering, National Institute of Technology\n"
            "- Class XII CBSE Board, Delhi Public School (94.5%)\n"
            "Technical Skills\n"
            "- Languages & Frameworks: Python, FastAPI, PostgreSQL, Docker, Pytest\n"
            "Internships\n"
            "Software Engineering Intern | Acme Tech | May 2025 - Jul 2025\n"
            "- Worked on a backend REST API with FastAPI and PostgreSQL for course registration.\n"
            "Projects\n"
            "JOBIFY Resume Analyzer | Python, Streamlit\n"
            "- Built automated PDF extraction and skill matching pipelines using PyMuPDF.\n"
            "Achievements\n"
            "- Won first place in the annual college hackathon with a prototype Streamlit app.\n"
        )
        bullets = extract_resume_bullets(resume_text)
        self.assertEqual(len(bullets), 3)
        joined = " ".join(bullets)
        self.assertNotIn("B.Tech", joined)
        self.assertNotIn("National Institute of Technology", joined)
        self.assertNotIn("Class XII", joined)
        self.assertNotIn("riya@example.com", joined)
        self.assertNotIn("Motivated Computer Science", joined)
        self.assertNotIn("Languages & Frameworks", joined)
        self.assertNotIn("Acme Tech | May 2025", joined)
        self.assertIn("FastAPI", bullets[0])
        self.assertIn("PyMuPDF", bullets[1])
        self.assertIn("hackathon", bullets[2])

    def test_returns_empty_when_no_project_or_experience_bullets_exist(self) -> None:
        resume_text = (
            "John Doe | john@example.com\n"
            "Education\n"
            "- Bachelor of Technology in Information Technology, State University, CGPA 8.7\n"
            "Skills\n"
            "- Python, SQL, Git\n"
        )
        self.assertEqual(extract_resume_bullets(resume_text), [])

    def test_generates_three_distinct_rewrites_without_inventing_metrics_or_skills(self) -> None:
        bullets_to_test = [
            "Worked on a backend REST API with FastAPI and PostgreSQL for course registration.",
            "Built an internship portal backend using FastAPI and PostgreSQL.",
            "Reduced API response time by 35% using Redis caching for user profiles.",
            "Won first place in the annual college hackathon with a prototype Streamlit app.",
        ]
        for bullet in bullets_to_test:
            res = rewrite_resume_bullet(
                bullet,
                jd_text="Seeking Python, FastAPI, Docker, and Kubernetes skills.",
                use_gemini=False,
                resume_text=f"Projects\n- {bullet}\n",
            )
            self.assertEqual(res.mode, "offline")
            self.assertIn("offline fallback", res.suggestion_label.lower())
            self.assertEqual(len(res.alternatives), 3)

            texts = [alt.rewritten_text for alt in res.alternatives]
            # All 3 rewrites must be unique and none may simply echo the original bullet
            self.assertEqual(len(set(texts)), 3)
            self.assertNotIn(bullet.strip(), texts)
            # Each rewrite must have a distinct sentence opening (different structure)
            first_words = [t.split()[0].lower() for t in texts]
            self.assertEqual(len(set(first_words)), 3, f"Expected distinct openings for {bullet}: {texts}")

        # Verify no unverified JD skills are hallucinated on the first bullet
        first_res = rewrite_resume_bullet(
            bullets_to_test[0],
            jd_text="Seeking Python, FastAPI, Docker, and Kubernetes skills.",
            use_gemini=False,
        )
        combined_text = " ".join(alt.rewritten_text for alt in first_res.alternatives)
        self.assertNotIn("Docker", combined_text)
        self.assertNotIn("Kubernetes", combined_text)
        self.assertIn("FastAPI", first_res.alternatives[1].rewritten_text)
        self.assertTrue(first_res.alternatives[1].rewritten_text.startswith("Applied"))

    def test_gemini_hallucinated_numbers_trigger_safe_offline_fallback(self) -> None:
        from src.bullet_rewriter import _GeminiBulletOption, _GeminiBulletRewriteOutput
        from src.llm_client import LLMInvocationResult

        hallucinated = _GeminiBulletRewriteOutput(
            alternatives=[
                _GeminiBulletOption(
                    style="1. Action",
                    rewritten_text="Built FastAPI service improving latency by 45% for 10,000 users.",
                    rationale="Test",
                ),
                _GeminiBulletOption(
                    style="2. Skills",
                    rewritten_text="Engineered FastAPI and PostgreSQL endpoints.",
                    rationale="Test",
                ),
                _GeminiBulletOption(
                    style="3. Impact",
                    rewritten_text="Delivered backend API with FastAPI.",
                    rationale="Test",
                ),
            ]
        )
        mock_res = LLMInvocationResult(used_gemini=True, data=hallucinated)
        with patch("src.bullet_rewriter.invoke_structured_gemini", return_value=mock_res):
            res = rewrite_resume_bullet(
                "Built a FastAPI and PostgreSQL backend service.",
                jd_text="FastAPI",
                use_gemini=True,
            )
            self.assertEqual(res.mode, "offline")
            self.assertIn("unverified numbers", (res.fallback_reason or "").lower())
            self.assertEqual(len(res.alternatives), 3)

    def test_gemini_valid_and_hallucinated_skill_guards(self) -> None:
        from src.bullet_rewriter import _GeminiBulletOption, _GeminiBulletRewriteOutput
        from src.llm_client import LLMInvocationResult

        valid_ai = _GeminiBulletRewriteOutput(
            alternatives=[
                _GeminiBulletOption(
                    style="1. Action-First",
                    rewritten_text="Engineered a backend API with FastAPI and PostgreSQL.",
                    rationale="Leads with action verb.",
                ),
                _GeminiBulletOption(
                    style="2. Skill-Focused",
                    rewritten_text="Applied FastAPI and PostgreSQL to build a backend API.",
                    rationale="Highlights verified stack.",
                ),
                _GeminiBulletOption(
                    style="3. Impact-Ready",
                    rewritten_text="Delivered backend API using FastAPI and PostgreSQL [add verified metric].",
                    rationale="Outcome-ready structure.",
                ),
            ]
        )
        with patch(
            "src.bullet_rewriter.invoke_structured_gemini",
            return_value=LLMInvocationResult(used_gemini=True, data=valid_ai),
        ):
            res_ai = rewrite_resume_bullet(
                "Built a FastAPI and PostgreSQL backend API.",
                jd_text="FastAPI, PostgreSQL, Kubernetes",
                use_gemini=True,
            )
            self.assertEqual(res_ai.mode, "gemini")
            self.assertIn("Gemini AI", res_ai.suggestion_label)
            self.assertEqual(len(res_ai.alternatives), 3)

        hallucinated_skill = _GeminiBulletRewriteOutput(
            alternatives=[
                _GeminiBulletOption(
                    style="1. Action-First",
                    rewritten_text="Deployed FastAPI and Kubernetes services.",
                    rationale="Invented Kubernetes.",
                ),
                _GeminiBulletOption(
                    style="2. Skill-Focused",
                    rewritten_text="Applied FastAPI and PostgreSQL to build backend API.",
                    rationale="Ok",
                ),
                _GeminiBulletOption(
                    style="3. Impact-Ready",
                    rewritten_text="Delivered backend API with FastAPI [add verified metric].",
                    rationale="Ok",
                ),
            ]
        )
        with patch(
            "src.bullet_rewriter.invoke_structured_gemini",
            return_value=LLMInvocationResult(used_gemini=True, data=hallucinated_skill),
        ):
            res_guard = rewrite_resume_bullet(
                "Built a FastAPI and PostgreSQL backend API.",
                jd_text="FastAPI, PostgreSQL, Kubernetes",
                use_gemini=True,
            )
            self.assertEqual(res_guard.mode, "offline")
            self.assertIn("unverified skills", (res_guard.fallback_reason or "").lower())

    def test_gemini_allows_validly_inferred_rephrasing_from_bullet(self) -> None:
        from src.bullet_rewriter import _GeminiBulletOption, _GeminiBulletRewriteOutput
        from src.llm_client import LLMInvocationResult

        inferred_rephrase = _GeminiBulletRewriteOutput(
            alternatives=[
                _GeminiBulletOption(
                    style="1. Action-First",
                    rewritten_text="Developed a Streamlit and Pandas dashboard for data visualization.",
                    rationale="Highlights visualization purpose implied by Streamlit dashboard.",
                ),
                _GeminiBulletOption(
                    style="2. Skill-Focused",
                    rewritten_text="Applied Python, Streamlit, and Pandas to create a data analysis dashboard.",
                    rationale="Python is directly inferred from Streamlit and Pandas.",
                ),
                _GeminiBulletOption(
                    style="3. Impact-Ready",
                    rewritten_text="Built an interactive Streamlit and Pandas dashboard [add verified metric].",
                    rationale="Outcome-ready template.",
                ),
            ]
        )
        with patch(
            "src.bullet_rewriter.invoke_structured_gemini",
            return_value=LLMInvocationResult(used_gemini=True, data=inferred_rephrase),
        ):
            res_ok = rewrite_resume_bullet(
                "Created an interactive data analysis dashboard in Streamlit and Pandas.",
                jd_text="Streamlit, Pandas, Data Visualization, Kubernetes",
                use_gemini=True,
            )
            self.assertEqual(res_ok.mode, "gemini")
            self.assertIn("Gemini AI", res_ok.suggestion_label)

    def test_empty_bullet_raises(self) -> None:
        with self.assertRaises(ValueError):
            rewrite_resume_bullet("   ")


class TestMultiJobComparer(unittest.TestCase):
    def test_ranks_roles_and_finds_common_missing_skills(self) -> None:
        resume_text = "Skills: Python, Pandas, PostgreSQL, Git"
        jobs = [
            JobTargetInput(
                title="Frontend Role",
                jd_text="Required: JavaScript, TypeScript, React, Docker, Git.",
            ),
            JobTargetInput(
                title="Data Intern",
                jd_text="Required: Python, Pandas, SQL, Docker, Scikit-learn.",
            ),
        ]
        res = compare_resume_across_jobs(resume_text, jobs)
        self.assertEqual(len(res.entries), 2)
        self.assertEqual(res.best_fit_role, "Data Intern")
        self.assertGreater(
            res.entries[0].report.overall_match_pct,
            res.entries[1].report.overall_match_pct,
        )
        self.assertIn("Docker", res.common_missing_skills)
        self.assertEqual(len(res.comparison_df), 2)

    def test_empty_resume_warns_gracefully(self) -> None:
        res = compare_resume_across_jobs("", [JobTargetInput("Role", "Python")])
        self.assertEqual(res.entries, [])
        self.assertTrue(res.warnings)


class TestUiAndFresherEnhancements(unittest.TestCase):
    def test_fresher_projects_not_flagged_as_missing_experience(self) -> None:
        resume_text = (
            "Aarav Sharma\n"
            "Summary\nComputer science student building backend APIs.\n"
            "Skills\nPython, SQL, FastAPI\n"
            "Projects\n- Built an inventory API using FastAPI and SQL.\n"
            "Education\n- B.Tech Computer Science\n"
        )
        jd_text = "Required: Python, SQL, FastAPI"
        report = match_resume_to_jd(resume_text, jd_text)
        imp_report = analyze_resume_improvements(resume_text, jd_text, report, use_gemini=False)

        self.assertNotIn("Experience", imp_report.missing_sections)
        self.assertNotIn("Experience / Projects", imp_report.missing_sections)
        self.assertTrue(
            any("project" in imp.suggestion.lower() and "experience" in imp.suggestion.lower() for imp in imp_report.improvements)
        )

    def test_contextual_phrases_infer_skills_with_evidence_sentences(self) -> None:
        resume_text = (
            "Projects\n"
            "- Completed a full-stack web development portal for student clubs.\n"
            "- Built an automated timetable tool for department scheduling.\n"
        )
        jd_text = "Required: HTML, CSS, JavaScript, Object-Oriented Programming, Problem Solving"
        report = match_resume_to_jd(resume_text, jd_text)
        by_skill = {item.skill: item for item in report.items}

        for expected in ("HTML", "CSS", "JavaScript"):
            self.assertEqual(by_skill[expected].status, "Inferred")
            self.assertTrue(by_skill[expected].evidence_snippets)
            self.assertTrue(
                any("web development" in snip.lower() for snip in by_skill[expected].evidence_snippets)
            )

        for expected in ("Object-Oriented Programming", "Problem Solving"):
            self.assertEqual(by_skill[expected].status, "Inferred")
            self.assertTrue(by_skill[expected].evidence_snippets)
            self.assertTrue(
                any("timetable tool" in snip.lower() for snip in by_skill[expected].evidence_snippets)
            )

    def test_match_tier_ranges(self) -> None:
        from src.ui_helpers import match_tier

        self.assertEqual(match_tier(0.0), ("Low match", "red"))
        self.assertEqual(match_tier(29.9), ("Low match", "red"))
        self.assertEqual(match_tier(30.0), ("Moderate match", "orange"))
        self.assertEqual(match_tier(59.9), ("Moderate match", "orange"))
        self.assertEqual(match_tier(60.0), ("Good match", "blue"))
        self.assertEqual(match_tier(79.9), ("Good match", "blue"))
        self.assertEqual(match_tier(80.0), ("Strong match", "green"))
        self.assertEqual(match_tier(100.0), ("Strong match", "green"))


if __name__ == "__main__":
    unittest.main()
