"""Unit tests for skill matching, classification, and transparent scoring."""

from __future__ import annotations

import os
import unittest
from unittest.mock import patch

from src.matcher import RETRIEVAL_SIMILARITY_THRESHOLD, match_resume_to_jd


class TestMatcher(unittest.TestCase):
    def test_explicit_inferred_missing_classification_and_scoring(self) -> None:
        # Resume explicitly mentions FastAPI, PostgreSQL, Docker, and GitHub.
        # JD asks for:
        # - FastAPI -> Explicit (1.0)
        # - Python -> Inferred via FastAPI (0.7)
        # - SQL -> Inferred via PostgreSQL (0.7)
        # - Kubernetes -> Missing (0.0)
        resume_text = (
            "Backend Intern Project: Built microservice APIs with FastAPI and PostgreSQL.\n"
            "Containerized deployment using Docker and hosted code on GitHub."
        )
        jd_text = (
            "Requirements:\n"
            "- Experience with Python and FastAPI.\n"
            "- Strong SQL database skills.\n"
            "- Production deployment with Kubernetes."
        )

        report = match_resume_to_jd(resume_text, jd_text, explicit_weight=1.0, inferred_weight=0.7)
        items_by_skill = {item.skill: item for item in report.items}

        self.assertEqual(report.jd_skills_count, 4)
        self.assertEqual(report.explicit_count, 1)
        self.assertEqual(report.inferred_count, 2)
        self.assertEqual(report.missing_count, 1)

        self.assertEqual(items_by_skill["FastAPI"].status, "Explicit")
        self.assertEqual(items_by_skill["Python"].status, "Inferred")
        self.assertIn("FastAPI", items_by_skill["Python"].inferred_via)
        self.assertTrue(items_by_skill["Python"].evidence_snippets)

        self.assertEqual(items_by_skill["SQL"].status, "Inferred")
        self.assertIn("PostgreSQL", items_by_skill["SQL"].inferred_via)

        self.assertEqual(items_by_skill["Kubernetes"].status, "Missing")

        # Exact: 1/4 = 25.0%
        self.assertEqual(report.exact_match_pct, 25.0)
        # Overall: (1*1.0 + 2*0.7) / 4 * 100 = 2.4 / 4 * 100 = 60.0%
        self.assertEqual(report.overall_match_pct, 60.0)

        # Docker and GitHub were in resume but not JD -> bonus skills
        bonus_names = {s.name for s in report.bonus_resume_skills}
        self.assertIn("Docker", bonus_names)
        self.assertIn("GitHub", bonus_names)

    def test_handles_empty_jd_gracefully(self) -> None:
        report = match_resume_to_jd("Python developer with SQL.", "General office duties.")
        self.assertEqual(report.jd_skills_count, 0)
        self.assertEqual(report.overall_match_pct, 0.0)
        self.assertTrue(report.warnings)

    def test_invalid_inferred_weight_raises_value_error(self) -> None:
        with self.assertRaises(ValueError):
            match_resume_to_jd("Python", "Python", explicit_weight=1.0, inferred_weight=1.5)

    def test_python_cpp_web_dev_resume_infers_only_web_basics_and_keeps_unrelated_missing(self) -> None:
        resume_text = (
            "Riya Sharma\n"
            "Skills: Python, C++\n"
            "Projects\n"
            "- Built a responsive web development portal for college club registrations.\n"
            "CERTIFICATIONS & ACHIEVEMENTS\n"
            "- Winner at Annual Campus Coding Contest 2025."
        )
        jd_text = (
            "Required Skills: Python, C++, HTML, CSS, JavaScript, "
            "Docker, AWS, MongoDB, PostgreSQL"
        )
        with patch.dict(os.environ, {"GEMINI_API_KEY": ""}, clear=False):
            report = match_resume_to_jd(resume_text, jd_text)

        by_skill = {item.skill: item for item in report.items}
        self.assertEqual(by_skill["Python"].status, "Explicit")
        self.assertEqual(by_skill["C++"].status, "Explicit")

        for web_skill in ("HTML", "CSS", "JavaScript"):
            self.assertEqual(by_skill[web_skill].status, "Inferred")
            self.assertTrue(
                any("Inferred: resume mentions" in s and web_skill in s for s in by_skill[web_skill].evidence_snippets)
            )

        for missing_skill in ("Docker", "AWS", "MongoDB", "PostgreSQL"):
            self.assertEqual(by_skill[missing_skill].status, "Missing")

    def test_rejects_headings_short_chunks_and_pure_similarity_without_relation(self) -> None:
        self.assertGreaterEqual(RETRIEVAL_SIMILARITY_THRESHOLD, 0.80)
        resume_text = "Skills: Python, C++"
        jd_text = "Required: AWS, Docker, MongoDB, HTML"

        # High similarity on a section heading or unrelated sentence must still stay Missing.
        fake_hits = [
            {"text": "CERTIFICATIONS & ACHIEVEMENTS", "score": 0.96, "chunk_index": 0},
            {"text": "Built a responsive web development dashboard for campus students.", "score": 0.88, "chunk_index": 1},
        ]
        with patch("src.matcher.build_index", return_value={"chunk_count": 2, "embedding_model": "gemini-embedding-001", "collection_name": "c"}):
            with patch("src.matcher.retrieve", return_value=fake_hits):
                report = match_resume_to_jd(resume_text, jd_text)

        by_skill = {item.skill: item for item in report.items}
        self.assertEqual(by_skill["AWS"].status, "Missing")
        self.assertEqual(by_skill["Docker"].status, "Missing")
        self.assertEqual(by_skill["MongoDB"].status, "Missing")
        self.assertEqual(by_skill["HTML"].status, "Inferred")


if __name__ == "__main__":
    unittest.main()
