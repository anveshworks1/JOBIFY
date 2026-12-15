"""Unit tests for skill taxonomy integrity and boundary-safe skill extraction."""

from __future__ import annotations

import unittest

from src.skill_extractor import SKILL_TAXONOMY, extract_skills, get_taxonomy_map


class TestSkillExtractor(unittest.TestCase):
    def test_taxonomy_integrity(self) -> None:
        names = [skill.name for skill in SKILL_TAXONOMY]
        self.assertEqual(len(names), len(set(names)), "Duplicate skill names in taxonomy.")

        taxonomy_map = get_taxonomy_map()
        for skill in SKILL_TAXONOMY:
            self.assertTrue(skill.aliases, f"{skill.name} must define at least one alias.")
            for source_name in skill.inferred_from:
                self.assertIn(
                    source_name,
                    taxonomy_map,
                    f"{skill.name} references unknown inferred_from skill '{source_name}'.",
                )
                self.assertNotEqual(source_name, skill.name)

    def test_empty_text_returns_no_skills(self) -> None:
        self.assertEqual(extract_skills(""), [])
        self.assertEqual(extract_skills("   \n\t  "), [])

    def test_java_does_not_falsely_match_javascript(self) -> None:
        text = "Built interactive frontend dashboards with JavaScript, React, and HTML5."
        names = {s.name for s in extract_skills(text)}
        self.assertIn("JavaScript", names)
        self.assertIn("React", names)
        self.assertIn("HTML", names)
        self.assertNotIn("Java", names)

    def test_single_letter_languages_avoid_false_positives(self) -> None:
        text = "Worked on CI/CD pipelines, USB-C firmware integration, and R&D strategy."
        names = {s.name for s in extract_skills(text)}
        self.assertIn("CI/CD", names)
        self.assertNotIn("C", names)
        self.assertNotIn("R", names)

    def test_special_symbol_skills_and_evidence_snippets(self) -> None:
        text = (
            "Technical Skills: C++, C#, .NET Core, Node.js, Scikit-learn, Postgres.\n"
            "Built automated CI/CD workflows using GitHub Actions."
        )
        extracted = {s.name: s for s in extract_skills(text)}
        for expected in ("C++", "C#", "ASP.NET", "Node.js", "Scikit-learn", "PostgreSQL", "CI/CD", "GitHub Actions"):
            self.assertIn(expected, extracted)
            self.assertTrue(extracted[expected].evidence_snippets)


if __name__ == "__main__":
    unittest.main()
