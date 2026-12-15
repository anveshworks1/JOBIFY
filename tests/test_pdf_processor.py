"""Unit tests for src/pdf_processor.py using PyMuPDF."""

from __future__ import annotations

import unittest

import pymupdf

from src.pdf_processor import extract_text_from_pdf


def _build_pdf_bytes(pages: list[str]) -> bytes:
    """Create a real in-memory PDF document with the given page texts."""
    doc = pymupdf.open()
    for content in pages:
        page = doc.new_page()
        if content:
            page.insert_text((72, 72), content, fontsize=11)
    pdf_bytes = doc.tobytes()
    doc.close()
    return pdf_bytes


class TestPDFProcessor(unittest.TestCase):
    def test_extracts_valid_multipage_pdf(self) -> None:
        pdf_bytes = _build_pdf_bytes(
            [
                "Anvesh Chauhan\nSkills: Python, FastAPI, PostgreSQL, Docker",
                "Experience: Built REST APIs and automated unit tests using Pytest.",
            ]
        )
        result = extract_text_from_pdf(pdf_bytes, filename="anvesh_resume.pdf")
        self.assertTrue(result.success)
        self.assertEqual(result.page_count, 2)
        self.assertEqual(result.pages_with_text, 2)
        self.assertIn("FastAPI", result.text)
        self.assertIn("Pytest", result.text)
        self.assertGreater(result.word_count, 10)
        self.assertIsNone(result.error_message)

    def test_rejects_empty_bytes(self) -> None:
        result = extract_text_from_pdf(b"", filename="empty.pdf")
        self.assertFalse(result.success)
        self.assertIn("no readable text", (result.error_message or "").lower())

    def test_rejects_non_pdf_payload(self) -> None:
        result = extract_text_from_pdf(b"This is plain text, not a PDF", filename="fake.pdf")
        self.assertFalse(result.success)
        self.assertIn("upload a pdf file", (result.error_message or "").lower())

    def test_rejects_corrupted_pdf(self) -> None:
        result = extract_text_from_pdf(b"%PDF-1.4\ncorrupted-trailer-bytes", filename="broken.pdf")
        self.assertFalse(result.success)
        self.assertIsNotNone(result.error_message)

    def test_rejects_blank_image_only_pdf(self) -> None:
        pdf_bytes = _build_pdf_bytes([""])
        result = extract_text_from_pdf(pdf_bytes, filename="scanned.pdf")
        self.assertFalse(result.success)
        self.assertIn("no readable text", (result.error_message or "").lower())

    def test_rejects_oversized_pdf(self) -> None:
        pdf_bytes = b"%PDF-1.4\n" + (b"0" * (2 * 1024 * 1024))
        result = extract_text_from_pdf(pdf_bytes, filename="large.pdf", max_size_mb=1)
        self.assertFalse(result.success)
        self.assertIn("larger than 1 mb", (result.error_message or "").lower())

    def test_warns_when_some_pages_have_no_text(self) -> None:
        pdf_bytes = _build_pdf_bytes(
            [
                "Candidate Name\nPython Developer with SQL and Git experience.",
                "",
            ]
        )
        result = extract_text_from_pdf(pdf_bytes, filename="partial.pdf")
        self.assertTrue(result.success)
        self.assertEqual(result.page_count, 2)
        self.assertEqual(result.pages_with_text, 1)
        self.assertEqual(len(result.warnings), 1)


if __name__ == "__main__":
    unittest.main()
