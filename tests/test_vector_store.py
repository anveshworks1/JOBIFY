"""Tests for ChromaDB + LangChain RAG layer and matcher integration."""

from __future__ import annotations

import os
import tempfile
import unittest
from unittest.mock import patch

from src.matcher import RETRIEVAL_SIMILARITY_THRESHOLD, match_resume_to_jd
from src.vector_store import build_index, clear_index_state, collection_name_for_resume, retrieve


class TestVectorStore(unittest.TestCase):
    def tearDown(self) -> None:
        clear_index_state()

    def test_chunking_persistence_reuse_and_retrieve(self) -> None:
        long_resume = (
            "Profile\nComputer Science student focused on backend APIs and data systems.\n\n"
            "Projects\n"
            "- Designed and built a distributed task queue with Python, FastAPI, and PostgreSQL.\n"
            "- Implemented interactive analytics dashboards using Streamlit and Pandas for lab datasets.\n"
            "- Automated CI workflows, Docker container builds, and unit tests using Pytest.\n\n"
            "Internships\n"
            "- Collaborated on REST microservices, schema migrations, and query tuning in PostgreSQL.\n"
            "- Built semantic document search prototypes indexing PDF files cleanly."
        )

        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp_dir:
            with patch.dict(os.environ, {"GEMINI_API_KEY": ""}, clear=False):
                info_first = build_index(long_resume, persist_directory=tmp_dir, use_gemini=False)
                self.assertGreater(info_first["chunk_count"], 1)
                self.assertEqual(info_first["collection_name"], collection_name_for_resume(long_resume))
                self.assertFalse(info_first["reused"])
                self.assertTrue(info_first["embedding_model"])

                # Same resume uploaded again reuses the existing collection.
                info_second = build_index(long_resume, persist_directory=tmp_dir, use_gemini=False)
                self.assertTrue(info_second["reused"])
                self.assertEqual(info_second["collection_name"], info_first["collection_name"])

                results = retrieve("FastAPI REST microservices PostgreSQL", k=3)
                self.assertTrue(results)
                self.assertLessEqual(len(results), 3)
                for hit in results:
                    self.assertIn("text", hit)
                    self.assertIn("score", hit)
                    self.assertGreaterEqual(hit["score"], 0.0)
                    self.assertLessEqual(hit["score"], 1.0)

                # Different resume builds a separate collection keyed by its hash.
                changed_resume = "Frontend Intern\nBuilt React TypeScript UI components and CSS themes."
                info_changed = build_index(changed_resume, persist_directory=tmp_dir, use_gemini=False)
                self.assertNotEqual(info_changed["collection_name"], info_first["collection_name"])
                self.assertFalse(info_changed["reused"])

    def test_offline_fallback_without_api_key_or_on_gemini_failure(self) -> None:
        resume_text = "Projects\n- Built Python FastAPI endpoints and automated Pytest test suites."
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp_dir:
            with patch.dict(os.environ, {"GEMINI_API_KEY": ""}, clear=False):
                info = build_index(resume_text, persist_directory=tmp_dir)
                self.assertEqual(info["chunk_count"], 1)
                self.assertNotEqual(info["embedding_model"], "gemini-embedding-001")
                hits = retrieve("Python FastAPI", k=3)
                self.assertEqual(len(hits), 1)

            # Even if Gemini embedding raises when key is set, build_index recovers gracefully.
            with patch.dict(os.environ, {"GEMINI_API_KEY": "fake-unit-test-key"}, clear=False):
                with patch(
                    "src.vector_store.GoogleGenerativeAIEmbeddings.embed_documents",
                    side_effect=RuntimeError("API unreachable"),
                ):
                    recovered = build_index(resume_text + "\nExtra line.", persist_directory=tmp_dir)
                    self.assertGreaterEqual(recovered["chunk_count"], 1)
                    self.assertNotEqual(recovered["embedding_model"], "gemini-embedding-001")

    def test_matcher_uses_retrieved_chunk_and_falls_back_on_error(self) -> None:
        resume_text = "Projects\n- Built a responsive web development portal for college club registrations."
        jd_text = "Required: HTML, Docker"

        # High similarity + relation-map term promotes HTML to Inferred; Docker without relation stays Missing.
        substantive_chunk = "Built a responsive web development portal for college club registrations."
        with patch("src.matcher.build_index", return_value={"chunk_count": 1, "embedding_model": "gemini-embedding-001", "collection_name": "c"}):
            with patch(
                "src.matcher.retrieve",
                return_value=[{"text": substantive_chunk, "score": RETRIEVAL_SIMILARITY_THRESHOLD + 0.05, "chunk_index": 0}],
            ):
                report = match_resume_to_jd(resume_text, jd_text)
                by_skill = {item.skill: item for item in report.items}
                self.assertEqual(by_skill["HTML"].status, "Inferred")
                self.assertEqual(by_skill["HTML"].retrieved_chunk, substantive_chunk)
                self.assertEqual(by_skill["Docker"].status, "Missing")
                self.assertIn("retrieved_chunk", report.details_df.columns)
                self.assertIn(substantive_chunk, report.details_df["retrieved_chunk"].tolist())

        # If ChromaDB retrieval raises, matcher falls back to deterministic inferred_phrases.
        phrase_resume = "Projects\n- Completed a web development project for student clubs."
        with patch("src.matcher.retrieve", side_effect=RuntimeError("chroma down")):
            fallback_report = match_resume_to_jd(phrase_resume, "Required: HTML, CSS, JavaScript")
            by_skill = {item.skill: item for item in fallback_report.items}
            self.assertEqual(by_skill["HTML"].status, "Inferred")
            self.assertEqual(by_skill["JavaScript"].status, "Inferred")


if __name__ == "__main__":
    unittest.main()
