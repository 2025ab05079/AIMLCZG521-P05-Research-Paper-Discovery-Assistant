"""Unit & integration tests for Orchestrator (L1-L3) & Grounded RAG (L7-L8).

Owned by Rajat Ravindra Koorse (2025AB05079).
"""

from __future__ import annotations

import io
import os
import sys
import unittest
import urllib.error
from pathlib import Path
from typing import List
from unittest.mock import patch

# Ensure repo root is importable regardless of working directory or test runner invocation
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.orchestrator import ConversationOrchestrator
from src.rag_generator import INSUFFICIENT_EVIDENCE_MESSAGE, GroundedRAGGenerator
from src.schemas import RetrievedChunk


class MockPaperRetriever:
    """Deterministic mock matching RetrieverProtocol for isolated unit testing."""

    def __init__(self, fail_with: Exception | None = None) -> None:
        self.fail_with = fail_with
        self.queries_seen: List[str] = []

    def search(self, query: str, top_k: int = 4) -> List[RetrievedChunk]:
        self.queries_seen.append(query)
        if self.fail_with is not None:
            raise self.fail_with

        lowered = query.lower()
        if "quantum error correction" in lowered:
            return [
                {
                    "doc_id": "Paper01",
                    "title": "Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks",
                    "page": 1,
                    "chunk_id": 1,
                    "text": "RAG models combine parametric memory with non-parametric Wikipedia retrieval.",
                    "score": 0.12,
                }
            ]

        if "exact match" in lowered or "natural questions" in lowered:
            return [
                {
                    "doc_id": "Paper01",
                    "title": "Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks",
                    "page": 5,
                    "chunk_id": 1,
                    "text": "RAG-Sequence achieved 44.5 exact match score on Natural Questions, outperforming BART and DPR baselines.",
                    "score": 0.87,
                }
            ]

        if "compare" in lowered or "chunking" in lowered:
            return [
                {
                    "doc_id": "Paper01",
                    "title": "Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks",
                    "page": 2,
                    "chunk_id": 3,
                    "text": "Paper01 uses Dense Passage Retrieval (DPR) over 100-word Wikipedia chunks with a BART-large generator.",
                    "score": 0.83,
                },
                {
                    "doc_id": "Paper02",
                    "title": "Dense Passage Retrieval for Open-Domain Question Answering",
                    "page": 3,
                    "chunk_id": 2,
                    "text": "Paper02 uses dual-encoder BERT embeddings with MIPS search over fixed passage blocks.",
                    "score": 0.79,
                },
            ]

        return [
            {
                "doc_id": "Paper01",
                "title": "Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks",
                "page": 2,
                "chunk_id": 3,
                "text": "Paper01 combines a pre-trained BART-large seq2seq generator with a Dense Passage Retriever (DPR) over Wikipedia.",
                "score": 0.88,
            }
        ][:top_k]


class TestOrchestratorAndGroundedRAG(unittest.TestCase):
    """Covers UC1, UC2, UC3, UC4, citation validation, NEG-1, and NEG-2."""

    def test_uc1_single_paper_grounded_citations_offline(self) -> None:
        retriever = MockPaperRetriever()
        orchestrator = ConversationOrchestrator(
            retriever=retriever,
            rag_generator=GroundedRAGGenerator(similarity_threshold=0.25, api_key=""),
        )

        response = orchestrator.handle_turn(
            "What generator and retriever components are used in Paper01?"
        )

        self.assertFalse(response.abstained)
        self.assertFalse(response.used_llm)
        self.assertIsNone(response.error)
        self.assertIn("BART-large", response.answer)
        self.assertIn("[Paper01, Page 2, Chunk 3]", response.citations)
        self.assertIn("[Paper01, Page 2, Chunk 3]", response.answer)

    def test_uc2_multiturn_followup_coreference_resolution(self) -> None:
        retriever = MockPaperRetriever()
        orchestrator = ConversationOrchestrator(
            retriever=retriever,
            rag_generator=GroundedRAGGenerator(similarity_threshold=0.25, api_key=""),
        )

        first = orchestrator.handle_turn(
            "What generator and retriever components are used in Paper01?"
        )
        self.assertFalse(first.abstained)

        second = orchestrator.handle_turn(
            "What exact match score did they achieve on Natural Questions?"
        )

        self.assertFalse(second.abstained)
        self.assertIn("Paper01", second.rewritten_query)
        self.assertIn("44.5", second.answer)
        self.assertIn("[Paper01, Page 5, Chunk 1]", second.citations)
        self.assertEqual(len(orchestrator.history), 4)

        third = orchestrator.handle_turn("Quote the exact passage supporting that score.")
        self.assertEqual(third.rewritten_query.count("(Context:"), 1)
        self.assertIn("Paper01", third.rewritten_query)

    def test_uc3_and_uc4_cross_paper_and_verbatim_quote(self) -> None:
        retriever = MockPaperRetriever()
        orchestrator = ConversationOrchestrator(
            retriever=retriever,
            rag_generator=GroundedRAGGenerator(similarity_threshold=0.25, api_key=""),
        )

        cross = orchestrator.handle_turn(
            "Compare the chunking and retrieval strategies across the indexed RAG papers."
        )
        self.assertFalse(cross.abstained)
        self.assertIn("[Paper01, Page 2, Chunk 3]", cross.citations)
        self.assertIn("[Paper02, Page 3, Chunk 2]", cross.citations)

        quote = orchestrator.handle_turn(
            "Quote the exact passage and page for Natural Questions."
        )
        self.assertFalse(quote.abstained)
        self.assertIn("Verbatim passage", quote.answer)
        self.assertIn("[Paper01, Page 5, Chunk 1]", quote.citations)

    def test_citation_validator_strips_hallucinated_tags_and_falls_back(self) -> None:
        def fake_llm_hallucinating_citation(_messages):
            return "Paper01 uses magic retrieval [Paper99, Page 99, Chunk 9]."

        retriever = MockPaperRetriever()
        generator = GroundedRAGGenerator(
            similarity_threshold=0.25,
            llm_callable=fake_llm_hallucinating_citation,
        )
        orchestrator = ConversationOrchestrator(retriever=retriever, rag_generator=generator)

        response = orchestrator.handle_turn("What retriever does Paper01 use?")

        self.assertFalse(response.abstained)
        # Because LLM only produced an invalid citation, generator falls back to grounded extractive mode
        self.assertFalse(response.used_llm)
        self.assertNotIn("Paper99", response.answer)
        self.assertIn("[Paper01, Page 2, Chunk 3]", response.citations)

    def test_llm_valid_citations_preserved(self) -> None:
        def fake_llm_valid(_messages):
            return "Paper01 uses BART-large with DPR [Paper01, Page 2, Chunk 3]."

        retriever = MockPaperRetriever()
        generator = GroundedRAGGenerator(
            similarity_threshold=0.25,
            llm_callable=fake_llm_valid,
        )
        orchestrator = ConversationOrchestrator(retriever=retriever, rag_generator=generator)

        response = orchestrator.handle_turn("What retriever does Paper01 use?")

        self.assertTrue(response.used_llm)
        self.assertFalse(response.abstained)
        self.assertEqual(response.citations, ["[Paper01, Page 2, Chunk 3]"])

    def test_neg1_out_of_corpus_low_similarity_abstention(self) -> None:
        retriever = MockPaperRetriever()
        orchestrator = ConversationOrchestrator(
            retriever=retriever,
            rag_generator=GroundedRAGGenerator(similarity_threshold=0.25, api_key=""),
        )

        response = orchestrator.handle_turn("What does the corpus say about quantum error correction?")

        self.assertTrue(response.abstained)
        self.assertEqual(response.citations, [])
        self.assertEqual(response.answer, INSUFFICIENT_EVIDENCE_MESSAGE)

    def test_neg2_empty_input_and_missing_index_graceful_handling(self) -> None:
        retriever = MockPaperRetriever()
        orchestrator = ConversationOrchestrator(
            retriever=retriever,
            rag_generator=GroundedRAGGenerator(similarity_threshold=0.25, api_key=""),
        )

        empty_resp = orchestrator.handle_turn("   ")
        self.assertTrue(empty_resp.abstained)
        self.assertEqual(empty_resp.error, "INVALID_INPUT")
        self.assertEqual(empty_resp.answer, "Please enter a non-empty research question.")
        self.assertEqual(retriever.queries_seen, [])

        missing_index_orchestrator = ConversationOrchestrator(
            retriever=MockPaperRetriever(fail_with=FileNotFoundError("data/index/faiss.index missing")),
            rag_generator=GroundedRAGGenerator(similarity_threshold=0.25, api_key=""),
        )
        missing_resp = missing_index_orchestrator.handle_turn("Explain Paper01")
        self.assertTrue(missing_resp.abstained)
        self.assertEqual(missing_resp.error, "INDEX_NOT_FOUND")
        self.assertIn("index could not be found", missing_resp.answer.lower())

    def test_blank_env_vars_use_safe_defaults(self) -> None:
        with patch.dict(
            os.environ,
            {
                "SIMILARITY_THRESHOLD": "   ",
                "TOP_K": "",
                "MAX_HISTORY_TURNS": "  ",
                "LLM_BASE_URL": "",
                "LLM_MODEL": "",
            },
            clear=False,
        ):
            orchestrator = ConversationOrchestrator(retriever=MockPaperRetriever())
            self.assertEqual(orchestrator.top_k, 4)
            self.assertEqual(orchestrator.max_history_turns, 6)
            self.assertEqual(orchestrator.rag_generator.similarity_threshold, 0.25)
            self.assertEqual(orchestrator.rag_generator.base_url, "https://api.openai.com/v1")
            self.assertEqual(orchestrator.rag_generator.model, "gpt-4o-mini")

    def test_history_window_bounded_to_max_turns(self) -> None:
        orchestrator = ConversationOrchestrator(
            retriever=MockPaperRetriever(),
            rag_generator=GroundedRAGGenerator(similarity_threshold=0.25, api_key=""),
            max_history_turns=2,
        )
        for idx in range(4):
            orchestrator.handle_turn(f"Question {idx} about Paper01")
        self.assertEqual(len(orchestrator.history), 4)
        self.assertEqual(orchestrator.history[0].content, "Question 2 about Paper01")

    def test_gemini_rest_provider_payload_and_response(self) -> None:
        generator = GroundedRAGGenerator(
            similarity_threshold=0.25,
            api_key="test-gemini-key",
            base_url="https://generativelanguage.googleapis.com/v1beta",
            model="gemini-flash-latest",
            provider="auto",
        )
        self.assertEqual(generator.resolved_provider, "gemini")

        captured = {}

        def fake_post_json(url, payload, headers):
            captured["url"] = url
            captured["payload"] = payload
            captured["headers"] = headers
            return {
                "candidates": [
                    {
                        "content": {
                            "parts": [
                                {"text": "Paper01 uses BART-large with DPR [Paper01, Page 2, Chunk 3]."}
                            ]
                        }
                    }
                ]
            }

        with patch.object(generator, "_post_json", side_effect=fake_post_json):
            orchestrator = ConversationOrchestrator(
                retriever=MockPaperRetriever(),
                rag_generator=generator,
            )
            response = orchestrator.handle_turn("What retriever does Paper01 use?")

        self.assertTrue(response.used_llm)
        self.assertFalse(response.abstained)
        self.assertEqual(
            captured["url"],
            "https://generativelanguage.googleapis.com/v1beta/models/gemini-flash-latest:generateContent",
        )
        self.assertEqual(captured["headers"], {"X-goog-api-key": "test-gemini-key"})
        self.assertIn("systemInstruction", captured["payload"])
        self.assertEqual(response.citations, ["[Paper01, Page 2, Chunk 3]"])

    def test_post_json_retries_once_on_transient_503(self) -> None:
        generator = GroundedRAGGenerator(api_key="test-key", max_retries=1)
        calls = {"count": 0}

        class FakeResponse:
            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def read(self):
                return b'{"ok": true}'

        def fake_urlopen(_req, timeout=20.0):
            calls["count"] += 1
            if calls["count"] == 1:
                raise urllib.error.HTTPError(
                    url="https://example.com",
                    code=503,
                    msg="Service Unavailable",
                    hdrs=None,
                    fp=io.BytesIO(b""),
                )
            return FakeResponse()

        with patch("time.sleep", return_value=None), patch("urllib.request.urlopen", side_effect=fake_urlopen):
            result = generator._post_json("https://example.com", {"a": 1}, {})

        self.assertEqual(result, {"ok": True})
        self.assertEqual(calls["count"], 2)


if __name__ == "__main__":
    unittest.main()
