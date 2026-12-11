"""End-to-end and negative tests: UC5 (corpus-wide topic discovery), NEG-1 and NEG-2, plus the Streamlit UI.

Owned by Nashrah Naseem (2025AA05919) - Member 4.

The tests run the real stack (FAISS ``SemanticPaperRetriever`` -> ``ConversationOrchestrator`` -> grounded RAG
generator -> Streamlit ``app.py`` through ``streamlit.testing.AppTest``). Only the embedding model is replaced
by a deterministic hashed bag-of-words embedder and the LLM is switched off, so they run offline in seconds.

Run:  python -m unittest tests.test_e2e_negative -v
"""

from __future__ import annotations

import hashlib
import os
import re
import sys
import tempfile
import unittest
from pathlib import Path
from typing import List
from unittest.mock import patch

import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src import session_state
from src.orchestrator import ConversationOrchestrator
from src.rag_generator import CITATION_PATTERN, INSUFFICIENT_EVIDENCE_MESSAGE, GroundedRAGGenerator
from src.retriever import SemanticPaperRetriever
from src.schemas import RetrievedChunk

SIMILARITY_THRESHOLD = 0.25
UC5_QUERY = "Which papers evaluate retrieval on Natural Questions for open-domain question answering?"
NEG1_QUERY = "What does the corpus say about quantum error correction?"
INDEX_MISSING_HINT = "python -m src.retriever build"

_STOPWORDS = {
    "a", "an", "the", "and", "or", "of", "on", "in", "to", "for", "with", "by", "is", "are", "was", "were",
    "what", "which", "how", "do", "does", "did", "that", "this", "these", "those", "their", "they", "it",
    "its", "as", "at", "from", "be", "across", "about", "say", "says", "papers", "paper", "corpus",
}


def hashed_bow_embedder(texts: List[str], dim: int = 512) -> np.ndarray:
    """Deterministic offline stand-in for the sentence-transformer (lexical overlap -> cosine similarity)."""
    vectors = np.zeros((len(texts), dim), dtype=np.float32)
    for row, text in enumerate(texts):
        for token in re.findall(r"[a-z0-9]+", text.lower()):
            if token in _STOPWORDS or len(token) < 2:
                continue
            bucket = int(hashlib.md5(token.encode("utf-8")).hexdigest(), 16) % dim
            vectors[row, bucket] += 1.0
    return vectors


def _chunk(doc_id: str, title: str, page: int, chunk_id: int, text: str) -> dict:
    return {"doc_id": doc_id, "title": title, "page": page, "chunk_id": chunk_id, "text": text}


RAG = "Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks"
DPR = "Dense Passage Retrieval for Open-Domain Question Answering"
SBERT = "Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks"

# Small synthetic corpus (paraphrased facts about public papers) spanning several documents.
CORPUS_CHUNKS = [
    _chunk("Paper01", RAG, 2, 3, "RAG combines a BART-large generator with a DPR dense passage retriever over a Wikipedia index."),
    _chunk("Paper01", RAG, 5, 1, "RAG-Sequence evaluation reaches 44.5 exact match on Natural Questions open-domain question answering."),
    _chunk("Paper02", DPR, 3, 2, "DPR encodes passages with a BERT dual encoder and indexes them for dense retrieval."),
    _chunk("Paper02", DPR, 6, 4, "Retrieval accuracy on Natural Questions open-domain question answering improves over the BM25 baseline."),
    _chunk("Paper03", SBERT, 1, 1, "Sentence-BERT uses siamese networks to produce sentence embeddings compared with cosine similarity."),
    _chunk("Paper03", SBERT, 7, 2, "Evaluation on STS benchmarks reports Spearman correlation for semantic textual similarity."),
]


def build_retriever(index_dir: str | None = None) -> SemanticPaperRetriever:
    retriever = SemanticPaperRetriever(
        index_dir=index_dir, model_name="test-hashed-bow", embedder=hashed_bow_embedder
    )
    retriever.build_index(CORPUS_CHUNKS)
    return retriever


def offline_generator() -> GroundedRAGGenerator:
    """Extractive offline mode regardless of any LLM key present in the environment."""
    return GroundedRAGGenerator(similarity_threshold=SIMILARITY_THRESHOLD, api_key="")


def build_orchestrator(retriever) -> ConversationOrchestrator:
    return ConversationOrchestrator(retriever=retriever, rag_generator=offline_generator(), top_k=4)


class SpyRetriever:
    """Counts search calls so tests can prove invalid input never reaches retrieval."""

    def __init__(self) -> None:
        self.calls = 0

    def search(self, query: str, top_k: int = 4) -> List[RetrievedChunk]:
        self.calls += 1
        return []


def cited_keys(citations: List[str]) -> set:
    return {(m.group(1), int(m.group(2)), int(m.group(3))) for c in citations for m in [CITATION_PATTERN.fullmatch(c)] if m}


class TestUC5CorpusWideTopicDiscovery(unittest.TestCase):
    """UC5: a topic question is answered from several papers, each claim cited and traceable to a source."""

    def test_uc5_topic_discovery_spans_multiple_papers_with_verified_citations(self) -> None:
        orchestrator = build_orchestrator(build_retriever())

        response = orchestrator.handle_turn(UC5_QUERY)

        self.assertFalse(response.abstained)
        self.assertIsNone(response.error)
        self.assertGreaterEqual(len(response.citations), 2)
        cited_docs = {doc for doc, _, _ in cited_keys(response.citations)}
        self.assertGreaterEqual(len(cited_docs), 2, "topic discovery should cite more than one paper")
        # Every citation points to a chunk that was really retrieved (no hallucinated references).
        retrieved_keys = {(c["doc_id"], c["page"], c["chunk_id"]) for c in response.retrieved_chunks}
        self.assertTrue(cited_keys(response.citations) <= retrieved_keys)
        # Only passages above the similarity threshold are shown, best first.
        scores = [c["score"] for c in response.retrieved_chunks]
        self.assertTrue(all(s >= SIMILARITY_THRESHOLD for s in scores))
        self.assertEqual(scores, sorted(scores, reverse=True))
        self.assertTrue(CITATION_PATTERN.search(response.answer))

    def test_uc5_ui_shows_answer_citations_and_one_source_card_per_chunk(self) -> None:
        at = run_app_with(build_retriever)
        at.chat_input[0].set_value(UC5_QUERY).run()

        self.assertFalse(at.exception)
        self.assertEqual([m.name for m in at.chat_message], ["user", "assistant"])
        orchestrator = at.session_state[session_state.ORCHESTRATOR_KEY]
        response = at.session_state[session_state.MESSAGES_KEY][-1]["response"]
        self.assertGreaterEqual(len(response.retrieved_chunks), 2)
        self.assertEqual(len(at.expander), len(response.retrieved_chunks))
        for expander, chunk in zip(at.expander, response.retrieved_chunks):
            self.assertIn(f"[{chunk['doc_id']}, Page {chunk['page']}, Chunk {chunk['chunk_id']}]", expander.label)
        page_text = " ".join(md.value for md in at.markdown)
        for citation in response.citations:
            self.assertIn(citation, page_text)
        self.assertEqual(len(orchestrator.history), 2)


class TestNeg1OutOfCorpusAbstention(unittest.TestCase):
    """NEG-1: an out-of-corpus question is refused, never answered from unrelated passages."""

    def test_neg1_out_of_corpus_query_abstains_with_refusal(self) -> None:
        orchestrator = build_orchestrator(build_retriever())

        response = orchestrator.handle_turn(NEG1_QUERY)

        self.assertTrue(response.abstained)
        self.assertEqual(response.answer, INSUFFICIENT_EVIDENCE_MESSAGE)
        self.assertEqual(response.citations, [])
        self.assertIsNone(response.error)
        self.assertFalse(response.used_llm)
        # Retrieval ran, but nothing reached the similarity threshold.
        self.assertTrue(all(c["score"] < SIMILARITY_THRESHOLD for c in response.retrieved_chunks))

    def test_neg1_ui_shows_refusal_and_no_source_cards(self) -> None:
        at = run_app_with(build_retriever)
        at.chat_input[0].set_value(NEG1_QUERY).run()

        self.assertFalse(at.exception)
        self.assertEqual(len(at.expander), 0)
        self.assertTrue(any("Abstained" in w.value for w in at.warning))
        self.assertIn(INSUFFICIENT_EVIDENCE_MESSAGE, " ".join(md.value for md in at.markdown))


class TestNeg2EmptyInputAndMissingIndex(unittest.TestCase):
    """NEG-2: empty or whitespace input and a missing FAISS index are handled gracefully, without a crash."""

    def test_neg2_empty_and_whitespace_queries_are_rejected_before_retrieval(self) -> None:
        spy = SpyRetriever()
        orchestrator = build_orchestrator(spy)

        for bad_input in ("", "   ", "\n\t ", None):
            with self.subTest(bad_input=bad_input):
                response = orchestrator.handle_turn(bad_input)
                self.assertTrue(response.abstained)
                self.assertEqual(response.error, "INVALID_INPUT")
                self.assertEqual(response.answer, "Please enter a non-empty research question.")
                self.assertEqual(response.citations, [])
                self.assertEqual(response.retrieved_chunks, [])
        self.assertEqual(spy.calls, 0, "invalid input must never reach the retriever")
        self.assertEqual(orchestrator.history, [], "rejected input must not pollute the conversation history")

    def test_neg2_overlong_query_is_rejected(self) -> None:
        response = build_orchestrator(SpyRetriever()).handle_turn("x" * 2001)
        self.assertEqual(response.error, "INVALID_INPUT")
        self.assertTrue(response.abstained)

    def test_neg2_missing_faiss_index_returns_friendly_message(self) -> None:
        with tempfile.TemporaryDirectory() as empty_dir:
            retriever = SemanticPaperRetriever(index_dir=empty_dir, embedder=hashed_bow_embedder)
            response = build_orchestrator(retriever).handle_turn(UC5_QUERY)

        self.assertTrue(response.abstained)
        self.assertEqual(response.error, "INDEX_NOT_FOUND")
        self.assertIn("index could not be found", response.answer)
        self.assertEqual(response.citations, [])
        self.assertEqual(response.retrieved_chunks, [])

    def test_neg2_ui_survives_whitespace_query_and_missing_index(self) -> None:
        at = run_app_with(build_retriever)
        at.chat_input[0].set_value("   ").run()
        self.assertFalse(at.exception)
        self.assertTrue(any("INVALID_INPUT" in w.value for w in at.warning))
        # The chat keeps working after the rejected input.
        at.chat_input[0].set_value(UC5_QUERY).run()
        self.assertFalse(at.exception)
        self.assertEqual(len(at.chat_message), 4)

        with tempfile.TemporaryDirectory() as empty_dir:
            missing = run_app_with(lambda: SemanticPaperRetriever(index_dir=empty_dir, embedder=hashed_bow_embedder))
            missing.chat_input[0].set_value(UC5_QUERY).run()
            self.assertFalse(missing.exception)
            self.assertTrue(any(INDEX_MISSING_HINT in e.value for e in missing.error))
            self.assertEqual(len(missing.expander), 0)


class TestSessionState(unittest.TestCase):
    """Multi-turn state helpers (src/session_state.py) on a plain dict, as st.session_state would be used."""

    def test_state_is_created_once_and_reused_across_reruns(self) -> None:
        state: dict = {}
        first = session_state.init_session_state(state, retriever_factory=build_retriever)
        second = session_state.init_session_state(state, retriever_factory=lambda: self.fail("must not rebuild"))
        self.assertIs(first, second)
        self.assertEqual(session_state.get_messages(state), [])

    def test_submit_records_both_messages_and_follow_ups_use_history(self) -> None:
        state: dict = {}
        session_state.init_session_state(state, retriever_factory=build_retriever)
        session_state.get_orchestrator(state).rag_generator = offline_generator()

        session_state.submit_user_query(state, "What generator and retriever does Paper01 use?")
        follow_up = session_state.submit_user_query(state, "What exact match score did they achieve on Natural Questions?")

        messages = session_state.get_messages(state)
        self.assertEqual([m["role"] for m in messages], ["user", "assistant", "user", "assistant"])
        self.assertIsNone(messages[0]["response"])
        self.assertIs(messages[3]["response"], follow_up)
        self.assertIn("Paper01", follow_up.rewritten_query, "'they' should be resolved with the previous turn")

    def test_reset_clears_messages_and_orchestrator_history_but_keeps_the_retriever(self) -> None:
        state: dict = {}
        session_state.init_session_state(state, retriever_factory=build_retriever)
        orchestrator = session_state.get_orchestrator(state)
        retriever = orchestrator.retriever
        session_state.submit_user_query(state, UC5_QUERY)
        self.assertTrue(orchestrator.history)

        session_state.reset_conversation(state)

        self.assertEqual(session_state.get_messages(state), [])
        self.assertEqual(orchestrator.history, [])
        self.assertIs(session_state.get_orchestrator(state), orchestrator)
        self.assertIs(orchestrator.retriever, retriever)

    def test_rejected_input_is_recorded_without_crashing(self) -> None:
        state: dict = {}
        session_state.init_session_state(state, retriever_factory=build_retriever)
        response = session_state.submit_user_query(state, "   ")
        self.assertEqual(response.error, "INVALID_INPUT")
        self.assertEqual(len(session_state.get_messages(state)), 2)


def run_app_with(retriever_factory):
    """Run app.py headlessly with ``retriever_factory`` as the retriever and no LLM key in play."""
    from streamlit.testing.v1 import AppTest

    import streamlit as st

    st.cache_resource.clear()
    patcher = patch.object(session_state, "default_retriever_factory", retriever_factory)
    env_patcher = patch.dict(os.environ, {"LLM_API_KEY": ""})
    patcher.start()
    env_patcher.start()
    at = AppTest.from_file(str(ROOT_DIR / "app.py"), default_timeout=60)
    try:
        at.run()
        # Keep the patches alive for later reruns of this AppTest; stop them when the test ends.
        _ACTIVE_PATCHERS.extend([patcher, env_patcher])
    except Exception:
        patcher.stop()
        env_patcher.stop()
        raise
    return at


_ACTIVE_PATCHERS: list = []


def tearDownModule() -> None:  # pragma: no cover - cleanup
    while _ACTIVE_PATCHERS:
        _ACTIVE_PATCHERS.pop().stop()


if __name__ == "__main__":
    unittest.main()
