"""Unit & integration tests for Embeddings & FAISS Semantic Retrieval (L6).

Owned by Lakshay Chaudhary (2025AB05067) — Member 3.

Most tests inject a deterministic hashed bag-of-words embedder so they run
offline in milliseconds while still exercising the real FAISS IndexFlatIP,
persistence and the RetrieverProtocol contract. The final test class runs the
real ``all-MiniLM-L6-v2`` model and is enabled with RUN_REAL_EMBEDDING_TESTS=1.

Run:  python -m unittest tests.test_retrieval -v
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import sys
import tempfile
import unittest
from pathlib import Path
from typing import List

import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.orchestrator import ConversationOrchestrator
from src.rag_generator import INSUFFICIENT_EVIDENCE_MESSAGE, GroundedRAGGenerator
from src.retriever import (
    INDEX_FILENAME,
    MANIFEST_FILENAME,
    METADATA_FILENAME,
    SemanticPaperRetriever,
    l2_normalize,
    validate_chunks,
)
from src.schemas import RetrieverProtocol

SIMILARITY_THRESHOLD = 0.25

_STOPWORDS = {
    "a", "an", "the", "and", "or", "of", "on", "in", "to", "for", "with", "by", "is", "are",
    "was", "were", "what", "which", "how", "do", "does", "did", "that", "this", "these", "those",
    "their", "they", "it", "its", "as", "at", "from", "be", "across", "about", "say", "says",
}


def hashed_bow_embedder(texts: List[str], dim: int = 512) -> np.ndarray:
    """Deterministic offline stand-in for a sentence-transformer.

    Each content word is hashed (md5, stable across runs) into one of ``dim``
    buckets, so lexical overlap translates into cosine similarity.
    """
    vectors = np.zeros((len(texts), dim), dtype=np.float32)
    for row, text in enumerate(texts):
        for token in re.findall(r"[a-z0-9]+", text.lower()):
            if token in _STOPWORDS or len(token) < 2:
                continue
            bucket = int(hashlib.md5(token.encode("utf-8")).hexdigest(), 16) % dim
            vectors[row, bucket] += 1.0
    return vectors


# Small synthetic corpus written for testing (paraphrased facts about public papers).
SAMPLE_CHUNKS = [
    {
        "doc_id": "Paper01",
        "title": "Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks",
        "page": 2,
        "chunk_id": 3,
        "text": "RAG combines a BART-large generator with a DPR dense passage retriever over a Wikipedia index.",
    },
    {
        "doc_id": "Paper01",
        "title": "Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks",
        "page": 5,
        "chunk_id": 1,
        "text": "RAG-Sequence achieved 44.5 exact match score on Natural Questions, outperforming BART and DPR baselines.",
    },
    {
        "doc_id": "Paper02",
        "title": "Dense Passage Retrieval for Open-Domain Question Answering",
        "page": 3,
        "chunk_id": 2,
        "text": "DPR retrieval encodes passages with a BERT dual encoder; Wikipedia is split into chunking windows of 100 words.",
    },
    {
        "doc_id": "Paper02",
        "title": "Dense Passage Retrieval for Open-Domain Question Answering",
        "page": 6,
        "chunk_id": 4,
        "text": "Top-20 retrieval accuracy on Natural Questions improves strongly over the BM25 sparse baseline.",
    },
    {
        "doc_id": "Paper03",
        "title": "Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks",
        "page": 1,
        "chunk_id": 1,
        "text": "Sentence-BERT uses siamese networks to produce sentence embeddings compared with cosine similarity.",
    },
    {
        "doc_id": "Paper03",
        "title": "Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks",
        "page": 7,
        "chunk_id": 2,
        "text": "Evaluation on STS benchmarks reports Spearman correlation for semantic textual similarity.",
    },
]

RETRIEVED_KEYS = {"doc_id", "title", "page", "chunk_id", "text", "score"}


def make_retriever(index_dir: str | None = None) -> SemanticPaperRetriever:
    retriever = SemanticPaperRetriever(
        index_dir=index_dir, model_name="test-hashed-bow", embedder=hashed_bow_embedder
    )
    retriever.build_index(SAMPLE_CHUNKS)
    return retriever


class TestIndexBuilding(unittest.TestCase):
    def test_build_index_counts_and_dimension(self) -> None:
        retriever = make_retriever()
        self.assertTrue(retriever.is_ready)
        self.assertEqual(retriever.size, len(SAMPLE_CHUNKS))
        self.assertEqual(retriever.dimension, 512)

    def test_l2_normalize_unit_norm_and_zero_safe(self) -> None:
        vectors = l2_normalize(np.array([[3.0, 4.0], [0.0, 0.0]]))
        self.assertAlmostEqual(float(np.linalg.norm(vectors[0])), 1.0, places=6)
        self.assertTrue(np.all(np.isfinite(vectors)))
        self.assertEqual(float(np.linalg.norm(vectors[1])), 0.0)

    def test_empty_chunk_list_rejected(self) -> None:
        with self.assertRaises(ValueError):
            SemanticPaperRetriever(embedder=hashed_bow_embedder).build_index([])

    def test_chunk_missing_field_rejected(self) -> None:
        bad = [dict(SAMPLE_CHUNKS[0])]
        del bad[0]["page"]
        with self.assertRaisesRegex(ValueError, "missing required field"):
            validate_chunks(bad)

    def test_duplicate_citation_key_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "Duplicate citation key"):
            validate_chunks([SAMPLE_CHUNKS[0], dict(SAMPLE_CHUNKS[0])])

    def test_empty_text_rejected(self) -> None:
        bad = dict(SAMPLE_CHUNKS[0], text="   ")
        with self.assertRaisesRegex(ValueError, "empty text"):
            validate_chunks([bad])


class TestSemanticSearch(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.retriever = make_retriever()

    def test_satisfies_retriever_protocol(self) -> None:
        self.assertIsInstance(self.retriever, RetrieverProtocol)

    def test_results_follow_schema_and_descending_scores(self) -> None:
        results = self.retriever.search("dense passage retriever Wikipedia", top_k=4)
        self.assertEqual(len(results), 4)
        for item in results:
            self.assertEqual(set(item.keys()), RETRIEVED_KEYS)
            self.assertIsInstance(item["score"], float)
            self.assertGreaterEqual(item["score"], -1.0)
            self.assertLessEqual(item["score"], 1.0)
        scores = [item["score"] for item in results]
        self.assertEqual(scores, sorted(scores, reverse=True))

    def test_uc1_single_paper_lookup_top_hit(self) -> None:
        results = self.retriever.search(
            "What generator and retriever components are used in RAG with BART-large?", top_k=4
        )
        top = results[0]
        self.assertEqual((top["doc_id"], top["page"], top["chunk_id"]), ("Paper01", 2, 3))
        self.assertGreaterEqual(top["score"], SIMILARITY_THRESHOLD)

    def test_uc3_cross_paper_retrieval_spans_multiple_documents(self) -> None:
        results = self.retriever.search(
            "Compare the retrieval or chunking approaches across the indexed RAG and DPR papers", top_k=4
        )
        relevant_docs = {item["doc_id"] for item in results if item["score"] >= SIMILARITY_THRESHOLD}
        self.assertGreaterEqual(len(relevant_docs), 2, f"Expected >=2 distinct papers, got {relevant_docs}")

    def test_uc4_exact_passage_returns_verbatim_text_and_metadata(self) -> None:
        results = self.retriever.search("exact match score on Natural Questions", top_k=2)
        top = results[0]
        source = SAMPLE_CHUNKS[1]
        self.assertEqual((top["doc_id"], top["page"], top["chunk_id"]), ("Paper01", 5, 1))
        self.assertEqual(top["text"], source["text"])  # verbatim, unmodified chunk text
        self.assertEqual(top["title"], source["title"])

    def test_uc5_topic_discovery_finds_evaluation_paper(self) -> None:
        results = self.retriever.search("Which papers report evaluation on STS benchmarks?", top_k=3)
        self.assertEqual(results[0]["doc_id"], "Paper03")

    def test_neg1_out_of_corpus_query_scores_below_threshold(self) -> None:
        results = self.retriever.search("quantum error correction surface codes", top_k=4)
        self.assertTrue(all(item["score"] < SIMILARITY_THRESHOLD for item in results), results)

    def test_top_k_larger_than_corpus_is_capped(self) -> None:
        results = self.retriever.search("BERT", top_k=50)
        self.assertEqual(len(results), len(SAMPLE_CHUNKS))
        keys = {(r["doc_id"], r["page"], r["chunk_id"]) for r in results}
        self.assertEqual(len(keys), len(SAMPLE_CHUNKS))  # no duplicates / padding rows

    def test_empty_query_and_non_positive_top_k_return_empty(self) -> None:
        self.assertEqual(self.retriever.search("   ", top_k=4), [])
        self.assertEqual(self.retriever.search("BERT", top_k=0), [])


class TestPersistence(unittest.TestCase):
    def test_save_and_load_roundtrip_gives_identical_results(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            original = make_retriever(index_dir=tmp)
            original.save()
            for name in (INDEX_FILENAME, METADATA_FILENAME, MANIFEST_FILENAME):
                self.assertTrue((Path(tmp) / name).is_file(), name)

            manifest = json.loads((Path(tmp) / MANIFEST_FILENAME).read_text(encoding="utf-8"))
            self.assertEqual(manifest["num_chunks"], len(SAMPLE_CHUNKS))
            self.assertEqual(manifest["num_documents"], 3)

            reloaded = SemanticPaperRetriever.from_index_dir(
                tmp, model_name="test-hashed-bow", embedder=hashed_bow_embedder
            )
            query = "BERT dual encoder passages"
            self.assertEqual(original.search(query, top_k=3), reloaded.search(query, top_k=3))

    def test_search_lazily_loads_persisted_index(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            make_retriever(index_dir=tmp).save()
            lazy = SemanticPaperRetriever(index_dir=tmp, model_name="test-hashed-bow", embedder=hashed_bow_embedder)
            self.assertFalse(lazy.is_ready)
            self.assertEqual(lazy.search("Sentence-BERT siamese", top_k=1)[0]["doc_id"], "Paper03")

    def test_missing_index_raises_file_not_found(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            retriever = SemanticPaperRetriever(index_dir=Path(tmp) / "nope", embedder=hashed_bow_embedder)
            with self.assertRaises(FileNotFoundError):
                retriever.search("anything", top_k=4)

    def test_model_mismatch_on_load_is_reported(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            make_retriever(index_dir=tmp).save()
            other = SemanticPaperRetriever(index_dir=tmp, model_name="some-other-model", embedder=hashed_bow_embedder)
            with self.assertRaisesRegex(ValueError, "built with"):
                other.load()


class TestOrchestratorIntegration(unittest.TestCase):
    """End-to-end with Member 1's orchestrator + RAG generator (offline mode)."""

    def _orchestrator(self, retriever: SemanticPaperRetriever) -> ConversationOrchestrator:
        return ConversationOrchestrator(
            retriever=retriever,
            rag_generator=GroundedRAGGenerator(similarity_threshold=SIMILARITY_THRESHOLD, llm_callable=None),
        )

    def setUp(self) -> None:
        # Force offline extractive mode regardless of the developer's .env
        self._saved_key = os.environ.pop("LLM_API_KEY", None)

    def tearDown(self) -> None:
        if self._saved_key is not None:
            os.environ["LLM_API_KEY"] = self._saved_key

    def test_grounded_answer_cites_retrieved_chunk(self) -> None:
        orchestrator = self._orchestrator(make_retriever())
        response = orchestrator.handle_turn("What generator and retriever components are used in RAG with BART-large?")
        self.assertFalse(response.abstained)
        self.assertIn("[Paper01, Page 2, Chunk 3]", response.citations)

    def test_out_of_corpus_query_abstains(self) -> None:
        orchestrator = self._orchestrator(make_retriever())
        response = orchestrator.handle_turn("What does the corpus say about quantum error correction?")
        self.assertTrue(response.abstained)
        self.assertEqual(response.answer, INSUFFICIENT_EVIDENCE_MESSAGE)

    def test_missing_index_surfaces_index_not_found(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            retriever = SemanticPaperRetriever(index_dir=Path(tmp) / "missing", embedder=hashed_bow_embedder)
            response = self._orchestrator(retriever).handle_turn("Explain Paper01")
            self.assertTrue(response.abstained)
            self.assertEqual(response.error, "INDEX_NOT_FOUND")


class TestConfigAndCorpusContract(unittest.TestCase):
    def test_blank_env_values_fall_back_to_defaults(self) -> None:
        saved = {name: os.environ.get(name) for name in ("INDEX_DIR", "EMBEDDING_MODEL")}
        try:
            os.environ["INDEX_DIR"] = "   "
            os.environ["EMBEDDING_MODEL"] = ""
            retriever = SemanticPaperRetriever(embedder=hashed_bow_embedder)
            self.assertEqual(retriever.index_dir, Path("data/index"))
            self.assertEqual(retriever.model_name, "sentence-transformers/all-MiniLM-L6-v2")
        finally:
            for name, value in saved.items():
                if value is None:
                    os.environ.pop(name, None)
                else:
                    os.environ[name] = value

    def test_member2_ingestion_output_indexes_cleanly(self) -> None:
        """Contract check: Member 2's real corpus chunks build a valid index."""
        try:
            from src.ingestion import extract_and_chunk_corpus
        except ImportError as exc:  # pymupdf missing or ingestion not merged
            self.skipTest(f"ingestion unavailable: {exc}")
        corpus_dir = ROOT_DIR / "data" / "corpus"
        if not any(corpus_dir.glob("*.pdf")):
            self.skipTest("no PDFs in data/corpus")

        chunks = extract_and_chunk_corpus(corpus_dir)
        retriever = SemanticPaperRetriever(model_name="test-hashed-bow", embedder=hashed_bow_embedder)
        self.assertEqual(retriever.build_index(chunks), len(chunks))  # unique citation keys, no empty text

        results = retriever.search("dense passage retrieval dual encoder", top_k=4)
        self.assertEqual(len(results), 4)
        self.assertGreaterEqual(results[0]["score"], SIMILARITY_THRESHOLD)
        self.assertIn("Dense Passage Retrieval", results[0]["title"])


@unittest.skipUnless(
    os.getenv("RUN_REAL_EMBEDDING_TESTS") == "1",
    "Set RUN_REAL_EMBEDDING_TESTS=1 to run with the real all-MiniLM-L6-v2 model (downloads ~90 MB once).",
)
class TestRealMiniLMEmbeddings(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.retriever = SemanticPaperRetriever()  # default all-MiniLM-L6-v2
        cls.retriever.build_index(SAMPLE_CHUNKS)

    def test_dimension_is_384(self) -> None:
        self.assertEqual(self.retriever.dimension, 384)

    def test_semantic_match_without_word_overlap(self) -> None:
        # Paraphrased query: little lexical overlap with the target chunk.
        results = self.retriever.search("How well did the model answer open-domain questions?", top_k=3)
        self.assertIn(results[0]["doc_id"], {"Paper01", "Paper02"})
        self.assertGreaterEqual(results[0]["score"], SIMILARITY_THRESHOLD)

    def test_out_of_corpus_below_threshold(self) -> None:
        results = self.retriever.search("recipe for chocolate chip cookies", top_k=4)
        self.assertTrue(all(item["score"] < SIMILARITY_THRESHOLD for item in results), results)


if __name__ == "__main__":
    unittest.main()
