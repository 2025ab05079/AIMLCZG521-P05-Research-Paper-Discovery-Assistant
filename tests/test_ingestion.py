"""Member 2 tests: chunk boundaries, PDF metadata and real corpus evidence."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import pymupdf as fitz

from src.chunker import chunk_text, normalize_text
from src.ingestion import DEFAULT_CORPUS, extract_and_chunk_corpus


class TestChunking(unittest.TestCase):
    def test_overlap_and_size(self):
        text = " ".join(f"word{i:03}" for i in range(150))
        chunks = chunk_text(text)
        self.assertGreater(len(chunks), 1)
        self.assertTrue(all(0 < len(c) <= 500 for c in chunks))
        offsets = [text.index(c) for c in chunks]
        self.assertEqual(offsets[0], 0)
        self.assertEqual(offsets[-1] + len(chunks[-1]), len(text))
        for i in range(1, len(chunks)):
            actual_overlap = offsets[i-1] + len(chunks[i-1]) - offsets[i]
            self.assertTrue(75 <= actual_overlap <= 100, actual_overlap)
            self.assertGreater(offsets[i], offsets[i-1])

    def test_empty_whitespace_and_long_token(self):
        self.assertEqual(chunk_text(" \n\t "), [])
        self.assertEqual(chunk_text("one\n two"), ["one two"])
        self.assertEqual(chunk_text("abc\x00def"), ["abcdef"])
        chunks = chunk_text("x" * 1200)
        self.assertEqual([len(c) for c in chunks], [500, 500, 360])

    def test_invalid_parameters(self):
        for size, overlap in ((0, 0), (500, 500), (10, -1)):
            with self.assertRaises(ValueError):
                chunk_text("test", size, overlap)


class TestPDFIngestion(unittest.TestCase):
    def test_page_metadata_and_no_cross_page_chunk(self):
        with TemporaryDirectory() as tmp:
            p = Path(tmp) / "Paper01.pdf"
            with fitz.open() as d:
                d.set_metadata({"title": "Synthetic Test Paper"})
                d.new_page().insert_text((72, 72), "First page only.")
                d.new_page()
                d.new_page().insert_text((72, 72), "Third page only.")
                d.save(p)
            chunks = extract_and_chunk_corpus(tmp)
            self.assertEqual([c["page"] for c in chunks], [1, 3])
            self.assertEqual([c["chunk_id"] for c in chunks], [1, 1])
            self.assertEqual(chunks[0], {
                "doc_id": "Paper01", "title": "Synthetic Test Paper",
                "page": 1, "chunk_id": 1, "text": "First page only.",
            })
            self.assertEqual(chunks[1]["text"], "Third page only.")

    def test_empty_missing_and_invalid_pdf(self):
        with TemporaryDirectory() as tmp:
            with self.assertRaises(FileNotFoundError):
                extract_and_chunk_corpus(Path(tmp) / "missing")
            with self.assertRaisesRegex(ValueError, "No PDF files"):
                extract_and_chunk_corpus(tmp)
            (Path(tmp) / "Paper01.pdf").write_text("Not a PDF")
            with self.assertRaisesRegex(ValueError, "Cannot ingest Paper01.pdf"):
                extract_and_chunk_corpus(tmp)


class TestRealCorpus(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.chunks = extract_and_chunk_corpus()

    def test_citation_records_match_pdf_pages(self):
        self.assertGreaterEqual(len({c["doc_id"] for c in self.chunks}), 10)
        keys = set()
        texts = {}
        for chunk in self.chunks:
            self.assertEqual(set(chunk), {"doc_id","title","page","chunk_id","text"})
            key = (chunk["doc_id"], chunk["page"], chunk["chunk_id"])
            self.assertNotIn(key, keys)
            keys.add(key)
            self.assertTrue(0 < len(chunk["text"]) <= 500)
            page_key = key[:2]
            if page_key not in texts:
                with fitz.open(DEFAULT_CORPUS / f"{page_key[0]}.pdf") as pdf:
                    texts[page_key] = normalize_text(pdf[page_key[1]-1].get_text("text"))
            self.assertIn(chunk["text"], texts[page_key])

    @unittest.skipUnless((DEFAULT_CORPUS / "Paper01.pdf").exists(), "Run download_corpus.py to enable Paper01 tests")
    def test_uc1_ingestion_supports_generator_and_retriever_lookup(self):
        paper = [c for c in self.chunks if c["doc_id"] == "Paper01"]
        self.assertTrue(any("BART-large" in c["text"] for c in paper))
        self.assertTrue(any("retrieval component" in c["text"] and "DPR" in c["text"] for c in paper))

    @unittest.skipUnless((DEFAULT_CORPUS / "Paper01.pdf").exists(), "Run download_corpus.py to enable Paper01 tests")
    def test_uc2_ingestion_supports_natural_questions_followup(self):
        self.assertTrue(any(
            c["doc_id"] == "Paper01" and "44.5" in c["text"] and "Natural Questions" in c["text"]
            for c in self.chunks
        ))


if __name__ == "__main__":
    unittest.main()
