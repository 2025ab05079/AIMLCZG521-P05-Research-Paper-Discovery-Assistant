# Member 2 — 2025AB05039 | Document Ingestion & Chunking

## Implementation
- PyMuPDF opens the local research PDFs and extracts text page by page.
- `src/chunker.py` collapses whitespace, strips unsupported control characters,
  and chooses sentence or word boundaries near a 500-character limit.
  Consecutive chunks target an 80-character overlap (adjusted slightly at
  word boundaries). Chunks never cross PDF pages.
- `src/ingestion.py` returns the exact existing `ChunkRecord` schema:
  doc_id, title, page, chunk_id, text. Page and chunk numbers are one-based;
  chunk numbering restarts per page. Distinct citations are identified by the
  combination of doc_id, page and chunk_id.
- Manifest titles avoid relying on missing PDF metadata, and stable document
  IDs preserve citations between runs. For uncatalogued PDFs, title metadata
  or filename is used.
- This is L6 preparation only; embeddings, FAISS, conversation and RAG belong
  to other team members.

## Observed execution
Environment: Python 3.12.16, PyMuPDF 1.26.6.
11 PDFs (including a locally downloaded arXiv Paper01), 1,866 chunks.
Eight Member 2 tests passed, including source-page matching of all chunks.
The existing seven coordinator mock tests also passed; see the combined log.

Actual Paper01 ingestion evidence for UC1:
- DPR: [Paper01, Page 3, Chunk 6]
- BART-large: [Paper01, Page 3, Chunk 8]

Actual Paper01 ingestion evidence for UC2:
- The narrative discussing 44.5 on Natural Questions is at
  [Paper01, Page 19, Chunk 2]. The score also appears in Table 1 on page 6.
- These are passage availability checks, not real retriever or end-to-end
  conversation results. Run UC1/UC2 again after integration and record the
  actual selected passages and responses, rather than assuming the mock
  page/chunk citations are correct.

## Technical rationale and limitations
- 500 characters balance context and granularity; 80-character overlap reduces
  boundary loss. These are initial heuristics, not experimentally optimized
  hyperparameters.
- Page-local splitting preserves citation provenance, at the cost of losing
  context from adjacent pages. Normalization preserves the wording but not
  original line breaks or typography.
- PDF text extraction may not preserve table structure, formulas, or column
  reading order perfectly. OCR is out of scope. The shared schema does not
  include section/paragraph metadata, so chunk ID is the citation locator.
- Challenge: many ACL PDFs provide an empty title metadata field. A curated
  manifest ensures accurate titles and fixed paper IDs, and automated tests
  verify records against normalized PDF page text.

## Reproduce
From the repository root:
```bash
python -m pip install pymupdf
python data/corpus/download_corpus.py
python -m src.ingestion
python -m unittest tests.test_ingestion -v
```

## AI use disclosure draft
ChatGPT assisted with implementation, corpus selection, test writing and
debugging. Member 2 should review and customize the code, execute tests
locally, explain the module in their own words, then disclose the actual use
and verification in the group report. Do not claim a personal execution,
commit hash, or video timestamp until it has occurred.
