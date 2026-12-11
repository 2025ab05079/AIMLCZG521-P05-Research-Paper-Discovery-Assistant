# P05 — Research Paper Discovery Assistant

**Course:** Conversational AI (`S1-26_AIMLCZG521`) — Assignment 1 (Phase I)  
**Group:** `Group 74`  
**Allotted Project:** `P05` (`((5079 + 5039 + 5067 + 5919) mod 50) + 1 = 5`)

---

## 1. Project Purpose

The **Research Paper Discovery Assistant** is a stateful, citation-grounded conversational AI application for querying and synthesizing technical findings across permitted open-access research articles (`data/corpus/`). It combines multi-turn conversation orchestration (**L1–L3**), dense semantic vector retrieval via FAISS (**L6**), and strict citation-verified Retrieval-Augmented Generation (**L7–L8**) so every factual claim carries an inline `[DocID, Page X, Chunk Y]` reference and unsupported queries are refused rather than hallucinated.

---

## 2. Architecture Overview

1. **Offline Ingestion & Indexing (`L6 Prep` & `L6`):** PDFs are extracted page-by-page with PyMuPDF (`src/ingestion.py`), chunked with metadata, embedded with `all-MiniLM-L6-v2`, and stored in FAISS `IndexFlatIP` (`src/retriever.py`).
2. **Online Conversation Pipeline (`L1–L3`, `L6`, `L7–L8`):**
   - **UI (`app.py`, `src/session_state.py`):** Captures user queries and renders answers alongside expandable source chunks.
   - **Orchestrator (`src/orchestrator.py`):** Validates input, reads multi-turn history to rewrite coreferential follow-up queries, queries the retriever, and updates conversation state.
   - **Grounded RAG (`src/rag_generator.py`, `src/prompts.py`):** Filters chunks by similarity threshold (`>= 0.25`), synthesizes answers (OpenAI-compatible LLM or deterministic offline extractive fallback), and verifies `[DocID, Page X, Chunk Y]` citations via regex.

Diagrams:
- Overall System Architecture: [`docs/architecture_diagram.svg`](docs/architecture_diagram.svg)
- Component Flow & State Read/Write Lifecycle: [`docs/component_flow_diagram.svg`](docs/component_flow_diagram.svg)
- Mermaid sources: [`docs/diagrams.md`](docs/diagrams.md)

---

## 3. Prerequisites

- **Python:** `3.10+`
- **OS:** Windows / macOS / Linux (CPU execution supported)
- **Optional LLM API Key:** Any OpenAI-compatible API key (OpenAI, Ollama, Groq, etc.). If `LLM_API_KEY` is left blank in `.env`, the system runs in deterministic offline extractive mode.

---

## 4. Setup & Installation

```bash
# 1. Clone repository
git clone https://github.com/2025ab05079/AIMLCZG521-P05-Research-Paper-Discovery-Assistant.git
cd AIMLCZG521-P05-Research-Paper-Discovery-Assistant

# 2. Create and activate a virtual environment
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS/Linux:
# source .venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Download Paper01.pdf (SHA-256 verified) to complete the 11-PDF corpus
python data/corpus/download_corpus.py

# 5. Configure environment variables (optional for offline mode)
copy .env.example .env
```

---

## 5. Run Commands

```bash
# Build the FAISS vector index (1,866 chunks from 11 PDFs -> data/index/)
python -m src.retriever build

# Run offline & UI test suite
python -m unittest discover -s tests -v

# Run full suite including real all-MiniLM-L6-v2 embedding tests
RUN_REAL_EMBEDDING_TESTS=1 python -m unittest discover -s tests -v

# Launch the Streamlit UI
python -m streamlit run app.py
```

---

## 6. Expected Input & Output

- **Valid single-paper / multi-turn query:**
  - *Turn 1 Input:* `"What generator and retriever components are used in Paper01?"`
  - *Expected Output:* Grounded summary with inline `[Paper01, Page 2, Chunk 3]` citation(s) and `abstained=False`.
  - *Turn 2 Input:* `"What exact match score did they achieve on Natural Questions?"`
  - *Expected Output:* Orchestrator resolves `"they"` using Turn 1 context, retrieves results chunks, and cites `[Paper01, Page 5, Chunk 1]`.
- **Out-of-corpus query (similarity `< 0.42` in `.env`):**
  - *Input:* `"What does the corpus say about quantum error correction?"`
  - *Expected Output:* Explicit refusal (`"Insufficient evidence in the indexed corpus..."`) with `abstained=True` and `citations=[]`.
- **Empty / malformed input:**
  - *Input:* `"   "`
  - *Expected Output:* Input validation message (`"Please enter a non-empty research question."`) without invoking retrieval or crashing.

---

## 7. Tests

- **Orchestrator & Grounded RAG (`tests/test_orchestrator_rag.py` — Rajat Ravindra Koorse):** 11 unit/integration tests covering `UC1`–`UC4`, citation regex stripping, transient HTTP retry, `NEG-1`, `NEG-2`, blank `.env` defaults, and Gemini REST formatting.
- **PDF Ingestion & Corpus (`tests/test_ingestion.py` — Karthikaa K):** 8 tests covering overlapping chunk boundaries, page metadata preservation, error handling, and real 11-PDF corpus verification (`1,866` chunks).
- **Embeddings & FAISS Retrieval (`tests/test_retrieval.py` — Lakshay Chaudhary):** 27 tests (24 offline FAISS tests + 3 real `all-MiniLM-L6-v2` tests enabled with `RUN_REAL_EMBEDDING_TESTS=1`).
- **UI, Session State & E2E/Negative (`tests/test_e2e_negative.py` — Nashrah Naseem):** 12 tests covering `UC5`, `NEG-1`, `NEG-2`, session state reuse/reset, and headless `app.py` execution via `AppTest`.

---

## 8. Limitations (Phase I)

1. **No Cross-Encoder Reranking:** Retrieval relies solely on bi-encoder cosine similarity (`all-MiniLM-L6-v2`), which may rank lexically similar chunks ahead of deeper conceptual matches (planned for Phase II).
2. **Plain-Text PDF Extraction:** Complex multi-column layouts, figures, and mathematical equations inside PDFs may lose formatting during text extraction.
3. **Extractive Offline Fallback:** Without an external `LLM_API_KEY`, offline mode selects and formats top retrieved sentences verbatim rather than generating paraphrased multi-document prose.

---

## 9. Team Ownership & Interface Contracts

All shared data contracts (`ChunkRecord`, `RetrievedChunk`, `TurnRecord`, `RAGResponse`, `RetrieverProtocol`) are defined in [`src/schemas.py`](src/schemas.py).

| Member | BITS ID | Owned Component | Owned Files |
| :--- | :--- | :--- | :--- |
| **Rajat Ravindra Koorse** (Coordinator) | `2025AB05079` | Orchestrator (`L1–L3`) & Grounded RAG (`L7–L8`) | `src/schemas.py`, `src/prompts.py`, `src/rag_generator.py`, `src/orchestrator.py`, `tests/test_orchestrator_rag.py`, `docs/` |
| **Karthikaa K** | `2025AB05039` | PDF Ingestion & Chunking (`L6 Prep`) | `src/ingestion.py`, `src/chunker.py`, `data/corpus/`, `tests/test_ingestion.py` |
| **Lakshay Chaudhary** | `2025AB05067` | Embeddings & FAISS Retriever (`L6`) | `src/retriever.py`, `tests/test_retrieval.py` |
| **Nashrah Naseem** | `2025AA05919` | Streamlit UI, Session State & E2E/Negative Tests | `app.py`, `src/session_state.py`, `tests/test_e2e_negative.py`, `evidence/` |

### Git Workflow
- Each member creates a feature branch, commits **only their own files from their own GitHub account**, opens a Pull Request into `main`, and completes at least one cross-module peer PR review.
