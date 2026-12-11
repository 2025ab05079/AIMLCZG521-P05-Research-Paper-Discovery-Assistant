# Four-Person Contribution & Cross-Review Matrix — Group 74 (P05)

## 1. Project Allotment
- **Course:** Conversational AI (`S1-26_AIMLCZG521`) — Assignment 1 (Phase I)
- **Group:** `Group 74`
- **Allotted Project:** `P05` — Research Paper Discovery Assistant
- **Formula:** `((5079 + 5039 + 5067 + 5919) mod 50) + 1 = (21104 mod 50) + 1 = 4 + 1 = P05`

---

## 2. Module Ownership, Commit IDs & Video Timestamps (D5)

| Member | BITS ID | Technical Contribution | Owned Files / Functions | GitHub Commit IDs (Branch → Merge) | Video Timestamp | Technical Challenge Resolved |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Rajat Ravindra Koorse** (Coordinator) | `2025AB05079` | Orchestrator (`L1–L3`), Grounded RAG & Citation Engine (`L7–L8`), D2 Architecture, Config & Report Coordination | `src/schemas.py`, `src/prompts.py`, `src/orchestrator.py`, `src/rag_generator.py`, `tests/test_orchestrator_rag.py`, `docs/`, `README.md`, `requirements.txt`, `.env.example` | `e5723b0`, `4fa221c`, `5b12931`, `c4b5f60` (`3fc10be`), `b5a26fd`, `baaf96c` (`4b4df74`) | `00:00–07:17`, `17:45–18:49` | Enforcing strict `[DocID, Page X, Chunk Y]` regex citation validation (`validate_citations`), calibrating `SIMILARITY_THRESHOLD=0.42` on the 1,866-chunk MiniLM index, non-nested multi-turn query rewriting, safe blank-`.env` defaults, and transient 503 retry + deterministic offline fallback. |
| **Karthikaa Kodandapani** | `2025AB05039` | PDF Ingestion & Metadata-Preserving Chunking (`L6 Prep`) | `src/ingestion.py`, `src/chunker.py`, `data/corpus/` (`11` PDFs, `manifest.json`, `download_corpus.py`), `tests/test_ingestion.py`, `evidence/2025AB05039_*` | `3c85b68` (`19d3a0e`) | `07:17–12:46` | Added a curated SHA-256 `manifest.json` to supply consistent titles and `doc_id`s where PDF metadata lacked titles, and resolved SSL certificate verification issues during corpus setup without disabling certificate verification. |
| **Lakshay Chaudhary** | `2025AB05067` | Dense Embeddings & FAISS Semantic Retrieval (`L6`) | `src/retriever.py`, `tests/test_retrieval.py` | `6d59d1e` (`2605784`) | `12:46–15:15` | Decoupled embedding injection so 24 offline unit tests run real FAISS `IndexFlatIP` logic without downloading the ~90 MB model (`RUN_REAL_EMBEDDING_TESTS=1` gates real-model tests), and aligned onto `main`'s `schemas.py` env helpers + real-corpus contract tests. |
| **Nashrah Naseem** | `2025AA05919` | Multi-Turn Streamlit UI, Session State & E2E / Negative Evaluation | `app.py`, `src/session_state.py`, `tests/test_e2e_negative.py`, `evidence/2025AA05919_*` | `4488995` (`32b4c32`) | `15:15–17:45` | Kept `st.session_state` history and `@st.cache_resource` retriever decoupled via `default_retriever_factory` so the real `app.py` is tested headlessly with `AppTest`, while ensuring whitespace inputs and missing-index states recover cleanly without corrupting session state. |

---

## 3. Cross-Module PR Review Log (Appendix A)

| PR # | Author (BITS ID) | Branch | Scope Reviewed | Merge Commit |
| :--- | :--- | :--- | :--- | :--- |
| `#1` | Rajat Ravindra Koorse (`2025AB05079`) | `feat/orchestrator-integration-rajat` | `src/schemas.py`, `src/rag_generator.py`, `src/orchestrator.py`, `tests/test_orchestrator_rag.py` | `3fc10be` |
| `#2` | Karthikaa Kodandapani (`2025AB05039`) | `feat/ingestion-karthikaa` | `src/ingestion.py`, `src/chunker.py`, `data/corpus/`, `tests/test_ingestion.py` | `19d3a0e` |
| `#3` | Lakshay Chaudhary (`2025AB05067`) | `feature/member3-retriever-2025AB05067` | `src/retriever.py`, `tests/test_retrieval.py` | `2605784` |
| `#4` | Nashrah Naseem (`2025AA05919`) | `feature/member4-ui-e2e-2025AA05919` | `app.py`, `src/session_state.py`, `tests/test_e2e_negative.py`, `evidence/2025AA05919_*` | `32b4c32` |
| `#5` | Rajat Ravindra Koorse (`2025AB05079`) | `fix/threshold-and-docs-rajat` | `0.42` threshold calibration, transient 503 retry, non-nested rewrite, `README.md` | `4b4df74` |
