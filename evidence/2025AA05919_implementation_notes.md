# Member 4 (2025AA05919) – UI, session state and E2E/negative tests

## Files delivered

| File | Purpose |
|---|---|
| `src/session_state.py` | Multi-turn state manager: message history, one `ConversationOrchestrator`, `submit_user_query`, `reset_conversation`. Works on any dict-like object, no Streamlit import. |
| `app.py` | Streamlit chat UI (`st.chat_input`, `st.chat_message`) calling `orchestrator.handle_turn()`. Shows answer, citations, rewritten query, abstain/error notices and one `st.expander` source card per retrieved chunk. Sidebar: new conversation, index status, answer mode, example questions. |
| `tests/test_e2e_negative.py` | 12 tests: UC5, NEG-1, NEG-2 (both at orchestrator level and through the real `app.py` using `streamlit.testing.v1.AppTest`) and session-state behaviour. |
| `evidence/2025AA05919_*` | Test runs, UC5/NEG-1/NEG-2 transcripts, UI screenshots, transcript generator script. |

## Execution results

- `python -m unittest tests.test_e2e_negative -v`: 12 tests, all OK (`evidence/2025AA05919_e2e_negative_tests.txt`).
- `python -m unittest discover -s tests -v`: 57 tests, OK, 3 skipped (`evidence/2025AA05919_full_suite_tests.txt`).
- UC5: a topic question returns an answer citing 2 different papers; every citation maps to a retrieved chunk; all shown chunks have score >= 0.25.
- NEG-1: "What does the corpus say about quantum error correction?" gives `abstained=True`, no citations, the insufficient-evidence message, and no source cards in the UI.
- NEG-2: empty, whitespace and `None` input give `INVALID_INPUT` and never reach the retriever; a missing FAISS index gives `INDEX_NOT_FOUND` with a friendly message; the UI keeps working after both.

> **Honest scope note:** the evidence in this folder was produced offline. The sandbox could not download `all-MiniLM-L6-v2` (HTTP 403 from huggingface.co), so tests and screenshots use a deterministic hashed bag-of-words embedder with a small synthetic corpus and a real FAISS index. The orchestrator, RAG generator, retriever and UI code paths are the real ones. To regenerate against the real model and PDFs, run `python -m src.ingestion`, `python -m src.retriever build`, then `python evidence/2025AA05919_generate_transcripts.py` (without `--offline`) and `streamlit run app.py`.

## Technical challenge resolved

Streamlit reruns the whole script on every interaction, so the conversation state and the heavy retriever (embedding model + FAISS) must survive reruns without being rebuilt, yet the UI also had to be testable without a browser or the real model.
Solution: `session_state.py` creates the orchestrator once and keeps it in `st.session_state`; `app.py` loads the retriever through `@st.cache_resource` that resolves `session_state.default_retriever_factory()` at run time. Tests swap that single factory and drive the real `app.py` headlessly with `AppTest`, so the UI is verified end to end in about 2 seconds with no network. Rejected input and missing-index errors are returned as `RAGResponse` objects by the orchestrator and rendered as notices, so they never raise in the UI.

## Limitations

- Evidence here uses the offline embedder (see scope note above); similarity scores differ from MiniLM, so the 0.25 threshold should be re-checked on the real index.
- Offline extractive answers are concatenated passages, not fluent synthesis; set `LLM_API_KEY` for LLM answers.
- Conversation state is per browser session and in memory only; no persistence across restarts.
- The retriever is shared across sessions (`cache_resource`); the FAISS index is read-only so this is safe, but a rebuilt index needs an app restart.

## AI-tool disclosure

GitHub Copilot (AI assistant in VS Code) helped read the existing module contracts, draft `src/session_state.py`, `app.py`, the test file and the transcript generator, and capture the screenshots. I reviewed the code, ran all tests myself and verified the UI behaviour in a browser. Replace/extend this paragraph with your own account of what you did and checked before submitting.
