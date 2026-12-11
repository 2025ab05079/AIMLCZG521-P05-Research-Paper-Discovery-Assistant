"""Streamlit chat UI for the Research Paper Discovery Assistant (Owned by Nashrah Naseem - 2025AA05919).

Run with:  streamlit run app.py

Each turn goes through ``ConversationOrchestrator.handle_turn`` (via ``src/session_state.py``) and is shown as
an answer, its verified ``[DocID, Page X, Chunk Y]`` citations, and one expandable card per source passage.
Abstentions (out-of-corpus questions), invalid input and a missing FAISS index are shown as clear messages
instead of errors.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import streamlit as st

from src import session_state
from src.schemas import RAGResponse, RetrievedChunk, get_env_str, load_project_env

APP_TITLE = "Research Paper Discovery Assistant"
EXAMPLE_QUESTIONS = (
    "What generator and retriever components are used in Paper01?",
    "What exact match score did they achieve on Natural Questions?",
    "Which papers in the corpus evaluate retrieval for open-domain question answering?",
    "What does the corpus say about quantum error correction?",
)
QUEUED_QUERY_KEY = "queued_query"

_ERROR_NOTICES = {
    "INVALID_INPUT": ("warning", "Input not accepted"),
    "INDEX_NOT_FOUND": (
        "error",
        "Search index not found. Build it first with `python -m src.retriever build`, then ask again.",
    ),
    "RETRIEVAL_ERROR": ("error", "Retrieval failed safely. The conversation is still usable."),
}


@st.cache_resource(show_spinner="Loading the retriever...")
def load_retriever():
    """One retriever (embedding model + FAISS index) shared by all browser sessions."""
    return session_state.default_retriever_factory()


def _source_label(chunk: RetrievedChunk) -> str:
    return (
        f"[{chunk['doc_id']}, Page {chunk['page']}, Chunk {chunk['chunk_id']}]  ·  "
        f"{chunk['title']}  ·  score {float(chunk['score']):.2f}"
    )


def render_response_details(response: RAGResponse, user_query: Optional[str]) -> None:
    """Show everything under an assistant answer: status, rewritten query, citations and source cards."""
    if response.error:
        level, message = _ERROR_NOTICES.get(response.error, ("error", response.error))
        # The answer text already carries the specific reason for INVALID_INPUT.
        getattr(st, level)(message if response.error != "INVALID_INPUT" else f"{message} ({response.error})")
        return

    if response.abstained:
        best = max((float(c["score"]) for c in response.retrieved_chunks), default=None)
        detail = (
            f"{len(response.retrieved_chunks)} passages retrieved, best similarity {best:.2f}, "
            "below the threshold, so none were used."
            if best is not None
            else "No passages were retrieved."
        )
        st.warning(f"Abstained: not enough evidence in the corpus. {detail}")
        return

    if response.rewritten_query and response.rewritten_query != (user_query or "").strip():
        st.caption(f"Follow-up rewritten as: {response.rewritten_query}")

    if response.citations:
        st.markdown("**Citations:** " + "  ".join(f"`{citation}`" for citation in response.citations))

    if response.retrieved_chunks:
        st.markdown(f"**Sources ({len(response.retrieved_chunks)})**")
        for chunk in response.retrieved_chunks:
            with st.expander(_source_label(chunk)):
                st.write(chunk["text"])


def render_history() -> None:
    last_user_query: Optional[str] = None
    for message in session_state.get_messages(st.session_state):
        with st.chat_message(message["role"]):
            if message["role"] == "user":
                last_user_query = message["content"]
                st.markdown(message["content"] if message["content"].strip() else "_(empty message)_")
            else:
                st.markdown(message["content"])
                response: Optional[RAGResponse] = message.get("response")
                if response is not None:
                    render_response_details(response, last_user_query)


def render_sidebar() -> None:
    orchestrator = session_state.get_orchestrator(st.session_state)
    with st.sidebar:
        st.header("Session")
        if st.button("New conversation", use_container_width=True):
            session_state.reset_conversation(st.session_state)
            st.rerun()

        index_file = Path(get_env_str("INDEX_DIR", "data/index")) / "faiss.index"
        if index_file.exists():
            st.success("FAISS index found")
        else:
            st.warning("FAISS index not built yet. Run `python -m src.retriever build`.")

        generator = orchestrator.rag_generator
        st.caption(
            f"Answer mode: LLM ({generator.model})" if generator.llm_enabled else "Answer mode: offline extractive"
        )
        st.caption(f"Similarity threshold: {generator.similarity_threshold:.2f}  ·  top-k: {orchestrator.top_k}")

        st.header("Try a question")
        for question in EXAMPLE_QUESTIONS:
            if st.button(question, use_container_width=True):
                st.session_state[QUEUED_QUERY_KEY] = question
                st.rerun()


def main() -> None:
    st.set_page_config(page_title=APP_TITLE, page_icon=":books:", layout="wide")
    load_project_env()
    session_state.init_session_state(st.session_state, retriever_factory=load_retriever)

    st.title(APP_TITLE)
    st.caption("Citation-grounded answers over the research-paper corpus. Every claim cites [DocID, Page X, Chunk Y].")
    render_sidebar()

    typed_query = st.chat_input("Ask about the papers...")
    query = st.session_state.pop(QUEUED_QUERY_KEY, None) or typed_query
    if query is not None:
        with st.spinner("Searching the papers..."):
            session_state.submit_user_query(st.session_state, query)

    render_history()


main()
