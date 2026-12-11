"""Multi-turn conversation orchestrator (L1-L3) (Owned by Rajat - 2025AB05079)."""

from __future__ import annotations

import re
from typing import List, Optional, Tuple

from src.prompts import build_query_rewrite_messages
from src.rag_generator import GroundedRAGGenerator
from src.schemas import (
    RAGResponse,
    RetrievedChunk,
    RetrieverProtocol,
    TurnRecord,
    get_env_int,
    load_project_env,
)

_COREFERENCE_PATTERN = re.compile(
    r"\b(it|its|they|their|them|those|these|that\s+(?:paper|method|model|approach|study|benchmark|baseline)|"
    r"this\s+(?:paper|method|model|approach|study)|the\s+authors|above|previous|same)\b",
    re.IGNORECASE,
)
_QUOTE_FOLLOWUP_PATTERN = re.compile(
    r"\b(quote|exact\s+passage|exact\s+paragraph|verbatim|supporting\s+excerpt)\b",
    re.IGNORECASE,
)
_PAPER_ID_PATTERN = re.compile(r"\b(Paper\d+)\b", re.IGNORECASE)


class ConversationOrchestrator:
    """Coordinates input validation, multi-turn query rewriting, retrieval, and grounded RAG."""

    def __init__(
        self,
        retriever: RetrieverProtocol,
        rag_generator: Optional[GroundedRAGGenerator] = None,
        top_k: Optional[int] = None,
        max_history_turns: Optional[int] = None,
        max_query_chars: int = 2000,
    ) -> None:
        load_project_env()
        self.retriever = retriever
        self.rag_generator = rag_generator or GroundedRAGGenerator()
        self.top_k = int(top_k if top_k is not None else get_env_int("TOP_K", 4))
        self.max_history_turns = int(
            max_history_turns if max_history_turns is not None else get_env_int("MAX_HISTORY_TURNS", 6)
        )
        self.max_query_chars = max_query_chars
        self.history: List[TurnRecord] = []

    def reset_history(self) -> None:
        """Clear stored conversation history."""
        self.history.clear()

    def validate_input(self, user_query: Optional[str]) -> Tuple[bool, str]:
        """Validate user input before retrieval (L1-L3 guardrails)."""
        if user_query is None or not isinstance(user_query, str):
            return False, "Please enter a non-empty research question."
        cleaned = user_query.strip()
        if not cleaned:
            return False, "Please enter a non-empty research question."
        if len(cleaned) > self.max_query_chars:
            return (
                False,
                f"Query is too long ({len(cleaned)} characters). Please limit to {self.max_query_chars} characters.",
            )
        return True, cleaned

    @staticmethod
    def _needs_contextualization(query: str) -> bool:
        return bool(_COREFERENCE_PATTERN.search(query) or _QUOTE_FOLLOWUP_PATTERN.search(query))

    def _deterministic_rewrite(self, user_query: str) -> str:
        """Resolve follow-up pronouns/references deterministically using prior turns."""
        raw_user_turns = [t.content for t in self.history if t.role == "user"]
        if not raw_user_turns:
            return user_query

        prior_context = raw_user_turns[-1]
        all_user_context = [t.rewritten_query or t.content for t in self.history if t.role == "user"]
        paper_ids = _PAPER_ID_PATTERN.findall(" ".join(all_user_context))
        doc_hint = paper_ids[-1] if paper_ids else ""

        if doc_hint and doc_hint.lower() not in user_query.lower():
            return f"{user_query} (Context: {doc_hint}; prior question: {prior_context})"
        return f"{user_query} (Context: {prior_context})"

    def contextualize_query(self, user_query: str) -> str:
        """Rewrite follow-up queries with conversation history when coreference is detected."""
        if not self.history or not self._needs_contextualization(user_query):
            return user_query

        if self.rag_generator.llm_enabled:
            messages = build_query_rewrite_messages(
                self.history, user_query, max_turns=self.max_history_turns
            )
            try:
                rewritten = self.rag_generator.call_llm(messages).strip()
                if rewritten:
                    return rewritten
            except Exception:
                pass

        return self._deterministic_rewrite(user_query)

    def _append_turn(self, role: str, content: str, rewritten_query: Optional[str] = None) -> None:
        self.history.append(TurnRecord(role=role, content=content, rewritten_query=rewritten_query))
        max_entries = self.max_history_turns * 2
        if len(self.history) > max_entries:
            self.history = self.history[-max_entries:]

    def handle_turn(self, user_query: Optional[str]) -> RAGResponse:
        """Execute one full conversational RAG turn: validate -> rewrite -> retrieve -> generate."""
        is_valid, cleaned_or_error = self.validate_input(user_query)
        if not is_valid:
            return RAGResponse(
                answer=cleaned_or_error,
                citations=[],
                retrieved_chunks=[],
                rewritten_query="",
                abstained=True,
                used_llm=False,
                error="INVALID_INPUT",
            )

        cleaned_query = cleaned_or_error
        rewritten_query = self.contextualize_query(cleaned_query)

        try:
            retrieved_chunks: List[RetrievedChunk] = list(
                self.retriever.search(rewritten_query, top_k=self.top_k)
            )
        except FileNotFoundError as exc:
            return RAGResponse(
                answer=(
                    "The paper index could not be found. Please run document ingestion and "
                    f"build the FAISS index first. ({exc})"
                ),
                citations=[],
                retrieved_chunks=[],
                rewritten_query=rewritten_query,
                abstained=True,
                used_llm=False,
                error="INDEX_NOT_FOUND",
            )
        except Exception as exc:
            return RAGResponse(
                answer=f"Retrieval failed safely without crashing: {exc}",
                citations=[],
                retrieved_chunks=[],
                rewritten_query=rewritten_query,
                abstained=True,
                used_llm=False,
                error="RETRIEVAL_ERROR",
            )

        answer, citations, abstained, used_llm = self.rag_generator.generate(
            rewritten_query, retrieved_chunks
        )
        relevant_chunks = self.rag_generator.filter_relevant_chunks(retrieved_chunks)

        self._append_turn("user", cleaned_query, rewritten_query=rewritten_query)
        self._append_turn("assistant", answer)

        return RAGResponse(
            answer=answer,
            citations=citations,
            retrieved_chunks=relevant_chunks if not abstained else retrieved_chunks,
            rewritten_query=rewritten_query,
            abstained=abstained,
            used_llm=used_llm,
            error=None,
        )
