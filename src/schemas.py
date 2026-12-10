"""Shared data contracts, config helpers, and module interfaces for P05 (All-Team Contract)."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import List, Optional, Protocol, TypedDict, runtime_checkable


def load_project_env() -> None:
    """Load variables from .env if python-dotenv is installed."""
    try:
        from dotenv import load_dotenv  # type: ignore

        load_dotenv()
    except ImportError:
        pass


def get_env_str(name: str, default: str) -> str:
    """Read an environment string, returning default if unset or blank."""
    value = os.getenv(name)
    return value.strip() if value is not None and value.strip() else default


def get_env_int(name: str, default: int) -> int:
    """Read an integer environment variable with safe fallback for blank values."""
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    return int(raw.strip())


def get_env_float(name: str, default: float) -> float:
    """Read a float environment variable with safe fallback for blank values."""
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    return float(raw.strip())


class ChunkRecord(TypedDict):
    """Metadata-preserving text chunk produced by Member 2 (src/ingestion.py)."""

    doc_id: str
    title: str
    page: int
    chunk_id: int
    text: str


class RetrievedChunk(ChunkRecord):
    """Chunk with cosine similarity score returned by Member 3 (src/retriever.py)."""

    score: float


@dataclass
class TurnRecord:
    """Single conversational turn stored in orchestrator/session history (L1-L3)."""

    role: str  # "user" or "assistant"
    content: str
    rewritten_query: Optional[str] = None


@dataclass
class RAGResponse:
    """Structured output returned by ConversationOrchestrator.handle_turn()."""

    answer: str
    citations: List[str] = field(default_factory=list)
    retrieved_chunks: List[RetrievedChunk] = field(default_factory=list)
    rewritten_query: str = ""
    abstained: bool = False
    used_llm: bool = False
    error: Optional[str] = None


@runtime_checkable
class RetrieverProtocol(Protocol):
    """Interface that Member 3's SemanticPaperRetriever must satisfy."""

    def search(self, query: str, top_k: int = 4) -> List[RetrievedChunk]:
        """Return top-k relevant chunks ordered by descending cosine similarity."""
        ...
