"""Prompt templates and context formatters for L1-L3 and L7-L8 (Owned by Rajat - 2025AB05079)."""

from __future__ import annotations

from typing import Dict, List, Sequence

from src.schemas import RetrievedChunk, TurnRecord

QUERY_REWRITE_SYSTEM_PROMPT = (
    "You rewrite conversational follow-up questions into standalone search queries "
    "for an academic paper discovery assistant.\n"
    "Rules:\n"
    "1. Resolve pronouns and implicit references (e.g., 'they', 'their', 'that method', "
    "'those baselines', 'that paper') using only the prior conversation turns.\n"
    "2. Preserve paper IDs, model names, datasets, and metrics mentioned earlier.\n"
    "3. Output ONLY the rewritten standalone query as a single line without commentary."
)

GROUNDED_RAG_SYSTEM_PROMPT = (
    "You are a citation-grounded research paper discovery assistant.\n"
    "Rules:\n"
    "1. Answer ONLY using facts explicitly present in the provided Context Chunks.\n"
    "2. Every factual claim MUST carry an inline citation in the exact format "
    "[DocID, Page X, Chunk Y], matching the chunk header.\n"
    "3. Do NOT fabricate numbers, citations, paper titles, or claims.\n"
    "4. If the provided context does not contain enough evidence to answer, respond "
    "explicitly that there is insufficient evidence in the indexed papers."
)


def format_citation_tag(doc_id: str, page: int, chunk_id: int) -> str:
    """Format a canonical inline citation tag."""
    return f"[{doc_id}, Page {int(page)}, Chunk {int(chunk_id)}]"


def format_context_block(chunks: Sequence[RetrievedChunk]) -> str:
    """Format retrieved chunks with explicit metadata headers for grounded prompting."""
    sections: List[str] = []
    for chunk in chunks:
        tag = format_citation_tag(chunk["doc_id"], chunk["page"], chunk["chunk_id"])
        sections.append(
            f"{tag} Title: {chunk.get('title', 'Unknown')} (score={chunk.get('score', 0.0):.3f})\n"
            f"{chunk['text'].strip()}"
        )
    return "\n\n---\n\n".join(sections)


def build_query_rewrite_messages(
    history: Sequence[TurnRecord],
    user_query: str,
    max_turns: int = 4,
) -> List[Dict[str, str]]:
    """Build chat messages to rewrite a follow-up query into a standalone search query."""
    recent = history[-max_turns:]
    history_lines = [f"{turn.role.upper()}: {turn.content}" for turn in recent]
    history_block = "\n".join(history_lines) if history_lines else "(none)"
    return [
        {"role": "system", "content": QUERY_REWRITE_SYSTEM_PROMPT},
        {
            "role": "user",
            "content": (
                f"Conversation History:\n{history_block}\n\n"
                f"Follow-up Question: {user_query}\n\n"
                "Standalone Search Query:"
            ),
        },
    ]


def build_grounded_rag_messages(
    query: str,
    chunks: Sequence[RetrievedChunk],
) -> List[Dict[str, str]]:
    """Build chat messages enforcing strict citation-grounded synthesis."""
    context_block = format_context_block(chunks)
    return [
        {"role": "system", "content": GROUNDED_RAG_SYSTEM_PROMPT},
        {
            "role": "user",
            "content": (
                f"Context Chunks:\n{context_block}\n\n"
                f"Research Question: {query}\n\n"
                "Grounded Answer (include [DocID, Page X, Chunk Y] for every claim):"
            ),
        },
    ]
