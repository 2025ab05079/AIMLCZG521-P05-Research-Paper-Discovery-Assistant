"""Regenerate the UC5 / NEG-1 / NEG-2 transcripts for Member 4 (2025AA05919).

Usage (from the repository root):
    python evidence/2025AA05919_generate_transcripts.py            # real index in data/index (MiniLM)
    python evidence/2025AA05919_generate_transcripts.py --offline  # synthetic test corpus + offline embedder

``--offline`` (same fixtures as tests/test_e2e_negative.py) is for machines that cannot download the sentence-transformer model; the transcript header
states which embedder was used so the evidence is never misrepresented.
"""

from __future__ import annotations

import argparse
import sys
import tempfile
from pathlib import Path
from typing import List

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))
sys.path.insert(0, str(ROOT_DIR / "tests"))

from src.orchestrator import ConversationOrchestrator  # noqa: E402
from src.rag_generator import GroundedRAGGenerator  # noqa: E402
from src.retriever import SemanticPaperRetriever  # noqa: E402
from src.schemas import RAGResponse  # noqa: E402
from test_e2e_negative import CORPUS_CHUNKS, hashed_bow_embedder  # noqa: E402

EVIDENCE_DIR = Path(__file__).resolve().parent
PREFIX = "2025AA05919"


def format_turn(query: object, response: RAGResponse) -> str:
    lines = [f"USER: {query!r}", f"ASSISTANT: {response.answer}", ""]
    lines.append(f"abstained={response.abstained}  error={response.error}  used_llm={response.used_llm}")
    lines.append(f"rewritten_query={response.rewritten_query!r}")
    lines.append(f"citations={response.citations}")
    lines.append(f"retrieved_chunks ({len(response.retrieved_chunks)}):")
    for chunk in response.retrieved_chunks:
        snippet = chunk["text"][:140].replace("\n", " ")
        lines.append(
            f"  - [{chunk['doc_id']}, Page {chunk['page']}, Chunk {chunk['chunk_id']}] "
            f"score={float(chunk['score']):.3f}  {snippet}..."
        )
    return "\n".join(lines) + "\n"


def write(name: str, header: str, body: str) -> None:
    path = EVIDENCE_DIR / f"{PREFIX}_{name}.txt"
    path.write_text(f"{header}\n{'=' * 78}\n{body}", encoding="utf-8")
    print(f"wrote {path.relative_to(ROOT_DIR)}")


def main(argv: List[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--offline", action="store_true", help="use the deterministic offline embedder")
    args = parser.parse_args(argv)

    tmp = tempfile.TemporaryDirectory()
    if args.offline:
        retriever = SemanticPaperRetriever(index_dir=tmp.name, model_name="offline-hashed-bow", embedder=hashed_bow_embedder)
        retriever.build_index(CORPUS_CHUNKS)
        mode = "offline hashed bag-of-words embedder over the small synthetic test corpus (NOT all-MiniLM-L6-v2, NOT the PDFs)"
    else:
        retriever = SemanticPaperRetriever()
        mode = "all-MiniLM-L6-v2 with the persisted FAISS index in data/index"

    def new_orchestrator(r=retriever) -> ConversationOrchestrator:
        return ConversationOrchestrator(retriever=r, rag_generator=GroundedRAGGenerator(api_key=""), top_k=4)

    header = f"Member 4 (2025AA05919) evidence | embedder: {mode} | answer mode: offline extractive"

    uc5 = new_orchestrator()
    uc5_body = ""
    for query in (
        "Which papers in the corpus evaluate retrieval for open-domain question answering?",
        "What exact match score did they achieve on Natural Questions?",
    ):
        uc5_body += format_turn(query, uc5.handle_turn(query)) + "\n"
    write("uc5_topic_discovery", f"UC5 corpus-wide topic discovery (multi-turn)\n{header}", uc5_body)

    neg1_query = "What does the corpus say about quantum error correction?"
    write("neg1_out_of_corpus", f"NEG-1 out-of-corpus refusal\n{header}", format_turn(neg1_query, new_orchestrator().handle_turn(neg1_query)))

    neg2_body = ""
    orchestrator = new_orchestrator()
    for query in ("", "   \t\n", None):
        neg2_body += "[empty / whitespace input]\n" + format_turn(query, orchestrator.handle_turn(query)) + "\n"
    with tempfile.TemporaryDirectory() as empty_dir:
        missing = SemanticPaperRetriever(index_dir=empty_dir, embedder=hashed_bow_embedder)
        neg2_body += "[missing FAISS index]\n" + format_turn("What is RAG?", new_orchestrator(missing).handle_turn("What is RAG?"))
    write("neg2_empty_and_missing_index", f"NEG-2 empty input and missing index\n{header}", neg2_body)
    tmp.cleanup()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
