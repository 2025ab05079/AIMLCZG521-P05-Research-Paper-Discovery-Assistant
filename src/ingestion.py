"""PDF ingestion and citation-preserving chunks (Member 2: 2025AB05039)."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pymupdf as fitz

from .chunker import chunk_text, normalize_text
from .schemas import ChunkRecord

DEFAULT_CORPUS = Path(__file__).resolve().parent.parent / "data" / "corpus"


def extract_and_chunk_corpus(
    corpus_dir: str | Path = DEFAULT_CORPUS,
    chunk_size: int = 500,
    overlap: int = 80,
) -> list[ChunkRecord]:
    """Extract searchable records from local PDFs in stable filename order.

    A manifest (if present) supplies the verified title and ID for each
    catalogued PDF. Other PDF titles fall back to PDF metadata, then filename.
    Each chunk has a one-based PDF page and page-local one-based chunk ID.
    Empty pages are skipped; unreadable PDFs raise a descriptive error.
    """
    if chunk_size <= 0 or not 0 <= overlap < chunk_size:
        raise ValueError("Require chunk_size > 0 and 0 <= overlap < chunk_size")
    directory = Path(corpus_dir)
    if not directory.is_dir():
        raise FileNotFoundError(f"Corpus directory not found: {directory}")
    paths = sorted(
        (p for p in directory.iterdir() if p.is_file() and p.suffix.lower() == ".pdf"),
        key=lambda p: (p.name.casefold(), p.name),
    )
    if not paths:
        raise ValueError(f"No PDF files found: {directory}")

    manifest_path = directory / "manifest.json"
    manifest = (
        {record["filename"]: record for record in json.loads(manifest_path.read_text(encoding="utf-8"))}
        if manifest_path.exists() else {}
    )

    # Preserve catalogued IDs even if another paper is added later.
    ids = {}
    for path in paths:
        supplied = manifest.get(path.name, {}).get("doc_id")
        if supplied or re.fullmatch(r"Paper\d+", path.stem):
            ids[path.name] = supplied or path.stem
    if len(set(ids.values())) != len(ids):
        raise ValueError("Duplicate document IDs in corpus")
    used = set(ids.values())
    next_id = 1
    records: list[ChunkRecord] = []
    for path in paths:
        if path.name not in ids:
            while f"Paper{next_id:02d}" in used:
                next_id += 1
            ids[path.name] = f"Paper{next_id:02d}"
            used.add(ids[path.name])
        doc_id = ids[path.name]
        try:
            with fitz.open(path) as document:
                if document.needs_pass:
                    raise ValueError("password-protected PDF")
                title = normalize_text(
                    manifest.get(path.name, {}).get("title")
                    or (document.metadata or {}).get("title")
                    or path.stem
                )
                before = len(records)
                for page in document:
                    # Use native PDF reading order; avoid mixing different pages.
                    text = page.get_text("text")
                    for chunk_id, text_chunk in enumerate(
                        chunk_text(text, chunk_size, overlap), start=1
                    ):
                        records.append({
                            "doc_id": doc_id,
                            "title": title,
                            "page": page.number + 1,
                            "chunk_id": chunk_id,
                            "text": text_chunk,
                        })
                if len(records) == before:
                    raise ValueError("no extractable text; OCR is outside Phase I")
        except Exception as exc:
            raise ValueError(f"Cannot ingest {path.name}: {exc}") from exc
    return records


if __name__ == "__main__":
    from collections import Counter

    chunks = extract_and_chunk_corpus()
    print(f"Documents: {len({c['doc_id'] for c in chunks})}")
    print(f"Chunks: {len(chunks)}")
    for doc_id, count in sorted(Counter(c["doc_id"] for c in chunks).items()):
        print(f"{doc_id}: {count} chunks")
