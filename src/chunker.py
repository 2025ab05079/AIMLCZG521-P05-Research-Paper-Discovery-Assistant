"""Page-local, word-boundary-aware overlapping character chunking."""

from __future__ import annotations

import re


def normalize_text(text: str) -> str:
    """Collapse layout whitespace without rewriting words or punctuation."""
    text = re.sub(r"[\x00-\x08\x0e-\x1f\x7f]", "", text)
    return re.sub(r"\s+", " ", text).strip()


def chunk_text(text: str, chunk_size: int = 500, overlap: int = 80) -> list[str]:
    """Split normalized text into <= chunk_size characters.

    Prefer sentence boundaries near the end of each window, otherwise use a
    word boundary. Snap the next start to a nearby word boundary so overlap is
    approximately the requested number of characters. Long tokens use a hard
    character limit. Input is one page; there is never a cross-page chunk.
    """
    if chunk_size <= 0 or not 0 <= overlap < chunk_size:
        raise ValueError("Require chunk_size > 0 and 0 <= overlap < chunk_size")
    text = normalize_text(text)
    chunks = []
    start = 0
    while start < len(text):
        limit = min(start + chunk_size, len(text))
        end = limit
        if limit < len(text):
            min_end = start + max(overlap + 1, int(chunk_size * 0.8))
            boundaries = [
                match.end() + start
                for match in re.finditer(r"[.!?](?= )", text[start:limit])
                if match.end() + start >= min_end
            ]
            if boundaries:
                end = boundaries[-1]
            else:
                space = text.rfind(" ", min_end, limit + 1)
                if space > start:
                    end = space
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end == len(text):
            break
        if overlap == 0:
            start = end
        else:
            target = max(start + 1, end - overlap)
            # Move towards the preceding word boundary without risking a loop.
            space = text.rfind(" ", max(start + 1, target - 20), target + 1)
            start = space + 1 if space >= 0 else target
        while start < len(text) and text[start].isspace():
            start += 1
    return chunks
