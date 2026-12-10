"""Dense embeddings & FAISS semantic retrieval (L6).

Owned by Lakshay Chaudhary (2025AB05067) — Member 3.

Responsibilities
----------------
* Embed metadata-preserving chunks (``ChunkRecord`` from ``src/ingestion.py``)
  with a sentence-transformer model (default ``all-MiniLM-L6-v2``, 384-dim).
* L2-normalise embeddings and store them in a FAISS ``IndexFlatIP`` so the
  inner product equals cosine similarity.
* Persist the index (``faiss.index``) together with chunk metadata
  (``metadata.json``) and a build manifest (``manifest.json``) under
  ``INDEX_DIR`` (default ``data/index``).
* Serve ``search(query, top_k)`` returning ``RetrievedChunk`` dicts ordered by
  descending cosine similarity, satisfying ``RetrieverProtocol``
  (``src/schemas.py``) consumed by ``ConversationOrchestrator``.

Similarity-threshold abstention is intentionally NOT applied here: the retriever
returns the raw top-k with scores and ``GroundedRAGGenerator`` (Member 1)
filters them, so the threshold lives in one place.

CLI usage
---------
    # Build the index from Member 2's ingestion pipeline (data/corpus/*.pdf)
    python -m src.retriever build

    # ...or from a pre-chunked JSON list of ChunkRecord dicts
    python -m src.retriever build --chunks data/chunks.json

    # Query an existing index
    python -m src.retriever search "Which papers use dense passage retrieval?" --top-k 4
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence

import numpy as np

from src.schemas import ChunkRecord, RetrievedChunk, get_env_int, get_env_str, load_project_env

DEFAULT_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
INDEX_FILENAME = "faiss.index"
METADATA_FILENAME = "metadata.json"
MANIFEST_FILENAME = "manifest.json"

REQUIRED_CHUNK_FIELDS = ("doc_id", "title", "page", "chunk_id", "text")

# An embedder maps a list of strings to a (n, dim) float array.
EmbedFn = Callable[[List[str]], np.ndarray]


def _import_faiss():
    try:
        import faiss  # type: ignore
    except ImportError as exc:  # pragma: no cover - environment specific
        raise ImportError(
            "faiss-cpu is required for semantic retrieval. Install with `pip install faiss-cpu`."
        ) from exc
    return faiss


def l2_normalize(vectors: np.ndarray) -> np.ndarray:
    """Return a float32 copy of ``vectors`` with each row scaled to unit L2 norm.

    Zero vectors are left as zeros (their cosine similarity with anything is 0)
    instead of producing NaNs.
    """
    arr = np.asarray(vectors, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms[norms == 0.0] = 1.0
    return (arr / norms).astype(np.float32)


def validate_chunks(chunks: Sequence[Dict[str, Any]]) -> List[ChunkRecord]:
    """Check that every chunk matches the ``ChunkRecord`` contract from Member 2.

    Raises ``ValueError`` with the offending position so ingestion bugs surface
    early instead of producing an index with broken citation metadata.
    """
    validated: List[ChunkRecord] = []
    seen_keys = set()
    for position, chunk in enumerate(chunks):
        missing = [name for name in REQUIRED_CHUNK_FIELDS if name not in chunk]
        if missing:
            raise ValueError(f"Chunk #{position} is missing required field(s): {', '.join(missing)}")
        text = str(chunk["text"]).strip()
        if not text:
            raise ValueError(f"Chunk #{position} ({chunk['doc_id']}) has empty text")
        record: ChunkRecord = {
            "doc_id": str(chunk["doc_id"]),
            "title": str(chunk["title"]),
            "page": int(chunk["page"]),
            "chunk_id": int(chunk["chunk_id"]),
            "text": text,
        }
        key = (record["doc_id"], record["page"], record["chunk_id"])
        if key in seen_keys:
            raise ValueError(
                f"Duplicate citation key [{key[0]}, Page {key[1]}, Chunk {key[2]}] at chunk #{position}; "
                "citation tags must be unique for verification."
            )
        seen_keys.add(key)
        validated.append(record)
    return validated


class SentenceTransformerEmbedder:
    """Lazy wrapper around ``sentence_transformers.SentenceTransformer``.

    The model is only loaded on first use so importing this module (and running
    unit tests with a fake embedder) never downloads model weights.
    """

    def __init__(self, model_name: str = DEFAULT_MODEL_NAME, batch_size: int = 32) -> None:
        self.model_name = model_name
        self.batch_size = batch_size
        self._model = None

    def _load(self):
        if self._model is None:
            try:
                from sentence_transformers import SentenceTransformer  # type: ignore
            except ImportError as exc:  # pragma: no cover - environment specific
                raise ImportError(
                    "sentence-transformers is required for real embeddings. "
                    "Install with `pip install sentence-transformers`."
                ) from exc
            self._model = SentenceTransformer(self.model_name)
        return self._model

    def __call__(self, texts: List[str]) -> np.ndarray:
        model = self._load()
        vectors = model.encode(
            texts,
            batch_size=self.batch_size,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return np.asarray(vectors, dtype=np.float32)


class SemanticPaperRetriever:
    """FAISS-backed dense retriever implementing ``RetrieverProtocol``.

    Parameters
    ----------
    index_dir:
        Folder holding ``faiss.index``, ``metadata.json`` and ``manifest.json``.
        Defaults to the ``INDEX_DIR`` env var, else ``data/index``.
    model_name:
        Sentence-transformer model used when ``embedder`` is not supplied.
    embedder:
        Optional callable ``List[str] -> np.ndarray``. Injected in unit tests so
        they run offline and deterministically.
    """

    def __init__(
        self,
        index_dir: Optional[str | os.PathLike[str]] = None,
        model_name: Optional[str] = None,
        embedder: Optional[EmbedFn] = None,
    ) -> None:
        load_project_env()
        self.index_dir = Path(index_dir or get_env_str("INDEX_DIR", "data/index"))
        self.model_name = model_name or get_env_str("EMBEDDING_MODEL", DEFAULT_MODEL_NAME)
        self._embedder: EmbedFn = embedder or SentenceTransformerEmbedder(self.model_name)
        self._index = None
        self._metadata: List[ChunkRecord] = []
        self.dimension: Optional[int] = None

    # ------------------------------------------------------------------ state
    @property
    def is_ready(self) -> bool:
        return self._index is not None and self._index.ntotal > 0

    @property
    def size(self) -> int:
        return 0 if self._index is None else int(self._index.ntotal)

    def _embed(self, texts: List[str]) -> np.ndarray:
        vectors = l2_normalize(self._embedder(texts))
        if vectors.shape[0] != len(texts):
            raise ValueError(
                f"Embedder returned {vectors.shape[0]} vectors for {len(texts)} texts"
            )
        return vectors

    # ------------------------------------------------------------ build/save
    def build_index(self, chunks: Sequence[Dict[str, Any]]) -> int:
        """Embed ``chunks`` and (re)build an in-memory ``IndexFlatIP``.

        Returns the number of indexed chunks. Call :meth:`save` to persist.
        """
        if not chunks:
            raise ValueError("Cannot build an index from an empty chunk list")
        faiss = _import_faiss()
        records = validate_chunks(chunks)
        vectors = self._embed([record["text"] for record in records])

        self.dimension = int(vectors.shape[1])
        index = faiss.IndexFlatIP(self.dimension)
        index.add(vectors)

        self._index = index
        self._metadata = records
        return self.size

    def save(self, index_dir: Optional[str | os.PathLike[str]] = None) -> Path:
        """Persist the FAISS index, chunk metadata and a build manifest."""
        if self._index is None:
            raise RuntimeError("No index to save; call build_index() first")
        faiss = _import_faiss()
        target = Path(index_dir) if index_dir is not None else self.index_dir
        target.mkdir(parents=True, exist_ok=True)

        faiss.write_index(self._index, str(target / INDEX_FILENAME))
        with open(target / METADATA_FILENAME, "w", encoding="utf-8") as handle:
            json.dump(self._metadata, handle, ensure_ascii=False, indent=2)
        manifest = {
            "model_name": self.model_name,
            "dimension": self.dimension,
            "num_chunks": self.size,
            "num_documents": len({record["doc_id"] for record in self._metadata}),
            "index_type": "IndexFlatIP (L2-normalised => cosine similarity)",
            "built_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        }
        with open(target / MANIFEST_FILENAME, "w", encoding="utf-8") as handle:
            json.dump(manifest, handle, indent=2)
        self.index_dir = target
        return target

    def load(self, index_dir: Optional[str | os.PathLike[str]] = None) -> "SemanticPaperRetriever":
        """Load a persisted index.

        Raises ``FileNotFoundError`` when the index files are missing, which
        ``ConversationOrchestrator`` turns into the ``INDEX_NOT_FOUND`` message.
        """
        faiss = _import_faiss()
        source = Path(index_dir) if index_dir is not None else self.index_dir
        index_path = source / INDEX_FILENAME
        metadata_path = source / METADATA_FILENAME
        for path in (index_path, metadata_path):
            if not path.is_file():
                raise FileNotFoundError(f"{path} missing")

        index = faiss.read_index(str(index_path))
        with open(metadata_path, "r", encoding="utf-8") as handle:
            metadata = json.load(handle)
        if index.ntotal != len(metadata):
            raise ValueError(
                f"Index/metadata mismatch in {source}: {index.ntotal} vectors vs {len(metadata)} metadata rows. "
                "Rebuild the index."
            )

        manifest_path = source / MANIFEST_FILENAME
        if manifest_path.is_file():
            with open(manifest_path, "r", encoding="utf-8") as handle:
                manifest = json.load(handle)
            built_with = manifest.get("model_name")
            if built_with and built_with != self.model_name:
                raise ValueError(
                    f"Index in {source} was built with '{built_with}' but the retriever is configured for "
                    f"'{self.model_name}'. Rebuild the index or set EMBEDDING_MODEL={built_with}."
                )

        self._index = index
        self._metadata = validate_chunks(metadata)
        self.dimension = int(index.d)
        self.index_dir = source
        return self

    @classmethod
    def from_index_dir(
        cls,
        index_dir: Optional[str | os.PathLike[str]] = None,
        model_name: Optional[str] = None,
        embedder: Optional[EmbedFn] = None,
    ) -> "SemanticPaperRetriever":
        """Convenience constructor: create a retriever and load the saved index."""
        retriever = cls(index_dir=index_dir, model_name=model_name, embedder=embedder)
        return retriever.load()

    # ---------------------------------------------------------------- search
    def search(self, query: str, top_k: int = 4) -> List[RetrievedChunk]:
        """Return up to ``top_k`` chunks ordered by descending cosine similarity.

        If no index is loaded yet, tries to load it from ``index_dir`` and raises
        ``FileNotFoundError`` when it does not exist.
        """
        if not isinstance(query, str) or not query.strip():
            return []
        if top_k <= 0:
            return []
        if self._index is None:
            self.load()

        k = min(int(top_k), self.size)
        if k == 0:
            return []

        query_vector = self._embed([query.strip()])
        if query_vector.shape[1] != self.dimension:
            raise ValueError(
                f"Query embedding dimension {query_vector.shape[1]} does not match index dimension {self.dimension}"
            )
        scores, ids = self._index.search(query_vector, k)

        results: List[RetrievedChunk] = []
        for score, idx in zip(scores[0], ids[0]):
            if idx < 0:  # FAISS pads with -1 when fewer than k results exist
                continue
            record = self._metadata[int(idx)]
            results.append(
                {
                    "doc_id": record["doc_id"],
                    "title": record["title"],
                    "page": record["page"],
                    "chunk_id": record["chunk_id"],
                    "text": record["text"],
                    "score": round(float(score), 4),
                }
            )
        return results

    def search_many(self, queries: Iterable[str], top_k: int = 4) -> Dict[str, List[RetrievedChunk]]:
        """Run :meth:`search` for several queries (used for evidence logging)."""
        return {query: self.search(query, top_k=top_k) for query in queries}


# ---------------------------------------------------------------------- CLI
def _load_chunks(chunks_path: Optional[str], corpus_dir: str) -> List[Dict[str, Any]]:
    if chunks_path:
        with open(chunks_path, "r", encoding="utf-8") as handle:
            return json.load(handle)
    try:
        from src.ingestion import extract_and_chunk_corpus  # Member 2's module
    except ImportError as exc:
        raise SystemExit(
            "src/ingestion.py (Member 2) is not available yet. Pass --chunks <file.json> instead."
        ) from exc
    return list(extract_and_chunk_corpus(corpus_dir))


def main(argv: Optional[List[str]] = None) -> int:
    load_project_env()
    parser = argparse.ArgumentParser(description="P05 FAISS semantic retriever (L6)")
    sub = parser.add_subparsers(dest="command", required=True)

    build_p = sub.add_parser("build", help="Embed chunks and persist the FAISS index")
    build_p.add_argument("--chunks", help="JSON file with a list of ChunkRecord dicts")
    build_p.add_argument("--corpus-dir", default=get_env_str("CORPUS_DIR", "data/corpus"))
    build_p.add_argument("--index-dir", default=get_env_str("INDEX_DIR", "data/index"))
    build_p.add_argument("--model", default=None)

    search_p = sub.add_parser("search", help="Query a persisted index")
    search_p.add_argument("query")
    search_p.add_argument("--top-k", type=int, default=get_env_int("TOP_K", 4))
    search_p.add_argument("--index-dir", default=get_env_str("INDEX_DIR", "data/index"))
    search_p.add_argument("--model", default=None)

    args = parser.parse_args(argv)
    retriever = SemanticPaperRetriever(index_dir=args.index_dir, model_name=args.model)

    if args.command == "build":
        chunks = _load_chunks(args.chunks, args.corpus_dir)
        started = time.perf_counter()
        count = retriever.build_index(chunks)
        path = retriever.save()
        elapsed = time.perf_counter() - started
        print(f"Indexed {count} chunks (dim={retriever.dimension}) into {path} in {elapsed:.2f}s")
        return 0

    started = time.perf_counter()
    try:
        results = retriever.search(args.query, top_k=args.top_k)
    except FileNotFoundError as exc:
        print(f"Index not found: {exc}. Run `python -m src.retriever build` first.", file=sys.stderr)
        return 1
    elapsed_ms = (time.perf_counter() - started) * 1000
    print(f"Query: {args.query!r}  (top_k={args.top_k}, {elapsed_ms:.1f} ms)")
    for rank, item in enumerate(results, start=1):
        snippet = item["text"][:160].replace("\n", " ")
        print(
            f"{rank}. score={item['score']:.4f} [{item['doc_id']}, Page {item['page']}, Chunk {item['chunk_id']}] "
            f"{item['title']}\n   {snippet}..."
        )
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
