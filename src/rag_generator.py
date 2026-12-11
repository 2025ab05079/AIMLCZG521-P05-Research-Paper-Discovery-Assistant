"""Grounded RAG generator and citation verifier (L7-L8) (Owned by Rajat - 2025AB05079)."""

from __future__ import annotations

import json
import os
import re
import time
import urllib.error
import urllib.request
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

from src.prompts import build_grounded_rag_messages, format_citation_tag
from src.schemas import RetrievedChunk, get_env_float, get_env_str, load_project_env

CITATION_PATTERN = re.compile(r"\[([A-Za-z0-9_.-]+),\s*Page\s*(\d+),\s*Chunk\s*(\d+)\]")

INSUFFICIENT_EVIDENCE_MESSAGE = (
    "Insufficient evidence in the indexed corpus to answer this question reliably "
    "(no retrieved passages met the similarity threshold)."
)

_STOPWORDS: Set[str] = {
    "a", "an", "and", "are", "as", "at", "be", "by", "did", "do", "does",
    "for", "from", "how", "in", "is", "it", "its", "of", "on", "or", "that",
    "the", "their", "them", "these", "they", "this", "those", "to", "was",
    "were", "what", "which", "who", "why", "with",
}

_QUOTE_KEYWORDS = ("quote", "exact passage", "exact paragraph", "verbatim")

LLMCallable = Callable[[List[Dict[str, str]]], str]


class GroundedRAGGenerator:
    """Synthesizes citation-verified answers with similarity-threshold abstention."""

    def __init__(
        self,
        similarity_threshold: Optional[float] = None,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        model: Optional[str] = None,
        provider: Optional[str] = None,
        llm_callable: Optional[LLMCallable] = None,
        timeout_seconds: float = 20.0,
        max_retries: int = 1,
    ) -> None:
        load_project_env()
        self.similarity_threshold = float(
            similarity_threshold
            if similarity_threshold is not None
            else get_env_float("SIMILARITY_THRESHOLD", 0.25)
        )
        self.api_key = (api_key if api_key is not None else os.getenv("LLM_API_KEY", "")).strip()
        self.base_url = (
            base_url if base_url is not None else get_env_str("LLM_BASE_URL", "https://api.openai.com/v1")
        ).strip()
        self.model = (model if model is not None else get_env_str("LLM_MODEL", "gpt-4o-mini")).strip()
        self.provider = (provider if provider is not None else get_env_str("LLM_PROVIDER", "auto")).lower()
        self.llm_callable = llm_callable
        self.timeout_seconds = timeout_seconds
        self.max_retries = max(0, int(max_retries))

    @property
    def resolved_provider(self) -> str:
        """Determine whether to use native Gemini REST or OpenAI-compatible chat API."""
        if self.provider in {"gemini", "openai"}:
            return self.provider
        if (
            "generativelanguage.googleapis.com" in self.base_url.lower()
            or self.model.lower().startswith("gemini")
        ):
            return "gemini"
        return "openai"

    @property
    def llm_enabled(self) -> bool:
        """Return True when an injected LLM callable or API key is configured."""
        return self.llm_callable is not None or bool(self.api_key)

    def filter_relevant_chunks(self, chunks: Sequence[RetrievedChunk]) -> List[RetrievedChunk]:
        """Keep only chunks meeting the similarity threshold, sorted descending by score."""
        relevant = [
            chunk
            for chunk in chunks
            if float(chunk.get("score", 0.0)) >= self.similarity_threshold
            and str(chunk.get("text", "")).strip()
        ]
        return sorted(relevant, key=lambda item: float(item.get("score", 0.0)), reverse=True)

    @staticmethod
    def _allowed_key_map(chunks: Sequence[RetrievedChunk]) -> Dict[Tuple[str, int, int], str]:
        mapping: Dict[Tuple[str, int, int], str] = {}
        for chunk in chunks:
            key = (str(chunk["doc_id"]), int(chunk["page"]), int(chunk["chunk_id"]))
            mapping[key] = format_citation_tag(*key)
        return mapping

    def validate_citations(
        self,
        answer_text: str,
        allowed_chunks: Sequence[RetrievedChunk],
    ) -> Tuple[str, List[str], List[str]]:
        """Verify inline [DocID, Page X, Chunk Y] citations against retrieved chunks.

        Any citation tag not present in allowed_chunks is stripped so ungrounded
        references cannot pass through to the final response.
        """
        allowed_map = self._allowed_key_map(allowed_chunks)
        valid_citations: List[str] = []
        invalid_citations: List[str] = []

        def _replace(match: re.Match[str]) -> str:
            key = (match.group(1), int(match.group(2)), int(match.group(3)))
            if key in allowed_map:
                canonical = allowed_map[key]
                if canonical not in valid_citations:
                    valid_citations.append(canonical)
                return canonical
            invalid_citations.append(match.group(0))
            return ""

        cleaned = CITATION_PATTERN.sub(_replace, answer_text)
        cleaned = re.sub(r"[ \t]{2,}", " ", cleaned).strip()
        return cleaned, valid_citations, invalid_citations

    def _post_json(self, url: str, payload: Dict[str, Any], headers: Dict[str, str]) -> Dict[str, Any]:
        """POST JSON payload and return parsed JSON response (retries once on 429/503/timeout)."""
        encoded = json.dumps(payload).encode("utf-8")
        last_exc: Optional[Exception] = None
        for attempt in range(self.max_retries + 1):
            req = urllib.request.Request(
                url,
                data=encoded,
                headers={"Content-Type": "application/json", **headers},
                method="POST",
            )
            try:
                with urllib.request.urlopen(req, timeout=self.timeout_seconds) as resp:
                    return dict(json.loads(resp.read().decode("utf-8")))
            except urllib.error.HTTPError as exc:
                last_exc = exc
                if exc.code in {429, 503} and attempt < self.max_retries:
                    time.sleep(1.0)
                    continue
                raise RuntimeError(f"LLM HTTP request failed: {exc}") from exc
            except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
                last_exc = exc
                if attempt < self.max_retries and not isinstance(exc, json.JSONDecodeError):
                    time.sleep(1.0)
                    continue
                raise RuntimeError(f"LLM HTTP request failed: {exc}") from exc
        raise RuntimeError(f"LLM HTTP request failed: {last_exc}")

    def _call_gemini(self, messages: List[Dict[str, str]]) -> str:
        """Invoke Google Gemini generateContent REST API using X-goog-api-key."""
        system_parts = [m["content"] for m in messages if m.get("role") == "system" and m.get("content")]
        contents = [
            {
                "role": "model" if m.get("role") == "assistant" else "user",
                "parts": [{"text": m["content"]}],
            }
            for m in messages
            if m.get("role") != "system"
        ]

        base = self.base_url.rstrip("/")
        if "generativelanguage.googleapis.com" not in base.lower():
            base = "https://generativelanguage.googleapis.com/v1beta"
        url = base if base.endswith(":generateContent") else f"{base}/models/{self.model}:generateContent"

        payload: Dict[str, Any] = {
            "contents": contents,
            "generationConfig": {"temperature": 0.0},
        }
        if system_parts:
            payload["systemInstruction"] = {"parts": [{"text": "\n\n".join(system_parts)}]}

        data = self._post_json(url, payload, headers={"X-goog-api-key": self.api_key})
        try:
            parts = data["candidates"][0]["content"]["parts"]
            return "".join(str(part.get("text", "")) for part in parts).strip()
        except (KeyError, IndexError, TypeError) as exc:
            raise RuntimeError(f"Unexpected Gemini response format: {exc}") from exc

    def _call_openai_compatible(self, messages: List[Dict[str, str]]) -> str:
        """Invoke OpenAI SDK or fallback to OpenAI-compatible HTTP chat completions."""
        try:
            from openai import OpenAI  # type: ignore

            client = OpenAI(api_key=self.api_key, base_url=self.base_url, timeout=self.timeout_seconds)
            completion = client.chat.completions.create(
                model=self.model,
                messages=messages,  # type: ignore[arg-type]
                temperature=0.0,
            )
            return (completion.choices[0].message.content or "").strip()
        except ImportError:
            url = f"{self.base_url.rstrip('/')}/chat/completions"
            data = self._post_json(
                url,
                {"model": self.model, "messages": messages, "temperature": 0.0},
                headers={"Authorization": f"Bearer {self.api_key}"},
            )
            try:
                return str(data["choices"][0]["message"]["content"]).strip()
            except (KeyError, IndexError, TypeError) as exc:
                raise RuntimeError(f"Unexpected OpenAI-compatible response format: {exc}") from exc

    def call_llm(self, messages: List[Dict[str, str]]) -> str:
        """Invoke an injected LLM callable, Gemini REST API, or OpenAI-compatible API."""
        if self.llm_callable is not None:
            return self.llm_callable(messages).strip()

        if not self.api_key:
            raise RuntimeError("No LLM API key configured.")

        if self.resolved_provider == "gemini":
            return self._call_gemini(messages)
        return self._call_openai_compatible(messages)

    @staticmethod
    def _tokenize(text: str) -> Set[str]:
        tokens = re.findall(r"[a-z0-9]+", text.lower())
        return {tok for tok in tokens if tok not in _STOPWORDS and len(tok) > 1}

    @staticmethod
    def _is_quote_request(query: str) -> bool:
        lowered = query.lower()
        return any(kw in lowered for kw in _QUOTE_KEYWORDS)

    def _generate_offline_extractive(
        self,
        query: str,
        relevant_chunks: Sequence[RetrievedChunk],
    ) -> Tuple[str, List[str]]:
        """Deterministic, zero-dependency extractive synthesis with exact citations."""
        if self._is_quote_request(query):
            top = relevant_chunks[0]
            tag = format_citation_tag(top["doc_id"], top["page"], top["chunk_id"])
            title = top.get("title", top["doc_id"])
            answer = (
                f'Verbatim passage from "{title}" {tag}:\n'
                f'> "{top["text"].strip()}"'
            )
            return answer, [tag]

        query_terms = self._tokenize(query)
        scored_lines: List[Tuple[float, str, str, str]] = []
        seen_docs: Set[str] = set()

        for chunk in relevant_chunks:
            tag = format_citation_tag(chunk["doc_id"], chunk["page"], chunk["chunk_id"])
            doc_id = str(chunk["doc_id"])
            base_score = float(chunk.get("score", 0.0))
            sentences = re.split(r"(?<=[.!?])\s+", chunk["text"].strip())
            best_sentence = chunk["text"].strip()
            best_sent_score = -1.0

            for sentence in sentences:
                sent_clean = sentence.strip()
                if not sent_clean:
                    continue
                overlap = len(query_terms & self._tokenize(sent_clean))
                sent_score = overlap * 2.0 + base_score
                if sent_score > best_sent_score:
                    best_sent_score = sent_score
                    best_sentence = sent_clean

            # Slight boost for distinct papers so cross-paper synthesis includes multiple sources
            diversity_bonus = 0.25 if doc_id not in seen_docs else 0.0
            seen_docs.add(doc_id)
            scored_lines.append((best_sent_score + diversity_bonus, doc_id, best_sentence, tag))

        scored_lines.sort(key=lambda item: item[0], reverse=True)
        selected = scored_lines[: min(3, len(scored_lines))]

        bullet_lines = [f"- {sentence} {tag}" for _, _, sentence, tag in selected]
        citations: List[str] = []
        for _, _, _, tag in selected:
            if tag not in citations:
                citations.append(tag)

        answer = "Based on the indexed research papers:\n" + "\n".join(bullet_lines)
        return answer, citations

    def generate(
        self,
        query: str,
        retrieved_chunks: Sequence[RetrievedChunk],
    ) -> Tuple[str, List[str], bool, bool]:
        """Generate a grounded answer with verified citations or abstain cleanly.

        Returns:
            (answer, valid_citations, abstained, used_llm)
        """
        relevant = self.filter_relevant_chunks(retrieved_chunks)
        if not relevant:
            return INSUFFICIENT_EVIDENCE_MESSAGE, [], True, False

        if self.llm_enabled:
            messages = build_grounded_rag_messages(query, relevant)
            try:
                raw_answer = self.call_llm(messages)
                lowered = raw_answer.lower()
                if "insufficient evidence" in lowered and not CITATION_PATTERN.search(raw_answer):
                    return raw_answer, [], True, True

                cleaned, valid_citations, _ = self.validate_citations(raw_answer, relevant)
                if valid_citations and cleaned:
                    return cleaned, valid_citations, False, True
            except Exception:
                # Fall back deterministically if API fails or emits invalid citations
                pass

        offline_answer, offline_citations = self._generate_offline_extractive(query, relevant)
        return offline_answer, offline_citations, False, False
