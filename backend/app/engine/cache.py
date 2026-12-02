from __future__ import annotations

import math
import re
import time
from collections import Counter
from dataclasses import dataclass
from typing import Optional


TOKEN_RE = re.compile(r"[a-z0-9_]+")


def _tokenize(text: str) -> list[str]:
    return TOKEN_RE.findall(text.lower())


def _cosine_similarity(a: str, b: str) -> float:
    ta = Counter(_tokenize(a))
    tb = Counter(_tokenize(b))
    if not ta or not tb:
        return 0.0
    common = set(ta.keys()) & set(tb.keys())
    dot = sum(ta[t] * tb[t] for t in common)
    norm_a = math.sqrt(sum(v * v for v in ta.values()))
    norm_b = math.sqrt(sum(v * v for v in tb.values()))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


@dataclass
class CacheEntry:
    query: str
    modality: str
    answer: str
    confidence: float
    citations: list[dict]
    tool_outputs: list[dict]
    created_at: float
    hits: int = 0


class SemanticCache:
    """In-memory semantic similarity cache for early-exit inference."""

    def __init__(self, similarity_threshold: float = 0.88, ttl_seconds: float = 1800.0):
        self.similarity_threshold = similarity_threshold
        self.ttl_seconds = ttl_seconds
        self._entries: list[CacheEntry] = []

    def lookup(self, query: str, modality: str = "text") -> tuple[Optional[CacheEntry], float]:
        now = time.time()
        self._entries = [e for e in self._entries if (now - e.created_at) < self.ttl_seconds]
        best_entry: Optional[CacheEntry] = None
        best_score = 0.0

        norm_q = " ".join(_tokenize(query))
        for entry in self._entries:
            if entry.modality != modality:
                continue
            if norm_q == " ".join(_tokenize(entry.query)):
                entry.hits += 1
                return entry, 1.0
            score = _cosine_similarity(query, entry.query)
            if score > best_score:
                best_score = score
                best_entry = entry

        if best_entry is not None and best_score >= self.similarity_threshold:
            best_entry.hits += 1
            return best_entry, round(best_score, 4)
        return None, round(best_score, 4)

    def store(
        self,
        query: str,
        modality: str,
        answer: str,
        confidence: float,
        citations: list[dict],
        tool_outputs: list[dict],
    ) -> None:
        if confidence < 0.78:
            return
        # Update if near-identical already exists
        norm_q = " ".join(_tokenize(query))
        for idx, entry in enumerate(self._entries):
            if entry.modality == modality and " ".join(_tokenize(entry.query)) == norm_q:
                self._entries[idx] = CacheEntry(
                    query=query,
                    modality=modality,
                    answer=answer,
                    confidence=confidence,
                    citations=citations,
                    tool_outputs=tool_outputs,
                    created_at=time.time(),
                    hits=entry.hits,
                )
                return
        self._entries.append(
            CacheEntry(
                query=query,
                modality=modality,
                answer=answer,
                confidence=confidence,
                citations=citations,
                tool_outputs=tool_outputs,
                created_at=time.time(),
            )
        )
        if len(self._entries) > 250:
            self._entries.pop(0)

    def stats(self) -> dict[str, int | float]:
        return {
            "entries": len(self._entries),
            "total_hits": sum(e.hits for e in self._entries),
            "similarity_threshold": self.similarity_threshold,
        }

    def clear(self) -> None:
        self._entries.clear()
