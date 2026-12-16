from __future__ import annotations

import math
import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol


@dataclass(frozen=True, slots=True)
class SourceDocument:
    source_id: str
    content: str

    def __post_init__(self) -> None:
        if not isinstance(self.source_id, str) or not self.source_id.strip():
            raise ValueError("source_id must be a non-empty string.")
        if not isinstance(self.content, str) or not self.content.strip():
            raise ValueError("content must be a non-empty string.")


@dataclass(frozen=True, slots=True)
class RetrievedSource:
    source_id: str
    excerpt: str
    score: float

    def __post_init__(self) -> None:
        if not isinstance(self.source_id, str) or not self.source_id.strip():
            raise ValueError("source_id must be a non-empty string.")
        if not isinstance(self.excerpt, str) or not self.excerpt.strip():
            raise ValueError("excerpt must be a non-empty string.")
        if (
            isinstance(self.score, bool)
            or not isinstance(self.score, (int, float))
            or not math.isfinite(self.score)
            or not 0 <= self.score <= 1
        ):
            raise ValueError("score must be a finite number between zero and one.")


class Retriever(Protocol):
    async def search(
        self,
        query: str,
        *,
        limit: int,
    ) -> Sequence[RetrievedSource]:
        """Return ranked, source-attributed excerpts for a query."""
        ...


class InMemoryRetriever:
    """Deterministic token-coverage baseline for small teaching corpora."""

    def __init__(self, documents: Sequence[SourceDocument]) -> None:
        if not isinstance(documents, Sequence) or isinstance(
            documents, (str, bytes)
        ):
            raise TypeError("documents must be a sequence of SourceDocument values.")
        if not all(isinstance(document, SourceDocument) for document in documents):
            raise TypeError("documents must contain only SourceDocument values.")
        source_ids = [document.source_id for document in documents]
        if len(set(source_ids)) != len(source_ids):
            raise ValueError("Source document IDs must be unique.")
        self._documents = tuple(documents)

    async def search(
        self,
        query: str,
        *,
        limit: int,
    ) -> tuple[RetrievedSource, ...]:
        if not isinstance(query, str) or not query.strip():
            raise ValueError("query must be a non-empty string.")
        if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
            raise ValueError("limit must be a positive integer.")

        query_terms = set(_terms(query))
        if not query_terms:
            return ()

        ranked: list[tuple[float, int, SourceDocument]] = []
        for index, document in enumerate(self._documents):
            document_terms = set(_terms(document.content))
            matched_terms = len(query_terms & document_terms)
            if matched_terms:
                ranked.append(
                    (matched_terms / len(query_terms), index, document)
                )
        ranked.sort(key=lambda result: (-result[0], result[1]))
        return tuple(
            RetrievedSource(document.source_id, document.content, score)
            for score, _, document in ranked[:limit]
        )


def _terms(text: str) -> tuple[str, ...]:
    return tuple(re.findall(r"\w+", text.casefold()))
