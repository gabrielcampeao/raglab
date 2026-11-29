"""Vector store interface and the exact in memory implementation."""

from __future__ import annotations

import json
import math
from abc import ABC, abstractmethod
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict
from pathlib import Path

from raglab.models import Chunk, SearchResult
from raglab.vectormath import Vector, cosine_similarity


def _matches_metadata(chunk: Chunk, filters: Mapping[str, str] | None) -> bool:
    if not filters:
        return True
    return all(chunk.metadata.get(key) == value for key, value in filters.items())


def _validated_vectors(
    vectors: Iterable[Sequence[float]], expected: int | None
) -> list[list[float]]:
    converted = [[float(value) for value in vector] for vector in vectors]
    if not converted:
        return converted
    width = expected if expected is not None else len(converted[0])
    if width == 0:
        raise ValueError("Vectors must have at least one dimension")
    for vector in converted:
        if len(vector) != width:
            raise ValueError(f"All vectors must have {width} dimensions")
        if not all(math.isfinite(value) for value in vector):
            raise ValueError("Vectors must contain only finite numbers")
    return converted


def _validated_query(query_vector: Sequence[float], expected: int | None) -> list[float]:
    if expected is not None and len(query_vector) != expected:
        raise ValueError(f"Query has {len(query_vector)} dimensions but the store holds {expected}")
    query = [float(value) for value in query_vector]
    if not all(math.isfinite(value) for value in query):
        raise ValueError("Query vector must contain only finite numbers")
    return query


class VectorStore(ABC):
    """Base class for vector indexes searched by cosine similarity."""

    @abstractmethod
    def __len__(self) -> int:
        raise NotImplementedError

    @property
    @abstractmethod
    def dimensions(self) -> int | None:
        """Vector width held by the store, or ``None`` while it is empty."""
        raise NotImplementedError

    @abstractmethod
    def add(self, chunks: Iterable[Chunk], vectors: Iterable[Sequence[float]]) -> None:
        """Add chunks with one vector each.

        Raises:
            ValueError: On a length mismatch, inconsistent widths or non finite values.
        """
        raise NotImplementedError

    @abstractmethod
    def clear(self) -> None:
        """Remove every chunk and vector."""
        raise NotImplementedError

    def remove(self, chunk_ids: Iterable[str]) -> None:
        """Delete the given chunk ids. Unknown ids are ignored.

        Optional. Stores that cannot delete single entries keep this default, which
        raises ``NotImplementedError``, and :class:`DenseRetriever` rebuilds them instead.
        """
        raise NotImplementedError

    @abstractmethod
    def search(
        self,
        query_vector: Sequence[float],
        k: int = 3,
        *,
        filters: Mapping[str, str] | None = None,
    ) -> list[SearchResult]:
        """Return the ``k`` chunks closest to ``query_vector``.

        Args:
            query_vector: Query embedding with the store's width.
            k: Number of results, must be positive.
            filters: Exact match metadata filters applied before truncation to ``k``.
        """
        raise NotImplementedError


class InMemoryVectorStore(VectorStore):
    """Exact brute force cosine search. Best for small corpora and tests."""

    def __init__(self) -> None:
        self._chunks: list[Chunk] = []
        self._vectors: list[Vector] = []

    def __len__(self) -> int:
        return len(self._chunks)

    @property
    def dimensions(self) -> int | None:
        return len(self._vectors[0]) if self._vectors else None

    @property
    def chunks(self) -> tuple[Chunk, ...]:
        return tuple(self._chunks)

    def add(self, chunks: Iterable[Chunk], vectors: Iterable[Sequence[float]]) -> None:
        new_chunks = list(chunks)
        new_vectors = _validated_vectors(vectors, self.dimensions)
        if len(new_chunks) != len(new_vectors):
            raise ValueError("Each chunk needs exactly one vector")
        self._chunks.extend(new_chunks)
        self._vectors.extend(new_vectors)

    def clear(self) -> None:
        self._chunks.clear()
        self._vectors.clear()

    def remove(self, chunk_ids: Iterable[str]) -> None:
        targets = set(chunk_ids)
        kept = [
            (chunk, vector)
            for chunk, vector in zip(self._chunks, self._vectors, strict=True)
            if chunk.id not in targets
        ]
        self._chunks = [chunk for chunk, _ in kept]
        self._vectors = [vector for _, vector in kept]

    def search(
        self,
        query_vector: Sequence[float],
        k: int = 3,
        *,
        filters: Mapping[str, str] | None = None,
    ) -> list[SearchResult]:
        if k <= 0:
            raise ValueError("k must be positive")
        if not self._chunks:
            return []
        query_vector = _validated_query(query_vector, self.dimensions)
        results = [
            SearchResult(chunk=chunk, score=cosine_similarity(query_vector, vector))
            for chunk, vector in zip(self._chunks, self._vectors, strict=True)
            if _matches_metadata(chunk, filters)
        ]
        results.sort(key=lambda result: (-result.score, result.chunk.id))
        return results[:k]

    def save(self, path: str | Path) -> None:
        payload = {
            "chunks": [asdict(chunk) for chunk in self._chunks],
            "vectors": self._vectors,
        }
        Path(path).write_text(json.dumps(payload), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> InMemoryVectorStore:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        store = cls()
        store.add((Chunk(**data) for data in payload["chunks"]), payload["vectors"])
        return store
