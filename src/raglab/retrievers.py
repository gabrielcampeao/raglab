"""Lexical, dense and hybrid retrievers."""

from __future__ import annotations

import hashlib
import math
from abc import ABC, abstractmethod
from array import array
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence

from raglab.embeddings import Embedder, HashingEmbedder, TfidfEmbedder
from raglab.models import Chunk, SearchResult
from raglab.text import tokenize
from raglab.vectorstore import InMemoryVectorStore, VectorStore

RETRIEVER_NAMES = ("dense", "tfidf", "bm25", "hybrid")

MetadataFilter = Mapping[str, str]


def _check_k(k: int) -> None:
    if k <= 0:
        raise ValueError("k must be positive")


def _rank(results: list[SearchResult], k: int) -> list[SearchResult]:
    results.sort(key=lambda result: (-result.score, result.chunk.id))
    return results[:k]


def _text_key(text: str) -> bytes:
    return hashlib.blake2b(text.encode("utf-8"), digest_size=16).digest()


def _searchable_text(chunk: Chunk) -> str:
    section = chunk.metadata.get("section", "")
    return f"{section}\n{chunk.text}" if section else chunk.text


def matches_filters(chunk: Chunk, filters: MetadataFilter | None) -> bool:
    """Return whether every filter key exists in the chunk metadata with an equal value."""
    if not filters:
        return True
    return all(chunk.metadata.get(key) == value for key, value in filters.items())


class Retriever(ABC):
    """Base class for anything that indexes chunks and ranks them for a query."""

    @abstractmethod
    def index(self, chunks: Iterable[Chunk]) -> None:
        """Replace the indexed corpus with ``chunks``."""
        raise NotImplementedError

    @abstractmethod
    def retrieve(
        self, query: str, k: int = 3, *, filters: MetadataFilter | None = None
    ) -> list[SearchResult]:
        """Return up to ``k`` chunks ranked for ``query``.

        Args:
            query: Natural language query.
            k: Number of results, must be positive.
            filters: Exact match metadata filters applied before ranking is truncated.
        """
        raise NotImplementedError


class DenseRetriever(Retriever):
    """Embed chunks and search them in a :class:`VectorStore`.

    Args:
        embedder: Defaults to :class:`HashingEmbedder`.
        store: Defaults to :class:`InMemoryVectorStore`.
        min_score: Drop results scoring below this cosine similarity.
        reuse_embeddings: Index incrementally when the embedder is stateless, that is,
            when it does not override :meth:`Embedder.fit`. Each call then embeds only
            chunks whose text was never embedded before, removes chunks that left the
            corpus with :meth:`VectorStore.remove`, and adds the new ones. Stores that
            cannot remove entries are rebuilt from cached vectors without calling the
            embedder again. Stateful embedders such as :class:`TfidfEmbedder` are always
            refitted on the whole corpus.
    """

    def __init__(
        self,
        embedder: Embedder | None = None,
        store: VectorStore | None = None,
        *,
        min_score: float = 0.0,
        reuse_embeddings: bool = True,
    ) -> None:
        self.embedder = embedder if embedder is not None else HashingEmbedder()
        self.store = store if store is not None else InMemoryVectorStore()
        self.min_score = min_score
        self.reuse_embeddings = reuse_embeddings
        self._indexed: dict[str, Chunk] = {}
        self._vector_cache: dict[bytes, array[float]] = {}
        self._tracked: tuple[Embedder, VectorStore] | None = None

    def index(self, chunks: Iterable[Chunk]) -> None:
        chunk_list = list(chunks)
        stateless = type(self.embedder).fit is Embedder.fit
        if not (self.reuse_embeddings and stateless):
            self._indexed = {}
            self._vector_cache = {}
            self._tracked = None
            self._rebuild_from_scratch(chunk_list)
            return
        tracked = self._tracked
        if tracked is None or tracked[0] is not self.embedder or tracked[1] is not self.store:
            self._indexed = {}
            self._vector_cache = {}
            self._tracked = (self.embedder, self.store)
        current = {chunk.id: chunk for chunk in chunk_list}
        if len(current) != len(chunk_list) or not self._apply_changes(chunk_list, current):
            self.store.clear()
            if chunk_list:
                self.store.add(chunk_list, self._vectors_for(chunk_list))
        self._indexed = current
        live_keys = {_text_key(_searchable_text(chunk)) for chunk in chunk_list}
        self._vector_cache = {
            key: vector for key, vector in self._vector_cache.items() if key in live_keys
        }

    def _rebuild_from_scratch(self, chunk_list: list[Chunk]) -> None:
        texts = [_searchable_text(chunk) for chunk in chunk_list]
        self.embedder.fit(texts)
        self.store.clear()
        if not chunk_list:
            return
        vectors = self.embedder.embed(texts)
        if vectors and len(vectors[0]) > 0:
            self.store.add(chunk_list, vectors)

    def _apply_changes(self, chunk_list: list[Chunk], current: dict[str, Chunk]) -> bool:
        if len(self.store) != len(self._indexed):
            return False
        stale = [
            chunk_id for chunk_id, chunk in self._indexed.items() if current.get(chunk_id) != chunk
        ]
        fresh = [chunk for chunk in chunk_list if self._indexed.get(chunk.id) != chunk]
        if stale:
            try:
                self.store.remove(stale)
            except NotImplementedError:
                return False
        if fresh:
            self.store.add(fresh, self._vectors_for(fresh))
        return True

    def _vectors_for(self, chunk_list: list[Chunk]) -> list[array[float]]:
        texts = [_searchable_text(chunk) for chunk in chunk_list]
        keys = [_text_key(text) for text in texts]
        missing: dict[bytes, str] = {}
        for key, text in zip(keys, texts, strict=True):
            if key not in self._vector_cache and key not in missing:
                missing[key] = text
        if missing:
            embedded = self.embedder.embed(list(missing.values()))
            if len(embedded) != len(missing):
                raise ValueError(
                    f"Embedder returned {len(embedded)} vectors for {len(missing)} texts"
                )
            for key, vector in zip(missing, embedded, strict=True):
                self._vector_cache[key] = array("d", vector)
        return [self._vector_cache[key] for key in keys]

    def retrieve(
        self, query: str, k: int = 3, *, filters: MetadataFilter | None = None
    ) -> list[SearchResult]:
        _check_k(k)
        if len(self.store) == 0:
            return []
        results = self.store.search(self.embedder.embed_query(query), k, filters=filters)
        return [result for result in results if result.score > self.min_score]


class BM25Retriever(Retriever):
    """Okapi BM25 lexical ranking.

    Args:
        k1: Term frequency saturation.
        b: Document length normalization, from 0 to 1.
    """

    def __init__(self, k1: float = 1.5, b: float = 0.75) -> None:
        if k1 < 0:
            raise ValueError("k1 cannot be negative")
        if not 0 <= b <= 1:
            raise ValueError("b must be between 0 and 1")
        self.k1 = k1
        self.b = b
        self._chunks: list[Chunk] = []
        self._term_frequencies: list[Counter[str]] = []
        self._lengths: list[int] = []
        self._average_length = 0.0
        self._idf: dict[str, float] = {}

    def index(self, chunks: Iterable[Chunk]) -> None:
        self._chunks = list(chunks)
        self._term_frequencies = [
            Counter(tokenize(_searchable_text(chunk))) for chunk in self._chunks
        ]
        self._lengths = [sum(frequencies.values()) for frequencies in self._term_frequencies]
        total = len(self._chunks)
        self._average_length = sum(self._lengths) / total if total else 0.0
        document_frequency = Counter(
            term for frequencies in self._term_frequencies for term in frequencies
        )
        self._idf = {
            term: math.log(1 + (total - count + 0.5) / (count + 0.5))
            for term, count in document_frequency.items()
        }

    def score(self, query_terms: Sequence[str], position: int) -> float:
        """BM25 score of the chunk at ``position`` for already tokenized query terms."""
        if self._average_length == 0:
            return 0.0
        frequencies = self._term_frequencies[position]
        length_ratio = self._lengths[position] / self._average_length
        total = 0.0
        for term in query_terms:
            frequency = frequencies.get(term, 0)
            if frequency == 0:
                continue
            saturation = frequency + self.k1 * (1 - self.b + self.b * length_ratio)
            total += self._idf[term] * frequency * (self.k1 + 1) / saturation
        return total

    def retrieve(
        self, query: str, k: int = 3, *, filters: MetadataFilter | None = None
    ) -> list[SearchResult]:
        _check_k(k)
        terms = tokenize(query)
        results: list[SearchResult] = []
        for position, chunk in enumerate(self._chunks):
            if not matches_filters(chunk, filters):
                continue
            value = self.score(terms, position)
            if value > 0:
                results.append(SearchResult(chunk=chunk, score=value))
        return _rank(results, k)


class HybridRetriever(Retriever):
    """Fuse several retrievers with reciprocal rank fusion.

    Args:
        retrievers: Defaults to a dense retriever plus BM25.
        rrf_k: RRF smoothing constant. Larger values flatten rank differences.
        candidate_pool: Results taken from each retriever before fusion.
        weights: One non negative weight per retriever, multiplied into its RRF
            contribution. Defaults to equal weights. Lower the weight of a weak
            retriever, such as a lexical embedder next to BM25, so it cannot drag
            down the stronger one.
    """

    def __init__(
        self,
        retrievers: Sequence[Retriever] | None = None,
        *,
        rrf_k: int = 60,
        candidate_pool: int = 20,
        weights: Sequence[float] | None = None,
    ) -> None:
        if rrf_k <= 0:
            raise ValueError("rrf_k must be positive")
        if candidate_pool <= 0:
            raise ValueError("candidate_pool must be positive")
        self.retrievers = (
            list(retrievers) if retrievers else [DenseRetriever(HashingEmbedder()), BM25Retriever()]
        )
        if weights is None:
            weights = [1.0] * len(self.retrievers)
        resolved = [float(weight) for weight in weights]
        if len(resolved) != len(self.retrievers):
            raise ValueError("weights needs one value per retriever")
        if any(not math.isfinite(weight) or weight < 0 for weight in resolved):
            raise ValueError("weights must be finite and non negative")
        if not any(resolved):
            raise ValueError("at least one weight must be positive")
        self.weights = resolved
        self.rrf_k = rrf_k
        self.candidate_pool = candidate_pool

    def index(self, chunks: Iterable[Chunk]) -> None:
        chunk_list = list(chunks)
        for retriever in self.retrievers:
            retriever.index(chunk_list)

    def retrieve(
        self, query: str, k: int = 3, *, filters: MetadataFilter | None = None
    ) -> list[SearchResult]:
        _check_k(k)
        pool = max(k, self.candidate_pool)
        fused: dict[str, float] = {}
        chunks: dict[str, Chunk] = {}
        for retriever, weight in zip(self.retrievers, self.weights, strict=True):
            if weight == 0:
                continue
            candidates = (
                retriever.retrieve(query, pool, filters=filters)
                if filters is not None
                else retriever.retrieve(query, pool)
            )
            for rank, result in enumerate(candidates, start=1):
                chunk_id = result.chunk.id
                fused[chunk_id] = fused.get(chunk_id, 0.0) + weight / (self.rrf_k + rank)
                chunks[chunk_id] = result.chunk
        results = [
            SearchResult(chunk=chunks[chunk_id], score=score) for chunk_id, score in fused.items()
        ]
        return _rank(results, k)


_FACTORIES: dict[str, Callable[[], Retriever]] = {
    "dense": lambda: DenseRetriever(HashingEmbedder()),
    "tfidf": lambda: DenseRetriever(TfidfEmbedder()),
    "bm25": BM25Retriever,
    "hybrid": HybridRetriever,
}


def create_retriever(name: str) -> Retriever:
    """Build a retriever by name. Valid names are listed in ``RETRIEVER_NAMES``."""
    factory = _FACTORIES.get(name)
    if factory is None:
        raise ValueError(f"Unknown retriever '{name}'. Choose one of: {', '.join(RETRIEVER_NAMES)}")
    return factory()
