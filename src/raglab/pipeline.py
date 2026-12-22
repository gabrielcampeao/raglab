"""The end to end retrieval augmented generation pipeline."""

from __future__ import annotations

import time
from collections.abc import Generator as GeneratorType
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

from raglab.cache import SemanticCache
from raglab.chunking import chunk_documents, chunk_markdown_documents
from raglab.documents import load_directory
from raglab.generation import ExtractiveGenerator, Generator
from raglab.models import Chunk, Document, SearchResult
from raglab.parent_child import ParentChildRetriever
from raglab.persistence import (
    chunk_from_dict,
    chunk_to_dict,
    read_json,
    require,
    write_json_atomic,
)
from raglab.prompting import (
    DEFAULT_TEMPLATE,
    build_prompt,
    estimate_tokens,
    format_context,
    pack_context,
    reorder_lost_in_middle,
)
from raglab.query import MultiQueryRetriever
from raglab.reranking import Reranker, diversify_mmr
from raglab.retrievers import HybridRetriever, MetadataFilter, Retriever
from raglab.security import ContextSanitizer
from raglab.telemetry import TraceSink, build_trace_event
from raglab.verification import GroundingDetector, GroundingReport, verify_answer

INDEX_FORMAT = "raglab.pipeline"
INDEX_VERSION = 1


@dataclass(frozen=True)
class PipelineTrace:
    """Timing and size measurements for one :meth:`RAGPipeline.ask` call."""

    retrieval_ms: float
    rerank_ms: float
    generation_ms: float
    total_ms: float
    candidates_retrieved: int
    candidates_selected: int
    context_tokens: int
    cache_hit: bool = False
    ranked_sources: tuple[str, ...] = ()


@dataclass(frozen=True)
class Answer:
    """Result of :meth:`RAGPipeline.ask`: the text, its sources, the prompt and checks."""

    question: str
    text: str
    sources: tuple[SearchResult, ...]
    prompt: str
    grounding: GroundingReport
    trace: PipelineTrace


@dataclass(frozen=True)
class _PreparedQuestion:
    question: str
    probe: str
    filters: MetadataFilter | None
    cacheable: bool
    selected: list[SearchResult]
    prompt: str
    context_tokens: int
    ranked_sources: tuple[str, ...]
    raw_count: int
    retrieval_ms: float
    rerank_ms: float
    started: float


class RAGPipeline:
    """Chunk, index, retrieve, rerank and answer with grounding checks.

    Args:
        retriever: Defaults to :class:`HybridRetriever`.
        generator: Defaults to :class:`ExtractiveGenerator`.
        reranker: Optional second stage reranker over the candidate pool.
        sanitizer: Cleans documents on ingest and results before prompting.
        cache: Optional :class:`SemanticCache`, cleared on every corpus change.
        trace_sink: Receives a :class:`TraceEvent` per answer.
        detector: Optional :class:`GroundingDetector` used instead of the word check.
        candidate_pool: Candidates retrieved before reranking.
        mmr_lambda: Enables MMR diversity selection when set.
        max_context_tokens: Token budget for the context block.
        reorder_context: Apply :func:`reorder_lost_in_middle`.
        markdown_aware: Chunk with :func:`chunk_markdown_documents`.
        max_chars: Maximum characters per chunk.
        overlap: Sentences repeated between neighboring chunks.
        top_k: Default number of sources per answer.
        template: Prompt template with ``{context}`` and ``{question}``.
    """

    def __init__(
        self,
        retriever: Retriever | None = None,
        generator: Generator | None = None,
        *,
        reranker: Reranker | None = None,
        sanitizer: ContextSanitizer | None = None,
        cache: SemanticCache | None = None,
        trace_sink: TraceSink | None = None,
        detector: GroundingDetector | None = None,
        candidate_pool: int = 15,
        mmr_lambda: float | None = None,
        max_context_tokens: int | None = None,
        reorder_context: bool = False,
        markdown_aware: bool = False,
        max_chars: int = 500,
        overlap: int = 1,
        top_k: int = 3,
        template: str = DEFAULT_TEMPLATE,
    ) -> None:
        if max_chars <= 0:
            raise ValueError("max_chars must be positive")
        if overlap < 0:
            raise ValueError("overlap cannot be negative")
        if top_k <= 0:
            raise ValueError("top_k must be positive")
        if candidate_pool <= 0:
            raise ValueError("candidate_pool must be positive")
        if mmr_lambda is not None and not 0.0 <= mmr_lambda <= 1.0:
            raise ValueError("mmr_lambda must be between 0 and 1")
        if max_context_tokens is not None and max_context_tokens <= 0:
            raise ValueError("max_context_tokens must be positive")
        self.retriever = retriever if retriever is not None else HybridRetriever()
        self.generator = generator if generator is not None else ExtractiveGenerator()
        self.reranker = reranker
        self.sanitizer = sanitizer
        self.cache = cache
        self.trace_sink = trace_sink
        self.detector = detector
        self.candidate_pool = candidate_pool
        self.mmr_lambda = mmr_lambda
        self.max_context_tokens = max_context_tokens
        self.reorder_context = reorder_context
        self.markdown_aware = markdown_aware
        self.max_chars = max_chars
        self.overlap = overlap
        self.top_k = top_k
        self.template = template
        self._chunks: list[Chunk] = []

    @property
    def chunks(self) -> tuple[Chunk, ...]:
        """Every indexed chunk, in ingest order."""
        return tuple(self._chunks)

    def ingest(self, documents: Iterable[Document]) -> int:
        """Chunk and index documents.

        A document whose id is already indexed replaces its old chunks. When an id appears
        twice in the same call, the last document wins.

        Returns:
            Number of chunks created from these documents.
        """
        latest = {doc.id: doc for doc in documents}.values()
        cleaned_docs = (
            [self.sanitizer.clean_document(doc) for doc in latest]
            if self.sanitizer is not None
            else list(latest)
        )
        if isinstance(self.retriever, ParentChildRetriever):
            new_chunks = self.retriever.chunk_parents(cleaned_docs)
        else:
            chunker = chunk_markdown_documents if self.markdown_aware else chunk_documents
            new_chunks = chunker(cleaned_docs, self.max_chars, self.overlap)
        replaced_ids = {doc.id for doc in cleaned_docs}
        self._chunks = [
            chunk for chunk in self._chunks if chunk.document_id not in replaced_ids
        ] + new_chunks
        self.retriever.index(self._chunks)
        if self.cache is not None:
            self.cache.clear()
        return len(new_chunks)

    def remove(self, document_ids: Iterable[str]) -> int:
        """Drop every chunk of the given document ids.

        Args:
            document_ids: Ids to remove. Unknown ids are ignored.

        Returns:
            Number of chunks removed.

        Raises:
            TypeError: If a single string is passed instead of a collection.
        """
        if isinstance(document_ids, str):
            raise TypeError("remove expects a list of document ids, not a single string")
        targets = set(document_ids)
        kept = [chunk for chunk in self._chunks if chunk.document_id not in targets]
        removed = len(self._chunks) - len(kept)
        if removed == 0:
            return 0
        self._chunks = kept
        self.retriever.index(self._chunks)
        if self.cache is not None:
            self.cache.clear()
        return removed

    def save_index(self, path: str | Path) -> None:
        """Write every chunk to ``path`` as JSON, atomically."""
        write_json_atomic(
            path,
            {
                "format": INDEX_FORMAT,
                "version": INDEX_VERSION,
                "chunks": [chunk_to_dict(chunk) for chunk in self._chunks],
            },
        )

    def load_index(self, path: str | Path) -> int:
        """Replace the corpus with the chunks saved at ``path`` and rebuild the indexes.

        Returns:
            Number of chunks loaded.

        Raises:
            IndexFileError: If the file is invalid. The pipeline keeps its current corpus.
        """
        raw = read_json(path, "pipeline index", INDEX_FORMAT, INDEX_VERSION)
        raw_chunks = raw.get("chunks")
        require(isinstance(raw_chunks, list), "pipeline index", "chunks must be a list")
        chunks = [chunk_from_dict(item, "pipeline index") for item in raw_chunks]
        require(
            len({chunk.id for chunk in chunks}) == len(chunks),
            "pipeline index",
            "chunk ids must be unique",
        )
        self._chunks = chunks
        self.retriever.index(self._chunks)
        if self.cache is not None:
            self.cache.clear()
        return len(chunks)

    def ingest_directory(self, path: str | Path) -> int:
        """Load a directory with :func:`load_directory` and ingest it."""
        return self.ingest(load_directory(path))

    def _select_candidates(
        self,
        question: str,
        k: int | None = None,
        *,
        filters: MetadataFilter | None = None,
    ) -> tuple[list[SearchResult], float, float, int]:
        if not question.strip():
            raise ValueError("The question must not be empty")
        if not self._chunks:
            raise RuntimeError("Ingest documents before asking questions")
        limit = self.top_k if k is None else k
        if limit <= 0:
            raise ValueError("k must be positive")

        delegated_interleave = (
            isinstance(self.retriever, MultiQueryRetriever)
            and self.retriever.fusion == "interleave"
        )
        uses_post_stage = (
            (self.reranker is not None and not delegated_interleave)
            or self.mmr_lambda is not None
            or self.sanitizer is not None
        )
        pool = max(limit, self.candidate_pool) if uses_post_stage else limit

        start_retrieval = time.perf_counter()
        if isinstance(self.retriever, MultiQueryRetriever) and delegated_interleave:
            raw_results = self.retriever.retrieve_decomposed(
                question,
                pool,
                filters=filters,
                reranker=self.reranker,
            )
        else:
            raw_results = (
                self.retriever.retrieve(question, pool, filters=filters)
                if filters is not None
                else self.retriever.retrieve(question, pool)
            )
        retrieval_ms = (time.perf_counter() - start_retrieval) * 1000.0

        start_rerank = time.perf_counter()
        selected = (
            self.sanitizer.sanitize_results(raw_results)
            if self.sanitizer is not None
            else list(raw_results)
        )
        if self.reranker is not None and not delegated_interleave and selected:
            rerank_limit = None if self.mmr_lambda is not None else limit
            selected = self.reranker.rerank(question, selected, k=rerank_limit)
        if self.mmr_lambda is not None and selected:
            selected = diversify_mmr(selected, k=limit, lambda_weight=self.mmr_lambda)
        else:
            selected = selected[:limit]
        rerank_ms = (time.perf_counter() - start_rerank) * 1000.0

        return selected, retrieval_ms, rerank_ms, len(raw_results)

    def retrieve(
        self,
        question: str,
        k: int | None = None,
        *,
        filters: MetadataFilter | None = None,
    ) -> list[SearchResult]:
        """Return the ranked sources that :meth:`ask` would use, without generating.

        Raises:
            RuntimeError: If nothing has been ingested.
        """
        selected, _, _, _ = self._select_candidates(question, k, filters=filters)
        return selected

    def ask(
        self,
        question: str,
        k: int | None = None,
        *,
        filters: MetadataFilter | None = None,
        retrieval_query: str | None = None,
        use_cache: bool = True,
    ) -> Answer:
        """Answer a question from the indexed corpus.

        Args:
            question: Question to answer.
            k: Number of sources, defaults to ``top_k``.
            filters: Exact match metadata filters.
            retrieval_query: Search with this text instead of ``question``.
            use_cache: Set to ``False`` to bypass the semantic cache.

        Returns:
            The answer with sources, prompt, grounding report and trace.

        Raises:
            ValueError: If the question is empty.
            RuntimeError: If nothing has been ingested.
        """
        prepared = self._prepare(question, k, filters, retrieval_query, use_cache)
        if isinstance(prepared, Answer):
            return prepared
        start_generation = time.perf_counter()
        text = self.generator.generate(question, prepared.prompt, prepared.selected)
        return self._finish(prepared, text, (time.perf_counter() - start_generation) * 1000.0)

    def ask_stream(
        self,
        question: str,
        k: int | None = None,
        *,
        filters: MetadataFilter | None = None,
        retrieval_query: str | None = None,
        use_cache: bool = True,
    ) -> GeneratorType[str | Answer, None, None]:
        """Answer like :meth:`ask`, yielding text pieces as the generator produces them.

        Every item before the last one is a ``str`` piece of the answer. The last item
        is the complete :class:`Answer`, with the grounding report computed on the full
        text. A cache hit yields the cached text as one piece. Validation errors are
        raised on the first ``next()`` call, before any text is produced.

        Args:
            question: Question to answer.
            k: Number of sources, defaults to ``top_k``.
            filters: Exact match metadata filters.
            retrieval_query: Search with this text instead of ``question``.
            use_cache: Set to ``False`` to bypass the semantic cache.
        """
        prepared = self._prepare(question, k, filters, retrieval_query, use_cache)
        if isinstance(prepared, Answer):
            yield prepared.text
            yield prepared
            return
        pieces: list[str] = []
        start_generation = time.perf_counter()
        for piece in self.generator.stream(question, prepared.prompt, prepared.selected):
            if piece:
                pieces.append(piece)
                yield piece
        generation_ms = (time.perf_counter() - start_generation) * 1000.0
        yield self._finish(prepared, "".join(pieces).strip(), generation_ms)

    def _prepare(
        self,
        question: str,
        k: int | None,
        filters: MetadataFilter | None,
        retrieval_query: str | None,
        use_cache: bool,
    ) -> _PreparedQuestion | Answer:
        if not question.strip():
            raise ValueError("The question must not be empty")
        if not self._chunks:
            raise RuntimeError("Ingest documents before asking questions")
        limit = self.top_k if k is None else k
        if limit <= 0:
            raise ValueError("k must be positive")

        probe = retrieval_query if retrieval_query is not None else question
        cacheable = use_cache and self.cache is not None and k is None and probe == question
        if cacheable and self.cache is not None:
            cached = self.cache.lookup(probe, filters=filters)
            if cached is not None:
                if self.trace_sink is not None:
                    self.trace_sink.record(build_trace_event(cached, filters))
                return cached

        ask_start = time.perf_counter()
        selected, retrieval_ms, rerank_ms, raw_count = self._select_candidates(
            probe, k, filters=filters
        )
        if self.max_context_tokens is not None and selected:
            selected = pack_context(selected, self.max_context_tokens)
        ranked_sources = tuple(item.chunk.source for item in selected)
        if self.reorder_context and len(selected) > 2:
            selected = reorder_lost_in_middle(selected)
        formatted_context = format_context(selected)
        return _PreparedQuestion(
            question=question,
            probe=probe,
            filters=filters,
            cacheable=cacheable,
            selected=selected,
            prompt=build_prompt(question, selected, self.template),
            context_tokens=estimate_tokens(formatted_context) if selected else 0,
            ranked_sources=ranked_sources,
            raw_count=raw_count,
            retrieval_ms=retrieval_ms,
            rerank_ms=rerank_ms,
            started=ask_start,
        )

    def _finish(self, prepared: _PreparedQuestion, text: str, generation_ms: float) -> Answer:
        grounding = verify_answer(
            text, prepared.selected, question=prepared.question, detector=self.detector
        )
        trace = PipelineTrace(
            retrieval_ms=prepared.retrieval_ms,
            rerank_ms=prepared.rerank_ms,
            generation_ms=generation_ms,
            total_ms=(time.perf_counter() - prepared.started) * 1000.0,
            candidates_retrieved=prepared.raw_count,
            candidates_selected=len(prepared.selected),
            context_tokens=prepared.context_tokens,
            cache_hit=False,
            ranked_sources=prepared.ranked_sources,
        )
        answer = Answer(
            question=prepared.question,
            text=text,
            sources=tuple(prepared.selected),
            prompt=prepared.prompt,
            grounding=grounding,
            trace=trace,
        )
        if prepared.cacheable and self.cache is not None:
            self.cache.store(prepared.probe, answer, filters=prepared.filters)
        if self.trace_sink is not None:
            self.trace_sink.record(build_trace_event(answer, prepared.filters))
        return answer
