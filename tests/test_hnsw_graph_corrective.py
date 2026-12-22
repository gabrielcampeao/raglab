from __future__ import annotations

import random
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest

from raglab import (
    Chunk,
    CrossTermReranker,
    DenseRetriever,
    Document,
    ExtractiveGenerator,
    Generator,
    GroundingDetector,
    HashingEmbedder,
    InMemoryVectorStore,
    RAGPipeline,
    SearchResult,
    SemanticCache,
)
from raglab.corrective import CorrectiveRAG
from raglab.graph import EntityGraphRetriever, KnowledgeGraph, extract_entities
from raglab.hnsw import HNSWVectorStore
from raglab.query import AcronymQueryExpander, QueryExpander
from raglab.vectormath import normalize

CORPUS_DIR = Path(__file__).resolve().parents[1] / "projects" / "incident_copilot" / "corpus"


def test_hnsw_vector_store_matches_exact_search_with_high_recall_and_filters() -> None:
    rng = random.Random(17)
    dim = 24
    chunks: list[Chunk] = []
    vectors: list[list[float]] = []
    for idx in range(250):
        vec = normalize([rng.gauss(0.0, 1.0) for _ in range(dim)])
        kind = "runbook" if idx % 3 == 0 else "postmortem"
        chunks.append(
            Chunk(
                id=f"doc#{idx}",
                text=f"chunk {idx}",
                document_id=f"doc_{idx}",
                position=0,
                metadata={"source": f"doc_{idx}.md", "kind": kind},
            )
        )
        vectors.append(vec)

    exact = InMemoryVectorStore()
    hnsw = HNSWVectorStore(m=16, ef_construction=64, ef_search=48, seed=17)
    exact.add(chunks, vectors)
    hnsw.add(chunks, vectors)

    assert len(hnsw) == 250
    assert hnsw.dimensions == dim

    recalls: list[float] = []
    for _ in range(20):
        query = normalize([rng.gauss(0.0, 1.0) for _ in range(dim)])
        exact_ids = {item.chunk.id for item in exact.search(query, k=5)}
        hnsw_ids = {item.chunk.id for item in hnsw.search(query, k=5)}
        recalls.append(len(exact_ids & hnsw_ids) / 5.0)

    assert sum(recalls) / len(recalls) >= 0.85

    probe = vectors[0]
    filtered = hnsw.search(probe, k=3, filters={"kind": "runbook"})
    assert len(filtered) == 3
    assert filtered[0].chunk.id == "doc#0"
    assert all(item.chunk.metadata["kind"] == "runbook" for item in filtered)

    hnsw.clear()
    assert len(hnsw) == 0
    assert hnsw.search(probe, k=3) == []


def test_hnsw_vector_store_validates_arguments() -> None:
    with pytest.raises(ValueError):
        HNSWVectorStore(m=1)
    with pytest.raises(ValueError):
        HNSWVectorStore(ef_construction=0)
    with pytest.raises(ValueError):
        HNSWVectorStore(ef_search=0)


def test_entity_graph_retriever_discovers_multi_hop_related_documents() -> None:
    entities = extract_entities(
        "Workers emit `SQLSTATE 53300` on Postgres and switch PgBouncer to transaction mode."
    )
    assert "sqlstate 53300" in entities
    assert "postgres" in entities
    assert "pgbouncer" in entities

    docs = [
        Document(
            id="hop1.md",
            text="Checkout workers emit `SQLSTATE 53300` when PgBouncer queues overflow.",
            metadata={"source": "hop1.md", "kind": "runbook"},
        ),
        Document(
            id="hop2.md",
            text=(
                "PgBouncer sidecars re resolve Patroni primary endpoints after Frankfurt failover."
            ),
            metadata={"source": "hop2.md", "kind": "postmortem"},
        ),
        Document(
            id="unrelated.md",
            text="Kafka consumer group rebalancing uses max.poll.interval.ms tuning.",
            metadata={"source": "unrelated.md", "kind": "runbook"},
        ),
    ]
    retriever = EntityGraphRetriever(hops=2, decay=0.5)
    pipeline = RAGPipeline(retriever=retriever, top_k=2)
    pipeline.ingest(docs)

    assert isinstance(retriever.graph, KnowledgeGraph)
    assert "pgbouncer" in retriever.graph.neighbors("sqlstate 53300")

    results = pipeline.retrieve("SQLSTATE 53300", k=2)
    sources = [item.chunk.source for item in results]
    assert sources == ["hop1.md", "hop2.md"]

    filtered = pipeline.retrieve("SQLSTATE 53300", k=2, filters={"kind": "postmortem"})
    assert [item.chunk.source for item in filtered] == ["hop2.md"]


def test_corrective_rag_rewrites_acronyms_relaxes_wrong_filters_and_abstains_traps() -> None:
    pipeline = RAGPipeline(
        retriever=DenseRetriever(HashingEmbedder(dimensions=256), HNSWVectorStore()),
        generator=ExtractiveGenerator(min_shared_terms=2, min_overlap_ratio=0.34),
        reranker=CrossTermReranker(),
        markdown_aware=True,
        max_chars=340,
    )
    pipeline.ingest_directory(CORPUS_DIR)
    crag = CorrectiveRAG(
        pipeline,
        expander=AcronymQueryExpander({"oom": "OOMKilled exit code 137 memory limits"}),
        min_top_score=0.30,
        allow_filter_relaxation=True,
    )

    direct = crag.ask(
        "Workers emit SQLSTATE 53300 on Postgres connections. What is the immediate mitigation?",
        filters={"kind": "runbook", "service": "postgres"},
    )
    assert direct.decision == "accepted"
    assert direct.answer.grounding.is_verified is True

    relaxed = crag.ask(
        "Workers emit SQLSTATE 53300 on Postgres connections. What is the immediate mitigation?",
        filters={"kind": "postmortem", "service": "postgres"},
    )
    assert relaxed.decision == "relaxed_filters"
    assert relaxed.answer.sources[0].chunk.source == "runbooks/postgres_pool_saturation.md"
    assert len(relaxed.steps) >= 2

    abstained = crag.ask("How do we provision NVIDIA H100 GPU nodes for fraud model training?")
    assert abstained.decision == "abstained"
    assert abstained.answer.grounding.abstained is True

    rewritten_question = "Why do checkout pods hit OOM?"
    rewritten = crag.ask(rewritten_question)
    assert rewritten.decision == "rewritten"
    assert rewritten.answer.question == rewritten_question
    assert rewritten.answer.grounding.is_verified is True
    assert len(rewritten.steps) == 2
    assert rewritten.steps[1].action == "rewrite"


def test_hnsw_and_graph_edge_cases() -> None:
    store = HNSWVectorStore(m=4, ef_construction=16, ef_search=16, seed=7)
    chunk = Chunk(id="c#0", text="hello", document_id="c", position=0, metadata={"kind": "note"})
    with pytest.raises(ValueError):
        store.add([chunk], [[]])
    store.add([chunk], [[1.0, 0.0]])
    with pytest.raises(ValueError):
        store.search([1.0], k=1)
    with pytest.raises(ValueError):
        store.search([1.0, 0.0], k=0)
    zero_hits = store.search([0.0, 0.0], k=1)
    assert len(zero_hits) == 1
    assert zero_hits[0].score == 0.0

    graph = KnowledgeGraph()
    graph.add_chunk("a#0", ["PgBouncer", "Postgres"])
    assert graph.neighbors("PgBouncer") == ("postgres",)

    empty_retriever = EntityGraphRetriever(hops=1, decay=0.5)
    assert empty_retriever.retrieve("Postgres", k=2) == []
    with pytest.raises(ValueError):
        empty_retriever.retrieve("Postgres", k=0)
    with pytest.raises(ValueError):
        EntityGraphRetriever(hops=-1)
    with pytest.raises(ValueError):
        EntityGraphRetriever(decay=1.5)


def test_hnsw_preserves_recall_across_sequential_clusters_and_rare_filters() -> None:
    rng = random.Random(42)
    dim = 16
    centroids = [normalize([rng.gauss(0.0, 1.0) for _ in range(dim)]) for _ in range(4)]
    chunks: list[Chunk] = []
    vectors: list[list[float]] = []
    for cluster_idx, center in enumerate(centroids):
        for offset in range(45):
            idx = cluster_idx * 45 + offset
            vec = normalize([c + rng.gauss(0.0, 0.12) for c in center])
            rare = "needle" if idx == 179 else "common"
            chunks.append(
                Chunk(
                    id=f"c{cluster_idx}#{offset}",
                    text=f"cluster {cluster_idx} item {offset}",
                    document_id=f"d{cluster_idx}",
                    position=offset,
                    metadata={"cluster": str(cluster_idx), "tag": rare},
                )
            )
            vectors.append(vec)

    exact = InMemoryVectorStore()
    hnsw = HNSWVectorStore(m=16, ef_construction=64, ef_search=48, seed=42)
    exact.add(chunks, vectors)
    hnsw.add(chunks, vectors)

    for cluster_idx, center in enumerate(centroids):
        exact_ids = {item.chunk.id for item in exact.search(center, k=5)}
        hnsw_ids = {item.chunk.id for item in hnsw.search(center, k=5)}
        assert len(exact_ids & hnsw_ids) >= 4, f"cluster {cluster_idx} recall dropped"

    rare_hits = hnsw.search(centroids[0], k=3, filters={"tag": "needle"})
    assert [item.chunk.id for item in rare_hits] == ["c3#44"]


def test_entity_graph_ignores_sql_stop_words_normalizes_and_overwrites_cleanly() -> None:
    retriever = EntityGraphRetriever(hops=2, decay=0.45)
    pipeline = RAGPipeline(retriever=retriever, markdown_aware=True, max_chars=340, top_k=3)
    pipeline.ingest_directory(CORPUS_DIR)

    assert pipeline.retrieve("Why did my printer not work?", k=3) == []
    assert pipeline.retrieve("How do I get a refund on my flight?", k=3) == []

    graph = KnowledgeGraph()
    graph.add_chunk("c1", ["PgBouncer", "Postgres"])
    assert graph.neighbors("  PgBouncer  ") == ("postgres",)
    assert "postgres" in graph.multi_hop_scores(["  PgBouncer  "], hops=1, decay=0.5)

    graph.add_chunk("c1", ["Redis", "Singleflight"])
    assert graph.neighbors("pgbouncer") == ()
    assert graph.neighbors("redis") == ("singleflight",)
    assert "pgbouncer" not in graph.entities

    with pytest.raises(ValueError):
        graph.multi_hop_scores(["redis"], hops=-1)
    with pytest.raises(ValueError):
        graph.multi_hop_scores(["redis"], decay=1.2)


class _BlankVariantExpander(QueryExpander):
    def expand(self, query: str) -> list[str]:
        return [query, "   ", f"{query} OOMKilled exit code 137 memory limits"]


class _UngroundedGenerator(Generator):
    def generate(
        self, question: str, prompt: str, results: tuple[SearchResult, ...] | list[SearchResult]
    ) -> str:
        return "Fabricated answer with invalid citation [99]."


class _StubLLMGenerator(Generator):
    def generate(
        self, question: str, prompt: str, results: tuple[SearchResult, ...] | list[SearchResult]
    ) -> str:
        return f"Memory limits triggered OOMKilled exit code 137 for {question} [1]."


def test_corrective_rag_default_rrf_cache_blank_variants_and_guardrails() -> None:
    default_pipeline = RAGPipeline(markdown_aware=True, max_chars=340)
    default_pipeline.ingest_directory(CORPUS_DIR)
    default_crag = CorrectiveRAG(default_pipeline)
    rrf_outcome = default_crag.ask(
        "Workers emit SQLSTATE 53300 on Postgres connections. What is the immediate mitigation?"
    )
    assert rrf_outcome.decision == "accepted"
    assert rrf_outcome.answer.grounding.is_verified is True

    cached_pipeline = RAGPipeline(
        retriever=DenseRetriever(HashingEmbedder(dimensions=256), HNSWVectorStore()),
        generator=ExtractiveGenerator(min_shared_terms=2, min_overlap_ratio=0.34),
        reranker=CrossTermReranker(),
        cache=SemanticCache(similarity_threshold=0.55),
        markdown_aware=True,
        max_chars=340,
    )
    cached_pipeline.ingest_directory(CORPUS_DIR)
    cached_crag = CorrectiveRAG(
        cached_pipeline,
        expander=_BlankVariantExpander(),
        min_top_score=0.30,
        allow_filter_relaxation=False,
    )
    rewritten = cached_crag.ask("Why do checkout pods hit OOM?")
    assert rewritten.decision == "rewritten"
    assert rewritten.answer.grounding.is_verified is True
    assert "Question: Why do checkout pods hit OOM?" in rewritten.answer.prompt
    assert "OOMKilled exit code 137" not in rewritten.answer.prompt.split("Question:")[-1]

    cached_repeat = cached_crag.ask("Why do checkout pods hit OOM?")
    assert cached_repeat.decision == "accepted"
    assert cached_repeat.steps[0].action == "cache"
    assert cached_repeat.answer.trace.cache_hit is True

    no_relax = cached_crag.ask(
        "Workers emit SQLSTATE 53300 on Postgres connections. What is the immediate mitigation?",
        filters={"kind": "postmortem", "service": "postgres"},
    )
    assert no_relax.decision == "abstained"

    ungrounded_pipeline = RAGPipeline(
        generator=_UngroundedGenerator(),
        reranker=CrossTermReranker(),
        markdown_aware=True,
        max_chars=340,
    )
    ungrounded_pipeline.ingest_directory(CORPUS_DIR)
    forced_abstain = CorrectiveRAG(ungrounded_pipeline, min_top_score=0.25).ask(
        "Workers emit SQLSTATE 53300 on Postgres connections."
    )
    assert forced_abstain.decision == "abstained"
    assert forced_abstain.answer.grounding.abstained is True

    llm_pipeline = RAGPipeline(
        retriever=DenseRetriever(HashingEmbedder(dimensions=256), HNSWVectorStore()),
        generator=_StubLLMGenerator(),
        reranker=CrossTermReranker(),
        markdown_aware=True,
        max_chars=340,
    )
    llm_pipeline.ingest_directory(CORPUS_DIR)
    llm_crag = CorrectiveRAG(
        llm_pipeline,
        expander=AcronymQueryExpander({"oom": "OOMKilled exit code 137 memory limits"}),
        min_top_score=0.45,
    )
    llm_outcome = llm_crag.ask("Why do checkout pods hit OOM?")
    assert "Question: Why do checkout pods hit OOM?" in llm_outcome.answer.prompt

    with pytest.raises(ValueError):
        CorrectiveRAG(default_pipeline, min_top_score=-0.1)
    with pytest.raises(ValueError):
        CorrectiveRAG(default_pipeline, min_grounded_ratio=1.5)


class _HalfSupportedGenerator(Generator):
    def generate(self, question: str, prompt: str, results: Sequence[SearchResult]) -> str:
        return (
            "Switch PgBouncer pool mode to transaction. [1] "
            "Provision NVIDIA hardware nodes in Oregon. [1]"
        )


def test_corrective_rag_requires_every_claim_unless_the_ratio_is_lowered() -> None:
    pipeline = RAGPipeline(generator=_HalfSupportedGenerator())
    pipeline.ingest([Document(id="pg.md", text="Switch PgBouncer pool mode to transaction.")])
    question = "How do we fix the PgBouncer pool mode?"

    strict = CorrectiveRAG(pipeline, min_top_score=0.0).ask(question)
    lenient = CorrectiveRAG(pipeline, min_top_score=0.0, min_grounded_ratio=0.5).ask(question)

    assert strict.decision == "abstained"
    assert lenient.decision == "accepted"
    assert lenient.answer.grounding.is_verified is False


class _IntroductionGenerator(Generator):
    def generate(self, question: str, prompt: str, results: Sequence[SearchResult]) -> str:
        return "Here is what helps:"


def test_corrective_rag_never_accepts_an_answer_without_claims() -> None:
    pipeline = RAGPipeline(generator=_IntroductionGenerator())
    pipeline.ingest([Document(id="pg.md", text="Switch PgBouncer pool mode to transaction.")])

    outcome = CorrectiveRAG(pipeline, min_top_score=0.0, min_grounded_ratio=0.0).ask("PgBouncer?")

    assert outcome.decision == "abstained"


class _QuestionRecorder(GroundingDetector):
    def __init__(self) -> None:
        self.questions: list[str] = []

    def unsupported_spans(
        self, question: str, answer: str, contexts: Sequence[str]
    ) -> list[tuple[int, int]]:
        self.questions.append(question)
        return []


def test_corrective_rag_judges_a_rewritten_search_against_the_original_question() -> None:
    detector = _QuestionRecorder()
    pipeline = RAGPipeline(detector=detector)
    pipeline.ingest([Document(id="k8s.md", text="Raise memory limits after OOMKilled pods.")])
    crag = CorrectiveRAG(
        pipeline,
        expander=AcronymQueryExpander({"oom": "OOMKilled memory limits"}),
        min_top_score=0.0,
    )

    outcome = crag.ask("Why OOM?")

    assert outcome.decision == "rewritten"
    assert detector.questions[-1] == "Why OOM?"


def test_corrective_rag_does_not_cache_relaxed_answer_under_original_filters() -> None:
    from raglab.cache import SemanticCache

    cache = SemanticCache()
    pipeline = RAGPipeline(
        generator=ExtractiveGenerator(min_shared_terms=2, min_overlap_ratio=0.34),
        cache=cache,
    )
    pipeline.ingest(
        [
            Document(
                id="b.md",
                text="Rotate the signing key with the vault rotate command.",
                metadata={"tenant": "b"},
            ),
            Document(id="a.md", text="Unrelated tenant note.", metadata={"tenant": "a"}),
        ]
    )
    crag = CorrectiveRAG(pipeline, allow_filter_relaxation=True, min_top_score=0.01)
    question = "How do we rotate the signing key with vault?"

    outcome = crag.ask(question, filters={"tenant": "a"})

    assert outcome.decision == "relaxed_filters"
    assert cache.lookup(question, filters={"tenant": "a"}) is None


def test_corrective_rag_uses_rrf_gate_for_interleave_multi_query() -> None:
    from raglab.corrective import _resolve_min_top_score
    from raglab.query import MultiQueryRetriever, SubQuestionDecomposer

    pipeline = RAGPipeline(
        retriever=MultiQueryRetriever(
            DenseRetriever(HashingEmbedder(dimensions=64)),
            SubQuestionDecomposer(),
            fusion="interleave",
        ),
        reranker=CrossTermReranker(),
    )

    assert _resolve_min_top_score(pipeline, None) == 0.01


def _built_store(count: int = 60) -> tuple[HNSWVectorStore, list[list[float]]]:
    rng = random.Random(7)
    vectors = [[rng.uniform(-1.0, 1.0) for _ in range(8)] for _ in range(count)]
    chunks = [
        Chunk(
            id=f"c{index}",
            text=f"text {index}",
            document_id=f"d{index % 5}",
            position=index,
            metadata={"team": "a" if index % 2 else "b"},
        )
        for index in range(count)
    ]
    store = HNSWVectorStore(m=6, ef_construction=32, ef_search=24, seed=3)
    store.add(chunks, vectors)
    return store, vectors


def test_hnsw_store_round_trips_through_disk(tmp_path: Path) -> None:
    store, vectors = _built_store()
    target = tmp_path / "index.json"
    store.save(target)
    loaded = HNSWVectorStore.load(target)

    assert len(loaded) == len(store)
    assert loaded.max_level == store.max_level
    assert (loaded.m, loaded.ef_construction, loaded.ef_search) == (6, 32, 24)
    for query in vectors[:10]:
        assert loaded.search(query, 5) == store.search(query, 5)
        assert loaded.search(query, 3, filters={"team": "a"}) == store.search(
            query, 3, filters={"team": "a"}
        )

    extra = Chunk(id="new", text="new", document_id="dx", position=0)
    store.add([extra], [vectors[0]])
    loaded.add([extra], [vectors[0]])
    assert loaded.search(vectors[0], 4) == store.search(vectors[0], 4)
    assert list(tmp_path.iterdir()) == [target]


def test_hnsw_store_round_trips_when_empty(tmp_path: Path) -> None:
    target = tmp_path / "empty.json"
    HNSWVectorStore().save(target)
    loaded = HNSWVectorStore.load(target)
    assert len(loaded) == 0
    assert loaded.search([1.0, 0.0], 3) == []


@pytest.mark.parametrize(
    "mutate",
    [
        lambda raw: raw.update(format="other"),
        lambda raw: raw.update(version=99),
        lambda raw: raw["neighbors"][0][0].append(10_000),
        lambda raw: raw["vectors"][0].__setitem__(0, "x"),
        lambda raw: raw["vectors"].pop(),
        lambda raw: raw.update(entry_point=-1),
        lambda raw: raw["chunks"][0].update(position=True),
        lambda raw: raw["chunks"][0].update(metadata={"k": 1}),
        lambda raw: raw["params"].update(m=1),
        lambda raw: raw.update(rng_state="bad"),
        lambda raw: raw.update(rng_state={}),
        lambda raw: raw["neighbors"].__setitem__(0, []),
        lambda raw: raw.update(max_level=raw["max_level"] + 1),
    ],
)
def test_hnsw_load_rejects_corrupt_files(tmp_path: Path, mutate: Any) -> None:
    import json

    store, _ = _built_store(20)
    target = tmp_path / "index.json"
    store.save(target)
    raw = json.loads(target.read_text(encoding="utf-8"))
    mutate(raw)
    target.write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(ValueError):
        HNSWVectorStore.load(target)


def test_hnsw_load_rejects_non_json(tmp_path: Path) -> None:
    target = tmp_path / "index.json"
    target.write_text("{not json", encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid HNSW index file"):
        HNSWVectorStore.load(target)
