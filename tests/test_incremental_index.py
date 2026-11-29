import random
from collections.abc import Iterable, Sequence

import pytest

from raglab import (
    Chunk,
    DenseRetriever,
    Document,
    HashingEmbedder,
    HNSWVectorStore,
    InMemoryVectorStore,
    RAGPipeline,
    TfidfEmbedder,
)
from raglab.vectormath import Vector


class _CountingEmbedder(HashingEmbedder):
    def __init__(self) -> None:
        super().__init__(dimensions=64)
        self.batches: list[list[str]] = []

    def embed(self, texts: Sequence[str]) -> list[Vector]:
        self.batches.append(list(texts))
        return super().embed(texts)

    @property
    def embedded(self) -> int:
        return sum(len(batch) for batch in self.batches)


class _CountingStore(InMemoryVectorStore):
    def __init__(self) -> None:
        super().__init__()
        self.cleared = 0
        self.removed: list[list[str]] = []
        self.added = 0

    def clear(self) -> None:
        self.cleared += 1
        super().clear()

    def remove(self, chunk_ids: Iterable[str]) -> None:
        ids = list(chunk_ids)
        self.removed.append(ids)
        super().remove(ids)

    def add(self, chunks: Iterable[Chunk], vectors: Iterable[Sequence[float]]) -> None:
        chunk_list = list(chunks)
        self.added += len(chunk_list)
        super().add(chunk_list, vectors)


def _doc(name: str, text: str, **metadata: str) -> Document:
    return Document(id=name, text=text, metadata={"source": name, **metadata})


def test_ingesting_more_documents_embeds_only_the_new_chunks() -> None:
    embedder, store = _CountingEmbedder(), _CountingStore()
    pipeline = RAGPipeline(DenseRetriever(embedder, store))
    pipeline.ingest([_doc("a.md", "Rotate keys yearly."), _doc("b.md", "Refunds need approval.")])
    assert embedder.embedded == 2

    pipeline.ingest([_doc("c.md", "Flush the Redis keyspace.")])
    assert embedder.batches[-1] == ["Flush the Redis keyspace."]
    assert embedder.embedded == 3
    assert store.cleared == 0
    assert store.added == 3

    pipeline.ingest([_doc("a.md", "Rotate keys yearly.")])
    assert embedder.embedded == 3
    assert store.added == 3


def test_removing_a_document_deletes_from_the_store_without_embedding() -> None:
    embedder, store = _CountingEmbedder(), _CountingStore()
    pipeline = RAGPipeline(DenseRetriever(embedder, store))
    pipeline.ingest([_doc("a.md", "Rotate keys yearly."), _doc("b.md", "Refunds need approval.")])
    pipeline.remove(["b.md"])

    assert store.removed == [["b.md#0"]]
    assert embedder.embedded == 2
    assert [chunk.id for chunk in store.chunks] == ["a.md#0"]


def test_changed_metadata_updates_the_store_from_cached_vectors() -> None:
    embedder = _CountingEmbedder()
    pipeline = RAGPipeline(DenseRetriever(embedder))
    pipeline.ingest([_doc("a.md", "Rotate keys yearly.", team="security")])
    pipeline.ingest([_doc("a.md", "Rotate keys yearly.", team="platform")])

    assert embedder.embedded == 1
    hits = pipeline.retriever.retrieve("rotate keys", 1, filters={"team": "platform"})
    assert [hit.chunk.metadata["team"] for hit in hits] == ["platform"]
    assert pipeline.retriever.retrieve("rotate keys", 1, filters={"team": "security"}) == []


def test_stores_without_remove_are_rebuilt_from_the_cache() -> None:
    embedder = _CountingEmbedder()
    pipeline = RAGPipeline(DenseRetriever(embedder, HNSWVectorStore()))
    pipeline.ingest([_doc("a.md", "Rotate keys yearly."), _doc("b.md", "Refunds need approval.")])
    pipeline.remove(["a.md"])

    assert embedder.embedded == 2
    assert [hit.chunk.id for hit in pipeline.retrieve("refunds approval", k=3)] == ["b.md#0"]


def test_stateful_embedders_and_opt_out_reindex_everything() -> None:
    class _CountingTfidf(TfidfEmbedder):
        def __init__(self) -> None:
            super().__init__()
            self.embedded = 0

        def embed(self, texts: Sequence[str]) -> list[Vector]:
            self.embedded += len(texts)
            return super().embed(texts)

    tfidf = _CountingTfidf()
    tfidf_pipeline = RAGPipeline(DenseRetriever(tfidf))
    tfidf_pipeline.ingest([_doc("a.md", "Rotate keys yearly.")])
    tfidf_pipeline.ingest([_doc("b.md", "Refunds need approval.")])
    assert tfidf.embedded == 3

    hashing = _CountingEmbedder()
    plain = RAGPipeline(DenseRetriever(hashing, reuse_embeddings=False))
    plain.ingest([_doc("a.md", "Rotate keys yearly.")])
    plain.ingest([_doc("b.md", "Refunds need approval.")])
    assert hashing.embedded == 3


def test_swapping_the_embedder_or_an_external_clear_forces_a_rebuild() -> None:
    first, second = _CountingEmbedder(), _CountingEmbedder()
    retriever = DenseRetriever(first)
    chunks = [Chunk(id="a", text="alpha", document_id="a", position=0)]
    retriever.index(chunks)
    retriever.embedder = second
    retriever.index(chunks)
    assert (first.embedded, second.embedded) == (1, 1)

    retriever.store.clear()
    retriever.index(chunks)
    assert len(retriever.store) == 1
    assert second.embedded == 1


def test_embedder_returning_the_wrong_count_is_rejected() -> None:
    class _Short(HashingEmbedder):
        def embed(self, texts: Sequence[str]) -> list[Vector]:
            return super().embed(texts)[:-1]

    retriever = DenseRetriever(_Short())
    with pytest.raises(ValueError, match="returned 1 vectors for 2 texts"):
        retriever.index(
            [
                Chunk(id="a", text="alpha", document_id="a", position=0),
                Chunk(id="b", text="beta", document_id="b", position=0),
            ]
        )


@pytest.mark.parametrize("seed", range(8))
@pytest.mark.parametrize("store_factory", [InMemoryVectorStore, HNSWVectorStore])
def test_random_ingest_and_remove_match_a_fresh_index(seed: int, store_factory: type) -> None:
    rng = random.Random(seed)
    words = [
        "pool",
        "redis",
        "kafka",
        "refund",
        "token",
        "rotate",
        "burn",
        "rate",
        "page",
        "latency",
        "disk",
        "queue",
    ]
    incremental = RAGPipeline(DenseRetriever(HashingEmbedder(dimensions=128), store_factory()))
    for _ in range(25):
        if incremental.chunks and rng.random() < 0.3:
            victim = rng.choice(incremental.chunks).document_id
            incremental.remove([victim])
        else:
            name = f"doc{rng.randint(0, 9)}.md"
            text = ". ".join(" ".join(rng.sample(words, 4)) for _ in range(rng.randint(1, 3)))
            incremental.ingest([_doc(name, text + ".", team=rng.choice(["a", "b"]))])
    if not incremental.chunks:
        return

    fresh = DenseRetriever(HashingEmbedder(dimensions=128), InMemoryVectorStore())
    fresh.index(incremental.chunks)
    for query in ("redis pool", "refund token", "burn rate page", "disk queue latency"):
        expected = [(hit.chunk, round(hit.score, 6)) for hit in fresh.retrieve(query, 5)]
        actual = [
            (hit.chunk, round(hit.score, 6)) for hit in incremental.retriever.retrieve(query, 5)
        ]
        assert actual == expected
