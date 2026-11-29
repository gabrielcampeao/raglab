import threading
from collections.abc import Sequence
from pathlib import Path

import pytest

from raglab import (
    CachedEmbedder,
    DenseRetriever,
    Document,
    HashingEmbedder,
    RAGPipeline,
    TfidfEmbedder,
)
from raglab.embedding_cache import default_namespace
from raglab.vectormath import Vector


class _Counting(HashingEmbedder):
    def __init__(self, dimensions: int = 32) -> None:
        super().__init__(dimensions=dimensions)
        self.calls: list[list[str]] = []

    def embed(self, texts: Sequence[str]) -> list[Vector]:
        self.calls.append(list(texts))
        return super().embed(texts)

    def embed_query(self, text: str) -> Vector:
        self.calls.append([f"query:{text}"])
        return super().embed([text])[0]


def test_vectors_survive_a_new_instance_and_match_the_wrapped_embedder(tmp_path: Path) -> None:
    path = tmp_path / "cache.sqlite"
    inner = _Counting()
    with CachedEmbedder(inner, path) as cached:
        first = cached.embed(["alpha beta", "gamma", "alpha beta"])
        assert inner.calls == [["alpha beta", "gamma"]]
        assert first == HashingEmbedder(dimensions=32).embed(["alpha beta", "gamma", "alpha beta"])
        assert len(cached) == 2

    again = _Counting()
    with CachedEmbedder(again, path) as reopened:
        assert reopened.embed(["gamma", "delta"]) == HashingEmbedder(dimensions=32).embed(
            ["gamma", "delta"]
        )
        assert again.calls == [["delta"]]
        assert (reopened.hits, reopened.misses) == (1, 1)
        assert reopened.embed([]) == []


def test_queries_are_delegated_and_never_stored(tmp_path: Path) -> None:
    inner = _Counting()
    with CachedEmbedder(inner, tmp_path / "c.sqlite") as cached:
        cached.embed_query("where is the runbook")
        cached.embed_query("where is the runbook")
        assert inner.calls == [["query:where is the runbook"]] * 2
        assert len(cached) == 0


def test_namespaces_keep_models_apart(tmp_path: Path) -> None:
    path = tmp_path / "shared.sqlite"
    small, large = _Counting(dimensions=16), _Counting(dimensions=64)
    assert default_namespace(small) != default_namespace(large)
    with CachedEmbedder(small, path) as first, CachedEmbedder(large, path) as second:
        assert len(first.embed(["text"])[0]) == 16
        assert len(second.embed(["text"])[0]) == 64
        assert small.calls == [["text"]]
        assert large.calls == [["text"]]


def test_rejects_stateful_embedders_and_corrupt_files(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="cannot be cached"):
        CachedEmbedder(TfidfEmbedder(), tmp_path / "x.sqlite")
    broken = tmp_path / "broken.sqlite"
    broken.write_bytes(b"this is not a sqlite database at all, just bytes" * 20)
    with pytest.raises(ValueError, match="not a valid embedding cache"):
        CachedEmbedder(HashingEmbedder(), broken)


def test_rejects_an_embedder_that_returns_the_wrong_count(tmp_path: Path) -> None:
    class _Short(HashingEmbedder):
        def embed(self, texts: Sequence[str]) -> list[Vector]:
            return super().embed(texts)[:-1]

    with (
        CachedEmbedder(_Short(), tmp_path / "s.sqlite") as cached,
        pytest.raises(ValueError, match="returned 1 vectors for 2 texts"),
    ):
        cached.embed(["a", "b"])


def test_large_batches_and_concurrent_threads(tmp_path: Path) -> None:
    texts = [f"chunk number {index}" for index in range(1_300)]
    with CachedEmbedder(_Counting(), tmp_path / "big.sqlite") as cached:
        assert len(cached.embed(texts)) == 1_300
        errors: list[BaseException] = []

        def worker() -> None:
            try:
                for _ in range(5):
                    cached.embed([*texts[:200], "fresh text"])
            except BaseException as error:
                errors.append(error)

        threads = [threading.Thread(target=worker) for _ in range(4)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        assert errors == []
        assert len(cached) == 1_301


def test_reloading_an_index_embeds_nothing_twice(tmp_path: Path) -> None:
    cache_path, index_path = tmp_path / "vectors.sqlite", tmp_path / "index.json"
    docs = [
        Document(id="pg.md", text="Switch PgBouncer to transaction pooling."),
        Document(id="redis.md", text="Flush only the affected Redis keyspace."),
    ]
    first_inner = _Counting()
    first = RAGPipeline(DenseRetriever(CachedEmbedder(first_inner, cache_path)))
    first.ingest(docs)
    first.save_index(index_path)
    assert sum(len(call) for call in first_inner.calls) == 2

    restarted_inner = _Counting()
    restarted = RAGPipeline(DenseRetriever(CachedEmbedder(restarted_inner, cache_path)))
    restarted.load_index(index_path)
    assert restarted_inner.calls == []
    hits = restarted.retrieve("PgBouncer transaction pooling", k=1)
    assert hits[0].chunk.document_id == "pg.md"
    assert restarted_inner.calls == [["query:PgBouncer transaction pooling"]]
