import os
import uuid
from collections.abc import Iterator
from pathlib import Path
from typing import Any, NoReturn

import pytest

from raglab import Chunk, DenseRetriever, Document, HashingEmbedder, RAGPipeline
from raglab.vectorstore import VectorStore

pytestmark = pytest.mark.integration

VECTORS = {
    "pg": [1.0, 0.0, 0.0, 0.0],
    "redis": [0.0, 1.0, 0.0, 0.0],
    "kafka": [0.0, 0.0, 1.0, 0.0],
    "pg-replica": [0.9, 0.1, 0.0, 0.0],
}


def _chunks() -> list[Chunk]:
    return [
        Chunk(
            id=name,
            text=f"{name} runbook",
            document_id=name,
            position=0,
            metadata={"team": "data" if name.startswith("pg") else "platform"},
        )
        for name in VECTORS
    ]


def _exercise(store: VectorStore) -> None:
    store.clear()
    store.add(_chunks(), list(VECTORS.values()))
    assert store.dimensions == 4

    hits = store.search([1.0, 0.05, 0.0, 0.0], k=2)
    assert [hit.chunk.id for hit in hits] == ["pg", "pg-replica"]
    assert hits[0].chunk.metadata["team"] == "data"
    assert hits[0].score > hits[1].score

    filtered = store.search([1.0, 0.0, 0.0, 0.0], k=3, filters={"team": "platform"})
    assert {hit.chunk.id for hit in filtered} == {"redis", "kafka"}

    store.remove(["redis", "not-there"])
    assert len(store) == 3
    remaining = store.search([0.0, 1.0, 0.0, 0.0], k=3, filters={"team": "platform"})
    assert [hit.chunk.id for hit in remaining] == ["kafka"]
    store.remove([])
    store.add(_chunks()[1:2], [VECTORS["redis"]])
    assert len(store) == 4

    with pytest.raises(ValueError):
        store.add(_chunks()[:1], [[float("nan"), 0.0, 0.0, 0.0]])
    with pytest.raises(ValueError):
        store.search([1.0, 0.0], k=1)

    store.clear()
    assert store.search([1.0, 0.0, 0.0, 0.0], k=1) == []


def _pipeline_round_trip(store: VectorStore) -> None:
    pipeline = RAGPipeline(DenseRetriever(HashingEmbedder(dimensions=64), store))
    pipeline.ingest(
        [
            Document(id="pg.md", text="Switch PgBouncer to transaction pooling on saturation."),
            Document(id="redis.md", text="Flush only the affected Redis keyspace."),
        ]
    )
    assert pipeline.retrieve("PgBouncer transaction pooling", k=1)[0].chunk.document_id == "pg.md"
    pipeline.remove(["pg.md"])
    assert all(hit.chunk.document_id == "redis.md" for hit in pipeline.retrieve("pooling", k=2))
    pipeline.ingest([Document(id="kafka.md", text="Rebalance Kafka consumer groups slowly.")])
    assert len(store) == 2
    assert pipeline.retrieve("Kafka consumer rebalance", k=1)[0].chunk.document_id == "kafka.md"


def _missing(reason: str) -> NoReturn:
    if os.environ.get("RAGLAB_REQUIRE_LIVE") == "1":
        pytest.fail(f"live backend required: {reason}")
    pytest.skip(reason)


@pytest.fixture
def qdrant_url() -> str:
    url = os.environ.get("RAGLAB_QDRANT_URL", "")
    if not url:
        _missing("set RAGLAB_QDRANT_URL to run against a real Qdrant server")
    return url


@pytest.fixture
def pg_connection() -> Iterator[Any]:
    dsn = os.environ.get("RAGLAB_PG_DSN")
    if not dsn:
        _missing("set RAGLAB_PG_DSN to run against a real PostgreSQL with pgvector")
    psycopg = pytest.importorskip("psycopg")
    connection = psycopg.connect(dsn)
    try:
        yield connection
    finally:
        connection.close()


def test_qdrant_server(qdrant_url: str) -> None:
    from raglab.integrations import QdrantVectorStore

    name = f"raglab_{uuid.uuid4().hex[:8]}"
    store = QdrantVectorStore(collection_name=name, url=qdrant_url)
    _exercise(store)
    _pipeline_round_trip(QdrantVectorStore(collection_name=f"{name}_p", url=qdrant_url))


def test_pgvector_server(pg_connection: Any) -> None:
    from raglab.integrations import PgVectorStore

    table = f"raglab_{uuid.uuid4().hex[:8]}"
    store = PgVectorStore(pg_connection, table_name=table, dimensions=4)
    store.ensure_schema()
    _exercise(store)
    wide = PgVectorStore(pg_connection, table_name=f"{table}_p", dimensions=64)
    wide.ensure_schema()
    _pipeline_round_trip(wide)


def test_chroma_persistent_client(tmp_path: Path) -> None:
    if os.environ.get("RAGLAB_CHROMA") != "1":
        _missing("set RAGLAB_CHROMA=1 with chromadb installed to run against real Chroma")
    pytest.importorskip("chromadb")
    from raglab.integrations import ChromaVectorStore

    _exercise(ChromaVectorStore("raglab_live", path=str(tmp_path / "chroma")))
    _pipeline_round_trip(ChromaVectorStore("raglab_live_p", path=str(tmp_path / "chroma_p")))
