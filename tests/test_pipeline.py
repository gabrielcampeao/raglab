from collections.abc import Sequence
from pathlib import Path

import pytest

from raglab.evaluation import evaluate_retrieval, load_cases
from raglab.generation import Generator
from raglab.models import Document, SearchResult
from raglab.pipeline import RAGPipeline
from raglab.retrievers import create_retriever


class RecordingGenerator(Generator):
    def __init__(self) -> None:
        self.prompts: list[str] = []

    def generate(self, question: str, prompt: str, results: Sequence[SearchResult]) -> str:
        self.prompts.append(prompt)
        return f"{len(results)} sources"


def test_pipeline_answers_from_ingested_documents(sample_documents: list[Document]) -> None:
    pipeline = RAGPipeline()

    assert pipeline.ingest(sample_documents) == 4

    answer = pipeline.ask("How many days do I have to request a refund?")

    assert "30 days" in answer.text
    assert answer.sources[0].chunk.source == "refunds.md"
    assert "Question: How many days do I have to request a refund?" in answer.prompt


def test_pipeline_passes_prompt_to_custom_generator(sample_documents: list[Document]) -> None:
    generator = RecordingGenerator()
    pipeline = RAGPipeline(generator=generator, top_k=2)
    pipeline.ingest(sample_documents)

    answer = pipeline.ask("Is two factor authentication available?")

    assert answer.text == "2 sources"
    assert generator.prompts == [answer.prompt]
    assert "security.md" in answer.prompt


def test_pipeline_accumulates_documents_across_ingest_calls(
    sample_documents: list[Document],
) -> None:
    pipeline = RAGPipeline(create_retriever("bm25"))
    pipeline.ingest(sample_documents[:2])
    pipeline.ingest(sample_documents[2:])

    assert len(pipeline.chunks) == 4
    assert pipeline.retrieve("sync conflicts offline")[0].chunk.source == "sync.md"
    assert pipeline.retrieve("refund")[0].chunk.source == "refunds.md"


def test_pipeline_requires_documents_before_answering() -> None:
    with pytest.raises(RuntimeError):
        RAGPipeline().ask("Anything?")


def test_pipeline_rejects_empty_questions(sample_documents: list[Document]) -> None:
    pipeline = RAGPipeline()
    pipeline.ingest(sample_documents)

    with pytest.raises(ValueError):
        pipeline.ask("   ")


@pytest.mark.parametrize("arguments", [{"top_k": 0}, {"max_chars": 0}, {"overlap": -1}])
def test_pipeline_rejects_invalid_settings(arguments: dict[str, int]) -> None:
    with pytest.raises(ValueError):
        RAGPipeline(**arguments)


def test_pipeline_ingests_a_directory(examples_data: Path) -> None:
    pipeline = RAGPipeline()

    assert pipeline.ingest_directory(examples_data) > 0
    assert pipeline.ask("How do I force a full resync?").sources[0].chunk.source == "sync.md"


@pytest.mark.parametrize("name", ["bm25", "hybrid"])
def test_sample_knowledge_base_retrieval_quality(name: str, examples_dir: Path) -> None:
    pipeline = RAGPipeline(create_retriever(name))
    pipeline.ingest_directory(examples_dir / "data")
    cases = load_cases(examples_dir / "eval_cases.json")

    report = evaluate_retrieval(pipeline.retrieve, cases, k=3)

    assert report.hit_rate >= 0.9
    assert report.mrr >= 0.8


def test_pipeline_supports_markdown_reranking_mmr_budget_and_telemetry() -> None:
    from raglab.reranking import CrossTermReranker

    documents = [
        Document(
            id="pg.md",
            text=(
                "# Postgres pool saturation\n"
                "## Immediate mitigation\n"
                "Switch PgBouncer pool mode to transaction during connection saturation.\n"
                "## Follow up\n"
                "Terminate idle transactions older than thirty seconds."
            ),
            metadata={"source": "pg.md", "kind": "runbook"},
        ),
        Document(
            id="postmortem.md",
            text=(
                "# April outage\n## Root cause\nConnection saturation started after retry storm."
            ),
            metadata={"source": "postmortem.md", "kind": "postmortem"},
        ),
    ]
    pipeline = RAGPipeline(
        reranker=CrossTermReranker(),
        candidate_pool=10,
        mmr_lambda=0.7,
        max_context_tokens=120,
        markdown_aware=True,
        top_k=2,
    )
    pipeline.ingest(documents)

    answer = pipeline.ask(
        "What is the immediate mitigation for PgBouncer connection saturation?",
        filters={"kind": "runbook"},
    )

    assert all(result.chunk.source == "pg.md" for result in answer.sources)
    assert "transaction" in answer.text
    assert answer.grounding.is_verified is True
    assert answer.trace.total_ms >= 0.0
    assert answer.trace.candidates_retrieved >= answer.trace.candidates_selected
    assert answer.trace.context_tokens > 0


def test_pipeline_rejects_non_positive_k_in_retrieve_and_ask(
    sample_documents: list[Document],
) -> None:
    pipeline = RAGPipeline()
    pipeline.ingest(sample_documents)

    with pytest.raises(ValueError):
        pipeline.retrieve("refund", k=0)
    with pytest.raises(ValueError):
        pipeline.ask("refund", k=0)


def test_ingest_replaces_chunks_of_a_document_ingested_again() -> None:
    from raglab.models import Document

    pipeline = RAGPipeline()
    pipeline.ingest([Document(id="refunds.md", text="Refunds take five days.")])
    pipeline.ingest([Document(id="pricing.md", text="The plan costs ten dollars.")])
    added = pipeline.ingest([Document(id="refunds.md", text="Refunds take ten business days.")])

    assert added == 1
    assert sorted(chunk.id for chunk in pipeline.chunks) == ["pricing.md#0", "refunds.md#0"]
    texts = [chunk.text for chunk in pipeline.chunks]
    assert "Refunds take five days." not in texts
    assert "Refunds take ten business days." in texts


def test_ingest_keeps_the_last_document_of_a_repeated_id(tmp_path: Path) -> None:
    pipeline = RAGPipeline()
    added = pipeline.ingest(
        [Document(id="a", text="Old limit is 50."), Document(id="a", text="New limit is 60.")]
    )
    pipeline.save_index(tmp_path / "index.json")

    assert added == 1
    assert [chunk.text for chunk in pipeline.chunks] == ["New limit is 60."]
    assert RAGPipeline().load_index(tmp_path / "index.json") == 1


def test_remove_drops_document_chunks_and_clears_cache() -> None:
    from raglab.cache import SemanticCache

    cache = SemanticCache()
    pipeline = RAGPipeline(cache=cache)
    pipeline.ingest(
        [
            Document(id="keep.md", text="Rotate the signing key every ninety days."),
            Document(id="drop.md", text="Refunds over five hundred dollars need approval."),
        ]
    )
    pipeline.ask("refunds approval")
    assert cache.lookup("refunds approval") is not None

    assert pipeline.remove(["drop.md", "missing.md"]) == 1
    assert {chunk.document_id for chunk in pipeline.chunks} == {"keep.md"}
    assert cache.lookup("refunds approval") is None
    assert all(hit.chunk.document_id == "keep.md" for hit in pipeline.retrieve("refunds"))
    assert pipeline.remove(["missing.md"]) == 0
    with pytest.raises(TypeError, match="single string"):
        pipeline.remove("keep.md")
    assert pipeline.remove(["keep.md"]) == 1
    with pytest.raises(RuntimeError, match="Ingest documents"):
        pipeline.retrieve("signing key")


def test_pipeline_index_round_trips_through_disk(tmp_path: Path) -> None:
    import json

    from raglab.parent_child import ParentChildRetriever

    docs = [
        Document(id="pg.md", text="# Postgres\nUse transaction pooling during saturation."),
        Document(
            id="redis.md", text="Flush only the affected Redis keyspace.", metadata={"k": "v"}
        ),
    ]
    for make in (RAGPipeline, lambda: RAGPipeline(ParentChildRetriever(create_retriever("bm25")))):
        original = make()
        original.ingest(docs)
        target = tmp_path / "index.json"
        original.save_index(target)

        restored = make()
        assert restored.load_index(target) == len(original.chunks)
        assert restored.chunks == original.chunks
        assert restored.retrieve("redis keyspace") == original.retrieve("redis keyspace")

    raw = json.loads(target.read_text(encoding="utf-8"))
    raw["chunks"].append(raw["chunks"][0])
    target.write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(ValueError, match="unique"):
        RAGPipeline().load_index(target)


@pytest.mark.parametrize(
    "content",
    [
        "{broken",
        '{"format": "raglab.hnsw", "version": 1, "chunks": []}',
        '{"format": "raglab.pipeline", "version": 2, "chunks": []}',
        '{"format": "raglab.pipeline", "version": 1, "chunks": {}}',
        '{"format": "raglab.pipeline", "version": 1, "chunks": [{"id": 1}]}',
        "[]",
    ],
)
def test_pipeline_load_index_rejects_bad_files(tmp_path: Path, content: str) -> None:
    from raglab import IndexFileError

    target = tmp_path / "index.json"
    target.write_text(content, encoding="utf-8")
    pipeline = RAGPipeline()
    pipeline.ingest([Document(id="a.md", text="kept when loading fails")])
    with pytest.raises(IndexFileError):
        pipeline.load_index(target)
    assert len(pipeline.chunks) == 1
