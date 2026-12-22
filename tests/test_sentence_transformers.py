import importlib.util
import math
import os
from collections.abc import Sequence
from typing import Any

import pytest

from raglab import Chunk, DenseRetriever, Document, RAGPipeline, SearchResult
from raglab.integrations import CrossEncoderReranker, SentenceTransformerEmbedder
from raglab.integrations.sentence_transformers import BGE_QUERY_PREFIX


class _FakeEncoder:
    def __init__(self) -> None:
        self.calls: list[list[str]] = []

    def encode(self, texts: list[str], **kwargs: Any) -> list[list[float]]:
        assert kwargs["normalize_embeddings"] is True
        self.calls.append(texts)
        rows = []
        for text in texts:
            vector = [float("car" in text or "automobile" in text), float("refund" in text), 0.1]
            length = math.sqrt(sum(value * value for value in vector))
            rows.append([value / length for value in vector])
        return rows


class _FakeCrossEncoder:
    def __init__(self, scores: Sequence[float] | None = None) -> None:
        self.scores = scores

    def predict(self, pairs: list[tuple[str, str]], **kwargs: Any) -> list[float]:
        if self.scores is not None:
            return list(self.scores)
        return [float(len(set(query.split()) & set(text.split()))) for query, text in pairs]


def _result(chunk_id: str, text: str, score: float) -> SearchResult:
    return SearchResult(Chunk(id=chunk_id, text=text, document_id=chunk_id, position=0), score)


def test_embedder_adds_prefixes_and_plugs_into_a_pipeline() -> None:
    fake = _FakeEncoder()
    embedder = SentenceTransformerEmbedder(model=fake, document_prefix="passage: ")
    assert embedder.query_prefix == BGE_QUERY_PREFIX
    pipeline = RAGPipeline(DenseRetriever(embedder))
    pipeline.ingest(
        [
            Document(id="car.md", text="The car battery was dead."),
            Document(id="refund.md", text="Refund rules for large orders."),
        ]
    )
    assert all(text.startswith("passage: ") for text in fake.calls[0])

    hits = pipeline.retrieve("my automobile will not start", k=1)
    assert hits[0].chunk.document_id == "car.md"
    assert fake.calls[-1] == [BGE_QUERY_PREFIX + "my automobile will not start"]
    assert embedder.embed([]) == []


def test_embedder_rejects_bad_settings_and_non_finite_output() -> None:
    assert SentenceTransformerEmbedder("other/model", model=_FakeEncoder()).query_prefix == ""
    with pytest.raises(ValueError, match="batch_size"):
        SentenceTransformerEmbedder(model=_FakeEncoder(), batch_size=0)

    class _Broken(_FakeEncoder):
        def encode(self, texts: list[str], **kwargs: Any) -> list[list[float]]:
            return [[float("nan")] for _ in texts]

    with pytest.raises(ValueError, match="non finite"):
        SentenceTransformerEmbedder(model=_Broken()).embed(["x"])


def test_cross_encoder_reorders_and_truncates() -> None:
    reranker = CrossEncoderReranker(model=_FakeCrossEncoder())
    results = [
        _result("a", "nothing related here", 0.9),
        _result("b", "pool saturation fix", 0.1),
        _result("c", "pool fix", 0.5),
    ]
    ranked = reranker.rerank("pool saturation fix", results)
    assert [item.chunk.id for item in ranked] == ["b", "c", "a"]
    assert [item.chunk.id for item in reranker.rerank("pool saturation fix", results, 1)] == ["b"]
    assert reranker.rerank("q", []) == []
    with pytest.raises(ValueError, match="k must be positive"):
        reranker.rerank("q", results, 0)


def test_cross_encoder_rejects_mismatched_or_non_finite_scores() -> None:
    results = [_result("a", "x", 1.0), _result("b", "y", 0.5)]
    with pytest.raises(ValueError, match="different number"):
        CrossEncoderReranker(model=_FakeCrossEncoder([1.0])).rerank("q", results)
    with pytest.raises(ValueError, match="non finite"):
        CrossEncoderReranker(model=_FakeCrossEncoder([1.0, float("inf")])).rerank("q", results)


def test_missing_library_gives_install_hint(monkeypatch: pytest.MonkeyPatch) -> None:
    import builtins

    real_import = builtins.__import__

    def fake_import(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == "sentence_transformers":
            raise ImportError(name)
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    with pytest.raises(RuntimeError, match="pip install sentence-transformers"):
        SentenceTransformerEmbedder()


@pytest.mark.skipif(
    importlib.util.find_spec("sentence_transformers") is None
    or os.environ.get("RAGLAB_MODEL_TESTS") != "1",
    reason="set RAGLAB_MODEL_TESTS=1 with sentence-transformers installed to download real models",
)
def test_real_models_match_paraphrases() -> None:
    pipeline = RAGPipeline(
        DenseRetriever(SentenceTransformerEmbedder()), reranker=CrossEncoderReranker()
    )
    pipeline.ingest(
        [
            Document(id="car.md", text="The car would not start because the battery was dead."),
            Document(id="fruit.md", text="Bananas are rich in potassium."),
        ]
    )
    assert pipeline.retrieve("my automobile won't turn on", k=1)[0].chunk.document_id == "car.md"


def test_cross_encoder_maps_logits_to_probabilities_by_default() -> None:
    results = [_result("a", "x", 1.0), _result("b", "y", 0.5), _result("c", "z", 0.1)]
    normalized = CrossEncoderReranker(model=_FakeCrossEncoder([-11.3, 0.0, 800.0])).rerank(
        "q", results
    )
    assert [item.chunk.id for item in normalized] == ["c", "b", "a"]
    assert normalized[0].score == pytest.approx(1.0)
    assert normalized[1].score == pytest.approx(0.5)
    assert 0.0 < normalized[2].score < 1e-4

    raw = CrossEncoderReranker(model=_FakeCrossEncoder([-11.3, 0.0, 800.0]), normalize=False)
    assert [item.score for item in raw.rerank("q", results)] == [800.0, 0.0, -11.3]
