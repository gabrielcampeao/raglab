"""Local neural embedders and rerankers built on sentence-transformers."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

from raglab.embeddings import Embedder
from raglab.models import SearchResult
from raglab.reranking import Reranker
from raglab.vectormath import Vector

DEFAULT_EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"
DEFAULT_CROSS_ENCODER = "cross-encoder/ms-marco-MiniLM-L-6-v2"
BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


def _load_module() -> Any:
    try:
        import sentence_transformers
    except ImportError as error:
        raise RuntimeError(
            "sentence-transformers is not installed. Install it with: "
            "pip install 'raglab[sentence-transformers]'"
        ) from error
    return sentence_transformers


def _as_floats(row: Any) -> list[float]:
    values = [float(value) for value in row]
    if not all(math.isfinite(value) for value in values):
        raise ValueError("The model produced a non finite value")
    return values


def _sigmoid(value: float) -> float:
    if value >= 0:
        return 1.0 / (1.0 + math.exp(-value))
    exponential = math.exp(value)
    return exponential / (1.0 + exponential)


class SentenceTransformerEmbedder(Embedder):
    """Embed text locally with a sentence-transformers model.

    Requires the ``sentence-transformers`` extra. Vectors are L2 normalized so cosine
    search works with every raglab vector store.

    Args:
        model_name: Hugging Face model id or local path.
        query_prefix: Text put before every query. BGE models expect
            :data:`BGE_QUERY_PREFIX`, which is the default for the default model.
        document_prefix: Text put before every indexed passage.
        batch_size: Texts encoded per forward pass.
        device: ``'cpu'``, ``'cuda'`` or ``None`` to let the library choose.
        model: Already loaded model with an ``encode`` method. Skips loading.
    """

    def __init__(
        self,
        model_name: str = DEFAULT_EMBEDDING_MODEL,
        *,
        query_prefix: str | None = None,
        document_prefix: str = "",
        batch_size: int = 32,
        device: str | None = None,
        model: Any = None,
    ) -> None:
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        self.model_name = model_name
        if query_prefix is None:
            query_prefix = BGE_QUERY_PREFIX if "bge" in model_name.lower() else ""
        self.query_prefix = query_prefix
        self.document_prefix = document_prefix
        self.batch_size = batch_size
        if model is None:
            model = _load_module().SentenceTransformer(model_name, device=device)
        self._model = model

    def _encode(self, texts: Sequence[str]) -> list[Vector]:
        if not texts:
            return []
        rows = self._model.encode(
            list(texts),
            batch_size=self.batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return [_as_floats(row) for row in rows]

    def embed(self, texts: Sequence[str]) -> list[Vector]:
        """Embed passages, adding ``document_prefix`` to each one."""
        return self._encode([self.document_prefix + text for text in texts])

    def embed_query(self, text: str) -> Vector:
        """Embed one query, adding ``query_prefix``."""
        return self._encode([self.query_prefix + text])[0]


class CrossEncoderReranker(Reranker):
    """Rerank candidates with a local cross encoder that reads query and passage together.

    Requires the ``sentence-transformers`` extra. Cross encoders are far more accurate
    than lexical rerankers, at the cost of one model call per candidate.

    Args:
        model_name: Hugging Face model id or local path.
        batch_size: Pairs scored per forward pass.
        device: ``'cpu'``, ``'cuda'`` or ``None`` to let the library choose.
        max_length: Token limit per pair. Longer passages are truncated.
        normalize: Map raw logits to relevance between 0 and 1 with a sigmoid, the
            same range as :class:`CohereCompatibleReranker`, so score thresholds such
            as the one in :class:`CorrectiveRAG` keep their meaning. Ranking is unchanged.
        model: Already loaded model with a ``predict`` method. Skips loading.
    """

    def __init__(
        self,
        model_name: str = DEFAULT_CROSS_ENCODER,
        *,
        batch_size: int = 32,
        device: str | None = None,
        max_length: int = 512,
        normalize: bool = True,
        model: Any = None,
    ) -> None:
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        self.model_name = model_name
        self.batch_size = batch_size
        self.normalize = normalize
        if model is None:
            model = _load_module().CrossEncoder(model_name, device=device, max_length=max_length)
        self._model = model

    def rerank(
        self, query: str, results: Sequence[SearchResult], k: int | None = None
    ) -> list[SearchResult]:
        """Score every ``(query, passage)`` pair and return results by that score."""
        if k is not None and k <= 0:
            raise ValueError("k must be positive")
        if not results:
            return []
        pairs = [(query, item.chunk.text) for item in results]
        raw_scores = self._model.predict(pairs, batch_size=self.batch_size, show_progress_bar=False)
        scores = _as_floats(raw_scores)
        if self.normalize:
            scores = [_sigmoid(score) for score in scores]
        if len(scores) != len(results):
            raise ValueError("The model returned a different number of scores than pairs")
        scored = [
            SearchResult(chunk=item.chunk, score=score)
            for item, score in zip(results, scores, strict=True)
        ]
        scored.sort(key=lambda item: (-item.score, item.chunk.id))
        return scored[:k] if k is not None else scored
