"""Core data types shared by every stage of the pipeline."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class Document:
    """A source document before chunking.

    Attributes:
        id: Stable identifier. Ingesting another document with the same id replaces it.
        text: Full document text.
        metadata: Flat string facets such as ``source`` or ``kind`` used for filtering.
    """

    id: str
    text: str
    metadata: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class Chunk:
    """A retrievable piece of a document.

    Attributes:
        id: Unique chunk id, usually ``<document_id>#<position>``.
        text: Chunk text sent to retrievers and to the prompt.
        document_id: Id of the document the chunk came from.
        position: Zero based order of the chunk inside its document.
        metadata: Facets inherited from the document plus chunker fields such as ``section``.
    """

    id: str
    text: str
    document_id: str
    position: int
    metadata: dict[str, str] = field(default_factory=dict)

    @property
    def source(self) -> str:
        """Citation label: ``metadata['source']`` when present, else the document id."""
        return self.metadata.get("source", self.document_id)


@dataclass(frozen=True)
class SearchResult:
    """A chunk paired with the score a retriever or reranker gave it. Higher is better."""

    chunk: Chunk
    score: float
