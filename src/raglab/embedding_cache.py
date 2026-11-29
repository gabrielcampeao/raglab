"""Persistent embedding cache backed by SQLite from the standard library."""

from __future__ import annotations

import hashlib
import sqlite3
import sys
import threading
from array import array
from collections.abc import Sequence
from pathlib import Path
from types import TracebackType

from raglab.embeddings import Embedder
from raglab.vectormath import Vector

_BATCH = 500
_FINGERPRINT_FIELDS = ("model_name", "model", "dimensions", "document_prefix", "use_bigrams")


def _key(text: str) -> bytes:
    return hashlib.blake2b(text.encode("utf-8"), digest_size=16).digest()


def _encode(vector: Sequence[float]) -> bytes:
    packed = array("d", vector)
    if sys.byteorder == "big":
        packed.byteswap()
    return packed.tobytes()


def _decode(blob: bytes) -> Vector | None:
    if not blob or len(blob) % 8:
        return None
    packed = array("d")
    packed.frombytes(blob)
    if sys.byteorder == "big":
        packed.byteswap()
    return packed.tolist()


def default_namespace(embedder: Embedder) -> str:
    """Identify an embedder by class and the settings that change its passage vectors."""
    kind = type(embedder)
    settings = [
        f"{field}={getattr(embedder, field)!r}"
        for field in _FINGERPRINT_FIELDS
        if isinstance(getattr(embedder, field, None), (str, int, float, bool))
    ]
    return "|".join([f"{kind.__module__}.{kind.__qualname__}", *settings])


class CachedEmbedder(Embedder):
    """Keep passage embeddings in a SQLite file so unchanged text is embedded only once.

    The cache survives restarts, so reloading an index with a neural or paid embedding
    model costs nothing for text that was embedded before. Queries are passed straight
    to the wrapped embedder and never stored.

    Args:
        embedder: Stateless embedder to wrap. Embedders that override
            :meth:`Embedder.fit`, such as :class:`TfidfEmbedder`, are rejected because
            their vectors depend on the whole corpus.
        path: SQLite file, created when missing.
        namespace: Label that separates vectors from different models in one file.
            Defaults to :func:`default_namespace`, built from the class and its model
            settings. Set it explicitly when two configurations would otherwise collide.

    Raises:
        ValueError: If the embedder is stateful or the file is not a valid cache.
    """

    def __init__(
        self, embedder: Embedder, path: str | Path, *, namespace: str | None = None
    ) -> None:
        if type(embedder).fit is not Embedder.fit:
            raise ValueError(
                f"{type(embedder).__name__} learns from the corpus and cannot be cached"
            )
        self.embedder = embedder
        self.path = Path(path)
        self.namespace = namespace if namespace is not None else default_namespace(embedder)
        self.hits = 0
        self.misses = 0
        self._lock = threading.Lock()
        try:
            self._connection = sqlite3.connect(str(self.path), check_same_thread=False)
            with self._connection:
                self._connection.execute(
                    "CREATE TABLE IF NOT EXISTS embeddings ("
                    "namespace TEXT NOT NULL, key BLOB NOT NULL, vector BLOB NOT NULL, "
                    "PRIMARY KEY (namespace, key))"
                )
        except sqlite3.DatabaseError as error:
            raise ValueError(f"{self.path} is not a valid embedding cache: {error}") from error

    def __len__(self) -> int:
        with self._lock:
            row = self._connection.execute(
                "SELECT count(*) FROM embeddings WHERE namespace = ?", (self.namespace,)
            ).fetchone()
        return int(row[0])

    def _lookup(self, keys: list[bytes]) -> dict[bytes, Vector]:
        found: dict[bytes, Vector] = {}
        for start in range(0, len(keys), _BATCH):
            batch = keys[start : start + _BATCH]
            placeholders = ",".join("?" * len(batch))
            rows = self._connection.execute(
                "SELECT key, vector FROM embeddings "
                f"WHERE namespace = ? AND key IN ({placeholders})",
                (self.namespace, *batch),
            ).fetchall()
            for key, blob in rows:
                vector = _decode(blob)
                if vector is not None:
                    found[bytes(key)] = vector
        return found

    def embed(self, texts: Sequence[str]) -> list[Vector]:
        """Return cached vectors and embed only the texts missing from the cache."""
        if not texts:
            return []
        keys = [_key(text) for text in texts]
        with self._lock:
            try:
                found = self._lookup(list(dict.fromkeys(keys)))
                missing = {
                    key: text for key, text in zip(keys, texts, strict=True) if key not in found
                }
                if missing:
                    vectors = self.embedder.embed(list(missing.values()))
                    if len(vectors) != len(missing):
                        raise ValueError(
                            f"Embedder returned {len(vectors)} vectors for {len(missing)} texts"
                        )
                    fresh = dict(zip(missing, vectors, strict=True))
                    with self._connection:
                        self._connection.executemany(
                            "INSERT OR REPLACE INTO embeddings (namespace, key, vector) "
                            "VALUES (?, ?, ?)",
                            [(self.namespace, key, _encode(vec)) for key, vec in fresh.items()],
                        )
                    found.update(
                        {key: [float(value) for value in vec] for key, vec in fresh.items()}
                    )
            except sqlite3.DatabaseError as error:
                raise ValueError(f"{self.path} is not a valid embedding cache: {error}") from error
            self.hits += len(keys) - len(missing)
            self.misses += len(missing)
        return [list(found[key]) for key in keys]

    def embed_query(self, text: str) -> Vector:
        """Embed a query with the wrapped embedder. Queries are not cached."""
        return self.embedder.embed_query(text)

    def close(self) -> None:
        """Close the SQLite connection."""
        with self._lock:
            self._connection.close()

    def __enter__(self) -> CachedEmbedder:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.close()
