from __future__ import annotations

import heapq
import json
import math
import os
import random
import tempfile
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

from raglab.models import Chunk, SearchResult
from raglab.vectormath import Vector, _fast_dot, norm, normalize
from raglab.vectorstore import (
    VectorStore,
    _matches_metadata,
    _validated_query,
    _validated_vectors,
)

FORMAT_NAME = "raglab.hnsw"
FORMAT_VERSION = 1


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(f"Invalid HNSW index file: {message}")


def _string_map(raw: Any, label: str) -> dict[str, str]:
    _require(isinstance(raw, dict), f"{label} must be an object")
    _require(
        all(isinstance(key, str) and isinstance(value, str) for key, value in raw.items()),
        f"{label} must map strings to strings",
    )
    return dict(raw)


def _parse_chunk(raw: Any) -> Chunk:
    _require(isinstance(raw, dict), "each chunk must be an object")
    for name in ("id", "text", "document_id"):
        _require(isinstance(raw.get(name), str), f"chunk {name} must be a string")
    position = raw.get("position")
    _require(
        isinstance(position, int) and not isinstance(position, bool) and position >= 0,
        "chunk position must be a non negative integer",
    )
    return Chunk(
        id=raw["id"],
        text=raw["text"],
        document_id=raw["document_id"],
        position=position,
        metadata=_string_map(raw.get("metadata", {}), "chunk metadata"),
    )


def _is_index(value: Any, size: int) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and 0 <= value < size


def _cosine_distance(first: Sequence[float], second: Sequence[float]) -> float:
    dot_product = _fast_dot(first, second)
    return 1.0 - max(-1.0, min(1.0, dot_product))


class HNSWVectorStore(VectorStore):
    def __init__(
        self,
        *,
        m: int = 16,
        ef_construction: int = 64,
        ef_search: int = 48,
        seed: int = 42,
    ) -> None:
        if m < 2:
            raise ValueError("m must be at least 2")
        if ef_construction <= 0:
            raise ValueError("ef_construction must be positive")
        if ef_search <= 0:
            raise ValueError("ef_search must be positive")
        self.m = m
        self.m_max0 = m * 2
        self.ef_construction = ef_construction
        self.ef_search = ef_search
        self._seed = seed
        self._level_mult = 1.0 / math.log(m)
        self._rng = random.Random(seed)
        self._chunks: list[Chunk] = []
        self._vectors: list[Vector] = []
        self._neighbors: list[list[list[int]]] = []
        self._entry_point: int | None = None
        self._max_level = -1

    def __len__(self) -> int:
        return len(self._chunks)

    @property
    def dimensions(self) -> int | None:
        return len(self._vectors[0]) if self._vectors else None

    @property
    def max_level(self) -> int:
        return self._max_level

    def _sample_level(self) -> int:
        draw = max(self._rng.random(), 1e-12)
        return int(-math.log(draw) * self._level_mult)

    def _greedy_descent(self, query: Sequence[float], entry: int, layer: int) -> tuple[int, float]:
        current = entry
        current_dist = _cosine_distance(query, self._vectors[current])
        improved = True
        while improved:
            improved = False
            for neighbor in self._neighbors[current][layer]:
                dist = _cosine_distance(query, self._vectors[neighbor])
                if dist < current_dist:
                    current = neighbor
                    current_dist = dist
                    improved = True
        return current, current_dist

    def _search_layer(
        self, query: Sequence[float], entry: int, ef: int, layer: int
    ) -> list[tuple[float, int]]:
        entry_dist = _cosine_distance(query, self._vectors[entry])
        visited = {entry}
        candidates: list[tuple[float, int]] = [(entry_dist, entry)]
        best: list[tuple[float, int]] = [(-entry_dist, -entry)]

        while candidates:
            cand_dist, cand_id = heapq.heappop(candidates)
            worst_dist = -best[0][0]
            if cand_dist > worst_dist and len(best) >= ef:
                break
            for neighbor in self._neighbors[cand_id][layer]:
                if neighbor in visited:
                    continue
                visited.add(neighbor)
                dist = _cosine_distance(query, self._vectors[neighbor])
                if len(best) < ef or dist < -best[0][0]:
                    heapq.heappush(candidates, (dist, neighbor))
                    heapq.heappush(best, (-dist, -neighbor))
                    if len(best) > ef:
                        heapq.heappop(best)

        ranked = [(-neg_dist, -neg_id) for neg_dist, neg_id in best]
        ranked.sort(key=lambda pair: (pair[0], pair[1]))
        return ranked

    def _select_neighbors(self, candidates: list[tuple[float, int]], limit: int) -> list[int]:
        if len(candidates) <= limit:
            return [node_id for _, node_id in candidates]
        selected: list[int] = []
        discarded: list[int] = []
        for dist_to_query, node_id in candidates:
            node_vec = self._vectors[node_id]
            closer_to_selected = any(
                _cosine_distance(node_vec, self._vectors[chosen]) < dist_to_query
                for chosen in selected
            )
            if not closer_to_selected:
                selected.append(node_id)
                if len(selected) == limit:
                    return selected
            else:
                discarded.append(node_id)
        for node_id in discarded:
            selected.append(node_id)
            if len(selected) == limit:
                break
        return selected

    def _insert_node(self, chunk: Chunk, vector: Vector) -> None:
        node_id = len(self._chunks)
        level = self._sample_level()
        self._chunks.append(chunk)
        self._vectors.append(vector)
        self._neighbors.append([[] for _ in range(level + 1)])

        if self._entry_point is None:
            self._entry_point = node_id
            self._max_level = level
            return

        entry = self._entry_point
        for layer in range(self._max_level, level, -1):
            entry, _ = self._greedy_descent(vector, entry, layer)

        top_insert = min(level, self._max_level)
        for layer in range(top_insert, -1, -1):
            found = self._search_layer(vector, entry, self.ef_construction, layer)
            if found:
                entry = found[0][1]
            max_conn = self.m_max0 if layer == 0 else self.m
            chosen = self._select_neighbors(found, max_conn)
            self._neighbors[node_id][layer] = list(chosen)
            for peer in chosen:
                peer_links = self._neighbors[peer][layer]
                if node_id not in peer_links:
                    peer_links.append(node_id)
                if len(peer_links) > max_conn:
                    peer_vec = self._vectors[peer]
                    scored = sorted(
                        (_cosine_distance(peer_vec, self._vectors[other]), other)
                        for other in peer_links
                    )
                    self._neighbors[peer][layer] = self._select_neighbors(scored, max_conn)

        if level > self._max_level:
            self._entry_point = node_id
            self._max_level = level

    def add(self, chunks: Iterable[Chunk], vectors: Iterable[Sequence[float]]) -> None:
        new_chunks = list(chunks)
        raw_vectors = _validated_vectors(vectors, self.dimensions)
        if len(new_chunks) != len(raw_vectors):
            raise ValueError("Each chunk needs exactly one vector")
        for chunk, raw in zip(new_chunks, raw_vectors, strict=True):
            self._insert_node(chunk, normalize(raw))

    def clear(self) -> None:
        self._chunks.clear()
        self._vectors.clear()
        self._neighbors.clear()
        self._entry_point = None
        self._max_level = -1
        self._rng = random.Random(self._seed)

    def save(self, path: str | Path) -> None:
        payload = {
            "format": FORMAT_NAME,
            "version": FORMAT_VERSION,
            "params": {
                "m": self.m,
                "ef_construction": self.ef_construction,
                "ef_search": self.ef_search,
                "seed": self._seed,
            },
            "entry_point": self._entry_point,
            "max_level": self._max_level,
            "rng_state": self._rng.getstate(),
            "chunks": [
                {
                    "id": chunk.id,
                    "text": chunk.text,
                    "document_id": chunk.document_id,
                    "position": chunk.position,
                    "metadata": chunk.metadata,
                }
                for chunk in self._chunks
            ],
            "vectors": self._vectors,
            "neighbors": self._neighbors,
        }
        target = Path(path)
        handle, temp_name = tempfile.mkstemp(
            dir=target.parent if str(target.parent) else ".",
            prefix=f".{target.name}.",
            suffix=".tmp",
        )
        try:
            with os.fdopen(handle, "w", encoding="utf-8") as stream:
                json.dump(payload, stream, allow_nan=False, separators=(",", ":"))
            os.replace(temp_name, target)
        except BaseException:
            Path(temp_name).unlink(missing_ok=True)
            raise

    @classmethod
    def load(cls, path: str | Path) -> HNSWVectorStore:
        try:
            raw = json.loads(Path(path).read_text(encoding="utf-8"))
        except json.JSONDecodeError as error:
            raise ValueError(f"Invalid HNSW index file: {error}") from error
        _require(isinstance(raw, dict), "top level must be an object")
        _require(raw.get("format") == FORMAT_NAME, "unknown format")
        _require(raw.get("version") == FORMAT_VERSION, "unsupported version")
        params = raw.get("params")
        _require(isinstance(params, dict), "params must be an object")
        for name in ("m", "ef_construction", "ef_search", "seed"):
            value = params.get(name)
            _require(
                isinstance(value, int) and not isinstance(value, bool),
                f"{name} must be an integer",
            )
        store = cls(
            m=params["m"],
            ef_construction=params["ef_construction"],
            ef_search=params["ef_search"],
            seed=params["seed"],
        )
        raw_chunks = raw.get("chunks")
        raw_vectors = raw.get("vectors")
        raw_neighbors = raw.get("neighbors")
        _require(isinstance(raw_chunks, list), "chunks must be a list")
        _require(isinstance(raw_vectors, list), "vectors must be a list")
        _require(isinstance(raw_neighbors, list), "neighbors must be a list")
        size = len(raw_chunks)
        _require(len(raw_vectors) == size, "vectors and chunks differ in length")
        _require(len(raw_neighbors) == size, "neighbors and chunks differ in length")
        chunks = [_parse_chunk(item) for item in raw_chunks]
        _require(
            all(isinstance(vector, list) for vector in raw_vectors), "each vector must be a list"
        )
        try:
            checked = _validated_vectors(raw_vectors, None)
        except (TypeError, ValueError) as error:
            raise ValueError(f"Invalid HNSW index file: {error}") from error
        vectors = [
            vector if abs(norm(vector) - 1.0) < 1e-9 else normalize(vector) for vector in checked
        ]
        max_level = raw.get("max_level")
        entry_point = raw.get("entry_point")
        if size == 0:
            _require(entry_point is None, "empty index cannot have an entry point")
        else:
            _require(_is_index(entry_point, size), "entry point out of range")
            _require(
                isinstance(max_level, int) and not isinstance(max_level, bool) and max_level >= 0,
                "max_level must be a non negative integer",
            )
        neighbors: list[list[list[int]]] = []
        for node_links in raw_neighbors:
            _require(
                isinstance(node_links, list) and len(node_links) > 0,
                "each node needs at least one layer",
            )
            layers: list[list[int]] = []
            for layer in node_links:
                _require(isinstance(layer, list), "each layer must be a list")
                _require(all(_is_index(peer, size) for peer in layer), "neighbor out of range")
                layers.append(list(layer))
            neighbors.append(layers)
        if size:
            _require(
                all(len(layers) <= max_level + 1 for layers in neighbors),
                "node level exceeds max_level",
            )
            _require(len(neighbors[entry_point]) == max_level + 1, "entry point is not on top")
            for node_id, layers in enumerate(neighbors):
                for layer, peers in enumerate(layers):
                    _require(
                        all(len(neighbors[peer]) > layer for peer in peers),
                        f"node {node_id} links to a peer missing layer {layer}",
                    )
        store._chunks = chunks
        store._vectors = vectors
        store._neighbors = neighbors
        store._entry_point = entry_point
        store._max_level = max_level if size else -1
        state = raw.get("rng_state")
        if state is not None:
            try:
                store._rng.setstate((state[0], tuple(state[1]), state[2]))
            except (TypeError, ValueError, IndexError, KeyError, OverflowError) as error:
                raise ValueError("Invalid HNSW index file: bad rng_state") from error
        return store

    def search(
        self,
        query_vector: Sequence[float],
        k: int = 3,
        *,
        filters: Mapping[str, str] | None = None,
    ) -> list[SearchResult]:
        if k <= 0:
            raise ValueError("k must be positive")
        if self._entry_point is None:
            return []
        query_vector = _validated_query(query_vector, self.dimensions)
        if norm(query_vector) == 0.0:
            matching = [
                SearchResult(chunk=chunk, score=0.0)
                for chunk in self._chunks
                if _matches_metadata(chunk, filters)
            ]
            matching.sort(key=lambda item: item.chunk.id)
            return matching[:k]

        query = normalize(query_vector)
        entry = self._entry_point
        for layer in range(self._max_level, 0, -1):
            entry, _ = self._greedy_descent(query, entry, layer)

        ef = max(self.ef_search, k * 4 if filters else k)
        beam = self._search_layer(query, entry, ef, 0)
        results = [
            SearchResult(chunk=self._chunks[node_id], score=1.0 - dist)
            for dist, node_id in beam
            if _matches_metadata(self._chunks[node_id], filters)
        ]

        if filters and len(results) < k:
            exact_filtered = [
                SearchResult(
                    chunk=chunk,
                    score=1.0 - _cosine_distance(query, vector),
                )
                for chunk, vector in zip(self._chunks, self._vectors, strict=True)
                if _matches_metadata(chunk, filters)
            ]
            exact_filtered.sort(key=lambda item: (-item.score, item.chunk.id))
            return exact_filtered[:k]

        results.sort(key=lambda item: (-item.score, item.chunk.id))
        return results[:k]
