"""Validated JSON index files."""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Any

from raglab.models import Chunk


class IndexFileError(ValueError):
    """Raised when an index file is malformed. Subclass of ``ValueError``."""

    pass


def require(condition: bool, label: str, message: str) -> None:
    if not condition:
        raise IndexFileError(f"Invalid {label} file: {message}")


def chunk_to_dict(chunk: Chunk) -> dict[str, Any]:
    return {
        "id": chunk.id,
        "text": chunk.text,
        "document_id": chunk.document_id,
        "position": chunk.position,
        "metadata": dict(chunk.metadata),
    }


def chunk_from_dict(raw: Any, label: str) -> Chunk:
    require(isinstance(raw, dict), label, "each chunk must be an object")
    for name in ("id", "text", "document_id"):
        require(isinstance(raw.get(name), str), label, f"chunk {name} must be a string")
    position = raw.get("position")
    require(
        isinstance(position, int) and not isinstance(position, bool) and position >= 0,
        label,
        "chunk position must be a non negative integer",
    )
    metadata = raw.get("metadata", {})
    require(isinstance(metadata, dict), label, "chunk metadata must be an object")
    require(
        all(isinstance(key, str) and isinstance(value, str) for key, value in metadata.items()),
        label,
        "chunk metadata must map strings to strings",
    )
    return Chunk(
        id=raw["id"],
        text=raw["text"],
        document_id=raw["document_id"],
        position=position,
        metadata=dict(metadata),
    )


def write_json_atomic(path: str | Path, payload: Any) -> None:
    target = Path(path)
    handle, temp_name = tempfile.mkstemp(
        dir=target.parent, prefix=f".{target.name}.", suffix=".tmp"
    )
    try:
        with os.fdopen(handle, "w", encoding="utf-8") as stream:
            json.dump(payload, stream, allow_nan=False, separators=(",", ":"))
        os.replace(temp_name, target)
    except BaseException:
        Path(temp_name).unlink(missing_ok=True)
        raise


def read_json(path: str | Path, label: str, format_name: str, version: int) -> Any:
    try:
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
    except (json.JSONDecodeError, UnicodeDecodeError) as error:
        raise IndexFileError(f"Invalid {label} file: {error}") from error
    require(isinstance(raw, dict), label, "top level must be an object")
    require(raw.get("format") == format_name, label, "unknown format")
    require(raw.get("version") == version, label, "unsupported version")
    return raw
