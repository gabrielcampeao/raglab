"""Answer generators."""

from __future__ import annotations

import http.client
import json
import os
import urllib.error
import urllib.parse
import urllib.request
from abc import ABC, abstractmethod
from collections.abc import Callable, Iterator, Sequence
from typing import Any

from raglab.chunking import split_sentences
from raglab.models import SearchResult
from raglab.text import tokenize

NO_ANSWER = "I could not find an answer to that in the indexed documents."

DEFAULT_SYSTEM_PROMPT = (
    "You are a careful assistant. Ground every statement in the provided context "
    "and cite sources by number."
)

DEFAULT_BASE_URL = "https://api.openai.com/v1"

Transport = Callable[[str, dict[str, str], dict[str, Any], float], dict[str, Any]]
StreamTransport = Callable[[str, dict[str, str], dict[str, Any], float], Iterator[dict[str, Any]]]


MAX_RESPONSE_BYTES = 8 * 1024 * 1024


class GenerationError(RuntimeError):
    """Raised when a language model or embedding service fails or returns malformed data."""

    pass


class Generator(ABC):
    """Base class that writes an answer from a prompt and its sources."""

    @abstractmethod
    def generate(self, question: str, prompt: str, results: Sequence[SearchResult]) -> str:
        """Return the answer text for ``question`` given the built ``prompt`` and ``results``."""
        raise NotImplementedError

    def stream(self, question: str, prompt: str, results: Sequence[SearchResult]) -> Iterator[str]:
        """Yield the answer in pieces. The default yields :meth:`generate` as one piece."""
        yield self.generate(question, prompt, results)


def _candidate_units(text: str) -> list[str]:
    units: list[str] = []
    prose_lines: list[str] = []
    fence_lines: list[str] = []
    in_fence = False

    def flush_prose() -> None:
        prose = "\n".join(prose_lines).strip()
        prose_lines.clear()
        if not prose:
            return
        for sentence in split_sentences(prose):
            if not sentence.startswith("#"):
                units.append(sentence)

    for line in text.splitlines():
        if line.lstrip().startswith("```"):
            if in_fence:
                fence_lines.append(line)
                units.append("\n".join(fence_lines))
                fence_lines.clear()
                in_fence = False
            else:
                flush_prose()
                fence_lines.append(line)
                in_fence = True
        elif in_fence:
            fence_lines.append(line)
        else:
            prose_lines.append(line)

    if fence_lines:
        units.append("\n".join(fence_lines))
    flush_prose()
    return units


class ExtractiveGenerator(Generator):
    """Answer by quoting the best matching source sentences with citations.

    Needs no model. Abstains when no sentence shares enough terms with the question.

    Args:
        max_sentences: Maximum sentences quoted.
        min_shared_terms: Minimum query terms a sentence must contain.
        min_overlap_ratio: Minimum share of query terms a sentence must contain.
    """

    def __init__(
        self,
        max_sentences: int = 2,
        *,
        min_shared_terms: int = 1,
        min_overlap_ratio: float = 0.0,
    ) -> None:
        if max_sentences <= 0:
            raise ValueError("max_sentences must be positive")
        if min_shared_terms <= 0:
            raise ValueError("min_shared_terms must be positive")
        if not 0.0 <= min_overlap_ratio <= 1.0:
            raise ValueError("min_overlap_ratio must be between 0 and 1")
        self.max_sentences = max_sentences
        self.min_shared_terms = min_shared_terms
        self.min_overlap_ratio = min_overlap_ratio

    def generate(self, question: str, prompt: str, results: Sequence[SearchResult]) -> str:
        query_terms = set(tokenize(question))
        if not query_terms:
            return NO_ANSWER
        required_terms = min(self.min_shared_terms, len(query_terms))
        candidates: list[tuple[int, int, int, str]] = []
        seen: set[str] = set()
        for source_number, result in enumerate(results, start=1):
            section_terms = set(tokenize(result.chunk.metadata.get("section", "")))
            for position, sentence in enumerate(_candidate_units(result.chunk.text)):
                if sentence in seen:
                    continue
                seen.add(sentence)
                sentence_terms = set(tokenize(sentence))
                direct_overlap = len(query_terms & sentence_terms)
                if direct_overlap == 0:
                    continue
                effective_overlap = len(query_terms & (sentence_terms | section_terms))
                coverage = effective_overlap / len(query_terms)
                strong_direct = direct_overlap >= max(3, self.min_shared_terms)
                if effective_overlap >= required_terms and (
                    coverage >= self.min_overlap_ratio or strong_direct
                ):
                    candidates.append((direct_overlap, source_number, position, sentence))
        if not candidates:
            return NO_ANSWER
        candidates.sort(key=lambda candidate: (-candidate[0], candidate[1], candidate[2]))
        selected = candidates[: self.max_sentences]
        return " ".join(f"{sentence} [{number}]" for _, number, _, sentence in selected)


def urllib_transport(
    url: str, headers: dict[str, str], payload: dict[str, Any], timeout: float
) -> dict[str, Any]:
    request = urllib.request.Request(
        url, data=json.dumps(payload).encode("utf-8"), headers=headers, method="POST"
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            raw = response.read(MAX_RESPONSE_BYTES + 1)
            if len(raw) > MAX_RESPONSE_BYTES:
                raise GenerationError(f"Response from {url} exceeded {MAX_RESPONSE_BYTES} bytes")
            parsed = json.loads(raw.decode("utf-8"))
    except urllib.error.URLError:
        raise
    except (ValueError, OSError, http.client.HTTPException) as error:
        raise GenerationError(f"Request to {url} returned an unusable response: {error}") from error
    if not isinstance(parsed, dict):
        raise GenerationError("API response must be a JSON object")
    return parsed


def urllib_stream_transport(
    url: str, headers: dict[str, str], payload: dict[str, Any], timeout: float
) -> Iterator[dict[str, Any]]:
    """POST ``payload`` and yield each JSON event of a server sent events response.

    Stops at the ``[DONE]`` marker. The whole stream is capped at the same byte limit
    as :func:`urllib_transport`.
    """
    request = urllib.request.Request(
        url, data=json.dumps(payload).encode("utf-8"), headers=headers, method="POST"
    )
    received = 0
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            for raw_line in response:
                received += len(raw_line)
                if received > MAX_RESPONSE_BYTES:
                    raise GenerationError(
                        f"Response from {url} exceeded {MAX_RESPONSE_BYTES} bytes"
                    )
                line = raw_line.decode("utf-8").strip()
                if not line.startswith("data:"):
                    continue
                data = line[len("data:") :].strip()
                if data == "[DONE]":
                    return
                event = json.loads(data)
                if not isinstance(event, dict):
                    raise GenerationError("Stream event must be a JSON object")
                yield event
    except urllib.error.URLError:
        raise
    except (ValueError, OSError, http.client.HTTPException) as error:
        raise GenerationError(
            f"Stream from {url} returned an unusable response: {error}"
        ) from error


def service_url(base_url: str) -> str:
    """Return the API root without a final slash.

    Error messages show this address, so a password or a key in it is refused.
    """
    parts = urllib.parse.urlsplit(base_url)
    if "@" in parts.netloc or parts.query:
        raise ValueError("The base URL cannot carry a password or a query. Use the API key instead")
    return base_url.rstrip("/")


def bearer(api_key: str) -> str:
    """Return the ``Authorization`` value for a key read from a file or the environment.

    A key saved with a line break makes the HTTP client raise an error that quotes the whole
    header, so spaces around it are removed and any other bad character is refused here.
    """
    key = api_key.strip()
    if not (key.isascii() and key.isprintable()):
        raise GenerationError("The API key has a character that an HTTP header cannot carry")
    return f"Bearer {key}"


class OpenAICompatibleGenerator(Generator):
    """Generate answers with any OpenAI compatible chat completions API.

    Args:
        model: Model name sent to the API.
        base_url: API root. Defaults to ``OPENAI_BASE_URL`` or the OpenAI endpoint.
        api_key: Defaults to ``OPENAI_API_KEY``.
        temperature: Sampling temperature.
        timeout: Request timeout in seconds.
        system_prompt: System message sent before the RAG prompt.
        transport: Replace the HTTP call of :meth:`generate`, mainly for tests.
        stream_transport: Replace the HTTP call of :meth:`stream`, mainly for tests.
    """

    def __init__(
        self,
        model: str,
        *,
        base_url: str | None = None,
        api_key: str | None = None,
        temperature: float = 0.0,
        timeout: float = 60.0,
        system_prompt: str = DEFAULT_SYSTEM_PROMPT,
        transport: Transport | None = None,
        stream_transport: StreamTransport | None = None,
    ) -> None:
        self.model = model
        self.base_url = service_url(
            base_url or os.environ.get("OPENAI_BASE_URL") or DEFAULT_BASE_URL
        )
        self.api_key = api_key if api_key is not None else os.environ.get("OPENAI_API_KEY")
        self.temperature = temperature
        self.timeout = timeout
        self.system_prompt = system_prompt
        self._transport = transport or urllib_transport
        self._stream_transport = stream_transport or urllib_stream_transport

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = bearer(self.api_key)
        return headers

    def build_payload(self, prompt: str) -> dict[str, Any]:
        """Return the JSON body sent to ``/chat/completions`` for ``prompt``."""
        return {
            "model": self.model,
            "temperature": self.temperature,
            "messages": [
                {"role": "system", "content": self.system_prompt},
                {"role": "user", "content": prompt},
            ],
        }

    def generate(self, question: str, prompt: str, results: Sequence[SearchResult]) -> str:
        url = f"{self.base_url}/chat/completions"
        try:
            data = self._transport(url, self._headers(), self.build_payload(prompt), self.timeout)
        except (urllib.error.URLError, TimeoutError) as error:
            raise GenerationError(f"Request to {url} failed: {error}") from error
        try:
            content = data["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as error:
            raise GenerationError(
                "The language model API returned an unexpected response"
            ) from error
        if not isinstance(content, str):
            raise GenerationError("The language model API returned no text content")
        return content.strip()

    def stream(self, question: str, prompt: str, results: Sequence[SearchResult]) -> Iterator[str]:
        """Yield answer pieces from the API's streaming mode as they arrive."""
        url = f"{self.base_url}/chat/completions"
        payload = {**self.build_payload(prompt), "stream": True}
        produced = False
        try:
            for event in self._stream_transport(url, self._headers(), payload, self.timeout):
                try:
                    choices = event["choices"]
                    delta = choices[0].get("delta", {}) if choices else {}
                    piece = delta.get("content")
                except (KeyError, IndexError, TypeError, AttributeError) as error:
                    raise GenerationError(
                        "The language model API returned an unexpected stream event"
                    ) from error
                if piece is None:
                    continue
                if not isinstance(piece, str):
                    raise GenerationError("The language model API streamed non text content")
                if piece:
                    produced = True
                    yield piece
        except (urllib.error.URLError, TimeoutError) as error:
            raise GenerationError(f"Request to {url} failed: {error}") from error
        if not produced:
            raise GenerationError("The language model API returned no text content")
