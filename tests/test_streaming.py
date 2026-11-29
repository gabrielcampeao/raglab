import json
import threading
import urllib.error
import urllib.request
from collections.abc import Iterator, Sequence
from typing import Any

import pytest

from raglab import Answer, Document, Generator, RAGPipeline, SearchResult, SemanticCache
from raglab.generation import GenerationError, OpenAICompatibleGenerator
from raglab.server import create_server

DOCS = [
    Document(id="pg.md", text="Switch PgBouncer to transaction pooling during saturation."),
    Document(id="redis.md", text="Flush only the affected Redis keyspace."),
]


class _PiecesGenerator(Generator):
    def __init__(self, pieces: Sequence[str], fail_after: int | None = None) -> None:
        self.pieces = list(pieces)
        self.fail_after = fail_after

    def generate(self, question: str, prompt: str, results: Sequence[SearchResult]) -> str:
        return "".join(self.pieces)

    def stream(self, question: str, prompt: str, results: Sequence[SearchResult]) -> Iterator[str]:
        for index, piece in enumerate(self.pieces):
            if self.fail_after is not None and index == self.fail_after:
                raise GenerationError("upstream dropped")
            yield piece


def _pipeline(generator: Generator, **kwargs: Any) -> RAGPipeline:
    pipeline = RAGPipeline(generator=generator, **kwargs)
    pipeline.ingest(DOCS)
    return pipeline


def test_ask_stream_yields_pieces_then_the_same_answer_as_ask() -> None:
    pieces = ["Switch PgBouncer ", "to transaction pooling ", "during saturation. [1]"]
    pipeline = _pipeline(_PiecesGenerator(pieces))
    items = list(pipeline.ask_stream("PgBouncer saturation"))

    assert items[:-1] == pieces
    final = items[-1]
    assert isinstance(final, Answer)
    expected = pipeline.ask("PgBouncer saturation")
    assert final.text == expected.text == "".join(pieces)
    assert final.grounding == expected.grounding
    assert final.sources == expected.sources


def test_ask_stream_uses_the_default_single_piece_stream_and_the_cache() -> None:
    cache = SemanticCache()
    pipeline = _pipeline(_PiecesGenerator(["Flush the Redis keyspace. [1]"]), cache=cache)
    first = list(pipeline.ask_stream("Redis keyspace"))
    second = list(pipeline.ask_stream("Redis keyspace"))
    assert second[0] == first[-1].text
    assert isinstance(second[1], Answer)
    assert second[1].trace.cache_hit is True
    assert len(second) == 2


def test_ask_stream_validates_before_producing_text() -> None:
    pipeline = RAGPipeline()
    with pytest.raises(RuntimeError, match="Ingest documents"):
        next(pipeline.ask_stream("anything"))
    with pytest.raises(ValueError, match="must not be empty"):
        next(_pipeline(_PiecesGenerator(["x"])).ask_stream("   "))


def _sse(*events: dict[str, Any] | str) -> Iterator[dict[str, Any]]:
    for event in events:
        if isinstance(event, str):
            yield {"choices": [{"delta": {"content": event}}]}
        else:
            yield event


def test_openai_stream_parses_deltas_and_sends_stream_flag() -> None:
    sent: dict[str, Any] = {}

    def transport(
        url: str, headers: dict[str, str], payload: dict[str, Any], timeout: float
    ) -> Iterator[dict[str, Any]]:
        sent.update(payload)
        return _sse(
            {"choices": [{"delta": {"role": "assistant"}}]}, "Hello", " world", {"choices": []}
        )

    generator = OpenAICompatibleGenerator("m", api_key="k", stream_transport=transport)
    assert list(generator.stream("q", "prompt", [])) == ["Hello", " world"]
    assert sent["stream"] is True


@pytest.mark.parametrize(
    "events",
    [
        [{"choices": [{"delta": {"content": 5}}]}],
        [{"nope": True}],
        [{"choices": [{"delta": {"role": "assistant"}}]}],
    ],
)
def test_openai_stream_rejects_bad_events(events: list[dict[str, Any]]) -> None:
    def transport(*args: Any) -> Iterator[dict[str, Any]]:
        return iter(events)

    generator = OpenAICompatibleGenerator("m", stream_transport=transport)
    with pytest.raises(GenerationError):
        list(generator.stream("q", "prompt", []))


def test_urllib_stream_transport_reads_server_sent_events() -> None:
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    from raglab.generation import urllib_stream_transport

    body = (
        b'data: {"choices": [{"delta": {"content": "Hi"}}]}\n\n'
        b": keep alive\n\n"
        b'data: {"choices": [{"delta": {"content": "!"}}]}\n\n'
        b"data: [DONE]\n\n"
        b'data: {"choices": [{"delta": {"content": "ignored"}}]}\n\n'
    )

    class _Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            self.rfile.read(int(self.headers["Content-Length"]))
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args: object) -> None:
            return None

    server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        url = f"http://127.0.0.1:{server.server_address[1]}/chat/completions"
        events = list(urllib_stream_transport(url, {}, {"stream": True}, 5))
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)
    assert [event["choices"][0]["delta"]["content"] for event in events] == ["Hi", "!"]


def _read_events(base: str, payload: dict[str, Any]) -> tuple[str, list[tuple[str, Any]]]:
    request = urllib.request.Request(
        f"{base}/v1/ask",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=5) as response:
        content_type = response.headers["Content-Type"]
        raw = response.read().decode("utf-8")
    events = []
    for block in raw.strip().split("\n\n"):
        lines = dict(line.split(": ", 1) for line in block.splitlines())
        events.append((lines["event"], json.loads(lines["data"])))
    return content_type, events


def _serve(pipeline: RAGPipeline) -> tuple[Any, threading.Thread, str]:
    server = create_server(pipeline, host="127.0.0.1", port=0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, thread, f"http://127.0.0.1:{server.server_address[1]}"


def test_server_streams_deltas_then_the_answer() -> None:
    pieces = ["Switch PgBouncer ", "to transaction pooling. [1]"]
    server, thread, base = _serve(_pipeline(_PiecesGenerator(pieces)))
    try:
        content_type, events = _read_events(base, {"question": "PgBouncer", "stream": True})
        assert content_type.startswith("text/event-stream")
        assert events[:-1] == [("delta", {"text": piece}) for piece in pieces]
        name, answer = events[-1]
        assert name == "answer"
        assert answer["answer"] == "".join(pieces)
        assert answer["sources"][0]["source"] == "pg.md"
        assert answer["grounding"]["verified"] is True
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def test_server_reports_errors_before_and_during_a_stream() -> None:
    server, thread, base = _serve(_pipeline(_PiecesGenerator(["one ", "two"], fail_after=1)))
    try:
        _, events = _read_events(base, {"question": "PgBouncer", "stream": True})
        assert events == [
            ("delta", {"text": "one "}),
            ("error", {"error": "The language model service is unavailable"}),
        ]
        for payload in ({"question": "  ", "stream": True}, {"question": "x", "stream": "yes"}):
            request = urllib.request.Request(
                f"{base}/v1/ask",
                data=json.dumps(payload).encode(),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with pytest.raises(urllib.error.HTTPError) as caught:
                urllib.request.urlopen(request, timeout=5)
            assert caught.value.code == 400
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def test_a_stalled_stream_reader_does_not_block_other_requests() -> None:
    import socket

    pieces = ["x" * 4096] * 2000
    server, thread, base = _serve(_pipeline(_PiecesGenerator(pieces)))
    port = server.server_address[1]
    body = json.dumps({"question": "PgBouncer", "stream": True}).encode()
    stalled = socket.create_connection(("127.0.0.1", port), timeout=5)
    try:
        stalled.sendall(
            b"POST /v1/ask HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\n"
            + f"Content-Length: {len(body)}\r\n\r\n".encode()
            + body
        )
        request = urllib.request.Request(
            f"{base}/v1/search",
            data=json.dumps({"query": "Redis keyspace"}).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(request, timeout=5) as response:
            assert response.status == 200
    finally:
        stalled.close()
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


class _SlowGenerator(_PiecesGenerator):
    def stream(self, question: str, prompt: str, results: Sequence[SearchResult]) -> Iterator[str]:
        import time

        for piece in self.pieces:
            time.sleep(0.05)
            yield piece


def test_a_disconnected_stream_stops_generation_and_frees_the_lock() -> None:
    import socket
    import time

    server, thread, base = _serve(_pipeline(_SlowGenerator(["word "] * 400)))
    port = server.server_address[1]
    body = json.dumps({"question": "PgBouncer", "stream": True}).encode()
    try:
        client = socket.create_connection(("127.0.0.1", port), timeout=5)
        client.sendall(
            b"POST /v1/ask HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\n"
            + f"Content-Length: {len(body)}\r\n\r\n".encode()
            + body
        )
        received = b""
        while b"event: delta" not in received:
            chunk = client.recv(4096)
            assert chunk
            received += chunk
        client.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, b"\x01\x00\x00\x00\x00\x00\x00\x00")
        client.close()

        started = time.monotonic()
        request = urllib.request.Request(
            f"{base}/v1/search",
            data=json.dumps({"query": "Redis keyspace"}).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(request, timeout=10) as response:
            assert response.status == 200
        assert time.monotonic() - started < 5
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)
