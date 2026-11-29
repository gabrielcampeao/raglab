from __future__ import annotations

import json
import threading
import urllib.error
import urllib.request
from typing import Any

import pytest

from raglab import CrossTermReranker, Document, ExtractiveGenerator, RAGPipeline
from raglab.cache import SemanticCache
from raglab.security import ContextSanitizer
from raglab.server import create_server


def _json_request(url: str, payload: dict[str, Any] | None = None) -> tuple[int, dict[str, Any]]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if payload is not None else {}
    method = "POST" if payload is not None else "GET"
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    with urllib.request.urlopen(req, timeout=5) as resp:
        return resp.status, json.loads(resp.read().decode("utf-8"))


def test_http_server_serves_health_inspector_search_and_verified_ask() -> None:
    pipeline = RAGPipeline(
        generator=ExtractiveGenerator(min_shared_terms=2, min_overlap_ratio=0.34),
        reranker=CrossTermReranker(),
        sanitizer=ContextSanitizer(),
        cache=SemanticCache(),
        markdown_aware=True,
    )
    pipeline.ingest(
        [
            Document(
                id="pg.md",
                text=(
                    "# Postgres saturation\n"
                    "## Mitigation\n"
                    "Switch PgBouncer pool_mode to transaction during SQLSTATE 53300."
                ),
                metadata={"source": "pg.md", "kind": "runbook"},
            )
        ]
    )

    server = create_server(pipeline, host="127.0.0.1", port=0)
    host, port = server.server_address[0], server.server_address[1]
    base = f"http://{host}:{port}"
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        status, health = _json_request(f"{base}/healthz")
        assert status == 200
        assert health["status"] == "ok"
        assert health["chunks"] == 1

        with urllib.request.urlopen(f"{base}/", timeout=5) as ui_resp:
            html = ui_resp.read().decode("utf-8")
            assert ui_resp.status == 200
            assert "raglab Inspector" in html
            assert "retrieval_ms" in html
            assert "rerank_ms" in html
            assert "generation_ms" in html
            assert "&quot;" in html
            assert "&#39;" in html

        status, search_body = _json_request(
            f"{base}/v1/search",
            {"query": "SQLSTATE 53300", "k": 1, "filters": {"kind": "runbook"}},
        )
        assert status == 200
        assert search_body["results"][0]["source"] == "pg.md"

        status, ask_body = _json_request(
            f"{base}/v1/ask",
            {
                "question": "How do we mitigate SQLSTATE 53300 PgBouncer saturation?",
                "filters": {"kind": "runbook"},
            },
        )
        assert status == 200
        assert "transaction" in ask_body["answer"]
        assert ask_body["grounding"]["verified"] is True
        assert ask_body["trace"]["cache_hit"] is False

        _, cached_body = _json_request(
            f"{base}/v1/ask",
            {
                "question": "How do we mitigate SQLSTATE 53300 PgBouncer saturation?",
                "filters": {"kind": "runbook"},
            },
        )
        assert cached_body["trace"]["cache_hit"] is True

        with pytest.raises(urllib.error.HTTPError) as exc_info:
            _json_request(f"{base}/v1/ask", {"question": "   "})
        assert exc_info.value.code == 400

        with pytest.raises(urllib.error.HTTPError) as exc_info:
            _json_request(f"{base}/v1/ask", {"question": None})
        assert exc_info.value.code == 400

        with pytest.raises(urllib.error.HTTPError) as exc_info:
            _json_request(f"{base}/v1/search", {"query": None})
        assert exc_info.value.code == 400

        with pytest.raises(urllib.error.HTTPError) as exc_info:
            _json_request(f"{base}/v1/search", {"query": "SQLSTATE", "k": True})
        assert exc_info.value.code == 400

        with pytest.raises(urllib.error.HTTPError) as exc_info:
            _json_request(f"{base}/v1/search", {"query": "SQLSTATE", "filters": {"kind": None}})
        assert exc_info.value.code == 400

        unknown_req = urllib.request.Request(f"{base}/v1/unknown", data=b"", method="POST")
        with pytest.raises(urllib.error.HTTPError) as exc_info:
            urllib.request.urlopen(unknown_req, timeout=5)
        assert exc_info.value.code == 404
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def test_http_server_returns_json_error_for_empty_pipeline() -> None:
    server = create_server(RAGPipeline(), host="127.0.0.1", port=0)
    host, port = server.server_address[0], server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        with pytest.raises(urllib.error.HTTPError) as exc_info:
            _json_request(f"http://{host}:{port}/v1/ask", {"question": "Hello?"})
        assert exc_info.value.code == 400
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def _start(pipeline: RAGPipeline) -> tuple[Any, threading.Thread, str]:
    server = create_server(pipeline, host="127.0.0.1", port=0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, thread, f"http://127.0.0.1:{server.server_address[1]}"


def test_http_server_rejects_out_of_range_k_and_sends_safety_headers() -> None:
    pipeline = RAGPipeline()
    pipeline.ingest([Document(id="a.md", text="PgBouncer pool_mode transaction.")])
    server, thread, base = _start(pipeline)
    try:
        for bad_k in (0, -3, 10_000):
            with pytest.raises(urllib.error.HTTPError) as exc_info:
                _json_request(f"{base}/v1/search", {"query": "pool", "k": bad_k})
            assert exc_info.value.code == 400

        with urllib.request.urlopen(f"{base}/healthz?probe=1", timeout=5) as resp:
            assert resp.status == 200
            assert resp.headers["X-Content-Type-Options"] == "nosniff"
            assert resp.headers["Cache-Control"] == "no-store"
        with urllib.request.urlopen(f"{base}/", timeout=5) as resp:
            csp = resp.headers["Content-Security-Policy"]
            assert "frame-ancestors 'none'" in csp
            assert "connect-src 'self'" in csp
        assert server.RequestHandlerClass.timeout is not None
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def test_inspector_csp_hash_matches_inline_script_body() -> None:
    import base64
    import hashlib
    import re

    from raglab.server import INSPECTOR_CSP, INSPECTOR_HTML

    body = re.search(r"<script>(.*?)</script>", INSPECTOR_HTML, re.DOTALL)
    assert body is not None
    digest = base64.b64encode(hashlib.sha256(body.group(1).encode("utf-8")).digest()).decode()
    assert f"'sha256-{digest}'" in INSPECTOR_CSP


def test_create_server_rejects_oversized_default_k() -> None:
    with pytest.raises(ValueError):
        create_server(RAGPipeline(top_k=500), host="127.0.0.1", port=0)


def test_stdlib_error_pages_carry_safety_headers() -> None:
    server, thread, base = _start(RAGPipeline())
    try:
        req = urllib.request.Request(f"{base}/", method="PUT")
        with pytest.raises(urllib.error.HTTPError) as exc_info:
            urllib.request.urlopen(req, timeout=5)
        assert exc_info.value.code == 501
        assert exc_info.value.headers["X-Content-Type-Options"] == "nosniff"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def test_http_server_maps_generation_error_to_bad_gateway() -> None:
    from raglab.generation import GenerationError, Generator

    class _Down(Generator):
        def generate(self, question: str, prompt: str, results: Any) -> str:
            raise GenerationError("upstream down")

    pipeline = RAGPipeline(generator=_Down())
    pipeline.ingest([Document(id="a.md", text="PgBouncer pool_mode transaction.")])
    server, thread, base = _start(pipeline)
    try:
        with pytest.raises(urllib.error.HTTPError) as exc_info:
            _json_request(f"{base}/v1/ask", {"question": "pool mode?"})
        assert exc_info.value.code == 502
        assert "upstream down" not in exc_info.value.read().decode("utf-8")
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def test_http_server_caps_concurrent_connections_and_body_deadline() -> None:
    import socket
    import time

    from raglab import server as server_module

    pipeline = RAGPipeline()
    pipeline.ingest([Document(id="a.md", text="PgBouncer pool_mode transaction.")])
    server = create_server(pipeline, host="127.0.0.1", port=0, max_connections=1)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    port = server.server_address[1]
    try:
        slow = socket.create_connection(("127.0.0.1", port), timeout=5)
        slow.sendall(b"POST /v1/search HTTP/1.1\r\nHost: x\r\nContent-Length: 100\r\n\r\n{")
        time.sleep(0.3)
        with pytest.raises((urllib.error.URLError, ConnectionError)) as exc_info:
            _json_request(f"http://127.0.0.1:{port}/healthz")
        if isinstance(exc_info.value, urllib.error.HTTPError):
            assert exc_info.value.code == 503
        slow.close()
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)
    assert server_module.BODY_DEADLINE_SECONDS > 0


def test_http_server_drops_clients_that_trickle_headers(monkeypatch: pytest.MonkeyPatch) -> None:
    import socket
    import time

    from raglab import server as server_module

    monkeypatch.setattr(server_module, "HEADER_DEADLINE_SECONDS", 0.3)
    server, thread, _base = _start(RAGPipeline())
    port = server.server_address[1]
    try:
        slow = socket.create_connection(("127.0.0.1", port), timeout=5)
        slow.sendall(b"GET /healthz HTTP/1.1\r\nHost: x\r\n")
        time.sleep(0.8)
        slow.settimeout(2)
        try:
            data = slow.recv(1024)
        except ConnectionError:
            data = b""
        assert data == b"" or b"200" not in data.split(b"\r\n", 1)[0]
        slow.close()
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def test_http_server_stays_quiet_when_clients_disconnect(
    capsys: pytest.CaptureFixture[str],
) -> None:
    import socket

    server, thread, base = _start(RAGPipeline())
    port = server.server_address[1]
    try:
        client = socket.create_connection(("127.0.0.1", port), timeout=5)
        crlf = bytes((13, 10))
        client.sendall(b"POST /v1/search HTTP/1.1" + crlf + b"Content-Length: 50" + crlf * 2)
        client.close()
        _json_request(f"{base}/healthz")
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)
    assert "Traceback" not in capsys.readouterr().err


def test_http_server_answers_500_without_leaking_internal_errors() -> None:
    class _BrokenPipeline(RAGPipeline):
        def retrieve(self, *args: Any, **kwargs: Any) -> Any:
            raise KeyError("secret internal detail")

    server, thread, base = _start(_BrokenPipeline())
    try:
        with pytest.raises(urllib.error.HTTPError) as exc_info:
            _json_request(f"{base}/v1/search", {"query": "anything"})
        assert exc_info.value.code == 500
        body = exc_info.value.read().decode("utf-8")
        assert "secret" not in body
        assert json.loads(body) == {"error": "Internal server error"}
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


WRITE_TOKEN = "s3cret-token-for-tests"


def _start_writable(pipeline: RAGPipeline) -> tuple[Any, threading.Thread, str]:
    server = create_server(pipeline, host="127.0.0.1", port=0, write_token=WRITE_TOKEN)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, thread, f"http://127.0.0.1:{server.server_address[1]}"


def _post(url: str, payload: Any, token: str | None) -> tuple[int, dict[str, Any]]:
    headers = {"Content-Type": "application/json"}
    if token is not None:
        headers["Authorization"] = f"Bearer {token}"
    req = urllib.request.Request(
        url, data=json.dumps(payload).encode("utf-8"), headers=headers, method="POST"
    )
    try:
        with urllib.request.urlopen(req, timeout=5) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as error:
        return error.code, json.loads(error.read().decode("utf-8"))


def test_write_routes_are_hidden_without_a_token() -> None:
    server, thread, base = _start(RAGPipeline())
    try:
        status, _ = _post(
            f"{base}/v1/ingest", {"documents": [{"id": "a", "text": "b"}]}, WRITE_TOKEN
        )
        assert status == 404
        status, _ = _post(f"{base}/v1/remove", {"document_ids": ["a"]}, WRITE_TOKEN)
        assert status == 404
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def test_write_routes_ingest_and_remove_with_a_valid_token() -> None:
    pipeline = RAGPipeline(cache=SemanticCache())
    server, thread, base = _start_writable(pipeline)
    try:
        doc = {"id": "refunds.md", "text": "Refunds over five hundred dollars need approval."}
        for token in (None, "wrong-token-of-enough-length", WRITE_TOKEN + "x"):
            status, body = _post(f"{base}/v1/ingest", {"documents": [doc]}, token)
            assert status == 401
            assert body == {"error": "Missing or invalid bearer token"}
        assert pipeline.chunks == ()

        status, body = _post(
            f"{base}/v1/ingest",
            {"documents": [{**doc, "metadata": {"team": "billing"}}]},
            WRITE_TOKEN,
        )
        assert status == 200
        assert body == {"chunks_added": 1, "total_chunks": 1}
        status, body = _post(f"{base}/v1/search", {"query": "refunds approval"}, None)
        assert body["results"][0]["source"] == "refunds.md"

        status, body = _post(f"{base}/v1/ingest", {"documents": [doc]}, WRITE_TOKEN)
        assert body == {"chunks_added": 1, "total_chunks": 1}

        status, body = _post(f"{base}/v1/remove", {"document_ids": ["refunds.md"]}, WRITE_TOKEN)
        assert status == 200
        assert body == {"chunks_removed": 1, "total_chunks": 0}
        status, body = _post(f"{base}/v1/search", {"query": "refunds"}, None)
        assert status == 400
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


@pytest.mark.parametrize(
    ("route", "payload"),
    [
        ("/v1/ingest", {}),
        ("/v1/ingest", {"documents": []}),
        ("/v1/ingest", {"documents": [{"id": "", "text": "x"}]}),
        ("/v1/ingest", {"documents": [{"id": "a", "text": "   "}]}),
        ("/v1/ingest", {"documents": [{"id": "a", "text": "x", "metadata": {"k": 1}}]}),
        ("/v1/ingest", {"documents": [{"id": "a", "text": "x"}, {"id": "a", "text": "y"}]}),
        ("/v1/ingest", {"documents": [{"id": str(n), "text": "x"} for n in range(101)]}),
        ("/v1/ingest", {"documents": ["text"]}),
        ("/v1/remove", {"document_ids": []}),
        ("/v1/remove", {"document_ids": [1]}),
    ],
)
def test_write_routes_reject_malformed_bodies(route: str, payload: dict[str, Any]) -> None:
    pipeline = RAGPipeline()
    server, thread, base = _start_writable(pipeline)
    try:
        status, body = _post(f"{base}{route}", payload, WRITE_TOKEN)
        assert status == 400
        assert "error" in body
        assert pipeline.chunks == ()
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def test_create_server_rejects_short_write_token() -> None:
    with pytest.raises(ValueError, match="write_token"):
        create_server(RAGPipeline(), port=0, write_token="short")


def test_write_routes_persist_to_the_index_file(tmp_path: Any) -> None:
    target = tmp_path / "index.json"
    pipeline = RAGPipeline()
    server = create_server(
        pipeline, host="127.0.0.1", port=0, write_token=WRITE_TOKEN, index_path=target
    )
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{server.server_address[1]}"
    try:
        doc = {"id": "a.md", "text": "Badges expire after nine days."}
        status, _ = _post(f"{base}/v1/ingest", {"documents": [doc]}, WRITE_TOKEN)
        assert status == 200
        restored = RAGPipeline()
        assert restored.load_index(target) == 1

        target.unlink()
        target.mkdir()
        status, body = _post(f"{base}/v1/remove", {"document_ids": ["a.md"]}, WRITE_TOKEN)
        assert status == 500
        assert "could not be saved" in body["error"]
        assert pipeline.chunks == ()
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)
