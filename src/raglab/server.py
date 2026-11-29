"""HTTP API and browser inspector."""

from __future__ import annotations

import base64
import contextlib
import hashlib
import hmac
import json
import queue
import socket
import sys
import threading
import time
from dataclasses import asdict
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from raglab._version import __version__
from raglab.generation import GenerationError
from raglab.models import Document
from raglab.pipeline import Answer, RAGPipeline

MAX_BODY_BYTES = 262_144
MAX_K = 50
REQUEST_TIMEOUT_SECONDS = 15.0
BODY_DEADLINE_SECONDS = 30.0
HEADER_DEADLINE_SECONDS = 20.0
MAX_CONNECTIONS = 64
STREAM_DEADLINE_SECONDS = 120.0
STREAM_MAX_CHARS = 8_000_000
MAX_DOCUMENTS_PER_REQUEST = 100
MIN_WRITE_TOKEN_LENGTH = 16
WRITE_ROUTES = ("/v1/ingest", "/v1/remove")

INSPECTOR_HTML = "\n".join(
    [
        "<!doctype html>",
        '<html lang="en">',
        "<head>",
        '<meta charset="utf-8">',
        '<meta name="viewport" content="width=device-width, initial-scale=1">',
        "<title>raglab Inspector</title>",
        "<style>",
        "  body { margin: 0; background: #0d1117; color: #e6edf3;",
        "    font-family: Segoe UI, Inter, system-ui, sans-serif; }",
        "  main { max-width: 920px; margin: 40px auto; padding: 0 20px; }",
        "  h1 { font-size: 26px; margin: 0 0 6px; }",
        "  p.sub { color: #8b949e; margin: 0 0 24px; font-size: 14px; }",
        "  .panel { background: #161b22; border: 1px solid #30363d;",
        "    border-radius: 12px; padding: 20px; margin-bottom: 18px; }",
        "  label { display: block; font-size: 12px; font-weight: 600;",
        "    color: #8b949e; margin-bottom: 6px; text-transform: uppercase; }",
        "  input { width: 100%; box-sizing: border-box; background: #0d1117;",
        "    color: #e6edf3; border: 1px solid #30363d; border-radius: 8px;",
        "    padding: 10px 12px; font-size: 14px; margin-bottom: 14px; }",
        "  button { background: #238636; color: #ffffff; border: 0;",
        "    border-radius: 8px; padding: 10px 18px; font-size: 14px;",
        "    font-weight: 600; cursor: pointer; }",
        "  button:hover { background: #2ea043; }",
        "  .meta { display: flex; gap: 14px; flex-wrap: wrap;",
        "    font-size: 12.5px; color: #8b949e; margin-top: 12px; }",
        "  .badge { padding: 2px 8px; border-radius: 999px;",
        "    font-weight: 600; font-size: 12px; }",
        "  .ok { background: rgba(46, 160, 67, 0.2); color: #3fb950; }",
        "  .warn { background: rgba(210, 153, 34, 0.2); color: #d29922; }",
        "  .src { border-top: 1px solid #21262d; padding-top: 10px;",
        "    margin-top: 10px; font-size: 13px; }",
        "  .code { font-family: ui-monospace, Consolas, monospace; color: #58a6ff; }",
        "</style>",
        "</head>",
        "<body>",
        "<main>",
        "  <h1>raglab Inspector</h1>",
        '  <p class="sub">Interactive retrieval, reranking, caching, and verification console.</p>',
        '  <div class="panel">',
        '    <label for="q">Question</label>',
        '    <input id="q" value="Workers emit SQLSTATE 53300. What is the immediate mitigation?">',
        '    <label for="f">Metadata filters (optional comma separated key=value)</label>',
        '    <input id="f" placeholder="kind=runbook, service=postgres">',
        '    <button id="run" type="button">Ask and verify</button>',
        "  </div>",
        '  <div id="out" class="panel" style="display:none"></div>',
        "</main>",
        "<script>{script}</script>",
        "</body>",
        "</html>",
    ]
)

_INSPECTOR_SCRIPT = "\n".join(
    [
        'document.getElementById("run").addEventListener("click", async () => {',
        '  const question = document.getElementById("q").value;',
        '  const rawFilters = document.getElementById("f").value.trim();',
        "  const filters = {};",
        "  if (rawFilters) {",
        '    for (const pair of rawFilters.split(",")) {',
        '      const idx = pair.indexOf("=");',
        "      if (idx > 0) filters[pair.slice(0, idx).trim()] = pair.slice(idx + 1).trim();",
        "    }",
        "  }",
        "  const payload = {",
        "    question,",
        "    filters: Object.keys(filters).length ? filters : null,",
        "    stream: true",
        "  };",
        '  const out = document.getElementById("out");',
        '  out.style.display = "block";',
        '  out.textContent = "";',
        '  const live = document.createElement("p");',
        '  live.style.lineHeight = "1.55";',
        "  out.appendChild(live);",
        "  let res;",
        "  try {",
        '    res = await fetch("/v1/ask", {',
        '      method: "POST",',
        '      headers: {"Content-Type": "application/json"},',
        "      body: JSON.stringify(payload)",
        "    });",
        "  } catch {",
        '    out.textContent = "Request failed";',
        "    return;",
        "  }",
        "  if (!res.ok) {",
        "    let failure = {};",
        "    try { failure = await res.json(); } catch {}",
        '    out.textContent = failure.error || "Request failed";',
        "    return;",
        "  }",
        "  const handle = (block) => {",
        '    let name = "";',
        '    let body = "";',
        '    for (const line of block.split("\\n")) {',
        '      if (line.startsWith("event: ")) name = line.slice(7);',
        '      else if (line.startsWith("data: ")) body += line.slice(6);',
        "    }",
        "    if (!body) return;",
        "    const message = JSON.parse(body);",
        '    if (name === "delta") live.textContent += message.text;',
        '    else if (name === "answer") render(message);',
        '    else if (name === "error") out.textContent = message.error;',
        "  };",
        "  const reader = res.body.getReader();",
        "  const decoder = new TextDecoder();",
        '  let buffer = "";',
        "  try {",
        "    while (true) {",
        "      const {value, done} = await reader.read();",
        "      if (done) break;",
        "      buffer += decoder.decode(value, {stream: true});",
        "      let cut;",
        '      while ((cut = buffer.indexOf("\\n\\n")) >= 0) {',
        "        handle(buffer.slice(0, cut));",
        "        buffer = buffer.slice(cut + 2);",
        "      }",
        "    }",
        "  } catch {",
        '    out.textContent = "Connection lost";',
        "  }",
        "});",
        "function render(data) {",
        '  const out = document.getElementById("out");',
        '  const cls = data.grounding.verified ? "ok" : "warn";',
        '  const lbl = data.grounding.abstained ? "abstained"',
        '    : (data.grounding.verified ? "verified" : "unverified");',
        "  const escMap = {'&': '&amp;', '<': '&lt;', '>': '&gt;',",
        "    '\"': '&quot;', \"'\": '&#39;'};",
        "  const esc = (s) => String(s).replace(/[&<>\"']/g, (c) => escMap[c]);",
        "  const t = data.trace;",
        '  let html = `<div><span class="badge ${cls}">${lbl}</span></div>`;',
        '  html += `<p style="line-height:1.55">${esc(data.answer)}</p>`;',
        '  html += `<div class="meta"><span>total: ${t.total_ms.toFixed(2)} ms</span>`',
        "    + `<span>retrieval: ${t.retrieval_ms.toFixed(2)} ms</span>`",
        "    + `<span>rerank: ${t.rerank_ms.toFixed(2)} ms</span>`",
        "    + `<span>gen: ${t.generation_ms.toFixed(2)} ms</span>`",
        "    + `<span>tokens: ${t.context_tokens}</span>`",
        "    + `<span>cache hit: ${t.cache_hit}</span></div>`;",
        "  for (const [i, s] of data.sources.entries()) {",
        '    const sec = s.section ? ` (${esc(s.section)})` : "";',
        '    html += `<div class="src"><div class="code">[${i + 1}] ${esc(s.source)}${sec}`',
        "      + ` | score ${s.score.toFixed(4)}</div>`",
        '      + `<div style="color:#8b949e;margin-top:4px">${esc(s.text)}</div></div>`;',
        "  }",
        "  out.innerHTML = html;",
        "}",
    ]
)

_SCRIPT_HASH = base64.b64encode(hashlib.sha256(_INSPECTOR_SCRIPT.encode("utf-8")).digest()).decode(
    "ascii"
)

INSPECTOR_HTML = INSPECTOR_HTML.replace("{script}", _INSPECTOR_SCRIPT)

INSPECTOR_CSP = (
    "default-src 'none'; "
    f"script-src 'sha256-{_SCRIPT_HASH}'; "
    "style-src 'unsafe-inline'; "
    "connect-src 'self'; "
    "base-uri 'none'; "
    "form-action 'none'; "
    "frame-ancestors 'none'"
)


def _parse_filters(raw: Any) -> dict[str, str] | None:
    if raw is None:
        return None
    if not isinstance(raw, dict):
        raise ValueError("'filters' must be a JSON object")
    parsed: dict[str, str] = {}
    for key, val in raw.items():
        if not isinstance(key, str) or not isinstance(val, str):
            raise ValueError("'filters' keys and values must be strings")
        parsed[key] = val
    return parsed


def _parse_k(raw: Any) -> int | None:
    if raw is None:
        return None
    if isinstance(raw, bool) or not isinstance(raw, int):
        raise ValueError("'k' must be an integer")
    if not 1 <= raw <= MAX_K:
        raise ValueError(f"'k' must be between 1 and {MAX_K}")
    return raw


def _require_text(body: dict[str, Any], field: str) -> str:
    value = body.get(field)
    if not isinstance(value, str):
        raise ValueError(f"'{field}' must be a string")
    return value


def _parse_documents(raw: Any) -> list[Document]:
    if not isinstance(raw, list) or not raw:
        raise ValueError("'documents' must be a non empty list")
    if len(raw) > MAX_DOCUMENTS_PER_REQUEST:
        raise ValueError(f"'documents' accepts at most {MAX_DOCUMENTS_PER_REQUEST} items")
    parsed: list[Document] = []
    seen: set[str] = set()
    for item in raw:
        if not isinstance(item, dict):
            raise ValueError("Each document must be a JSON object")
        doc_id = item.get("id")
        text = item.get("text")
        if not isinstance(doc_id, str) or not doc_id.strip():
            raise ValueError("Each document needs a non empty string 'id'")
        if not isinstance(text, str) or not text.strip():
            raise ValueError(f"Document '{doc_id}' needs a non empty string 'text'")
        if doc_id in seen:
            raise ValueError(f"Document '{doc_id}' appears more than once")
        seen.add(doc_id)
        metadata = item.get("metadata", {})
        if not isinstance(metadata, dict) or not all(
            isinstance(key, str) and isinstance(val, str) for key, val in metadata.items()
        ):
            raise ValueError(f"Document '{doc_id}' metadata must map strings to strings")
        parsed.append(Document(id=doc_id, text=text.strip(), metadata=dict(metadata)))
    return parsed


def _parse_document_ids(raw: Any) -> list[str]:
    if not isinstance(raw, list) or not raw:
        raise ValueError("'document_ids' must be a non empty list")
    if len(raw) > MAX_DOCUMENTS_PER_REQUEST:
        raise ValueError(f"'document_ids' accepts at most {MAX_DOCUMENTS_PER_REQUEST} items")
    if not all(isinstance(item, str) for item in raw):
        raise ValueError("'document_ids' must contain only strings")
    return list(raw)


def _answer_payload(answer: Answer) -> dict[str, Any]:
    return {
        "question": answer.question,
        "answer": answer.text,
        "grounding": {**asdict(answer.grounding), "verified": answer.grounding.is_verified},
        "trace": asdict(answer.trace),
        "sources": [
            {
                "chunk_id": item.chunk.id,
                "source": item.chunk.source,
                "section": item.chunk.metadata.get("section", ""),
                "score": round(item.score, 6),
                "text": item.chunk.text,
            }
            for item in answer.sources
        ],
    }


def _produce_stream(
    pipeline: RAGPipeline,
    lock: threading.Lock,
    question: str,
    k: int | None,
    filters: dict[str, str] | None,
    stop: threading.Event,
    deadline: float,
) -> queue.Queue[tuple[str, Any]]:
    items: queue.Queue[tuple[str, Any]] = queue.Queue()
    buffered = [0]

    def offer(entry: tuple[str, Any]) -> bool:
        if stop.is_set() or time.monotonic() > deadline:
            return False
        if isinstance(entry[1], str):
            buffered[0] += len(entry[1])
            if buffered[0] > STREAM_MAX_CHARS:
                items.put(("error", RuntimeError("The answer is too long to stream")))
                return False
        items.put(entry)
        return True

    def run() -> None:
        if not lock.acquire(timeout=max(deadline - time.monotonic(), 0.0)):
            offer(("error", RuntimeError("The server is busy, try again")))
            return
        try:
            if stop.is_set():
                return
            events = pipeline.ask_stream(question, k=k, filters=filters)
            try:
                for item in events:
                    if not offer(("item", item)):
                        return
            finally:
                events.close()
        except Exception as error:
            offer(("error", error))
        finally:
            lock.release()

    threading.Thread(target=run, name="raglab-stream", daemon=True).start()
    return items


_BUSY_BODY = b'{"error": "Server is too busy"}'
_BUSY_RESPONSE = (
    b"HTTP/1.1 503 Service Unavailable\r\n"
    b"Content-Type: application/json; charset=utf-8\r\n"
    + f"Content-Length: {len(_BUSY_BODY)}\r\n".encode("ascii")
    + b"X-Content-Type-Options: nosniff\r\n"
    b"Cache-Control: no-store\r\n"
    b"Connection: close\r\n\r\n" + _BUSY_BODY
)


class _BoundedHTTPServer(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, address: tuple[str, int], handler: Any, max_connections: int) -> None:
        super().__init__(address, handler)
        self._slots = threading.BoundedSemaphore(max_connections)

    def process_request(self, request: Any, client_address: Any) -> None:
        if not self._slots.acquire(blocking=False):
            with contextlib.suppress(OSError):
                request.setblocking(False)
                with contextlib.suppress(BlockingIOError):
                    request.recv(65_536)
                request.send(_BUSY_RESPONSE)
            self.shutdown_request(request)
            return
        try:
            super().process_request(request, client_address)
        except Exception:
            self._slots.release()
            raise

    def handle_error(self, request: Any, client_address: Any) -> None:
        error = sys.exc_info()[1]
        if isinstance(error, (OSError, ValueError)):
            return
        super().handle_error(request, client_address)

    def process_request_thread(self, request: Any, client_address: Any) -> None:
        try:
            super().process_request_thread(request, client_address)
        finally:
            self._slots.release()


def create_server(
    pipeline: RAGPipeline,
    host: str = "127.0.0.1",
    port: int = 8000,
    *,
    max_connections: int = MAX_CONNECTIONS,
    write_token: str | None = None,
    index_path: str | Path | None = None,
) -> ThreadingHTTPServer:
    """Build a threaded HTTP server for ``pipeline``. Call ``serve_forever`` to run it.

    Args:
        pipeline: Pipeline served by every route.
        host: Interface to bind.
        port: TCP port. 0 picks a free one.
        max_connections: Concurrent connections before answering 503.
        write_token: Enables ``/v1/ingest`` and ``/v1/remove`` behind this bearer token.
        index_path: Save the index here after every successful write.

    Raises:
        ValueError: If ``top_k`` is too large or the token is shorter than 16 characters.
    """
    if pipeline.top_k > MAX_K:
        raise ValueError(f"top_k must be at most {MAX_K} when serving over HTTP")
    if max_connections <= 0:
        raise ValueError("max_connections must be positive")
    if write_token is not None and len(write_token) < MIN_WRITE_TOKEN_LENGTH:
        raise ValueError(f"write_token must have at least {MIN_WRITE_TOKEN_LENGTH} characters")
    expected_auth = f"Bearer {write_token}".encode() if write_token is not None else None
    lock = threading.Lock()

    class _Handler(BaseHTTPRequestHandler):
        timeout = REQUEST_TIMEOUT_SECONDS
        _read_watchdog: threading.Timer | None = None

        def setup(self) -> None:
            super().setup()
            watchdog = threading.Timer(HEADER_DEADLINE_SECONDS, self._abort_slow_client)
            watchdog.daemon = True
            watchdog.start()
            self._read_watchdog = watchdog

        def _abort_slow_client(self) -> None:
            with contextlib.suppress(OSError):
                self.connection.shutdown(socket.SHUT_RDWR)

        def _stop_watchdog(self) -> None:
            if self._read_watchdog is not None:
                self._read_watchdog.cancel()
                self._read_watchdog = None

        def finish(self) -> None:
            self._stop_watchdog()
            super().finish()

        @property
        def route(self) -> str:
            return self.path.split("?", 1)[0]

        def _send_common_headers(self, content_type: str, length: int) -> None:
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(length))

        def end_headers(self) -> None:
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Referrer-Policy", "no-referrer")
            super().end_headers()

        def log_message(self, format: str, *args: object) -> None:
            return None

        def _send_json(self, status: int, payload: dict[str, Any]) -> None:
            raw = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self._send_common_headers("application/json; charset=utf-8", len(raw))
            self.end_headers()
            self.wfile.write(raw)

        def _read_json(self) -> dict[str, Any]:
            length = int(self.headers.get("Content-Length", "0"))
            if length <= 0 or length > MAX_BODY_BYTES:
                raise ValueError("Request body must be a non empty JSON object")
            deadline = time.monotonic() + BODY_DEADLINE_SECONDS
            received = bytearray()
            while len(received) < length:
                if time.monotonic() > deadline:
                    raise ValueError("Request body took too long to arrive")
                try:
                    piece = self.rfile.read1(min(65_536, length - len(received)))
                except TimeoutError as error:
                    raise ValueError("Request body took too long to arrive") from error
                if not piece:
                    raise ValueError("Request body ended early")
                received.extend(piece)
            self._stop_watchdog()
            body = json.loads(received.decode("utf-8"))
            if not isinstance(body, dict):
                raise ValueError("Request body must be a JSON object")
            return body

        def do_GET(self) -> None:
            self._stop_watchdog()
            if self.route == "/healthz":
                with lock:
                    count = len(pipeline.chunks)
                self._send_json(
                    HTTPStatus.OK,
                    {"status": "ok", "version": __version__, "chunks": count},
                )
                return
            if self.route == "/":
                raw = INSPECTOR_HTML.encode("utf-8")
                self.send_response(HTTPStatus.OK)
                self._send_common_headers("text/html; charset=utf-8", len(raw))
                self.send_header("Content-Security-Policy", INSPECTOR_CSP)
                self.send_header("X-Frame-Options", "DENY")
                self.end_headers()
                self.wfile.write(raw)
                return
            self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})

        def _authorized(self) -> bool:
            if expected_auth is None:
                return False
            supplied = self.headers.get("Authorization", "").encode("utf-8", "replace")
            return hmac.compare_digest(supplied, expected_auth)

        def _handle_write(self) -> None:
            body = self._read_json()
            with lock:
                if self.route == "/v1/ingest":
                    added = pipeline.ingest(_parse_documents(body.get("documents")))
                    result = {"chunks_added": added}
                else:
                    removed = pipeline.remove(_parse_document_ids(body.get("document_ids")))
                    result = {"chunks_removed": removed}
                total = len(pipeline.chunks)
                saved = True
                if index_path is not None:
                    try:
                        pipeline.save_index(index_path)
                    except OSError:
                        saved = False
            if not saved:
                self._send_json(
                    HTTPStatus.INTERNAL_SERVER_ERROR,
                    {"error": "The change is live but the index file could not be saved"},
                )
                return
            self._send_json(HTTPStatus.OK, {**result, "total_chunks": total})

        def _send_event(self, name: str, payload: dict[str, Any]) -> None:
            self.wfile.write(f"event: {name}\ndata: {json.dumps(payload)}\n\n".encode())
            self.wfile.flush()

        def _stream_events(
            self, first: Any, items: queue.Queue[tuple[str, Any]], deadline: float
        ) -> None:
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("X-Accel-Buffering", "no")
            self.send_header("Connection", "close")
            self.end_headers()
            self.close_connection = True
            kind, value = "item", first
            while True:
                if kind == "error":
                    message = (
                        "The language model service is unavailable"
                        if isinstance(value, GenerationError)
                        else "Internal server error"
                    )
                    self._send_event("error", {"error": message})
                    return
                if isinstance(value, Answer):
                    self._send_event("answer", _answer_payload(value))
                    return
                self._send_event("delta", {"text": value})
                try:
                    kind, value = items.get(timeout=max(deadline - time.monotonic(), 0.0))
                except queue.Empty:
                    self._send_event("error", {"error": "The answer took too long"})
                    return

        def do_POST(self) -> None:
            writes_enabled = expected_auth is not None
            if self.route in WRITE_ROUTES and writes_enabled:
                if not self._authorized():
                    self._stop_watchdog()
                    raw = json.dumps({"error": "Missing or invalid bearer token"}).encode()
                    self.send_response(HTTPStatus.UNAUTHORIZED)
                    self._send_common_headers("application/json; charset=utf-8", len(raw))
                    self.send_header("WWW-Authenticate", 'Bearer realm="raglab"')
                    self.send_header("Connection", "close")
                    self.end_headers()
                    self.wfile.write(raw)
                    self.close_connection = True
                    return
            elif self.route not in ("/v1/search", "/v1/ask"):
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})
                return
            try:
                if self.route in WRITE_ROUTES:
                    self._handle_write()
                    return
                body = self._read_json()
                filters = _parse_filters(body.get("filters"))
                k_val = _parse_k(body.get("k"))

                if self.route == "/v1/search":
                    query = _require_text(body, "query")
                    with lock:
                        results = pipeline.retrieve(query, k=k_val, filters=filters)
                    self._send_json(
                        HTTPStatus.OK,
                        {
                            "results": [
                                {
                                    "chunk_id": item.chunk.id,
                                    "source": item.chunk.source,
                                    "section": item.chunk.metadata.get("section", ""),
                                    "score": round(item.score, 6),
                                    "text": item.chunk.text,
                                }
                                for item in results
                            ]
                        },
                    )
                    return

                question = _require_text(body, "question")
                stream = body.get("stream", False)
                if not isinstance(stream, bool):
                    raise ValueError("'stream' must be a boolean")
                if stream:
                    deadline = time.monotonic() + STREAM_DEADLINE_SECONDS
                    stop = threading.Event()
                    items = _produce_stream(
                        pipeline, lock, question, k_val, filters, stop, deadline
                    )
                    try:
                        try:
                            kind, value = items.get(timeout=STREAM_DEADLINE_SECONDS)
                        except queue.Empty as error:
                            raise RuntimeError("The answer took too long") from error
                        if kind == "error":
                            raise value
                        self._stream_events(value, items, deadline)
                    finally:
                        stop.set()
                    return
                with lock:
                    answer = pipeline.ask(question, k=k_val, filters=filters)
                self._send_json(HTTPStatus.OK, _answer_payload(answer))
            except GenerationError:
                self._send_json(
                    HTTPStatus.BAD_GATEWAY,
                    {"error": "The language model service is unavailable"},
                )
            except (ValueError, RuntimeError) as error:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(error)})
            except OSError:
                raise
            except Exception:
                self._send_json(
                    HTTPStatus.INTERNAL_SERVER_ERROR, {"error": "Internal server error"}
                )

    return _BoundedHTTPServer((host, port), _Handler, max_connections)
