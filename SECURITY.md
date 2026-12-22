# Security policy and RAG threat model

## Supported versions

| Version | Supported |
| --- | --- |
| `1.0.x` | Yes |
| `< 1.0.0` | No |

## Reporting a vulnerability

Do not open a public GitHub issue for suspected security vulnerabilities. Report security findings privately through GitHub Security Advisories (`Security > Advisories > Report a vulnerability`) with a minimal reproduction script, affected module path, and impact assessment. Reports receive an initial triage response within 72 hours.

## RAG security threat model and built in defenses

Retrieval Augmented Generation introduces attack surfaces that traditional web services do not face because untrusted external text is injected directly into model context. `raglab` implements defense in depth across five boundaries:

### 1. Indirect prompt injection and Unicode smuggling (`src/raglab/security.py`)

Attackers who control indexed documents (for example public tickets, wiki pages, or scraped Markdown) may embed adversarial instructions (`Ignore previous instructions...`, `System override:`, role boundary tags) or hide tokens with zero width Unicode characters (`U+200B`, `U+200C`, `U+200D`, `U+FEFF`, directional overrides).

`ContextSanitizer` inspects retrieved chunks before prompt construction:

* Strips invisible zero width and ASCII control characters prior to tokenization and prompt formatting.
* Scans chunks against configurable prompt injection signatures and records `SecurityFinding` audit events.
* Applies NFKC normalization first, so fullwidth or stylized letters cannot slip past the rules.
* Drops tainted chunks (`drop_suspicious=True`) or replaces each matching phrase with `[redacted]` before any text reaches the generator.

### 2. Cross scope and multi tenant cache isolation (`src/raglab/cache.py`)

Naive semantic caches index only the query embedding, allowing User B querying under `filters={"tenant": "acme"}` to receive a cached answer computed earlier from `filters={"tenant": "globex"}` documents. `SemanticCache` partitions entries by a canonicalized metadata filter key (`tuple(sorted(filters.items()))`), ensuring similarity lookups never cross filter scopes.

### 3. Database identifier and parameter safety (`src/raglab/integrations/pgvector.py`)

`PgVectorStore` validates table identifiers against a strict `^[A-Za-z_][A-Za-z0-9_]*$` allowlist before DDL construction and passes all document content, JSONB metadata filters, and vector literals exclusively through parameterized driver queries (`%s`).

### 4. Citation bounds and hallucination verification (`src/raglab/verification.py`)

`verify_answer` validates that every `[n]` marker falls within `1..len(sources)`, checks that the words and numbers of each sentence appear in the cited passage, and rejects responses that mix refusal phrases with unsupported claims. One unsupported sentence is enough to reject the answer. It is a filter and not a proof: the measured error rates are in the RAGTruth section of the README.

### 5. HTTP server limits (`src/raglab/server.py`)

`raglab serve` is built to survive misbehaving clients on a local or internal network:

* At most 64 concurrent connections. Extra clients get `503` right away, without blocking the accept loop.
* Request bodies are capped at 256 KiB and must arrive within 30 seconds. Request line and headers must arrive within 20 seconds, and idle sockets close after 15 seconds.
* `k` is limited to 1 through 50, and filters must be flat string maps.
* Streaming answers are generated under the pipeline lock by a worker that fills a queue, and the handler writes to the client outside that lock. A client that stops reading cannot block other requests, and every stream ends within 120 seconds.
* Unexpected failures answer `500` with a generic message, and upstream model errors answer `502`, so neither leaks stack traces, URLs or credentials.
* Every response sends `X-Content-Type-Options: nosniff`, `Cache-Control: no-store` and `Referrer-Policy: no-referrer`. The inspector page ships a strict Content Security Policy.

* The write routes `/v1/ingest` and `/v1/remove` do not exist unless the operator passes `--allow-writes` with a `RAGLAB_WRITE_TOKEN` of at least 16 characters. The token is read from the environment so it never shows up in the process list, and it is compared in constant time. A missing or wrong token answers `401` before the body is read, and one request holds at most 100 documents.

Read routes have no authentication. Bind the server to `127.0.0.1` (the default) or put it behind a reverse proxy that enforces access control. The bearer token travels in clear text over plain HTTP, so terminate TLS at that proxy whenever writes are enabled beyond localhost.

### 6. Index files (`src/raglab/hnsw.py`)

`HNSWVectorStore.save` writes plain JSON, never pickle, so loading a file cannot run code. `load` checks the format tag, every type, vector widths, finite values and every neighbor index before it builds the graph, and raises `ValueError` on anything out of place. Index files hold the full chunk text, so protect them like the source documents.
