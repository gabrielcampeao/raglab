# Using raglab from code and over HTTP

The [README](../README.md) shows the command line. This page covers the Python API and the JSON API.

## Python

```python
from raglab import (
    BM25Retriever,
    ContextSanitizer,
    CrossTermReranker,
    DenseRetriever,
    ExtractiveGenerator,
    HashingEmbedder,
    HybridRetriever,
    JsonlTraceSink,
    MultiQueryRetriever,
    RAGPipeline,
    SemanticCache,
)
from raglab.integrations import QdrantVectorStore

qdrant_store = QdrantVectorStore(collection_name="sre_docs", location=":memory:")
hybrid = MultiQueryRetriever(
    HybridRetriever(
        [
            DenseRetriever(HashingEmbedder(dimensions=512), qdrant_store),
            BM25Retriever(),
        ]
    )
)

pipeline = RAGPipeline(
    retriever=hybrid,
    generator=ExtractiveGenerator(min_shared_terms=2, min_overlap_ratio=0.34),
    reranker=CrossTermReranker(),
    sanitizer=ContextSanitizer(drop_suspicious=True),
    cache=SemanticCache(similarity_threshold=0.90),
    trace_sink=JsonlTraceSink("traces/audit.jsonl"),
    mmr_lambda=0.65,
    max_context_tokens=260,
    markdown_aware=True,
    max_chars=340,
)
pipeline.ingest_directory("projects/incident_copilot/corpus")

answer = pipeline.ask(
    "What burn rate threshold pages Sev1 immediately?",
    filters={"kind": "architecture"},
)
print(answer.text)
print(answer.grounding.is_verified, answer.trace.cache_hit, answer.trace.total_ms)
```

`diagnose` answers a list of labeled questions and says which step lost each wrong answer, as `raglab diagnose` does on the command line:

```python
from raglab import diagnose, load_cases

report = diagnose(pipeline, load_cases("projects/incident_copilot/benchmark.json"))
print(report.summary())
print(report.fix_first, report.count("passage_missed"))
```

Keep the index current without rebuilding it from scratch. Ingesting a document again under the same id replaces its old chunks, and `remove` drops a document entirely. Both clear the semantic cache.

```python
from raglab import Document

pipeline.ingest([Document(id="runbooks/pg.md", text="# Postgres\nUse transaction pooling.")])
pipeline.remove(["runbooks/legacy.md"])
```

`save_index` and `load_index` keep the chunked corpus in a JSON file, so a restart skips reading and chunking the source files again. Loading rebuilds the retriever indexes from those chunks, and a bad file raises `IndexFileError` (a `ValueError`) while the pipeline keeps its current contents.

```python
pipeline.save_index("index/pipeline.json")

restored = RAGPipeline(markdown_aware=True)
restored.load_index("index/pipeline.json")
```

Every answer is checked against the sources it cites. By default a sentence passes when enough of its words and all of its numbers appear there, and `unsupported_claims` lists the ones that fail. Pass a detector to check meaning with a small local model instead (`pip install -e ".[lettucedetect]"`, Python 3.11 or newer):

```python
from raglab import RAGPipeline
from raglab.integrations import LettuceGroundingDetector

pipeline = RAGPipeline(detector=LettuceGroundingDetector())
pipeline.ingest_directory("projects/incident_copilot/corpus")

answer = pipeline.ask("What burn rate threshold pages Sev1 immediately?")
print(answer.grounding.is_verified, answer.grounding.unsupported_claims)
```

Wrap any stateless embedder in `CachedEmbedder` to keep passage vectors in a SQLite file. Reloading an index, or restarting the server with `--index-file`, then embeds nothing that was embedded before, which matters with neural models and paid APIs. The cache keeps one namespace per model, so switching models never mixes vectors.

```python
from raglab import CachedEmbedder, DenseRetriever, RAGPipeline
from raglab.integrations import SentenceTransformerEmbedder

embedder = CachedEmbedder(SentenceTransformerEmbedder(), "index/vectors.sqlite")
pipeline = RAGPipeline(DenseRetriever(embedder))
```

`HNSWVectorStore` can be saved to disk and loaded later, so a large graph does not need to be rebuilt on every start. The file is plain JSON, written atomically, and checked on load so a corrupt or edited file raises `ValueError` instead of producing a broken graph.

```python
from raglab import HNSWVectorStore

store.save("index/hnsw.json")
store = HNSWVectorStore.load("index/hnsw.json")
```

## HTTP

`raglab serve` starts a small JSON API next to the browser inspector. It binds to `127.0.0.1:8000` by default. Read routes have no authentication of their own, so put the server behind a reverse proxy that handles access before you expose it to a network.

| Method and path | Body | Returns |
| --- | --- | --- |
| `GET /healthz` | none | `{"status": "ok", "version": "2.0.0", "chunks": 36}` |
| `GET /` | none | The inspector page |
| `POST /v1/search` | `{"query": "...", "k": 3, "filters": {"kind": "runbook"}}` | `{"results": [...]}` with ranked chunks |
| `POST /v1/ask` | `{"question": "...", "k": 3, "filters": {...}}` | Answer, grounding report, trace and sources |
| `POST /v1/ingest` | `{"documents": [{"id": "...", "text": "...", "metadata": {...}}]}` | `{"chunks_added": 2, "total_chunks": 38}` |
| `POST /v1/remove` | `{"document_ids": ["..."]}` | `{"chunks_removed": 2, "total_chunks": 36}` |

`k` and `filters` are optional. `k` must be an integer from 1 to 50, and filter keys and values must be strings.

Add `"stream": true` to `/v1/ask` to receive the answer as server sent events. Each `delta` event carries a piece of text as the generator produces it, and a final `answer` event carries the same payload as the non streaming response, with grounding checked on the full text. If the model fails midway, the stream ends with an `error` event. Errors found before any text, such as an empty question, still answer `400`.

```bash
curl -N http://127.0.0.1:8000/v1/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "What burn rate pages Sev1?", "stream": true}'
```

```text
event: delta
data: {"text": "Page immediately (Sev1): "}

event: answer
data: {"question": "What burn rate pages Sev1?", "answer": "...", "grounding": {...}, "sources": [...]}
```

In Python, `RAGPipeline.ask_stream` yields the text pieces and then the final `Answer`.

The two write routes are off by default and answer `404` until you turn them on. Set a secret of at least 16 characters in `RAGLAB_WRITE_TOKEN` and start the server with `--allow-writes`. Every write request must then send that secret as a bearer token. One request accepts up to 100 documents, and a document id that already exists replaces the old version.

`--index-file` makes those changes survive a restart. On the first start the server builds the index from `--data` and saves it to that file. On later starts it loads the file and ignores `--data`, and every successful write saves the file again. If saving fails, the change is still live in memory and the route answers `500` so the caller knows the file is behind.

```bash
export RAGLAB_WRITE_TOKEN="$(python -c 'import secrets; print(secrets.token_urlsafe(32))')"
raglab serve --data projects/incident_copilot/corpus --allow-writes --index-file index.json

curl -s http://127.0.0.1:8000/v1/ingest \
  -H "Authorization: Bearer $RAGLAB_WRITE_TOKEN" \
  -H "Content-Type: application/json" \
  -d '{"documents": [{"id": "runbooks/redis.md", "text": "# Redis\nFlush only the affected keyspace."}]}'
```

```bash
curl -s http://127.0.0.1:8000/v1/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "What burn rate pages Sev1?", "filters": {"kind": "architecture"}}'
```

```json
{
  "question": "What burn rate pages Sev1?",
  "answer": "... Page immediately (Sev1): `14.4x` error budget burn over both `5 minutes` and `1 hour` ... [1]",
  "grounding": {"abstained": false, "cited_indices": [1], "invalid_citations": [], "grounded_sentences": 2, "total_sentences": 2, "grounded_ratio": 1.0, "unsupported_claims": [], "verified": true},
  "trace": {"retrieval_ms": 0.74, "rerank_ms": 0.0, "generation_ms": 0.12, "total_ms": 1.06, "candidates_retrieved": 2, "candidates_selected": 2, "context_tokens": 195, "cache_hit": false, "ranked_sources": ["architecture/slo_and_burn_rates.md", "architecture/slo_and_burn_rates.md"]},
  "sources": [{"chunk_id": "architecture/slo_and_burn_rates.md#1", "source": "architecture/slo_and_burn_rates.md", "section": "...", "score": 0.032787, "text": "..."}]
}
```

| Situation | Response |
| --- | --- |
| Invalid JSON, wrong field types, `k` out of range, body over 256 KiB, empty index, more than 100 documents | `400` with `{"error": "<reason>"}` |
| Write route called without the right bearer token | `401` |
| Write applied but `--index-file` could not be saved | `500` |
| Unknown path, or a write route while writes are off | `404` |
| Unexpected server failure | `500` with a generic message and no internal detail |
| Language model upstream down or malformed | `502` with a fixed message |
| More than 64 open connections | `503` |
| Headers not sent within 20 s, body not sent within 30 s, socket idle for 15 s | Connection closed |
