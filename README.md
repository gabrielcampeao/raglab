<div align="center">
  <img src="docs/assets/raglab_logo.svg" alt="raglab mark" width="124" height="124" />
  <h1>Raglab</h1>
  <p><strong>Answers questions from your own documents, cites the source of each sentence and checks the answer against it.<br/>Plain Python, nothing else to install.</strong></p>
  <p>
    <a href="https://github.com/gabrielcampeao/raglab/releases/tag/v1.0.0"><img src="https://img.shields.io/badge/release-v1.0.0-0969da?style=flat" alt="Release v1.0.0" /></a>
    <a href="https://github.com/gabrielcampeao/raglab/actions/workflows/ci.yml"><img src="https://github.com/gabrielcampeao/raglab/actions/workflows/ci.yml/badge.svg?branch=main" alt="CI status" /></a>
    <a href="pyproject.toml"><img src="https://img.shields.io/badge/python-3.10%20to%203.13-0969da?style=flat" alt="Python 3.10 to 3.13" /></a>
    <a href="pyproject.toml"><img src="https://img.shields.io/badge/runtime%20dependencies-0-2da44e?style=flat" alt="Zero runtime dependencies" /></a>
  </p>
  <p>
    <a href="#try-it-in-one-minute">Try it</a> ·
    <a href="#5-quick-start">More commands</a> ·
    <a href="#7-http-api">HTTP API</a> ·
    <a href="SECURITY.md">Security</a> ·
    <a href="#1-two-stage-rag-architecture">Architecture</a> ·
    <a href="#3-empirical-benchmarks-and-ablation-charts">Benchmarks</a> ·
    <a href="docs/advanced_rag_patterns.md">Studies</a> ·
    <a href="CONTRIBUTING.md">Contributing</a>
  </p>
</div>

<br />

A program that answers from company documents fails in two ways: it reads the wrong page, or it makes the answer up. `raglab` is a small engine for studying and fixing both. You can follow a question from the document to the cited answer, change any step and measure what the change did.

## Try it in one minute

No API key, no model to download and no database:

```bash
git clone https://github.com/gabrielcampeao/raglab.git
cd raglab
python -m venv .venv && source .venv/bin/activate    # Windows: .venv\Scripts\activate
pip install -e .

raglab ask "Workers emit SQLSTATE 53300 on Postgres connections. What is the immediate mitigation?" \
  --data projects/incident_copilot/corpus --markdown --rerank --mmr 0.65
```

```text
Answer:
Checkout and ledger workers emit `SQLSTATE 53300` (`too many connections for role atlas_app`)
and p99 write latency climbs past 1200 milliseconds. [1] Switch PgBouncer `pool_mode` to
`transaction` on the affected pool and cap `default_pool_size` at 60 per primary core group so
background workers cannot starve checkout writes. [2]

Sources:
  [1] runbooks/postgres_pool_saturation.md (... > Symptoms and paging alerts) (score 0.7250)
  [2] runbooks/postgres_pool_saturation.md (... > Immediate mitigation) (score 0.5897)
  [3] runbooks/kubernetes_oomkilled.md (... > Immediate mitigation) (score 0.4339)
```

Ask it something the documents do not cover, such as `"Who won the 2022 World Cup?"`, and it says it could not find an answer. Point `--data` at a folder of your own `.md` or `.txt` files to try it on them.

## What it does well, and what it does not

| Question | Measured result | Where |
| --- | --- | --- |
| Does it find the right document? | nDCG@10 of 0.670 with BM25 and 0.713 with a small neural model, in line with the published scores | [SciFact](#public-beir-benchmark), 300 public questions |
| Does it catch a made up answer? | 134 of 160 caught. It also rejects 281 of 715 good answers | [RAGTruth](#finding-invented-answers-on-ragtruth), answers marked by people |
| Is the answer right without a language model? | 8 of 20 | [example system](#pipeline-stage-ablation) |
| Does it refuse when the documents do not say? | 4 of 4 questions about something unrelated, but only 1 of 12 about a missing detail of something they do cover | [example system](#pipeline-stage-ablation) |

The third row is low because the built in generator only copies sentences from the documents. Connect a language model with `OpenAICompatibleGenerator` to get written answers. That setup is supported and has not been measured here.

**Good for** learning how these systems work, comparing search settings on your own documents, and small internal tools. **Not for** a large public service: a framework with a bigger community, such as LlamaIndex or Haystack, is the safer choice there.

## What is inside

* **Retrieval:** BM25, dense vectors, hybrid fusion (RRF), a pure Python HNSW index, multi hop entity graph search, HyDE, query decomposition and small to big parent and child chunks.
* **Answer quality:** lexical reranking, Maximal Marginal Relevance, token budgeted prompts, citation checks, abstention on out of scope questions and a Corrective RAG loop that rewrites the query or relaxes filters when the first answer does not hold up.
* **Safety:** prompt injection and Unicode smuggling filters, a semantic cache isolated per filter scope, and an HTTP server with connection, body, header and time limits.
* **Production adapters (optional):** Qdrant, PostgreSQL with `pgvector`, Chroma, OpenAI compatible and Ollama embeddings, and Cohere compatible rerankers.

The code is typed with `mypy --strict`, every query records how long each stage took, and every number in this README comes from a benchmark script you can rerun.

[projects/incident_copilot](projects/incident_copilot/README.md) is the example system: an on call assistant for a fictional payment platform (`Atlas Pay`) that answers from runbooks, postmortems and architecture records.

### Sister projects

| Project | What it answers |
| --- | --- |
| **raglab** (this one) | Is the answer in my documents, and is it supported? |
| [guardrails](https://github.com/gabrielcampeao/guardrails) | How do I stop an attack while the agent runs? |
| [feint](https://github.com/gabrielcampeao/feint) | How often does an attack on my agent work? |
| [llm-finetuning-lora](https://github.com/gabrielcampeao/llm-finetuning-lora) | Can a small model learn my task on one cheap GPU? |

## 1. Two stage RAG architecture

![Two stage RAG architecture in raglab](docs/assets/architecture_overview.svg)

A reliable RAG pipeline separates candidate recall from top k precision and treats generation as an untrusted consumer of retrieved passages. `raglab` executes structural indexing offline and runs a verified funnel on every query.

| Stage | Responsibility | Core module |
| --- | --- | --- |
| 1. Document ingestion | Loads `.md` and `.txt` corpora and merges optional `metadata.json` facets (`kind`, `service`) | [documents.py](src/raglab/documents.py) |
| 2. Markdown & hierarchy | Tracks ATX heading breadcrumbs (`chunking.py`) and decouples search vs context windows via `ParentChildRetriever` | [chunking.py](src/raglab/chunking.py), [parent_child.py](src/raglab/parent_child.py) |
| 3. Query transforms & cache | Supports acronym RRF, compound `SubQuestionDecomposer`, `HyDERetriever`, multi turn `ConversationalRAG`, and `SemanticCache` | [query.py](src/raglab/query.py), [conversation.py](src/raglab/conversation.py), [cache.py](src/raglab/cache.py) |
| 4. Prefiltered Hybrid, HNSW & Graph | Evaluates metadata predicates before top k truncation across `HNSWVectorStore`, `EntityGraphRetriever`, `Qdrant`, `pgvector`, `Chroma`, `Memory`, and `BM25` | [hnsw.py](src/raglab/hnsw.py), [graph.py](src/raglab/graph.py), [retrievers.py](src/raglab/retrievers.py) |
| 5. Security sanitization | Strips invisible Unicode smuggling characters and drops or scrubs indirect prompt injection payloads | [security.py](src/raglab/security.py) |
| 6. Reranking & MMR | Rescores candidates via `CrossTermReranker` or `CohereCompatibleReranker` and suppresses duplicate siblings via `diversify_mmr` | [reranking.py](src/raglab/reranking.py), [rerankers.py](src/raglab/integrations/rerankers.py) |
| 7. Budgeted prompting & Corrective RAG | Packs chunks within `max_context_tokens`, applies `reorder_lost_in_middle`, verifies `[n]` citations, and loops rewrites or filter relaxation via `CorrectiveRAG` | [prompting.py](src/raglab/prompting.py), [verification.py](src/raglab/verification.py), [corrective.py](src/raglab/corrective.py) |
| 8. Telemetry & HTTP inspector | Exports `JsonlTraceSink` spans and serves `/v1/ask`, `/v1/search`, `/healthz`, and the browser inspector console | [telemetry.py](src/raglab/telemetry.py), [server.py](src/raglab/server.py) |

For mathematical derivations and research studies, read [docs/how_rag_works.md](docs/how_rag_works.md), [docs/advanced_rag_patterns.md](docs/advanced_rag_patterns.md), and [docs/evaluation_and_failure_taxonomy.md](docs/evaluation_and_failure_taxonomy.md).

![Evolution of RAG paradigms](docs/assets/advanced_rag_taxonomy.svg)

## 2. Production ecosystem integrations

![Production RAG ecosystem map](docs/assets/ecosystem_tooling_map.svg)

`src/raglab/integrations` connects the core pipeline to common vector databases, embedding servers, and neural rerankers through the `VectorStore`, `Embedder`, and `Reranker` interfaces:

| Component | Integration class | Capabilities |
| --- | --- | --- |
| **Qdrant** | [QdrantVectorStore](src/raglab/integrations/qdrant.py) | Runs in memory (`:memory:`), embedded on disk, or against Qdrant Server / Cloud via `query_points`, deterministic UUID5 upserts, and native `Filter` + `FieldCondition` payload pushdown |
| **PostgreSQL + pgvector** | [PgVectorStore](src/raglab/integrations/pgvector.py) | Provisions `vector` extension, `HNSW` index (`vector_cosine_ops`), `GIN` JSONB index (`jsonb_path_ops`), `<=>` cosine search, and `@>` metadata prefiltering |
| **Chroma** | [ChromaVectorStore](src/raglab/integrations/chroma.py) | Supports `EphemeralClient`, `PersistentClient`, and `HttpClient` with cosine HNSW space and compound `$and` / `$eq` filters |
| **OpenAI / vLLM / LiteLLM Embeddings** | [OpenAIEmbedder](src/raglab/integrations/embeddings.py) | Calls `/v1/embeddings` (`text-embedding-3-small`, `text-embedding-3-large`, `BAAI/bge-m3`) with Matryoshka `dimensions` support |
| **Ollama Local Embeddings** | [OllamaEmbedder](src/raglab/integrations/embeddings.py) | Calls `/api/embed` for local `nomic-embed-text` and `mxbai-embed-large` models |
| **Local neural models** | [SentenceTransformerEmbedder, CrossEncoderReranker](src/raglab/integrations/sentence_transformers.py) | Runs `BAAI/bge-small-en-v1.5` embeddings and `cross-encoder/ms-marco-MiniLM-L-6-v2` reranking on your machine with `pip install -e ".[sentence-transformers]"`, loaded lazily so the core stays dependency free |
| **LettuceDetect** | [LettuceGroundingDetector](src/raglab/integrations/lettucedetect.py) | Checks answers against their sources with a 17M parameter token classifier on CPU, with `pip install -e ".[lettucedetect]"` |
| **Cohere / TEI / vLLM Rerank** | [CohereCompatibleReranker](src/raglab/integrations/rerankers.py) | Calls `/rerank` cross encoder endpoints (`rerank-v3.5`, `bge-reranker-v2-m3`) over first stage candidate pools |
| **Docker Infrastructure** | [deploy/compose.yaml](deploy/compose.yaml) | Ready to run local stack with `qdrant/qdrant`, `pgvector/pgvector:pg16`, and `ollama/ollama` |

Every adapter except the remote APIs is tested in CI against the real backend: Qdrant and PostgreSQL with pgvector run as service containers, and Chroma runs through its persistent client.

Read [docs/ecosystem_and_tools.md](docs/ecosystem_and_tools.md) for HNSW memory sizing formulas, quantization tradeoffs (`int8` vs binary), and guidance on choosing between Qdrant, `pgvector`, Chroma, Milvus, Weaviate, and FAISS.

## 3. Empirical benchmarks and ablation charts

Every chart below is rendered deterministically from [benchmark_results.json](projects/incident_copilot/benchmark_results.json) by `python scripts/generate_charts.py` and verified against drift in `pytest`.

### Pipeline stage ablation

![Pipeline ablation benchmark](docs/assets/retrieval_ablation.svg)

| Configuration | Chunks | Hit@1 | MRR@3 | NDCG@3 | Multi doc NDCG@3 | Right answers | Correct refusals | Mean latency |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `dense` (128d unigram hash, unfiltered) | 66 | 0.90 | 0.95 | 0.93 | 0.67 | 6 of 20 | 2 of 16 | 0.7 ms |
| `tfidf` (unigram cosine, unfiltered) | 66 | 1.00 | 1.00 | 0.98 | 0.87 | 7 of 20 | 0 of 16 | 2.2 ms |
| `bm25` (lexical Okapi BM25, unfiltered) | 66 | 1.00 | 1.00 | 0.98 | 0.87 | 7 of 20 | 0 of 16 | 0.3 ms |
| `hybrid_rrf` (Dense + BM25 + metadata prefilter) | 66 | 1.00 | 1.00 | 0.96 | 0.74 | 6 of 20 | 0 of 16 | 2.8 ms |
| `senior_full` (Markdown + Hybrid RRF + Rerank + MMR + Guardrail) | 43 | 1.00 | 1.00 | 1.00 | 0.97 | 8 of 20 | 5 of 16 | 3.0 ms |

Key observations from the benchmark data:

1. **RRF without MMR degrades multi document questions (`0.74` vs `0.97` Multi doc `NDCG@3`).** When a question requires both a runbook and a postmortem, three sibling chunks from the longer document score high in both BM25 and Dense retrieval and fill all top 3 RRF slots. Applying `CrossTermReranker` and `diversify_mmr(lambda_weight=0.65)` suppresses redundant siblings and restores `Recall@3` to `1.00`.
2. **The right document does not guarantee the right answer.** `senior_full` ranks a relevant document first for all 20 answerable questions, yet only 8 of its answers contain every fact listed in `expected_facts`. `ExtractiveGenerator` copies the sentences that share the most words with the question, and those often describe the symptom instead of the fix.
3. **Close questions are the hard ones to refuse.** The coverage gate in `senior_full` turns down all 4 questions about systems the documents never mention. It turns down only 1 of the 12 that ask for a missing detail of something they do cover, such as the Redis version or the number of Kafka brokers.
4. **Markdown aware chunking shrinks the index by 35 percent (`43` vs `66` chunks)** while keeping fenced SQL blocks intact and attaching section breadcrumbs.

### Chunk size versus token cost

![Chunk size tradeoff curve](docs/assets/chunk_size_tradeoff.svg)

Sweeping flat sentence `max_chars` from `140` to `1400` characters highlights why chunk sizing must balance retrieval precision against prompt budget:

* Below `220` characters, procedures split into `77` to `116` tiny fragments.
* Around `340` characters, `NDCG@3` holds at `0.99` with `Precision@3` at `0.78` and an average budget of `159` context tokens (`59` flat chunks, or `43` structural chunks under `markdown_aware=True`).
* At `1400` characters, whole documents become single chunks (`12` total). Fetching `top_k = 3` then injects two unrelated documents into every single document query, dropping `Precision@3` from `0.88` to `0.38` and pushing prompt cost to `466` tokens.

### Quality versus query latency

![Quality versus latency frontier](docs/assets/latency_vs_quality.svg)

### HNSW approximate search scaling

![HNSW approximate search scaling benchmark](docs/assets/hnsw_scaling_benchmark.svg)

Growing the vector corpus `10x` from `200` to `2000` vectors (`24D` clustered unit embeddings, `k = 5`, `m = 16`, `ef_construction = 48`, `ef_search = 40`) increases exact linear scan latency from `0.53 ms` to `11.68 ms`, while pure Python `HNSWVectorStore` stays between `0.30 ms` and `1.74 ms`, delivering a `6.72x` speedup at `2000` vectors with `0.99` `Recall@5`.

### Public BEIR benchmark

The charts above use the project's own corpus. To compare with other libraries, [scripts/benchmark_beir.py](scripts/benchmark_beir.py) runs the retrievers on public [BEIR](https://github.com/beir-cellar/beir) datasets and reports nDCG@10 and Recall@100 over the full test split. Raw results live in [docs/benchmarks/](docs/benchmarks/).

Full test splits of SciFact (5,183 documents, 300 queries) and NFCorpus (3,633 documents, 323 queries):

| System | SciFact nDCG@10 | SciFact Recall@100 | NFCorpus nDCG@10 | NFCorpus Recall@100 |
| --- | --- | --- | --- | --- |
| BM25 | 0.670 | 0.903 | 0.326 | 0.243 |
| Hashing dense (built in, lexical) | 0.431 | 0.700 | 0.181 | 0.192 |
| Hybrid BM25 + hashing, equal weights | 0.546 | 0.890 | 0.296 | 0.247 |
| `bge-small-en-v1.5` dense | **0.713** | 0.942 | 0.346 | 0.311 |
| Hybrid BM25 + `bge-small-en-v1.5` | 0.711 | **0.968** | **0.365** | **0.313** |
| Hybrid + MiniLM cross encoder on the top 30 | 0.699 | 0.968 | 0.360 | 0.313 |

BM25 and `bge-small-en-v1.5` land on their published scores for both datasets (SciFact 0.665 and about 0.713, NFCorpus 0.325 and about 0.34), which checks the harness. Three findings shape the defaults you should pick:

* The built in hashing embedder is a teaching and offline fallback, not a production retriever. Next to BM25 at equal weight it lowers nDCG@10 on both datasets. Use `HybridRetriever(weights=...)` to down weight it, or replace it with a neural embedder.
* A neural embedder is where hybrid search pays off. BM25 plus `bge-small-en-v1.5` has the best recall on both datasets and the best nDCG@10 on NFCorpus, and stays within 0.002 of the dense model on SciFact.
* The MS MARCO cross encoder slightly lowers nDCG@10 on both datasets. Rerankers trained on web search do not always transfer to scientific and medical text, so measure on your own data before adding one.

```bash
pip install -e ".[sentence-transformers]"
python scripts/benchmark_beir.py --dataset scifact --neural --json docs/benchmarks/beir_scifact.json
python scripts/benchmark_beir.py --dataset nfcorpus --neural --json docs/benchmarks/beir_nfcorpus.json
```

### Finding invented answers on RAGTruth

[scripts/benchmark_ragtruth.py](scripts/benchmark_ragtruth.py) runs `verify_answer` on [RAGTruth](https://github.com/ParticleMedia/RAGTruth), where people marked every invented part in answers from six language models. An answer counts as caught when `is_verified` is false. These are the 875 question answering responses of the test split, with 95% intervals that resample whole questions:

| Check | Invented answers caught | Good answers rejected | Balanced accuracy | CPU time |
| --- | --- | --- | --- | --- |
| Words and numbers (default) | 134 of 160 (83.8%, 78% to 89%) | 281 of 715 (39.3%, 35% to 43%) | 0.72 | 1 ms |
| `LettuceGroundingDetector` (17M parameters) | 118 of 160 (73.8%, 66% to 81%) | 138 of 715 (19.3%, 16% to 23%) | 0.77 | 62 ms |

* The default check needs no model and is strict. It catches more invented answers than the neural one, and it also rejects about two good answers in five. Treat a rejection as a reason to look, not as proof of an error.
* The neural check rejects half as many good answers and has the better balance. It misses about one invented answer in four.
* A verified answer is supported by its sources. It can still miss the point of the question, which is why the ablation above counts right answers separately.
* The rules and the threshold of the default check were chosen on the train split. The test split only measured the result.

```bash
pip install -e ".[lettucedetect]"
python scripts/benchmark_ragtruth.py --neural --json docs/benchmarks/ragtruth_qa.json
```

#### What that means for 1,000 answers

Suppose you show only verified answers and send the rest to a person. With the share of invented answers in this benchmark, 18.3%, this happens:

| Check | Shown | Wrong among those shown | Held back | Good but held back |
| --- | ---: | ---: | ---: | ---: |
| No check | 1000 | 183 (18.3%) | 0 | 0 |
| Words and numbers (default) | 526 | 30 (5.7%) | 474 | 321 |
| `LettuceGroundingDetector` | 707 | 48 (6.8%) | 293 | 158 |

* **Use the neural check when somebody is waiting for the answer.** It shows a third more answers with about the same share of wrong ones, and people have 181 fewer answers to read. It costs 62 ms on a CPU, far less than writing the answer.
* **Keep the default check when you cannot run a model,** or when a wrong answer costs much more than a late one.
* **The better your language model, the more good answers a check holds back.** If only 1 answer in 20 were invented, 9 in 10 of those held back by the default check would be good. Count how often your own model invents before you decide to hide answers instead of adding a warning.

## 4. Example system: Atlas Pay Incident Copilot

Located in [projects/incident_copilot](projects/incident_copilot/README.md), `incident_copilot` indexes 12 SRE operational documents (`runbooks/`, `postmortems/`, `architecture/`) and executes an autonomous incident triage playbook that poses operational questions, filters by service and document kind, verifies citations, and refuses out of scope traps:

```bash
python projects/incident_copilot/run_playbook.py
```

```text
Atlas Pay Incident Copilot initialized (43 structural chunks)

[1] Question: Workers emit SQLSTATE 53300 on Postgres connections. What is the immediate PgBouncer mitigation?
    Scope: kind=runbook, service=postgres
    Answer: Checkout and ledger workers emit `SQLSTATE 53300` (`too many connections for role atlas_app`) and p99 write latency climbs past 1200 milliseconds. [1] Switch PgBouncer `pool_mode` to `transaction` on the affected pool and cap `default_pool_size` at 60 per primary core group so background workers cannot starve checkout writes. [2]
    Top citation: runbooks/postgres_pool_saturation.md (Postgres connection pool saturation > Symptoms and paging alerts)
    Verification: verified | tokens=180 | latency=15.48ms

[6] Question: How do we provision NVIDIA H100 GPU nodes for fraud model training?
    Scope: unfiltered
    Answer: I could not find an answer to that in the indexed documents.
    Verification: abstained (out of scope) | tokens=195 | latency=16.17ms
```

## 5. Quick start

Requires Python 3.10 or newer. The install in [Try it in one minute](#try-it-in-one-minute) covers everything here except Qdrant and the neural models. For Qdrant and the development tools:

```bash
pip install -e ".[dev,qdrant]"
```

Query the SRE corpus using either the built in pure Python **HNSW** index (`--backend hnsw`) or **Qdrant** (`--backend qdrant`), with indirect prompt injection sanitization, semantic caching, and execution trace telemetry:

```bash
raglab ask "Workers emit SQLSTATE 53300 on Postgres connections. What is the immediate mitigation?" \
  --data projects/incident_copilot/corpus \
  --backend hnsw \
  --filter kind=runbook --filter service=postgres \
  --markdown --rerank --mmr 0.65 --sanitize --cache --max-tokens 260 \
  --show-trace
```

Swap the built in lexical embedder for a neural one when paraphrases matter, keep its vectors in a SQLite cache so later runs embed only new text, and rerank with a cross encoder:

```bash
pip install -e ".[sentence-transformers]"
raglab ask "How do I get my money back after cancelling?" \
  --data examples/data \
  --embedder sentence-transformers --embedding-cache .raglab/vectors.sqlite \
  --reranker cross-encoder --stream
```

`--embedder` also accepts `openai` and `ollama`, `--embedding-model` picks the model, and `--dense-weight` sets the dense share of hybrid fusion.

Launch the interactive **raglab Inspector** web UI and JSON API (`/v1/ask`, `/v1/search`, `/healthz`) on `http://127.0.0.1:8000`:

```bash
raglab serve --data projects/incident_copilot/corpus --backend qdrant --markdown --rerank --mmr 0.65 --sanitize --cache
```

Evaluate all retrievers or launch the full Docker stack (`Qdrant` + `PostgreSQL 16 pgvector` + `Ollama`):

```bash
raglab evaluate --data projects/incident_copilot/corpus --cases projects/incident_copilot/benchmark.json --markdown --rerank --mmr 0.65
docker compose -f deploy/compose.yaml up -d
```

## 6. Python API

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

## 7. HTTP API

`raglab serve` starts a small JSON API next to the browser inspector. It binds to `127.0.0.1:8000` by default. Read routes have no authentication of their own, so put the server behind a reverse proxy that handles access before you expose it to a network.

| Method and path | Body | Returns |
| --- | --- | --- |
| `GET /healthz` | none | `{"status": "ok", "version": "1.0.0", "chunks": 36}` |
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

## 8. Known limits

* The core indexes live in memory inside one process. They work well up to tens of thousands of chunks. Beyond that, use the Qdrant, `pgvector` or Chroma adapters.
* The built in embedders (`HashingEmbedder`, `TfidfEmbedder`) are lexical and do not understand synonyms. On BEIR they score well below BM25 (see the benchmark above), so use `SentenceTransformerEmbedder`, `OpenAIEmbedder` or `OllamaEmbedder` for dense retrieval in real use.
* `ExtractiveGenerator` quotes sentences from the sources instead of writing new text. Use `OpenAICompatibleGenerator` for fluent answers and keep `verify_answer` on to catch unsupported claims.
* The default grounding check compares words and numbers, not meaning. It misses a claim that reuses the words of a source to say something else, and it rejects good answers that paraphrase. `LettuceGroundingDetector` raises fewer false alarms and catches somewhat fewer invented answers (see the RAGTruth results above). Neither replaces a person for answers that matter.
* The HTTP server handles one pipeline call at a time behind a lock. Only the optional write routes are authenticated. It fits local use, demos and internal tools.
* Without `--index-file`, documents added through `/v1/ingest` live in memory only and a restart rebuilds the index from `--data`. With it, the JSON file becomes the record, so back it up like any other data file.
* Dense retrieval with a stateless embedder (hashing, sentence-transformers, OpenAI, Ollama) indexes incrementally: a write embeds only new text and only touches changed chunks in the vector store. BM25, TF IDF and the entity graph still rebuild on every write. They are in memory and cheap at the corpus sizes above, but the cost grows with the corpus.

## 9. Repository structure and documentation map

```text
raglab/
├── src/raglab/
│   ├── models.py                Document, Chunk, and SearchResult dataclasses
│   ├── documents.py             Directory loader with metadata.json manifest support
│   ├── chunking.py              Sentence and ATX Markdown structure aware chunkers
│   ├── parent_child.py          Small to big ParentChildRetriever hierarchy
│   ├── persistence.py           Validated JSON index files written atomically
│   ├── query.py                 Acronym RRF, SubQuestionDecomposer, and HyDERetriever
│   ├── conversation.py          Multi turn coreference condenser and ConversationalRAG
│   ├── cache.py                 Scope isolated SemanticCache with TTL and eviction
│   ├── security.py              Unicode smuggling stripper and ContextSanitizer
│   ├── embeddings.py            HashingEmbedder and TfidfEmbedder
│   ├── vectorstore.py           VectorStore interface and InMemoryVectorStore
│   ├── hnsw.py                  Pure Python HNSW approximate nearest neighbor index
│   ├── graph.py                 Multi hop KnowledgeGraph and EntityGraphRetriever
│   ├── corrective.py            CorrectiveRAG verification, rewrite, and relaxation loop
│   ├── retrievers.py            DenseRetriever, BM25Retriever, and HybridRetriever (RRF)
│   ├── reranking.py             CrossTermReranker and Maximal Marginal Relevance (MMR)
│   ├── prompting.py             Token estimator, budget packer, and prompt formatter
│   ├── generation.py            ExtractiveGenerator and OpenAICompatibleGenerator
│   ├── verification.py          Citation bounds, claim attribution, and abstention verifier
│   ├── telemetry.py             TraceEvent, InMemoryTraceSink, and JsonlTraceSink
│   ├── server.py                ThreadingHTTPServer JSON API and browser Inspector UI
│   ├── evaluation.py            Hit@k, MRR, NDCG@k, Precision@k, and EndToEndReport
│   ├── pipeline.py              Instrumented RAGPipeline with PipelineTrace
│   ├── cli.py                   Command line interface (ask, search, evaluate, serve)
│   └── integrations/            Qdrant, pgvector, Chroma, OpenAI/Ollama/sentence-transformers embedders, rerankers, LettuceDetect
├── projects/incident_copilot/   SRE triage copilot, 12 doc corpus, 36 case benchmark
├── examples/                    Eight progressive runnable scripts (01_quickstart to 08_hnsw_graph_corrective)
├── scripts/                     Chart generator, BEIR, RAGTruth and language model benchmarks, commit message checker
├── deploy/compose.yaml          Local Docker stack (Qdrant + PostgreSQL pgvector + Ollama)
├── docs/
│   ├── benchmarks/              Raw results written by the benchmark scripts
│   ├── assets/                  Geometric SVG brand mark plus seven deterministic architecture & benchmark charts
│   ├── how_rag_works.md         Core mathematical derivations (TFIDF, BM25, RRF, MMR)
│   ├── advanced_rag_patterns.md Study of Small to Big, Decomposition, HyDE, Lost in the Middle, CRAG, and GraphRAG
│   ├── evaluation_and_failure_taxonomy.md  Worked NDCG math, the RAG Triad, calibration matrix, and 10 failure modes
│   ├── ecosystem_and_tools.md   Deep dive into Qdrant, pgvector, Chroma, Milvus, FAISS, and rerankers
│   ├── use_cases.md             Domain configurations and RAG anti patterns
│   ├── architecture_spec.md     System specification and self answered architectural Q and A
│   └── design_notes.md          Core tradeoffs and design constraints
├── SECURITY.md                  Vulnerability reporting policy and RAG threat model
├── CODE_OF_CONDUCT.md           Community participation standards
├── CONTRIBUTING.md              Development setup, testing gate, and commit rules
└── tests/                       450+ unit, security, server, streaming, CLI, docs and style tests, plus live backend tests
```

## 10. Verification and engineering standards

```bash
ruff format --check .
ruff check .
mypy --strict src/raglab
pytest --cov
python scripts/generate_charts.py
```

* Static typing with `mypy --strict` and a PEP 561 `py.typed` marker. Every exported class and function has a Google style docstring, private helpers have none, and no module carries comments. A test enforces all three.
* Automated CI gates for `lint`, `typecheck`, `security`, and full `pytest` matrix across Python 3.10, 3.11, 3.12, and 3.13.
* Conventional Commits checked by `.githooks/commit-msg`. See [CONTRIBUTING.md](CONTRIBUTING.md), [SECURITY.md](SECURITY.md), and [CHANGELOG.md](CHANGELOG.md).

## License

Released under the [MIT License](LICENSE).
