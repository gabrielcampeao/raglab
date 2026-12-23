# Changelog

Notable changes to `raglab` follow [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and [Semantic Versioning](https://semver.org/).

## [Unreleased]

## [2.0.0] December 22, 2026

Version 1.0 could show that an answer came from the documents. Give this one questions with known answers and it also counts how many it gets right, and names the step to fix for each one it gets wrong. The search and the answer check now have results on public data (SciFact, NFCorpus, RAGTruth).

### Before you upgrade

1. **You use `is_verified`.** One unsupported claim is now enough to make it false. Before, half of the claims could be wrong. Expect fewer verified answers. To keep the old rule, compare `grounded_ratio >= 0.5`, or pass `min_grounded_ratio=0.5` to `CorrectiveRAG`.
2. **You call `ingest` again with an id that exists.** The new text replaces the old one. Before, both stayed searchable.
3. **You load a folder.** Files inside hidden folders are skipped, and a file that is not UTF 8 stops the load with its name.
4. **You load labeled questions from JSON.** `answerable` has to be `true` or `false`, and an answerable question needs its relevant sources.
5. **You run `raglab serve`.** `k` goes from 1 to 50, a failure of the language model returns 502, and an unexpected error returns 500.

### Added

* `raglab diagnose` and `diagnose()` answer your labeled questions and say which step lost each wrong answer: the documents, the search, the passages sent to the model or the model itself. The report also shows what people would see if only verified answers were shown.
* `--timeout` sets how long the CLI waits for a language model, which matters when it runs on a CPU.
* Results for a 4B language model on the Incident Copilot questions, in `docs/benchmarks/language_model_3_sources.json`: 15 right answers of 20, against 8 for the generator that copies sentences.
* MIT license. The repository was public without one, so nobody had permission to use the code.
* `LettuceGroundingDetector` checks answers with a 17M parameter model on CPU, through the new `lettucedetect` extra. Pass it as `RAGPipeline(detector=...)` or `verify_answer(..., detector=...)`, or write your own `GroundingDetector`.
* `GroundingReport.unsupported_claims` lists the sentences that failed the check.
* `scripts/benchmark_ragtruth.py` measures `verify_answer` on RAGTruth, a public set of model answers with every invented part marked by people. Results live in `docs/benchmarks/ragtruth_qa.json`.
* `EvalCase.expected_facts` and `EndToEndReport.answer_accuracy` compare answers with the facts they should contain. The Incident Copilot benchmark lists them for its 20 answerable questions and gains 12 questions that ask for a missing detail of a covered system.
* `SentenceTransformerEmbedder` and `CrossEncoderReranker` run local neural embeddings and cross encoder reranking through the new `sentence-transformers` extra. They load lazily, so the core keeps zero runtime dependencies, and BGE models get their query prefix automatically.
* `scripts/benchmark_beir.py` measures the retrievers on public BEIR datasets with nDCG@10 and Recall@100. Results for SciFact and NFCorpus live in `docs/benchmarks/` and match published BM25 and `bge-small-en-v1.5` scores.
* `RAGPipeline.ask_stream` and `Generator.stream` produce answers piece by piece, with server sent events support in `OpenAICompatibleGenerator`. `POST /v1/ask` streams when the body sets `"stream": true`.
* A CI job runs the Qdrant, pgvector and Chroma adapters against live backends.
* `HybridRetriever(weights=...)` scales each retriever's share of the fused score, so a weak retriever can stay in the mix without dragging a strong one down.
* `raglab ask --stream` prints the answer as it is generated.
* The Inspector page streams answers as they are generated and still renders the verified answer with its sources at the end. A test drives its script with Node.js against a live server, including HTML escaping of retrieved text.
* `CachedEmbedder` keeps passage embeddings in a SQLite file from the standard library, with one namespace per model, so reloading an index or restarting the server embeds only text it has never seen.
* The CLI accepts `--embedder` (`hashing`, `sentence-transformers`, `openai`, `ollama`), `--embedding-model`, `--embedding-cache`, `--dense-weight` and `--reranker cross-encoder`. Until now it could only use the lexical hashing embedder.
* `DenseRetriever` indexes incrementally when its embedder is stateless. Each ingest or removal embeds only text it has not seen, deletes departed chunks with the new optional `VectorStore.remove`, and adds the new ones, instead of re-embedding and rewriting the whole corpus. With `bge-small-en-v1.5` on 1,000 SciFact abstracts, adding one document dropped from 140 s to 0.05 s and removing one from 140 s to 0.01 s, and with a paid embedding API the cost of a write drops from the whole corpus to the new text. `InMemoryVectorStore`, `QdrantVectorStore`, `PgVectorStore` and `ChromaVectorStore` implement `remove`; `HNSWVectorStore` is rebuilt from cached vectors. Pass `reuse_embeddings=False` for the old behavior.
* Every exported class and function has a docstring, and a test keeps it that way.
* A test compiles every Python snippet in the README and the docs.
* `RAGPipeline.remove(document_ids)` drops every chunk of the given documents, reindexes and clears the semantic cache. It returns the number of chunks removed.
* `HNSWVectorStore.save(path)` and `HNSWVectorStore.load(path)` persist the graph as validated JSON. Saving is atomic, and a loaded store returns the same results as the original and keeps accepting new vectors.
* `RAGPipeline.save_index(path)` and `RAGPipeline.load_index(path)` store the chunked corpus as validated JSON, so a restart skips reading and chunking the sources again. A bad file raises the new `IndexFileError`, a `ValueError`, and leaves the pipeline untouched.
* `raglab serve --index-file PATH` builds the index from `--data` on the first start, loads it on later starts, and saves every write made through the API, so ingested documents survive a restart.
* `raglab serve --allow-writes` enables `POST /v1/ingest` and `POST /v1/remove`, guarded by a bearer token read from `RAGLAB_WRITE_TOKEN`. Without the flag those routes answer `404`.

### Changed

* `GroundingReport.is_verified` requires every claim to be supported. Half was enough before, so an invented sentence passed next to a true one. `CorrectiveRAG` follows the same rule by default. The default check also rejects good answers that paraphrase, so with a language model give the pipeline a detector. The report keeps `grounded_ratio` for code that needs the old threshold, and `CorrectiveRAG` takes `min_grounded_ratio=0.5`.
* The README reports right answers and correct refusals instead of "Verified E2E", which stayed near 1.0 because the extractive generator copies its sentences from the sources.
* `load_directory` skips files inside hidden folders such as `.git` or `.cache` while still loading dotfiles placed in visible folders, and a file that is not valid UTF 8 now raises a `ValueError` naming that file instead of a bare decode error.

### Fixed

* An API key with a line break at the end, common in files saved on Windows, no longer appears in the error message. Spaces around the key are removed. A base URL with a password or a query is refused for the same reason.
* `verify_answer` recognizes a refusal that cites sources or repeats the question, and no longer fails on a citation with thousands of digits. A refusal is shown as verified, so every word of it has to come from a fixed list or from the question.
* `raglab ask` no longer lists its matches under "Sources" when it refuses to answer. They now appear as the closest documents, with a note that none of them answers the question.
* Install hints name the missing library instead of `raglab`. The package called `raglab` on PyPI is an unrelated project, so the old hint installed someone else's code.
* `verify_answer` rejects a claim with a number that is not in the cited sources, stops counting list markers such as `1.`, headings and introduction lines as claims, and recognizes refusals such as "Unable to answer based on given passages". On the RAGTruth test split it catches 134 of 160 invented answers, up from 19, and rejects 282 of 715 good ones, up from 37.
* `ContextSanitizer` also checks the section title and the source of a chunk, because both appear in the prompt. A Markdown heading with an injected instruction used to reach the model without a finding.
* `RAGPipeline.ingest` keeps the last document when an id appears twice in the same call. It used to index both under the same chunk ids, and an index saved that way could not be loaded.
* The streaming route held the pipeline lock while writing to the client, so one client that stopped reading blocked every other request. Generation now runs in a worker that stops when the request ends, and the handler writes outside the lock with a 120 second deadline.
* README snippets for document removal and the ingest route were broken: a Python string and a JSON body were split across lines, and shell line continuations were lost.
* `HNSWVectorStore.load` raises `ValueError` for a malformed `rng_state` object instead of a bare `KeyError`. Found by fuzzing the loader with random corruptions.
* `RAGPipeline.remove` raises `TypeError` when given a single string. Passing `"doc.md"` used to be read as a set of characters and silently removed nothing.
* `RAGPipeline.ingest` replaces the chunks of a document that is ingested again under the same id. It used to append a second copy, so the outdated text stayed searchable next to the new one and chunk ids were duplicated.
* `QdrantVectorStore`, `PgVectorStore` and `ChromaVectorStore` reject NaN and infinite values in vectors and queries with the same `ValueError` as the core stores.
* `InMemoryVectorStore` and `HNSWVectorStore` reject vectors and queries that hold NaN or infinity. The HNSW graph used to rank such a chunk with a perfect score of 1.0, and the flat store returned NaN scores that broke the sort. The flat store also rejects vectors with zero dimensions, like the HNSW store already did.
* `DenseRetriever` with a TF IDF embedder no longer fails on a corpus made only of punctuation. The store stays empty and search returns no results.
* `OpenAICompatibleGenerator` raises `GenerationError` when the API returns a null or non text `content`, which happens on refusals and tool calls. It used to return the literal answer "None".
* `load_cases` requires `answerable` to be a real boolean and rejects answerable cases with no relevant sources. A value such as `"false"` used to count as answerable.
* The CLI prints a single error line for any file system error, such as an unreadable cases path or a port already in use, instead of a traceback.
* `raglab serve` answers 500 with a generic message for unexpected server failures. They used to come back as 400 with the raw exception text, or drop the connection with no reply. Clients that disconnect mid request no longer print tracebacks.
* `CorrectiveRAG` no longer caches an answer found after relaxing filters under the original filtered scope. That answer is now stored without filters, so a filtered request can never receive chunks from outside its own filter through the cache.
* `RAGPipeline.ask` skips the semantic cache when `retrieval_query` differs from `question`, because the cached answer would belong to a different question.
* `raglab serve` answers 502 instead of 400 when the language model upstream fails, with a fixed message that does not expose the upstream URL or error details. `GenerationError` was being caught by the generic client error branch.
* `urllib_transport` reports malformed bodies, dropped connections and partial reads as `GenerationError` instead of letting raw decode or socket errors escape.
* `CorrectiveRAG` no longer abstains on every simple question when the pipeline uses a `MultiQueryRetriever` with interleave fusion. That mode returns rank fusion scores, so the gate now uses the matching low threshold.
* `verify_answer` only treats "don't know" as an abstention when it is said in the first person, such as "I don't know". A sentence like "If you don't know the root cause, restart the pool" is now checked for grounding like any other claim.
* `PgVectorStore` retries a filtered search as an exact scan when the HNSW index returns fewer than `k` rows, so a selective filter no longer hides matching chunks.
* `ChromaVectorStore` and `QdrantVectorStore` reject chunks whose metadata uses their reserved keys instead of silently overwriting those values.

### Security

* `raglab serve` gives each connection 20 seconds to send its request line and headers, so a client trickling one byte at a time can no longer hold a connection slot. The busy reply sent when the pool is full no longer blocks the accept loop.
* `urllib_transport` stops reading a model API response after 8 MiB.
* `strip_invisible_characters` now also removes Unicode tag characters (the ASCII smuggling range from U+E0000 to U+E007F), bidi isolates from U+2066 to U+2069, invisible math operators, variation selectors (U+FE00 to U+FE0F and U+E0100 to U+E01EF), the Arabic letter mark, Hangul fillers, the soft hyphen, the Mongolian vowel separator and DEL. Hidden instructions written with those characters used to reach the prompt untouched.
* `SemanticCache` takes a new `max_scopes` argument (default 64) and drops the least recently used filter scope once the limit is reached. A cache hit keeps its scope alive. Before this, every distinct filter set sent to `raglab serve` opened a new bucket that was never freed.
* `raglab serve` rejects `k` values outside 1 to 50 and refuses to start when the default `top_k` is above 50. It closes idle connections after 15 seconds, ignores query strings when routing and sends `nosniff`, `no-store` and `no-referrer` headers on every response, error pages from the standard library included. It also caps concurrent connections at 64 by default (`max_connections`), answering 503 once the cap is reached, and gives each request body 30 seconds in total to arrive, so slow clients can no longer hold threads indefinitely. The inspector page also ships a strict Content Security Policy that only allows its own inline script by hash.
* `ContextSanitizer` applies NFKC normalization before scanning, so fullwidth letters no longer slip past the injection rules. The invisible character filter also covers the combining grapheme joiner, Khmer inherent vowels, Mongolian variation selectors and interlinear annotation marks.

## [1.0.0] November 27, 2026

### Added

* Pure Python `HNSWVectorStore` (`src/raglab/hnsw.py`) implementing layered Hierarchical Navigable Small World approximate nearest neighbor search, heuristic neighbor selection, and exact filtered fallback, exposed via `--backend hnsw` in `src/raglab/cli.py`.
* Multi hop `KnowledgeGraph`, `EntityGraphRetriever`, and `extract_entities` (`src/raglab/graph.py`) with decaying activation propagation and entity IDF weighting.
* `CorrectiveRAG`, `CorrectiveStep`, and `CorrectiveOutcome` (`src/raglab/corrective.py`) implementing confidence gated query rewriting, automatic metadata filter relaxation, and verified abstention.
* Runnable script `examples/08_hnsw_graph_corrective.py` and real scaling benchmark chart `docs/assets/hnsw_scaling_benchmark.svg` comparing exact cosine scan against `HNSWVectorStore`.
* Per stage millisecond breakdown (`retrieval_ms`, `rerank_ms`, `generation_ms`) and escaped DOM rendering inside `raglab Inspector` (`src/raglab/server.py`).

### Changed

* Upgraded GitHub Actions CI workflows in `.github/workflows/ci.yml` to `actions/checkout@v7` and `actions/setup-python@v7` for native Node 24 runner execution with zero deprecation annotations.

## [0.5.0] November 27, 2026

### Added

* `ParentChildRetriever` and `build_parent_child_chunks` (`src/raglab/parent_child.py`) decoupling fine grained child search (`180` chars) from full parent section context (`750` chars).
* `SubQuestionDecomposer` with round robin interleave fusion, `decompose_query`, and `HyDERetriever` in `src/raglab/query.py`.
* `reorder_lost_in_middle` in `src/raglab/prompting.py` and `reorder_context=True` on `RAGPipeline`.
* `ConversationalRAG` and `condense_follow_up` (`src/raglab/conversation.py`) resolving multi turn pronouns against prior turn section anchors.
* Runnable script `examples/07_advanced_patterns.py`, `docs/assets/advanced_rag_taxonomy.svg`, and two research study guides (`docs/advanced_rag_patterns.md` and `docs/evaluation_and_failure_taxonomy.md`).

## [0.4.0] November 27, 2026

### Added

* `ContextSanitizer` (`src/raglab/security.py`) stripping invisible Unicode smuggling characters and blocking or redacting indirect prompt injection payloads before prompt assembly.
* Filter isolated `SemanticCache` (`src/raglab/cache.py`) with cosine threshold matching, TTL expiration, bounded capacity, and `PipelineTrace.cache_hit` tracking.
* `AcronymQueryExpander` and `MultiQueryRetriever` (`src/raglab/query.py`) fusing expanded operational queries via Reciprocal Rank Fusion.
* Structured telemetry sinks (`TraceEvent`, `InMemoryTraceSink`, `JsonlTraceSink`) in `src/raglab/telemetry.py`.
* Zero dependency HTTP API and browser `raglab Inspector` (`src/raglab/server.py` and `raglab serve`) serving `/healthz`, `/v1/search`, `/v1/ask`, and `/` UI.
* PEP 561 `py.typed` marker, `mypy --strict` static type checking, and dedicated `typecheck` and `security` GitHub Actions jobs.
* Repository governance files (`SECURITY.md`, `CODE_OF_CONDUCT.md`, GitHub issue templates) and centered hero header with geometric SVG brand mark.

## [0.3.0] November 26, 2026

### Added

* `VectorStore` interface plus `QdrantVectorStore`, `PgVectorStore`, `ChromaVectorStore`, `OpenAIEmbedder`, `OllamaEmbedder`, and `CohereCompatibleReranker` in `src/raglab/integrations`.
* `--backend {memory,qdrant}` CLI support, `examples/06_qdrant_hybrid.py`, `deploy/compose.yaml`, `docs/ecosystem_and_tools.md`, and `docs/assets/ecosystem_tooling_map.svg`.

### Removed

* Removed open source license file and package license metadata.

## [0.2.0] November 26, 2026

### Added

* Structure aware Markdown chunking, metadata prefiltering, `CrossTermReranker`, `diversify_mmr`, token budget packing, `verify_answer` grounding guardrail, `NDCG@k`, `projects/incident_copilot`, and deterministic SVG benchmark charts.

## [0.1.0] November 26, 2026

### Added

* Core document loader, sentence chunker, `HashingEmbedder`, `TfidfEmbedder`, `InMemoryVectorStore`, `DenseRetriever`, `BM25Retriever`, `HybridRetriever`, `ExtractiveGenerator`, `OpenAICompatibleGenerator`, evaluation metrics, and `raglab` CLI.
