<div align="center">
  <img src="docs/assets/raglab_logo.svg" alt="raglab mark" width="124" height="124" />
  <h1>Raglab</h1>
  <p><strong>Answers questions from your own documents, cites the source of each sentence and checks the answer against it.<br/>Plain Python, nothing else to install.</strong></p>
  <p>
    <a href="https://github.com/gabrielcampeao/raglab/releases/tag/v2.0.0"><img src="https://img.shields.io/badge/release-v2.0.0-0969da?style=flat" alt="Release v2.0.0" /></a>
    <a href="https://github.com/gabrielcampeao/raglab/actions/workflows/ci.yml"><img src="https://github.com/gabrielcampeao/raglab/actions/workflows/ci.yml/badge.svg?branch=main" alt="CI status" /></a>
    <a href="pyproject.toml"><img src="https://img.shields.io/badge/python-3.10%20to%203.13-0969da?style=flat" alt="Python 3.10 to 3.13" /></a>
    <a href="pyproject.toml"><img src="https://img.shields.io/badge/runtime%20dependencies-0-2da44e?style=flat" alt="Zero runtime dependencies" /></a>
  </p>
  <p>
    <a href="#try-it-in-one-minute">Try it</a> ·
    <a href="#find-out-why-your-answers-are-wrong">Find what to fix</a> ·
    <a href="#should-you-hide-an-answer-that-fails-the-check">Decide what to show</a> ·
    <a href="#benchmarks">Benchmarks</a> ·
    <a href="docs/usage.md">Python and HTTP</a> ·
    <a href="SECURITY.md">Security</a> ·
    <a href="CONTRIBUTING.md">Contributing</a>
  </p>
</div>

<br />

A program that answers from company documents fails in two ways: it reads the wrong page, or it makes the answer up. `raglab` tells you which of the two happened, so you fix the right part. You can follow a question from the document to the cited answer, change any step and see what the change did.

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
| Does it find the right document? | nDCG@10 of 0.670 with BM25 and 0.713 with a small neural model, in line with the published scores | [SciFact](#search-on-public-data), 300 public questions |
| Is the answer right? | 15 of 20 with a 4B model running on a CPU. 8 of 20 with the built in generator, which only copies sentences | [example system](#where-the-wrong-answers-come-from) |
| Does it refuse when the documents do not say? | The 4B model declined all 16 such questions. The built in generator declined 5 | [example system](#where-the-wrong-answers-come-from) |
| Does it catch a made up answer? | 134 of 160 caught. It also rejects 282 of 715 good answers | [RAGTruth](#catching-made-up-answers), answers marked by people |

**Good for** learning how these systems work, comparing search settings on your own documents, and small internal tools. **Not for** a large public service: a framework with a bigger community, such as LlamaIndex or Haystack, is the safer choice there.

## Find out why your answers are wrong

A wrong answer can come from a page nobody wrote, a search that missed it, or a model that ignored it. Each needs a different fix, and a bigger model only helps with the last one. `raglab diagnose` tells them apart.

Write about 20 questions with the facts a right answer must contain, and add a few that your documents do not answer. [benchmark.json](projects/incident_copilot/benchmark.json) shows the format. Facts are compared as text, so list numbers, names and commands, not sentences. Then:

```bash
raglab diagnose --data my_docs --cases my_cases.json --markdown --rerank \
  --generator openai --base-url http://127.0.0.1:8080/v1 --model my-model --timeout 300
```

Any server with the OpenAI chat API works, including `llama-server` or Ollama on your own machine. This is the result for the [example system](#where-the-wrong-answers-come-from) with Qwen3 4B, without the questions it lists under each point:

```text
The documents answer 20:
    15  right
     4  wrong: the search found the document but not the passage
     1  wrong: the generator had the fact and missed it

The documents do not answer 16:
     8  declined
     8  declined and then said more

Right answers, 95% range: 53% to 89%

If people only see answers that pass the check:
    21  shown: 10 right, 2 wrong, 8 refusals, 1 to read
    15  held back: 5 right, 3 wrong, 0 refusals, 7 to read

Fix first, 4 wrong: the search found the document but not the passage
  Send more passages, raise the token limit, or split along headings.
```

| If it says | Change |
| --- | --- |
| the listed documents do not contain the fact | The documents. No setting can fix this |
| the injection filter removed the passage | That passage. It reads like an order to the model |
| the search missed the document | The search. `--embedder sentence-transformers` finds text that uses other words than the question |
| the search found the document but not the passage | How much the model receives: `--k`, `--max-tokens`, `--markdown` |
| the generator had the fact and missed it | The model or its prompt |

Then `raglab serve` takes the same search and model options, and opens a page to try questions and a JSON API on `127.0.0.1:8000`. Give both the same `--max-tokens`, because `serve` limits the passages to 260 tokens on its own. It has no login for reading, so put it behind a proxy that has one. [docs/usage.md](docs/usage.md) covers the Python API, streaming, adding documents while it runs and every error code.

## Should you hide an answer that fails the check?

Every answer is checked against the sources it cites. Suppose you show only verified answers and send the rest to a person. With the share of invented answers in [RAGTruth](#catching-made-up-answers), 18.3%, this happens:

| Check | Shown | Wrong among those shown | Held back | Good but held back |
| --- | ---: | ---: | ---: | ---: |
| No check | 1000 | 183 (18.3%) | 0 | 0 |
| Words and numbers (default) | 525 | 30 (5.7%) | 475 | 322 |
| `LettuceGroundingDetector` | 707 | 48 (6.8%) | 293 | 158 |

* **Use the neural check when somebody is waiting for the answer.** It shows a third more answers with about the same share of wrong ones, and people have 182 fewer answers to read. It costs 37 ms on a CPU, far less than writing the answer.
* **Keep the default check when you cannot run a model,** or when a wrong answer costs much more than a late one.
* **The better your language model, the more good answers a check holds back.** If only 1 answer in 20 were invented, 9 in 10 of those held back by the default check would be good. Count how often your own model invents before you decide to hide answers instead of adding a warning.

## How it works

![Two stage RAG architecture in raglab](docs/assets/architecture_overview.svg)

Documents are split along their headings. Each question goes through a fast search over everything, then a slower and more careful ranking of the few best passages, and only those reach the generator. What comes back is treated as untrusted until its citations, words and numbers are checked.

* **Search:** BM25, dense vectors, both combined (RRF), a pure Python HNSW index, entity graph search, HyDE, query decomposition, and small passages that return their larger parent.
* **Answers:** reranking, Maximal Marginal Relevance, a token budget, citation checks, refusal, and a Corrective RAG loop that searches again when the first answer does not hold up.
* **Safety:** filters for prompt injection and invisible Unicode, a cache that never mixes filter scopes, and an HTTP server with connection, body, header and time limits.

Every query records how long each stage took. [docs/how_rag_works.md](docs/how_rag_works.md) explains the math of each step.

### Connecting real infrastructure

| Component | Class | Install |
| --- | --- | --- |
| Qdrant | [QdrantVectorStore](src/raglab/integrations/qdrant.py) | `pip install -e ".[qdrant]"` |
| PostgreSQL with pgvector | [PgVectorStore](src/raglab/integrations/pgvector.py) | `pip install -e ".[postgres]"` |
| Chroma | [ChromaVectorStore](src/raglab/integrations/chroma.py) | `pip install -e ".[chroma]"` |
| Local neural search and reranking | [SentenceTransformerEmbedder, CrossEncoderReranker](src/raglab/integrations/sentence_transformers.py) | `pip install -e ".[sentence-transformers]"` |
| Local answer checking | [LettuceGroundingDetector](src/raglab/integrations/lettucedetect.py) | `pip install -e ".[lettucedetect]"`, Python 3.11 or newer |
| OpenAI compatible and Ollama embeddings | [OpenAIEmbedder, OllamaEmbedder](src/raglab/integrations/embeddings.py) | nothing |
| Cohere compatible reranking | [CohereCompatibleReranker](src/raglab/integrations/rerankers.py) | nothing |

CI tests every adapter except the remote APIs against the real backend. [deploy/compose.yaml](deploy/compose.yaml) starts Qdrant, PostgreSQL and Ollama locally, and [docs/ecosystem_and_tools.md](docs/ecosystem_and_tools.md) helps you choose and size them.

## Benchmarks

Every number here comes from a command you can rerun, and the raw results are in [docs/benchmarks/](docs/benchmarks/) and [benchmark_results.json](projects/incident_copilot/benchmark_results.json).

### Where the wrong answers come from

[projects/incident_copilot](projects/incident_copilot/README.md) is an on call assistant for a fictional payment platform, with 12 runbooks, postmortems and architecture records. Its [36 questions](projects/incident_copilot/benchmark.json) are 20 with a known answer and 16 that the documents do not answer. Of those 16, 12 are hard: they ask for a missing detail of something the documents do cover, such as the Redis version.

| Generator, with 3 passages | Right answers | Declined what it could not know |
| --- | ---: | ---: |
| `ExtractiveGenerator`, copies sentences, with the strict settings of the example | 8 of 20 | 5 of 16 |
| `ExtractiveGenerator`, defaults | 9 of 20 | 0 of 16 |
| Qwen3 4B, 4 bits, on a CPU | 15 of 20 | 16 of 16 |

* **A bigger model would fix 1 of the 5 misses.** In the other 4 the search found the right document, but the passage with the fact was not among the 3 the model received. In the last one the model had both facts, repeated them and ended with "I do not know".
* **The check is stricter than a reader.** Of the 15 right answers, the default check verifies 10. Of the 16 refusals, all read by hand, the check accepts 8. The others add a fact or words that are not in the question. A refusal is shown without a check, so the rule only accepts one that cannot hide a claim, such as "I do not know. It is safe to delete the database."
* **Matching facts is not reading.** All 15 right answers and all 16 refusals were also read by hand. The answer that ends with "I do not know" contains every expected fact, so a plain text match would have called it right.
* **20 questions are few.** The 95% range for 15 of 20 is 53% to 89%. The rule that recognizes refusals was also improved after reading these answers, so the 8 is not an independent test.

```bash
llama-server -m model.gguf --port 8080
raglab diagnose --data projects/incident_copilot/corpus --cases projects/incident_copilot/benchmark.json \
  --markdown --max-chars 340 --rerank --mmr 0.65 --max-tokens 260 --timeout 300 \
  --generator openai --base-url http://127.0.0.1:8080/v1 --model NAME --json result.json
```

### What each search step adds

![Pipeline ablation benchmark](docs/assets/retrieval_ablation.svg)

| Configuration | Chunks | Hit@1 | MRR@3 | NDCG@3 | Multi doc NDCG@3 | Right answers | Correct refusals | Mean latency |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `dense` (128d unigram hash, unfiltered) | 66 | 0.90 | 0.95 | 0.93 | 0.67 | 6 of 20 | 2 of 16 | 0.7 ms |
| `tfidf` (unigram cosine, unfiltered) | 66 | 1.00 | 1.00 | 0.98 | 0.87 | 7 of 20 | 0 of 16 | 2.2 ms |
| `bm25` (lexical Okapi BM25, unfiltered) | 66 | 1.00 | 1.00 | 0.98 | 0.87 | 7 of 20 | 0 of 16 | 0.3 ms |
| `hybrid_rrf` (Dense + BM25 + metadata prefilter) | 66 | 1.00 | 1.00 | 0.96 | 0.74 | 6 of 20 | 0 of 16 | 2.8 ms |
| `senior_full` (Markdown + Hybrid RRF + Rerank + MMR + Guardrail) | 43 | 1.00 | 1.00 | 1.00 | 0.97 | 8 of 20 | 5 of 16 | 3.0 ms |

1. **Combining two searches is not enough for questions that need two documents.** Three passages of the longer document fill the first three places, and NDCG@3 falls to 0.74. Reranking and removing near duplicates brings it to 0.97.
2. **The right document does not guarantee the right answer.** The full pipeline puts a relevant document first for all 20 questions and still answers 8. The generator copies the sentences that share the most words with the question, and those often describe the symptom instead of the fix.
3. **Splitting along headings makes the index 35% smaller,** 43 passages instead of 66, and keeps SQL blocks whole.

Passage size, latency and HNSW scaling have their own charts in [docs/how_rag_works.md](docs/how_rag_works.md) and [docs/ecosystem_and_tools.md](docs/ecosystem_and_tools.md).

### Search on public data

[scripts/benchmark_beir.py](scripts/benchmark_beir.py) runs the same code on public [BEIR](https://github.com/beir-cellar/beir) datasets, so you can compare it with other libraries. Full test splits of SciFact (5,183 documents, 300 queries) and NFCorpus (3,633 documents, 323 queries):

| System | SciFact nDCG@10 | SciFact Recall@100 | NFCorpus nDCG@10 | NFCorpus Recall@100 |
| --- | --- | --- | --- | --- |
| BM25 | 0.670 | 0.903 | 0.326 | 0.243 |
| Hashing dense (built in, lexical) | 0.431 | 0.700 | 0.181 | 0.192 |
| Hybrid BM25 + hashing, equal weights | 0.546 | 0.890 | 0.296 | 0.247 |
| `bge-small-en-v1.5` dense | **0.713** | 0.942 | 0.346 | 0.311 |
| Hybrid BM25 + `bge-small-en-v1.5` | 0.711 | **0.968** | **0.365** | **0.313** |
| Hybrid + MiniLM cross encoder on the top 30 | 0.699 | 0.968 | 0.360 | 0.313 |

BM25 and `bge-small-en-v1.5` land on their published scores for both datasets (SciFact 0.665 and about 0.713, NFCorpus 0.325 and about 0.34), which checks the benchmark itself.

* **Do not use the built in hashing embedder in production.** It exists for teaching and offline use. At equal weight it makes BM25 worse on both datasets.
* **Combining pays off with a neural embedder.** BM25 plus `bge-small-en-v1.5` finds the most relevant documents on both datasets.
* **Measure a reranker before you pay for it.** The one trained on web search slightly lowers nDCG@10 on scientific and medical text.

```bash
pip install -e ".[sentence-transformers]"
python scripts/benchmark_beir.py --dataset scifact --neural --json docs/benchmarks/beir_scifact.json
```

### Catching made up answers

[scripts/benchmark_ragtruth.py](scripts/benchmark_ragtruth.py) runs `verify_answer` on [RAGTruth](https://github.com/ParticleMedia/RAGTruth), where people marked every invented part in answers from six language models. An answer counts as caught when `is_verified` is false. These are the 875 question answering responses of the test split, with 95% intervals that resample whole questions:

| Check | Invented answers caught | Good answers rejected | Balanced accuracy | CPU time |
| --- | --- | --- | --- | --- |
| Words and numbers (default) | 134 of 160 (83.8%, 78% to 89%) | 282 of 715 (39.4%, 35% to 43%) | 0.72 | 2 ms |
| `LettuceGroundingDetector` (17M parameters) | 118 of 160 (73.8%, 66% to 81%) | 138 of 715 (19.3%, 16% to 23%) | 0.77 | 37 ms |

* The default check needs no model and is strict. It catches more invented answers than the neural one, and it also rejects about two good answers in five. Treat a rejection as a reason to look, not as proof of an error.
* The neural check rejects half as many good answers and has the better balance. It misses about one invented answer in four.
* A verified answer is supported by its sources. It can still miss the point of the question, which is why the ablation above counts right answers separately.
* The rules and the threshold of the default check were chosen on the train split. The test split only measured the result.

```bash
pip install -e ".[lettucedetect]"
python scripts/benchmark_ragtruth.py --neural --json docs/benchmarks/ragtruth_qa.json
```

## Known limits

* The core indexes live in memory inside one process. They work well up to tens of thousands of chunks. Beyond that, use the Qdrant, `pgvector` or Chroma adapters.
* The built in embedders (`HashingEmbedder`, `TfidfEmbedder`) are lexical and do not understand synonyms. On BEIR they score well below BM25 (see the benchmark above), so use `SentenceTransformerEmbedder`, `OpenAIEmbedder` or `OllamaEmbedder` for dense retrieval in real use.
* `ExtractiveGenerator` quotes sentences from the sources instead of writing new text. Use `OpenAICompatibleGenerator` for fluent answers and keep `verify_answer` on to catch unsupported claims.
* The default grounding check compares words and numbers, not meaning. It misses a claim that reuses the words of a source to say something else, and it rejects good answers that paraphrase. `LettuceGroundingDetector` raises fewer false alarms and catches somewhat fewer invented answers (see the RAGTruth results above). Neither replaces a person for answers that matter. A refusal is recognized in English only, and it can still take something for granted, as in "the context does not mention the deleted backup".
* The HTTP server handles one pipeline call at a time behind a lock. Only the optional write routes are authenticated. It fits local use, demos and internal tools.
* Without `--index-file`, documents added through `/v1/ingest` live in memory only and a restart rebuilds the index from `--data`. With it, the JSON file becomes the record, so back it up like any other data file.
* Dense retrieval with a stateless embedder (hashing, sentence-transformers, OpenAI, Ollama) indexes incrementally: a write embeds only new text and only touches changed chunks in the vector store. BM25, TF IDF and the entity graph still rebuild on every write. They are in memory and cheap at the corpus sizes above, but the cost grows with the corpus.

## Documentation

| If you want to... | Read |
| --- | --- |
| Call it from Python or over HTTP | [Usage](docs/usage.md), and eight scripts in [examples/](examples/) |
| Understand each algorithm | [How RAG works](docs/how_rag_works.md) |
| Learn HyDE, CRAG, GraphRAG and other patterns | [Advanced patterns](docs/advanced_rag_patterns.md) |
| Find out why your system fails | [Evaluation and failure modes](docs/evaluation_and_failure_taxonomy.md) |
| Choose settings for support, legal or engineering documents | [Use cases](docs/use_cases.md) |
| Know why it is built this way | [Architecture](docs/architecture_spec.md) and [design notes](docs/design_notes.md) |
| Report a security problem | [SECURITY.md](SECURITY.md) |
| Send a change | [CONTRIBUTING.md](CONTRIBUTING.md) |

CI checks style, `mypy --strict`, security and the full test suite on Python 3.10 to 3.13.

### Sister projects

| Project | What it answers |
| --- | --- |
| **raglab** (this one) | Is the answer in my documents, and is it supported? |
| [guardrails](https://github.com/gabrielcampeao/guardrails) | How do I stop an attack while the agent runs? |
| [feint](https://github.com/gabrielcampeao/feint) | How often does an attack on my agent work? |
| [llm-finetuning-lora](https://github.com/gabrielcampeao/llm-finetuning-lora) | Can a small model learn my task on one cheap GPU? |

## License

Released under the [MIT License](LICENSE).
