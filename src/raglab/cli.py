from __future__ import annotations

import argparse
import json
import os
import sys
from collections.abc import Callable, Iterator, Sequence
from dataclasses import asdict
from pathlib import Path

from raglab import __version__
from raglab.cache import SemanticCache
from raglab.diagnosis import diagnose
from raglab.documents import load_directory
from raglab.embedding_cache import CachedEmbedder
from raglab.embeddings import Embedder, HashingEmbedder
from raglab.evaluation import EvalCase, evaluate_retrieval, load_cases
from raglab.generation import (
    ExtractiveGenerator,
    GenerationError,
    Generator,
    OpenAICompatibleGenerator,
)
from raglab.hnsw import HNSWVectorStore
from raglab.integrations.embeddings import OllamaEmbedder, OpenAIEmbedder
from raglab.integrations.qdrant import QdrantVectorStore
from raglab.integrations.sentence_transformers import (
    DEFAULT_EMBEDDING_MODEL,
    CrossEncoderReranker,
    SentenceTransformerEmbedder,
)
from raglab.models import Document
from raglab.pipeline import Answer, RAGPipeline
from raglab.query import MultiQueryRetriever
from raglab.reranking import CrossTermReranker, Reranker
from raglab.retrievers import (
    RETRIEVER_NAMES,
    BM25Retriever,
    DenseRetriever,
    HybridRetriever,
    Retriever,
    create_retriever,
)
from raglab.security import ContextSanitizer
from raglab.server import create_server
from raglab.vectorstore import InMemoryVectorStore, VectorStore

PREVIEW_LENGTH = 110
WRITE_TOKEN_ENV = "RAGLAB_WRITE_TOKEN"
REPORTED_SETTINGS = (
    "generator",
    "model",
    "k",
    "max_tokens",
    "max_chars",
    "overlap",
    "markdown",
    "retriever",
    "embedder",
    "embedding_model",
    "dense_weight",
    "rerank",
    "reranker",
    "mmr",
    "expand_queries",
    "sanitize",
)
EMBEDDER_NAMES = ("hashing", "sentence-transformers", "openai", "ollama")


def _add_index_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--data", required=True, help="directory with .md or .txt files to index")
    parser.add_argument("--k", type=int, default=3, help="number of chunks to retrieve")
    parser.add_argument("--max-chars", type=int, default=500, help="maximum characters per chunk")
    parser.add_argument(
        "--overlap", type=int, default=1, help="sentences shared by neighboring chunks"
    )
    parser.add_argument(
        "--markdown",
        action="store_true",
        help="preserve Markdown section headings and fenced code blocks",
    )


def _add_ranking_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--retriever", choices=RETRIEVER_NAMES, default="hybrid")
    parser.add_argument(
        "--backend",
        choices=("memory", "hnsw", "qdrant"),
        default="memory",
        help="vector store backend used by dense and hybrid retrievers",
    )
    parser.add_argument(
        "--qdrant-url",
        default=None,
        help="Qdrant server URL such as http://localhost:6333 (defaults to in memory)",
    )
    parser.add_argument(
        "--embedder",
        choices=EMBEDDER_NAMES,
        default="hashing",
        help="embedder for dense and hybrid retrieval; neural options need their extra",
    )
    parser.add_argument(
        "--embedding-model",
        default=None,
        help="model name for the chosen embedder, such as BAAI/bge-small-en-v1.5",
    )
    parser.add_argument(
        "--embedding-cache",
        default=None,
        metavar="PATH",
        help="SQLite file that keeps passage embeddings across runs",
    )
    parser.add_argument(
        "--dense-weight",
        type=float,
        default=1.0,
        help="weight of the dense retriever in hybrid fusion, with BM25 fixed at 1.0",
    )
    parser.add_argument(
        "--rerank",
        action="store_true",
        help="apply second stage lexical cross feature reranking",
    )
    parser.add_argument(
        "--reranker",
        choices=("cross-term", "cross-encoder"),
        default=None,
        help="second stage reranker; implies --rerank",
    )
    parser.add_argument(
        "--mmr",
        type=float,
        default=None,
        help="apply Maximal Marginal Relevance with lambda between 0 and 1",
    )
    parser.add_argument(
        "--expand-queries",
        action="store_true",
        help="expand operational acronyms using multi query RRF fusion",
    )
    parser.add_argument(
        "--sanitize",
        action="store_true",
        help="strip invisible characters and block indirect prompt injection",
    )


def _add_filter_option(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--filter",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="restrict retrieval to chunks matching metadata key=value",
    )


def _add_generator_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--generator", choices=("extractive", "openai"), default="extractive")
    parser.add_argument(
        "--model", default="gpt-4o-mini", help="model name for the openai generator"
    )
    parser.add_argument("--base-url", default=None, help="base URL of an OpenAI compatible API")
    parser.add_argument(
        "--timeout", type=float, default=60.0, help="seconds to wait for the model, more on a CPU"
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="raglab",
        description="Reference Retrieval Augmented Generation engine and evaluation CLI.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    commands = parser.add_subparsers(dest="command", required=True)

    ask = commands.add_parser("ask", help="answer a question from retrieved context")
    ask.add_argument("question")
    ask.add_argument(
        "--stream", action="store_true", help="print the answer as the generator produces it"
    )
    _add_index_options(ask)
    _add_ranking_options(ask)
    _add_filter_option(ask)
    ask.add_argument(
        "--max-tokens",
        type=int,
        default=None,
        help="pack retrieved chunks up to a maximum context token budget",
    )
    _add_generator_options(ask)
    ask.add_argument(
        "--show-prompt", action="store_true", help="print the prompt sent to the model"
    )
    ask.add_argument(
        "--cache",
        action="store_true",
        help="enable filter isolated semantic query caching",
    )
    ask.add_argument(
        "--show-trace",
        action="store_true",
        help="print stage latency and grounding verification details",
    )
    ask.set_defaults(handler=_run_ask)

    search = commands.add_parser("search", help="show the chunks a query retrieves")
    search.add_argument("query")
    _add_index_options(search)
    _add_ranking_options(search)
    _add_filter_option(search)
    search.set_defaults(handler=_run_search)

    evaluate = commands.add_parser("evaluate", help="compare retrievers on labeled questions")
    _add_index_options(evaluate)
    evaluate.add_argument("--cases", required=True, help="JSON file with evaluation cases")
    evaluate.add_argument(
        "--rerank",
        action="store_true",
        help="apply second stage reranking on top of each retriever",
    )
    evaluate.add_argument(
        "--mmr",
        type=float,
        default=None,
        help="apply Maximal Marginal Relevance with lambda between 0 and 1",
    )
    evaluate.set_defaults(handler=_run_evaluate)

    diagnosis = commands.add_parser("diagnose", help="find which step loses each wrong answer")
    _add_index_options(diagnosis)
    _add_ranking_options(diagnosis)
    _add_generator_options(diagnosis)
    diagnosis.add_argument("--cases", required=True, help="JSON file with evaluation cases")
    diagnosis.add_argument(
        "--max-tokens", type=int, default=None, help="maximum context token budget"
    )
    diagnosis.add_argument("--json", default=None, help="also write every answer to this file")
    diagnosis.set_defaults(handler=_run_diagnose)

    serve = commands.add_parser("serve", help="start HTTP API and interactive RAG inspector")
    _add_index_options(serve)
    _add_ranking_options(serve)
    _add_filter_option(serve)
    serve.add_argument("--host", default="127.0.0.1", help="interface to bind")
    serve.add_argument("--port", type=int, default=8000, help="TCP port to bind")
    serve.add_argument("--max-tokens", type=int, default=260, help="maximum context token budget")
    _add_generator_options(serve)
    serve.add_argument("--cache", action="store_true", help="enable semantic query caching")
    serve.add_argument(
        "--index-file",
        default=None,
        help="load the index from this JSON file, or build it from --data and save it there; "
        "writes through the API are saved to it",
    )
    serve.add_argument(
        "--allow-writes",
        action="store_true",
        help=f"enable /v1/ingest and /v1/remove, guarded by the {WRITE_TOKEN_ENV} bearer token",
    )
    serve.set_defaults(handler=_run_serve)
    return parser


def _load_documents(path: str) -> list[Document]:
    documents = load_directory(path)
    if not documents:
        raise ValueError(f"No .md or .txt files found in {path}")
    return documents


def _parse_cli_filters(items: Sequence[str]) -> dict[str, str] | None:
    if not items:
        return None
    parsed: dict[str, str] = {}
    for entry in items:
        if "=" not in entry:
            raise ValueError(f"Invalid filter '{entry}'. Expected KEY=VALUE")
        key, value = entry.split("=", 1)
        clean_key, clean_value = key.strip(), value.strip()
        if not clean_key or not clean_value:
            raise ValueError(f"Invalid filter '{entry}'. Expected non empty KEY=VALUE")
        parsed[clean_key] = clean_value
    return parsed


def _build_generator(args: argparse.Namespace) -> Generator:
    if args.generator == "openai":
        return OpenAICompatibleGenerator(args.model, base_url=args.base_url, timeout=args.timeout)
    return ExtractiveGenerator()


def _build_embedder(args: argparse.Namespace) -> Embedder:
    existing = getattr(args, "_embedder", None)
    if isinstance(existing, Embedder):
        return existing
    name = getattr(args, "embedder", "hashing")
    model = getattr(args, "embedding_model", None)
    embedder: Embedder
    if name == "sentence-transformers":
        embedder = SentenceTransformerEmbedder(model or DEFAULT_EMBEDDING_MODEL)
    elif name == "openai":
        embedder = OpenAIEmbedder(model or "text-embedding-3-small")
    elif name == "ollama":
        embedder = OllamaEmbedder(model or "nomic-embed-text")
    else:
        embedder = HashingEmbedder()
    cache_path = getattr(args, "embedding_cache", None)
    if cache_path:
        embedder = CachedEmbedder(embedder, cache_path)
    args._embedder = embedder
    return embedder


def _build_reranker(args: argparse.Namespace) -> Reranker | None:
    name = getattr(args, "reranker", None)
    if name is None and getattr(args, "rerank", False):
        name = "cross-term"
    if name == "cross-encoder":
        return CrossEncoderReranker()
    if name == "cross-term":
        return CrossTermReranker()
    return None


def _select_retriever(name: str, args: argparse.Namespace) -> Retriever:
    if name not in ("dense", "hybrid"):
        base = create_retriever(name)
    else:
        backend = getattr(args, "backend", "memory")
        store: VectorStore
        if backend == "qdrant":
            store = QdrantVectorStore(url=getattr(args, "qdrant_url", None))
        elif backend == "hnsw":
            store = HNSWVectorStore()
        else:
            store = InMemoryVectorStore()
        dense = DenseRetriever(_build_embedder(args), store)
        base = (
            dense
            if name == "dense"
            else HybridRetriever(
                [dense, BM25Retriever()], weights=[getattr(args, "dense_weight", 1.0), 1.0]
            )
        )
    if getattr(args, "expand_queries", False):
        return MultiQueryRetriever(base)
    return base


def _build_pipeline(
    args: argparse.Namespace,
    retriever_name: str,
    documents: Sequence[Document],
    generator: Generator | None = None,
) -> RAGPipeline:
    reranker = _build_reranker(args)
    sanitizer = ContextSanitizer() if getattr(args, "sanitize", False) else None
    cache = SemanticCache() if getattr(args, "cache", False) else None
    pipeline = RAGPipeline(
        _select_retriever(retriever_name, args),
        generator,
        reranker=reranker,
        sanitizer=sanitizer,
        cache=cache,
        mmr_lambda=getattr(args, "mmr", None),
        max_context_tokens=getattr(args, "max_tokens", None),
        markdown_aware=getattr(args, "markdown", False),
        max_chars=args.max_chars,
        overlap=args.overlap,
        top_k=args.k,
    )
    pipeline.ingest(documents)
    return pipeline


def _preview(text: str) -> str:
    flat = " ".join(text.split())
    return flat if len(flat) <= PREVIEW_LENGTH else flat[: PREVIEW_LENGTH - 3] + "..."


def _run_ask(args: argparse.Namespace) -> int:
    documents = _load_documents(args.data)
    pipeline = _build_pipeline(args, args.retriever, documents, _build_generator(args))
    filters = _parse_cli_filters(args.filter)
    if args.stream:
        print("Answer:")
        answer = None
        for item in pipeline.ask_stream(args.question, filters=filters):
            if isinstance(item, Answer):
                answer = item
            else:
                print(item, end="", flush=True)
        print()
        print()
        if answer is None:
            raise RuntimeError("The pipeline finished without an answer")
        if args.show_prompt:
            print("Prompt:")
            print(answer.prompt)
            print()
    else:
        answer = pipeline.ask(args.question, filters=filters)
        if args.show_prompt:
            print("Prompt:")
            print(answer.prompt)
            print()
        print("Answer:")
        print(answer.text)
        print()
    refused = answer.grounding.abstained
    print("Closest documents, none of them answers the question:" if refused else "Sources:")
    if not answer.sources:
        print("  none")
    for number, result in enumerate(answer.sources, start=1):
        section = result.chunk.metadata.get("section")
        label = f"{result.chunk.source} ({section})" if section else result.chunk.source
        print(f"  [{number}] {label} (score {result.score:.4f})")
    if args.show_trace:
        print()
        status = "verified" if answer.grounding.is_verified else "unverified"
        print(
            f"Grounding: {status} (ratio {answer.grounding.grounded_ratio:.2f}, "
            f"abstained={answer.grounding.abstained})"
        )
        print(
            f"Trace: total={answer.trace.total_ms:.2f}ms "
            f"retrieval={answer.trace.retrieval_ms:.2f}ms "
            f"rerank={answer.trace.rerank_ms:.2f}ms "
            f"tokens={answer.trace.context_tokens}"
        )
    return 0


def _run_search(args: argparse.Namespace) -> int:
    documents = _load_documents(args.data)
    pipeline = _build_pipeline(args, args.retriever, documents)
    filters = _parse_cli_filters(args.filter)
    results = pipeline.retrieve(args.query, filters=filters)
    if not results:
        print("No matching chunks.")
        return 0
    for number, result in enumerate(results, start=1):
        print(f"[{number}] {result.chunk.id}  score={result.score:.4f}")
        print(f"    {_preview(result.chunk.text)}")
    return 0


def _run_evaluate(args: argparse.Namespace) -> int:
    documents = _load_documents(args.data)
    cases = load_cases(args.cases)
    answerable_count = sum(1 for case in cases if case.answerable)
    if answerable_count == 0:
        raise ValueError("At least one answerable evaluation case is required")
    print(f"Evaluated {answerable_count} questions with k={args.k}")
    print()
    print(f"{'retriever':<10} {'hit rate':>9} {'mrr':>7} {'ndcg':>7} {'recall':>7}")
    for name in RETRIEVER_NAMES:
        pipeline = _build_pipeline(args, name, documents)
        report = evaluate_retrieval(pipeline.retrieve, cases, args.k)
        print(
            f"{name:<10} {report.hit_rate:>9.2f} {report.mrr:>7.2f} "
            f"{report.ndcg:>7.2f} {report.recall:>7.2f}"
        )
    return 0


def _announced(cases: Sequence[EvalCase]) -> Iterator[EvalCase]:
    for number, case in enumerate(cases, start=1):
        print(f"{number}/{len(cases)} {case.question}", file=sys.stderr)
        yield case


def _run_diagnose(args: argparse.Namespace) -> int:
    cases = load_cases(args.cases)
    documents = _load_documents(args.data)
    pipeline = _build_pipeline(args, args.retriever, documents, _build_generator(args))
    report = diagnose(pipeline, _announced(cases))
    print(report.summary())
    if args.json:
        settings = {name: getattr(args, name) for name in REPORTED_SETTINGS}
        target = Path(args.json)
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = {"settings": settings, "cases": [asdict(case) for case in report.cases]}
        text = json.dumps(payload, indent=1, ensure_ascii=False) + "\n"
        target.write_text(text, encoding="utf-8", newline="\n")
    return 0


def _run_serve(args: argparse.Namespace) -> int:
    index_file = Path(args.index_file) if args.index_file else None
    if index_file is not None and index_file.is_file():
        pipeline = _build_pipeline(args, args.retriever, [], _build_generator(args))
        loaded = pipeline.load_index(index_file)
        print(f"Loaded {loaded} chunks from {index_file}")
    else:
        documents = _load_documents(args.data)
        pipeline = _build_pipeline(args, args.retriever, documents, _build_generator(args))
        if index_file is not None:
            pipeline.save_index(index_file)
    write_token = None
    if args.allow_writes:
        write_token = os.environ.get(WRITE_TOKEN_ENV, "")
        if not write_token:
            raise ValueError(f"--allow-writes needs the {WRITE_TOKEN_ENV} environment variable")
    server = create_server(
        pipeline,
        host=args.host,
        port=args.port,
        write_token=write_token,
        index_path=index_file,
    )
    raw_host = server.server_address[0]
    bound_host = raw_host.decode("utf-8") if isinstance(raw_host, bytes) else str(raw_host)
    bound_port = server.server_address[1]
    print(f"raglab Inspector listening on http://{bound_host}:{bound_port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        handler: Callable[[argparse.Namespace], int] = args.handler
        return handler(args)
    except (OSError, ValueError, RuntimeError, GenerationError) as error:
        print(f"raglab: error: {error}", file=sys.stderr)
        return 1
