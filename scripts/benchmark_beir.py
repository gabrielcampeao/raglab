"""Measure raglab retrievers on public BEIR datasets with nDCG@10 and Recall@100.

Usage:
    python scripts/benchmark_beir.py --dataset scifact
    python scripts/benchmark_beir.py --dataset nfcorpus --neural

The dataset zip is downloaded once from the official BEIR mirror into ``--cache`` and
read straight from the archive, without extracting files to disk. ``--neural`` adds the
sentence-transformers embedder and cross encoder, which need the
``sentence-transformers`` extra and download their models on first use.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import math
import ssl
import sys
import time
import urllib.request
import zipfile
from collections.abc import Callable
from pathlib import Path

from raglab import BM25Retriever, Chunk, DenseRetriever, HashingEmbedder, HybridRetriever
from raglab.retrievers import Retriever

BEIR_URL = "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/{name}.zip"
DATASETS = ("scifact", "nfcorpus", "arguana", "scidocs", "fiqa", "trec-covid")
MAX_ARCHIVE_BYTES = 600 * 1024 * 1024
RERANK_DEPTH = 30

Qrels = dict[str, dict[str, int]]
Search = Callable[[str], list[str]]


def _tls_context() -> ssl.SSLContext:
    try:
        import certifi
    except ImportError:
        return ssl.create_default_context()
    return ssl.create_default_context(cafile=certifi.where())


def download(name: str, cache: Path) -> Path:
    cache.mkdir(parents=True, exist_ok=True)
    target = cache / f"{name}.zip"
    if target.is_file():
        return target
    url = BEIR_URL.format(name=name)
    print(f"Downloading {url}", file=sys.stderr)
    partial = target.with_suffix(".part")
    with (
        urllib.request.urlopen(url, timeout=60, context=_tls_context()) as response,
        partial.open("wb") as out,
    ):
        received = 0
        while block := response.read(1 << 20):
            received += len(block)
            if received > MAX_ARCHIVE_BYTES:
                raise RuntimeError("Archive is larger than expected, aborting")
            out.write(block)
    partial.replace(target)
    return target


def _lines(archive: zipfile.ZipFile, name: str, member: str) -> io.TextIOWrapper:
    wanted = f"{name}/{member}"
    if wanted not in archive.namelist():
        raise RuntimeError(f"{wanted} is missing from the archive")
    return io.TextIOWrapper(archive.open(wanted), encoding="utf-8")


def load(name: str, archive_path: Path, split: str) -> tuple[list[Chunk], dict[str, str], Qrels]:
    with zipfile.ZipFile(archive_path) as archive:
        chunks: list[Chunk] = []
        with _lines(archive, name, "corpus.jsonl") as corpus:
            for line in corpus:
                row = json.loads(line)
                doc_id = str(row["_id"])
                text = f"{row.get('title', '')}\n{row['text']}".strip()
                chunks.append(Chunk(id=doc_id, text=text, document_id=doc_id, position=0))
        with _lines(archive, name, "queries.jsonl") as raw_queries:
            queries = {str(row["_id"]): str(row["text"]) for row in map(json.loads, raw_queries)}
        qrels: Qrels = {}
        with _lines(archive, name, f"qrels/{split}.tsv") as raw_qrels:
            reader = csv.reader(raw_qrels, delimiter="\t")
            next(reader)
            for query_id, doc_id, score in reader:
                if int(score) > 0:
                    qrels.setdefault(query_id, {})[doc_id] = int(score)
    return chunks, {qid: queries[qid] for qid in qrels if qid in queries}, qrels


def ndcg_at(ranked: list[str], relevant: dict[str, int], k: int) -> float:
    dcg = sum(
        (2 ** relevant.get(doc_id, 0) - 1) / math.log2(rank + 2)
        for rank, doc_id in enumerate(ranked[:k])
    )
    ideal = sorted(relevant.values(), reverse=True)[:k]
    idcg = sum((2**grade - 1) / math.log2(rank + 2) for rank, grade in enumerate(ideal))
    return dcg / idcg if idcg else 0.0


def recall_at(ranked: list[str], relevant: dict[str, int], k: int) -> float:
    return len(set(ranked[:k]) & set(relevant)) / len(relevant)


def evaluate(search: Search, queries: dict[str, str], qrels: Qrels) -> tuple[float, float, float]:
    ndcg = recall = 0.0
    started = time.perf_counter()
    for query_id, text in queries.items():
        ranked = search(text)
        ndcg += ndcg_at(ranked, qrels[query_id], 10)
        recall += recall_at(ranked, qrels[query_id], 100)
    elapsed = (time.perf_counter() - started) * 1000 / len(queries)
    return ndcg / len(queries), recall / len(queries), elapsed


def _from_retriever(retriever: Retriever) -> Search:
    return lambda query: [hit.chunk.document_id for hit in retriever.retrieve(query, 100)]


def build_systems(chunks: list[Chunk], neural: bool) -> dict[str, Search]:
    systems: dict[str, Retriever] = {
        "bm25": BM25Retriever(),
        "hashing dense": DenseRetriever(HashingEmbedder()),
        "hybrid bm25 + hashing": HybridRetriever(
            [DenseRetriever(HashingEmbedder()), BM25Retriever()], candidate_pool=100
        ),
    }
    if neural:
        from raglab.integrations import SentenceTransformerEmbedder

        embedder = SentenceTransformerEmbedder()
        systems["bge small dense"] = DenseRetriever(embedder)
        systems["hybrid bm25 + bge"] = HybridRetriever(
            [DenseRetriever(embedder), BM25Retriever()], candidate_pool=100
        )
    searches: dict[str, Search] = {}
    for name, retriever in systems.items():
        started = time.perf_counter()
        retriever.index(chunks)
        print(f"indexed {name} in {time.perf_counter() - started:.1f} s", file=sys.stderr)
        searches[name] = _from_retriever(retriever)
    if neural:
        from raglab.integrations import CrossEncoderReranker

        reranker = CrossEncoderReranker()
        base = systems["hybrid bm25 + bge"]

        def reranked(query: str) -> list[str]:
            candidates = base.retrieve(query, 100)
            head = reranker.rerank(query, candidates[:RERANK_DEPTH])
            return [hit.chunk.document_id for hit in head + candidates[RERANK_DEPTH:]]

        searches[f"hybrid bm25 + bge + cross encoder top {RERANK_DEPTH}"] = reranked
    return searches


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Benchmark raglab retrievers on BEIR.")
    parser.add_argument("--dataset", choices=DATASETS, default="scifact")
    parser.add_argument("--split", default="test")
    parser.add_argument("--cache", type=Path, default=Path.home() / ".cache" / "raglab" / "beir")
    parser.add_argument("--neural", action="store_true", help="add sentence-transformers systems")
    parser.add_argument("--max-queries", type=int, default=None, help="evaluate a subset")
    parser.add_argument("--json", type=Path, default=None, help="also write results to this file")
    args = parser.parse_args(argv)

    chunks, queries, qrels = load(args.dataset, download(args.dataset, args.cache), args.split)
    if args.max_queries is not None:
        queries = dict(list(queries.items())[: args.max_queries])
    print(f"{args.dataset}: {len(chunks)} documents, {len(queries)} queries", file=sys.stderr)

    rows = []
    for name, search in build_systems(chunks, args.neural).items():
        ndcg, recall, latency = evaluate(search, queries, qrels)
        rows.append(
            {
                "system": name,
                "ndcg@10": round(ndcg, 4),
                "recall@100": round(recall, 4),
                "ms_per_query": round(latency, 1),
            }
        )
        print(f"{name:<44} nDCG@10 {ndcg:.4f}  Recall@100 {recall:.4f}  {latency:8.1f} ms/query")
    if args.json is not None:
        summary = {
            "dataset": args.dataset,
            "split": args.split,
            "documents": len(chunks),
            "queries": len(queries),
            "results": rows,
        }
        args.json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
