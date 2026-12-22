"""Measure how well verify_answer finds invented text in real model answers.

Usage:
    python scripts/benchmark_ragtruth.py
    python scripts/benchmark_ragtruth.py --neural --json docs/benchmarks/ragtruth_qa.json

RAGTruth holds answers written by six language models from retrieved passages, with every
invented part marked by people. This script reads the question answering task. The dataset
is downloaded once from a fixed commit into ``--cache``. ``--neural`` adds the LettuceDetect
model, which needs the ``lettucedetect`` extra and is downloaded on first use.

The word check was tuned on the train split only. Use ``--split train`` to tune it further
and keep the test split for the final number. The neural model was trained on the train
split, so its score there means nothing.
"""

from __future__ import annotations

import argparse
import json
import random
import re
import ssl
import sys
import time
import urllib.request
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from raglab import Chunk, GroundingDetector, SearchResult, verify_answer

COMMIT = "c103204b9ce28d6bbad859304bf30de72b8ed8fe"
DATA_URL = "https://raw.githubusercontent.com/ParticleMedia/RAGTruth/{commit}/dataset/{name}"
FILES = ("source_info.jsonl", "response.jsonl")
MAX_FILE_BYTES = 100 * 1024 * 1024
RESAMPLES = 2000
_PASSAGE_LABEL = re.compile(r"passage \d+:")

Outcome = tuple[str, bool, bool]


@dataclass(frozen=True)
class LabeledAnswer:
    question: str
    sources: tuple[SearchResult, ...]
    text: str
    invented: bool


def _tls_context() -> ssl.SSLContext:
    try:
        import certifi
    except ImportError:
        return ssl.create_default_context()
    return ssl.create_default_context(cafile=certifi.where())


def download(cache: Path) -> Path:
    folder = cache / COMMIT
    folder.mkdir(parents=True, exist_ok=True)
    for name in FILES:
        target = folder / name
        if target.is_file():
            continue
        url = DATA_URL.format(commit=COMMIT, name=name)
        print(f"Downloading {url}", file=sys.stderr)
        partial = target.with_suffix(".part")
        with (
            urllib.request.urlopen(url, timeout=60, context=_tls_context()) as response,
            partial.open("wb") as out,
        ):
            received = 0
            while block := response.read(1 << 20):
                received += len(block)
                if received > MAX_FILE_BYTES:
                    raise RuntimeError("File is larger than expected, aborting")
                out.write(block)
        partial.replace(target)
    return folder


def _rows(path: Path) -> Iterator[dict[str, Any]]:
    with path.open(encoding="utf-8") as lines:
        yield from map(json.loads, lines)


def _sources(passages: str) -> tuple[SearchResult, ...]:
    texts = [text.strip() for text in _PASSAGE_LABEL.split(passages) if text.strip()]
    return tuple(
        SearchResult(Chunk(id=str(rank), text=text, document_id=str(rank), position=0), 1.0)
        for rank, text in enumerate(texts, start=1)
    )


def load(folder: Path, split: str) -> list[LabeledAnswer]:
    prompts = {
        row["source_id"]: (row["source_info"]["question"], _sources(row["source_info"]["passages"]))
        for row in _rows(folder / "source_info.jsonl")
        if row["task_type"] == "QA"
    }
    return [
        LabeledAnswer(*prompts[row["source_id"]], row["response"], bool(row["labels"]))
        for row in _rows(folder / "response.jsonl")
        if row["source_id"] in prompts and row["split"] == split and row["quality"] == "good"
    ]


def interval(counts: Sequence[tuple[int, int]]) -> tuple[float, float]:
    """95% interval of a rate, resampling questions because their answers are related."""
    rng = random.Random(0)
    rates = []
    for _ in range(RESAMPLES):
        sample = rng.choices(counts, k=len(counts))
        total = sum(size for _, size in sample)
        if total:
            rates.append(sum(hits for hits, _ in sample) / total)
    rates.sort()
    return round(rates[int(0.025 * len(rates))], 4), round(rates[int(0.975 * len(rates))], 4)


def summarize(outcomes: Sequence[Outcome]) -> dict[str, Any]:
    counts: dict[bool, dict[str, tuple[int, int]]] = {True: {}, False: {}}
    for question, invented, rejected in outcomes:
        hits, size = counts[invented].get(question, (0, 0))
        counts[invented][question] = (hits + rejected, size + 1)
    caught, bad = (sum(column) for column in zip(*counts[True].values(), strict=True))
    alarms, good = (sum(column) for column in zip(*counts[False].values(), strict=True))
    catch_rate, alarm_rate = caught / bad, alarms / good
    return {
        "caught": caught,
        "invented_answers": bad,
        "catch_rate": round(catch_rate, 4),
        "catch_rate_95": interval(list(counts[True].values())),
        "false_alarms": alarms,
        "supported_answers": good,
        "false_alarm_rate": round(alarm_rate, 4),
        "false_alarm_rate_95": interval(list(counts[False].values())),
        "balanced_accuracy": round((catch_rate + 1 - alarm_rate) / 2, 4),
    }


def delivery_row(result: dict[str, Any], invented_share: float | None = None) -> str:
    """Return table cells for 1,000 answers when only the verified ones are shown.

    ``invented_share`` replaces the share of invented answers measured in this benchmark.
    """
    invented, supported = result["invented_answers"], result["supported_answers"]
    share = invented / (invented + supported) if invented_share is None else invented_share
    caught = 1000 * share * result["caught"] / invented
    rejected = 1000 * (1 - share) * result["false_alarms"] / supported
    wrong, held = 1000 * share - caught, caught + rejected
    return (
        f"{1000 - held:.0f} | {wrong:.0f} ({wrong / (1000 - held):.1%}) | "
        f"{held:.0f} | {rejected:.0f} |"
    )


def evaluate(answers: Sequence[LabeledAnswer], detector: GroundingDetector | None) -> list[Outcome]:
    outcomes: list[Outcome] = []
    for answer in answers:
        report = verify_answer(
            answer.text, answer.sources, question=answer.question, detector=detector
        )
        outcomes.append((answer.question, answer.invented, not report.is_verified))
    return outcomes


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Benchmark verify_answer on RAGTruth.")
    parser.add_argument("--split", choices=("train", "test"), default="test")
    parser.add_argument(
        "--cache", type=Path, default=Path.home() / ".cache" / "raglab" / "ragtruth"
    )
    parser.add_argument("--neural", action="store_true", help="add the LettuceDetect model")
    parser.add_argument("--device", default="cpu", help="device for the neural model")
    parser.add_argument("--json", type=Path, default=None, help="also write results to this file")
    args = parser.parse_args(argv)

    answers = load(download(args.cache), args.split)
    print(f"RAGTruth QA {args.split}: {len(answers)} answers", file=sys.stderr)
    systems: dict[str, GroundingDetector | None] = {"words and numbers": None}
    if args.neural:
        from raglab.integrations import LettuceGroundingDetector

        detector = LettuceGroundingDetector(device=args.device)
        systems[detector.model_name] = detector

    rows = []
    for name, detector_or_none in systems.items():
        started = time.perf_counter()
        summary = summarize(evaluate(answers, detector_or_none))
        latency = (time.perf_counter() - started) * 1000 / len(answers)
        rows.append({"system": name, **summary, "ms_per_answer": round(latency, 1)})
        print(
            f"{name:<44} caught {summary['catch_rate']:.1%}  "
            f"false alarms {summary['false_alarm_rate']:.1%}  "
            f"balanced accuracy {summary['balanced_accuracy']:.3f}  {latency:.1f} ms/answer"
        )
        print(f"  shown, wrong, held back, good but held back: {delivery_row(summary)}")
    if args.json is not None:
        report = {
            "dataset": "RAGTruth QA",
            "commit": COMMIT,
            "split": args.split,
            "answers": len(answers),
            "questions": len({answer.question for answer in answers}),
            "results": rows,
        }
        args.json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
