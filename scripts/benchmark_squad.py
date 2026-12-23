"""Measure right answers, refusals and both answer checks on public SQuAD 2.0 questions.

Usage:
    llama-server -m model.gguf --port 8080
    python scripts/benchmark_squad.py --model NAME --json docs/benchmarks/squad.json
    python scripts/benchmark_squad.py --neural --json docs/benchmarks/squad.json

Half of the questions have their answer in the paragraph. The other half were written by
people to look answerable from it when they are not. The model reads that one paragraph, so
retrieval plays no part. Questions are drawn with a fixed seed from the development set,
which is downloaded once from a fixed commit into ``--cache``.

Answers already in the ``--json`` file are kept, so a stopped run continues and ``--neural``
can score them later without a model server. The file has question ids and not the questions,
which carry their own license.
"""

from __future__ import annotations

import argparse
import json
import random
import re
import string
import sys
import urllib.request
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from raglab import (
    Chunk,
    GenerationError,
    Generator,
    GroundingDetector,
    OpenAICompatibleGenerator,
    SearchResult,
    verify_answer,
    wilson_interval,
)
from raglab.prompting import DEFAULT_TEMPLATE, format_context
from raglab.refusal import opens_with_refusal

COMMIT = "240e165ab706d95bd4323653bb92421f446208cf"
DATA_URL = (
    f"https://raw.githubusercontent.com/rajpurkar/SQuAD-explorer/{COMMIT}/dataset/dev-v2.0.json"
)
SEED = 0
CHECKS = {"word_check": "words and numbers", "neural_check": "LettuceGroundingDetector"}
_ARTICLES = re.compile(r"\b(?:a|an|the)\b")
_PUNCTUATION = str.maketrans("", "", string.punctuation)


@dataclass(frozen=True)
class Question:
    id: str
    text: str
    source: SearchResult
    answers: tuple[str, ...]


def download(cache: Path) -> Path:
    target = cache / COMMIT / "dev-v2.0.json"
    if not target.is_file():
        target.parent.mkdir(parents=True, exist_ok=True)
        print(f"Downloading {DATA_URL}", file=sys.stderr)
        partial = target.with_suffix(".part")
        with urllib.request.urlopen(DATA_URL, timeout=60) as response:
            partial.write_bytes(response.read())
        partial.replace(target)
    return target


def load(path: Path) -> list[Question]:
    questions = []
    for article in json.loads(path.read_text(encoding="utf-8"))["data"]:
        for paragraph in article["paragraphs"]:
            chunk = Chunk(
                id=article["title"], text=paragraph["context"], document_id="", position=0
            )
            for row in paragraph["qas"]:
                answers = () if row["is_impossible"] else tuple(a["text"] for a in row["answers"])
                source = SearchResult(chunk, 1.0)
                questions.append(Question(row["id"], row["question"], source, answers))
    return questions


def draw(questions: Sequence[Question], size: int) -> list[Question]:
    """Draw the same number of questions with and without an answer."""
    rng = random.Random(SEED)
    answerable = [question for question in questions if question.answers]
    unanswerable = [question for question in questions if not question.answers]
    return rng.sample(answerable, size) + rng.sample(unanswerable, size)


def _words(text: str) -> str:
    plain = _ARTICLES.sub(" ", text.lower().translate(_PUNCTUATION))
    return f" {' '.join(plain.split())} "


def has_answer(text: str, answers: Sequence[str]) -> bool:
    """Tell whether one of the accepted answers appears in the text as whole words."""
    return any(_words(answer) in _words(text) for answer in answers if _words(answer).strip())


def ask(generator: Generator, question: Question) -> str:
    sources = [question.source]
    prompt = DEFAULT_TEMPLATE.format(context=format_context(sources), question=question.text)
    return generator.generate(question.text, prompt, sources)


def score(
    question: Question, answer: str, detector: GroundingDetector | None = None
) -> dict[str, Any]:
    sources = [question.source]
    report = verify_answer(answer, sources, question=question.text)
    row: dict[str, Any] = {
        "id": question.id,
        "answerable": bool(question.answers),
        "answer": answer,
        "refused": report.abstained,
        "declined": opens_with_refusal(answer),
        "right": has_answer(answer, question.answers) and not opens_with_refusal(answer),
        "word_check": report.is_verified,
    }
    if detector is not None:
        neural = verify_answer(answer, sources, question=question.text, detector=detector)
        row["neural_check"] = neural.is_verified
    return row


def summarize(rows: Sequence[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    answerable = [row for row in rows if row["answerable"]]
    unanswerable = [row for row in rows if not row["answerable"]]
    groups = {
        "right answers": [row["right"] for row in answerable],
        "declined by mistake": [row["declined"] for row in answerable],
        "declined: no answer in the text": [row["declined"] for row in unanswerable],
        "refusals the check recognizes": [row["refused"] for row in rows if row["declined"]],
    }
    for key, name in CHECKS.items():
        if rows and all(key in row for row in rows):
            right = [not row[key] for row in answerable if row["right"]]
            made_up = [not row[key] for row in unanswerable if not row["declined"]]
            groups[f"{name}: right answers rejected"] = right
            groups[f"{name}: unsupported answers caught"] = made_up
    return {
        name: {
            "hits": sum(hits),
            "total": len(hits),
            "interval": [round(end, 4) for end in wilson_interval(sum(hits), len(hits))],
        }
        for name, hits in groups.items()
        if hits
    }


def write(path: Path, model: str, rows: Sequence[dict[str, Any]]) -> None:
    report = {
        "dataset": "SQuAD 2.0 development set",
        "commit": COMMIT,
        "seed": SEED,
        "model": model,
        "summary": summarize(rows),
        "answers": list(rows),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(report, indent=1, ensure_ascii=False) + "\n"
    partial = path.with_suffix(".part")
    partial.write_text(text, encoding="utf-8", newline="\n")
    partial.replace(path)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Benchmark a language model on SQuAD 2.0.")
    parser.add_argument("--model", default="", help="model name sent to the server")
    parser.add_argument("--base-url", default="http://127.0.0.1:8080/v1")
    parser.add_argument("--size", type=int, default=100, help="questions of each kind")
    parser.add_argument("--timeout", type=float, default=300.0, help="seconds per answer")
    parser.add_argument("--neural", action="store_true", help="add the LettuceDetect model")
    parser.add_argument("--cache", type=Path, default=Path.home() / ".cache" / "raglab" / "squad")
    parser.add_argument("--json", type=Path, required=True, help="results file, also read first")
    args = parser.parse_args(argv)

    saved: dict[str, Any] = {}
    if args.json.is_file():
        saved = json.loads(args.json.read_text(encoding="utf-8"))
    answers = {row["id"]: row["answer"] for row in saved.get("answers", [])}
    model = args.model or saved.get("model", "")
    if saved and saved["model"] != model:
        parser.error(f"{args.json} holds answers of {saved['model']}")
    detector = None
    if args.neural:
        from raglab.integrations import LettuceGroundingDetector

        detector = LettuceGroundingDetector(device="cpu")

    generator = OpenAICompatibleGenerator(model, base_url=args.base_url, timeout=args.timeout)
    questions = draw(load(download(args.cache)), args.size)
    if not answers.keys() <= {question.id for question in questions}:
        parser.error(f"{args.json} holds answers to other questions. Use a larger --size")
    missing = [question for question in questions if question.id not in answers]
    if missing and not args.model:
        parser.error("--model is required to answer new questions")
    failed = 0
    for question in missing:
        try:
            answers[question.id] = ask(generator, question)
        except GenerationError as error:
            failed += 1
            print(f"{question.id}: {error}", file=sys.stderr)
            continue
        write(args.json, model, [score(q, answers[q.id]) for q in questions if q.id in answers])
    rows = [score(q, answers[q.id], detector) for q in questions if q.id in answers]
    write(args.json, model, rows)
    for name, group in summarize(rows).items():
        low, high = group["interval"]
        print(f"{name:<55} {group['hits']} of {group['total']}  ({low:.0%} to {high:.0%})")
    if failed:
        print(f"{failed} requests failed. Run the same command again.", file=sys.stderr)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
