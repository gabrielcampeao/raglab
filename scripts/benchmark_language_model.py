"""Measure the answers of a language model on the Incident Copilot questions.

Usage:
    llama-server -m model.gguf --port 8080
    python scripts/benchmark_language_model.py --model NAME --json docs/benchmarks/NAME.json

Any server with the OpenAI chat API works. 20 of the 36 questions list the facts that a
right answer contains. The documents do not answer the other 16, so the model should refuse.
The output keeps every answer, because a fact can also appear in a wrong sentence and only
a person reading it can tell.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from raglab import GenerationError, Generator, OpenAICompatibleGenerator, load_cases
from raglab.evaluation import _contains_facts
from raglab.prompting import format_context

UNRELATED, CLOSE = "unanswerable", "near_miss"


def measure(generator: Generator, sources: int, context_tokens: int) -> list[dict[str, Any]]:
    root = str(Path(__file__).resolve().parents[1])
    if root not in sys.path:
        sys.path.insert(0, root)
    from projects.incident_copilot.copilot import BENCHMARK_PATH, build_incident_copilot

    pipeline = build_incident_copilot(generator=generator, max_context_tokens=context_tokens)
    rows: list[dict[str, Any]] = []
    for case in load_cases(BENCHMARK_PATH):
        facts = case.expected_facts
        row = {
            "category": case.category,
            "question": case.question,
            "answer": "",
            "right": False if facts else None,
            "facts_in_context": False if facts else None,
            "refused": False,
            "verified": False,
            "error": "",
        }
        try:
            answer = pipeline.ask(case.question, k=sources, filters=case.filter_map or None)
        except GenerationError as error:
            row["error"] = str(error)
        else:
            refused = answer.grounding.abstained
            row |= {
                "answer": answer.text,
                "refused": refused,
                "verified": answer.grounding.is_verified,
            }
            if facts:
                row["right"] = not refused and _contains_facts(answer.text, facts)
                row["facts_in_context"] = _contains_facts(format_context(answer.sources), facts)
        rows.append(row)
        print(f"{len(rows)}: {case.question}", file=sys.stderr)
    return rows


def wilson(hits: int, total: int) -> list[float]:
    """95% interval of a rate from a small number of questions."""
    z = 1.96
    rate, scale = hits / total, 1 + z * z / total
    middle = rate + z * z / (2 * total)
    margin = z * math.sqrt(rate * (1 - rate) / total + z * z / (4 * total * total))
    return [round(max(0.0, middle - margin) / scale, 4), round((middle + margin) / scale, 4)]


def summarize(rows: Sequence[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    answerable = [row for row in rows if row["right"] is not None]
    groups = {
        "right answers": [row["right"] for row in answerable],
        "facts in the context": [row["facts_in_context"] for row in answerable],
        "refused by mistake": [row["refused"] for row in answerable],
        "refused: unrelated question": [r["refused"] for r in rows if r["category"] == UNRELATED],
        "refused: close question": [r["refused"] for r in rows if r["category"] == CLOSE],
    }
    return {
        name: {"hits": sum(hits), "total": len(hits), "interval": wilson(sum(hits), len(hits))}
        for name, hits in groups.items()
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Benchmark a language model with raglab.")
    parser.add_argument("--model", required=True, help="model name sent to the server")
    parser.add_argument("--base-url", default="http://127.0.0.1:8080/v1")
    parser.add_argument("--sources", type=int, default=3, help="passages sent per question")
    parser.add_argument("--context-tokens", type=int, default=260, help="limit of those passages")
    parser.add_argument("--timeout", type=float, default=300.0, help="seconds per answer")
    parser.add_argument("--json", type=Path, default=None, help="also write results to this file")
    args = parser.parse_args(argv)

    generator = OpenAICompatibleGenerator(args.model, base_url=args.base_url, timeout=args.timeout)
    rows = measure(generator, args.sources, args.context_tokens)
    summary = summarize(rows)
    failed = sum(bool(row["error"]) for row in rows)
    if failed:
        print(f"{failed} requests failed and count as neither right nor refused", file=sys.stderr)
    for name, score in summary.items():
        low, high = score["interval"]
        print(f"{name:<30} {score['hits']} of {score['total']}  ({low:.0%} to {high:.0%})")
    if args.json is not None:
        payload = {
            "model": args.model,
            "sources": args.sources,
            "context_tokens": args.context_tokens,
            "summary": summary,
            "answers": rows,
        }
        args.json.parent.mkdir(parents=True, exist_ok=True)
        text = json.dumps(payload, indent=1, ensure_ascii=False) + "\n"
        args.json.write_text(text, encoding="utf-8", newline="\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
