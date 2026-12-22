import json
from pathlib import Path
from typing import Any

import pytest
from scripts.benchmark_ragtruth import delivery_row, interval, load, summarize

ROOT = Path(__file__).resolve().parents[1]
README = (ROOT / "README.md").read_text(encoding="utf-8")
REPORT = json.loads((ROOT / "docs/benchmarks/ragtruth_qa.json").read_text(encoding="utf-8"))


def _write(path: Path, rows: list[dict[str, object]]) -> None:
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def test_load_keeps_complete_answers_of_the_requested_split(tmp_path: Path) -> None:
    passages = "passage 1:The pool has 60 slots.\n\npassage 2:Restart is safe.\n\n"
    _write(
        tmp_path / "source_info.jsonl",
        [
            {
                "source_id": "1",
                "task_type": "QA",
                "source_info": {"question": "How many slots?", "passages": passages},
            },
            {"source_id": "2", "task_type": "Summary", "source_info": "text"},
        ],
    )
    base = {"source_id": "1", "split": "test", "quality": "good", "labels": []}
    _write(
        tmp_path / "response.jsonl",
        [
            {**base, "response": "60 slots."},
            {**base, "response": "600 slots.", "labels": [{"start": 0, "end": 3}]},
            {**base, "response": "Other split.", "split": "train"},
            {**base, "response": "Cut short", "quality": "truncated"},
            {**base, "response": "A summary.", "source_id": "2"},
        ],
    )

    answers = load(tmp_path, "test")

    assert [(answer.text, answer.invented) for answer in answers] == [
        ("60 slots.", False),
        ("600 slots.", True),
    ]
    assert answers[0].question == "How many slots?"
    assert [hit.chunk.text for hit in answers[0].sources] == [
        "The pool has 60 slots.",
        "Restart is safe.",
    ]


def test_summarize_reports_both_kinds_of_error() -> None:
    outcomes = [("q1", True, True), ("q1", True, False), ("q2", False, True), ("q2", False, False)]

    summary = summarize(outcomes)

    assert summary["caught"] == 1
    assert summary["invented_answers"] == 2
    assert summary["false_alarms"] == 1
    assert summary["supported_answers"] == 2
    assert summary["balanced_accuracy"] == 0.5


def test_interval_resamples_whole_questions() -> None:
    same_result_per_question = [(5, 5)] * 5 + [(0, 5)] * 5

    low, high = interval(same_result_per_question)

    assert low <= 0.2
    assert high >= 0.8


def test_delivery_row_splits_answers_into_shown_and_held_back() -> None:
    """Of 1,000 answers, 500 are invented here and the check catches 4 in 5 of them."""
    result = {"invented_answers": 10, "supported_answers": 10, "caught": 8, "false_alarms": 2}
    assert delivery_row(result) == "500 | 100 (20.0%) | 500 | 100 |"
    assert delivery_row(result, invented_share=0.1) == "740 | 20 (2.7%) | 260 | 180 |"


@pytest.mark.parametrize("result", REPORT["results"], ids=lambda result: result["system"])
def test_readme_tables_match_the_published_results(result: dict[str, Any]) -> None:
    """Both tables of the README come from the results file."""
    lines = README.splitlines()
    assert any(line.endswith(f"| {delivery_row(result)}") for line in lines)
    counts = (
        f"{result['caught']} of {result['invented_answers']} ({result['catch_rate']:.1%}",
        f"{result['false_alarms']} of {result['supported_answers']} "
        f"({result['false_alarm_rate']:.1%}",
        f"| {result['balanced_accuracy']:.2f} | {result['ms_per_answer']:.0f} ms |",
    )
    assert any(all(count in line for count in counts) for line in lines)


def test_readme_says_what_a_better_model_changes() -> None:
    """With 1 invented answer in 20, most of the answers held back are good."""
    default = REPORT["results"][0]
    _, _, held, good, _ = delivery_row(default, invented_share=0.05).split("|")
    assert round(10 * int(good) / int(held)) == 9
    assert "If only 1 answer in 20 were invented, 9 in 10 of those held back" in README
