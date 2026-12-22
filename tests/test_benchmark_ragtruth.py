import json
from pathlib import Path

from scripts.benchmark_ragtruth import interval, load, summarize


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
