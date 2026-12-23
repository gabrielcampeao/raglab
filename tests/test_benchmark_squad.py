import json
from collections.abc import Sequence
from pathlib import Path

import pytest
from scripts import benchmark_squad
from scripts.benchmark_squad import draw, has_answer, load, score, summarize

from raglab import GenerationError, SearchResult

TEXT = "The Duke of Normandy built the castle in 1066 near the river Orne."


def _dataset(path: Path, size: int = 4) -> Path:
    rows = [
        {
            "id": f"q{number}",
            "question": f"When was castle {number} built?",
            "is_impossible": number % 2 == 1,
            "answers": [] if number % 2 else [{"text": "in 1066"}],
        }
        for number in range(size)
    ]
    data = {"data": [{"title": "Castle", "paragraphs": [{"context": TEXT, "qas": rows}]}]}
    target = path / benchmark_squad.COMMIT / "dev-v2.0.json"
    target.parent.mkdir(parents=True)
    target.write_text(json.dumps(data), encoding="utf-8")
    return target


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("It was built in 1066 [1].", True),
        ("Built by the Duke, in  1066.", True),
        ("It was built in 10660.", False),
        ("", False),
    ],
)
def test_an_answer_must_appear_as_whole_words(text: str, expected: bool) -> None:
    assert has_answer(text, ["in 1066", "the"]) is expected


def test_draw_takes_the_same_questions_every_time(tmp_path: Path) -> None:
    questions = load(_dataset(tmp_path, 40))
    drawn = draw(questions, 5)

    assert [bool(question.answers) for question in drawn] == [True] * 5 + [False] * 5
    assert drawn == draw(questions, 5)


def test_scores_separate_refusals_from_unsupported_answers(tmp_path: Path) -> None:
    answerable, unanswerable, *_ = load(_dataset(tmp_path))
    rows = [
        score(answerable, "The castle was built in 1066 [1]."),
        score(answerable, "I do not know."),
        score(unanswerable, "The provided context does not mention it."),
        score(unanswerable, "The castle was built in 1492 [1]."),
        score(unanswerable, "I do not know. The text is about a duke."),
    ]
    summary = summarize(rows)

    assert {name: (group["hits"], group["total"]) for name, group in summary.items()} == {
        "right answers": (1, 2),
        "declined by mistake": (1, 2),
        "declined: no answer in the text": (2, 3),
        "refusals the check recognizes": (2, 3),
        "words and numbers: right answers rejected": (0, 1),
        "words and numbers: unsupported answers caught": (1, 1),
    }


class _Flaky:
    asked: list[str]
    broken: bool

    def __init__(self, *_: object, **__: object) -> None: ...

    def generate(self, question: str, prompt: str, results: Sequence[SearchResult]) -> str:
        if _Flaky.broken and "castle 2" in question:
            raise GenerationError("timed out")
        _Flaky.asked.append(question)
        return "The castle was built in 1066 [1]."


def test_a_second_run_asks_only_what_is_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _dataset(tmp_path)
    monkeypatch.setattr(benchmark_squad, "OpenAICompatibleGenerator", _Flaky)
    output = tmp_path / "result.json"
    command = ["--cache", str(tmp_path), "--json", str(output), "--size", "2"]
    _Flaky.asked, _Flaky.broken = [], True

    assert benchmark_squad.main([*command, "--model", "small"]) == 1
    assert len(json.loads(output.read_text(encoding="utf-8"))["answers"]) == 3
    _Flaky.asked, _Flaky.broken = [], False
    assert benchmark_squad.main([*command, "--model", "small"]) == 0
    assert _Flaky.asked == ["When was castle 2 built?"]
    assert benchmark_squad.main(command) == 0
    report = json.loads(output.read_text(encoding="utf-8"))
    assert (len(report["answers"]), report["model"]) == (4, "small")
    assert TEXT not in output.read_text(encoding="utf-8")
    with pytest.raises(SystemExit):
        benchmark_squad.main([*command, "--model", "other"])
    with pytest.raises(SystemExit):
        benchmark_squad.main([*command[:-1], "1"])
    assert len(json.loads(output.read_text(encoding="utf-8"))["answers"]) == 4


def test_new_questions_need_a_model(tmp_path: Path) -> None:
    _dataset(tmp_path)
    with pytest.raises(SystemExit):
        benchmark_squad.main(
            ["--cache", str(tmp_path), "--json", str(tmp_path / "r.json"), "--size", "1"]
        )
