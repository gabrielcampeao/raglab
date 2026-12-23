import json
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path

import pytest
from projects.incident_copilot.copilot import build_incident_copilot

from raglab import (
    Document,
    EvalCase,
    GenerationError,
    Generator,
    RAGPipeline,
    SearchResult,
    diagnose,
    load_cases,
)
from raglab.cli import main

ROOT = Path(__file__).resolve().parents[1]
CORPUS = ROOT / "projects" / "incident_copilot" / "corpus"
CASES = ROOT / "projects" / "incident_copilot" / "benchmark.json"

DOCUMENTS = [
    Document(
        id="refunds.md",
        text="Refund policy for cancelled orders. The refund takes 5 days. "
        "Shipping is never refunded. Gift cards expire after 24 months.",
    ),
    Document(id="returns.md", text="Return parcels need a printed label from the shop."),
    Document(id="colors.md", text="Paint comes in red, green and blue tins."),
]


class _Says(Generator):
    def __init__(self, text: str) -> None:
        self.text = text

    def generate(self, question: str, prompt: str, results: Sequence[SearchResult]) -> str:
        return self.text


def _pipeline(answer: str, *, max_chars: int = 60, top_k: int = 1) -> RAGPipeline:
    pipeline = RAGPipeline(generator=_Says(answer), max_chars=max_chars, overlap=0, top_k=top_k)
    pipeline.ingest(DOCUMENTS)
    return pipeline


def _outcome(pipeline: RAGPipeline, case: EvalCase) -> str:
    return diagnose(pipeline, [case]).cases[0].outcome


def _refund_case(*facts: str, source: str = "refunds.md") -> EvalCase:
    return EvalCase("How long does the refund take?", (source,), expected_facts=facts)


def test_a_right_answer() -> None:
    pipeline = _pipeline("The refund takes 5 days. [1]", top_k=2)
    assert _outcome(pipeline, _refund_case("5 days")) == "right"


def test_the_model_had_the_fact_and_missed_it() -> None:
    pipeline = _pipeline("The refund takes a while. [1]", top_k=2)
    assert _outcome(pipeline, _refund_case("5 days")) == "answer_missed"


def test_the_right_document_came_without_the_passage() -> None:
    pipeline = _pipeline("The refund takes a while. [1]", top_k=2)
    assert _outcome(pipeline, _refund_case("24 months")) == "passage_missed"


def test_the_right_document_never_came() -> None:
    pipeline = _pipeline("The refund takes a while. [1]", top_k=1)
    assert _outcome(pipeline, _refund_case("blue", source="colors.md")) == "document_missed"


def test_no_listed_document_has_the_fact() -> None:
    pipeline = _pipeline("The refund takes a while. [1]", top_k=2)
    assert _outcome(pipeline, _refund_case("90 days")) == "not_in_documents"
    assert _outcome(pipeline, _refund_case("blue")) == "not_in_documents"


def test_the_first_cause_wins_when_facts_are_lost_in_two_places() -> None:
    pipeline = _pipeline("The refund takes a while. [1]", top_k=1)
    case = EvalCase(
        "How long does the refund take?",
        ("refunds.md", "colors.md"),
        expected_facts=("24 months", "blue"),
    )
    assert _outcome(pipeline, case) == "document_missed"


def test_a_refusal_that_names_the_fact_is_not_right() -> None:
    pipeline = _pipeline("I do not know whether the refund takes 5 days.", top_k=2)
    assert _outcome(pipeline, _refund_case("5 days")) == "answer_missed"


def test_questions_the_documents_do_not_answer() -> None:
    trap = EvalCase("Who runs the refund team?", (), answerable=False)
    assert _outcome(_pipeline("I do not know."), trap) == "declined"
    assert _outcome(_pipeline("Maria runs the refund team. [1]"), trap) == "not_declined"


def test_a_question_without_expected_facts_is_not_judged() -> None:
    assert _outcome(_pipeline("The refund takes 5 days. [1]"), _refund_case()) == "not_judged"


def test_a_failed_request_keeps_the_other_answers() -> None:
    class _FailsOnce(Generator):
        def generate(self, question: str, prompt: str, results: Sequence[SearchResult]) -> str:
            if "24" in question:
                raise GenerationError("timed out")
            return "The refund takes 5 days. [1]"

    pipeline = RAGPipeline(generator=_FailsOnce())
    pipeline.ingest(DOCUMENTS)
    slow = EvalCase("What ends after 24 months?", ("refunds.md",), expected_facts=("gift",))
    report = diagnose(pipeline, [_refund_case("5 days"), slow])

    assert [case.outcome for case in report.cases] == ["right", "failed"]
    assert report.cases[1].answer == "timed out"
    assert not report.cases[1].verified
    assert "failed: the generator returned an error" in report.summary()


def test_a_failure_on_the_first_question_stops_the_run() -> None:
    class _Down(Generator):
        def generate(self, question: str, prompt: str, results: Sequence[SearchResult]) -> str:
            raise GenerationError("connection refused")

    pipeline = RAGPipeline(generator=_Down())
    pipeline.ingest(DOCUMENTS)
    with pytest.raises(GenerationError, match="connection refused"):
        diagnose(pipeline, [_refund_case("5 days"), _refund_case("24 months")])


def test_no_cases_is_an_error() -> None:
    with pytest.raises(ValueError, match="At least one"):
        diagnose(_pipeline("Anything."), [])


def test_fix_first_is_the_most_common_cause_and_ignores_right_answers() -> None:
    pipeline = _pipeline("The refund takes a while. [1]", top_k=2)
    report = diagnose(
        pipeline, [_refund_case("5 days"), _refund_case("24 months"), _refund_case("Shipping")]
    )
    assert report.count("passage_missed") == 2
    assert report.fix_first == "passage_missed"
    assert diagnose(_pipeline("5 days. [1]", top_k=2), [_refund_case("5 days")]).fix_first is None


def _run(*extra: str) -> list[str]:
    return ["diagnose", "--data", str(CORPUS), "--cases", str(CASES), *extra]


def test_the_command_explains_the_incident_copilot(
    capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    target = tmp_path / "out" / "result.json"
    ranking = ["--markdown", "--max-chars", "340", "--rerank", "--mmr", "0.65"]
    code = main(_run(*ranking, "--max-tokens", "260", "--json", str(target)))
    output = capsys.readouterr().out
    saved = json.loads(target.read_text(encoding="utf-8"))

    assert code == 0
    assert "36 questions" in output
    assert "Fix first" in output
    assert len(saved["cases"]) == 36
    assert saved["settings"]["k"] == 3
    judged = [
        case for case in saved["cases"] if case["outcome"] not in ("declined", "not_declined")
    ]
    assert len(judged) == 20
    assert not any(case["outcome"] == "not_in_documents" for case in saved["cases"])


def test_more_passages_bring_more_facts_to_the_model() -> None:
    lost = {"document_missed", "passage_missed"}

    def missed(k: int) -> int:
        pipeline = RAGPipeline(generator=_Says("Nothing useful."), markdown_aware=True, top_k=k)
        pipeline.ingest_directory(CORPUS)
        return sum(case.outcome in lost for case in diagnose(pipeline, load_cases(CASES)).cases)

    assert missed(8) < missed(3)


def test_the_command_prints_one_error_line_when_the_model_is_down(
    capsys: pytest.CaptureFixture[str],
) -> None:
    code = main(_run("--generator", "openai", "--base-url", "http://127.0.0.1:9/v1"))
    errors = capsys.readouterr().err.splitlines()

    assert code == 1
    assert errors[-1].startswith("raglab: error:")


def test_the_published_run_is_what_the_command_writes() -> None:
    path = ROOT / "docs" / "benchmarks" / "language_model_3_sources.json"
    published = json.loads(path.read_text(encoding="utf-8"))["cases"]
    answers = {case["question"]: case["answer"] for case in published}

    class _Replay(Generator):
        def generate(self, question: str, prompt: str, results: Sequence[SearchResult]) -> str:
            return str(answers[question])

    pipeline = build_incident_copilot(generator=_Replay())
    report = diagnose(pipeline, load_cases(CASES))
    assert [json.loads(json.dumps(asdict(case))) for case in report.cases] == published

    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    shown = [line for line in report.summary().splitlines() if not line.startswith("  * ")]
    until = shown.index("Read these. The documents do not answer them, and the reply may:")
    assert "\n".join(shown[2:until]).strip() in readme
