import json
from collections.abc import Callable, Sequence
from pathlib import Path

import pytest

from raglab.evaluation import (
    EvalCase,
    evaluate_by_category,
    evaluate_pipeline,
    evaluate_retrieval,
    load_cases,
)
from raglab.generation import NO_ANSWER, Generator
from raglab.models import Chunk, Document, SearchResult
from raglab.pipeline import RAGPipeline


def _result(source: str) -> SearchResult:
    chunk = Chunk(
        id=f"{source}#0", text="", document_id=source, position=0, metadata={"source": source}
    )
    return SearchResult(chunk=chunk, score=1.0)


def _fake_retrieve(ranked: dict[str, list[str]]) -> Callable[[str, int], Sequence[SearchResult]]:
    def retrieve(question: str, k: int) -> list[SearchResult]:
        return [_result(source) for source in ranked[question]]

    return retrieve


def test_evaluate_retrieval_computes_hit_rate_mrr_and_recall() -> None:
    cases = [
        EvalCase("q1", ("a.md",)),
        EvalCase("q2", ("b.md", "c.md")),
        EvalCase("q3", ("d.md",)),
    ]
    retrieve = _fake_retrieve(
        {"q1": ["a.md", "x.md"], "q2": ["x.md", "c.md"], "q3": ["x.md", "y.md"]}
    )

    report = evaluate_retrieval(retrieve, cases, k=2)

    assert report.cases == 3
    assert report.k == 2
    assert report.hit_rate == pytest.approx(2 / 3)
    assert report.mrr == pytest.approx((1 + 0.5 + 0) / 3)
    assert report.recall == pytest.approx((1 + 0.5 + 0) / 3)


def test_evaluate_retrieval_only_counts_the_top_k_results() -> None:
    retrieve = _fake_retrieve({"q": ["x.md", "a.md"]})

    report = evaluate_retrieval(retrieve, [EvalCase("q", ("a.md",))], k=1)

    assert report.hit_rate == 0.0


def test_evaluate_retrieval_rejects_empty_case_list() -> None:
    with pytest.raises(ValueError):
        evaluate_retrieval(_fake_retrieve({}), [])


def test_evaluate_retrieval_rejects_non_positive_k() -> None:
    with pytest.raises(ValueError):
        evaluate_retrieval(_fake_retrieve({"q": []}), [EvalCase("q", ("a.md",))], k=0)


def test_evaluate_retrieval_rejects_cases_without_sources() -> None:
    with pytest.raises(ValueError):
        evaluate_retrieval(_fake_retrieve({"q": []}), [EvalCase("q", ())])


def test_load_cases_reads_json(tmp_path: Path) -> None:
    path = tmp_path / "cases.json"
    path.write_text(
        json.dumps([{"question": "How?", "relevant_sources": ["a.md", "b.md"]}]),
        encoding="utf-8",
    )

    assert load_cases(path) == [EvalCase("How?", ("a.md", "b.md"))]


@pytest.mark.parametrize("content", [{"question": "x"}, [{"question": "x"}], ["text"]])
def test_load_cases_rejects_invalid_files(tmp_path: Path, content: object) -> None:
    path = tmp_path / "cases.json"
    path.write_text(json.dumps(content), encoding="utf-8")

    with pytest.raises(ValueError):
        load_cases(path)


def test_evaluate_retrieval_computes_ndcg_precision_and_skips_unanswerable_cases() -> None:
    cases = [
        EvalCase("q1", ("a.md",), category="exact"),
        EvalCase("q2", ("b.md",), category="paraphrase"),
        EvalCase("q_trap", (), category="unanswerable", answerable=False),
    ]
    retrieve = _fake_retrieve(
        {"q1": ["a.md", "x.md"], "q2": ["x.md", "b.md"], "q_trap": ["x.md", "y.md"]}
    )

    report = evaluate_retrieval(retrieve, cases, k=2)

    assert report.cases == 2
    assert report.hit_rate == pytest.approx(1.0)
    assert report.precision == pytest.approx(0.5)
    assert 0.8 < report.ndcg < 0.9


def test_evaluate_by_category_groups_answerable_slices_and_forwards_filters() -> None:
    seen_filters: list[dict[str, str] | None] = []

    def filtered_retrieve(
        question: str, k: int, *, filters: dict[str, str] | None = None
    ) -> list[SearchResult]:
        seen_filters.append(filters)
        return [_result("pg.md")]

    cases = [
        EvalCase("q1", ("pg.md",), category="scoped", filters=(("kind", "runbook"),)),
        EvalCase("q2", (), category="unanswerable", answerable=False),
    ]

    grouped = evaluate_by_category(filtered_retrieve, cases, k=2)

    assert set(grouped) == {"scoped"}
    assert grouped["scoped"].hit_rate == 1.0
    assert seen_filters == [{"kind": "runbook"}]


def test_evaluate_pipeline_scores_grounding_and_abstention() -> None:
    from raglab.generation import ExtractiveGenerator

    pipeline = RAGPipeline(
        generator=ExtractiveGenerator(min_shared_terms=2, min_overlap_ratio=0.34),
        markdown_aware=True,
    )
    pipeline.ingest(
        [
            Document(
                id="pg.md",
                text="# Pool saturation\nSwitch PgBouncer pool mode to transaction.",
                metadata={"source": "pg.md", "kind": "runbook"},
            )
        ]
    )
    cases = [
        EvalCase(
            "How do we mitigate PgBouncer pool mode saturation?",
            ("pg.md",),
            category="exact",
        ),
        EvalCase(
            "Which vendor handles biometric hardware tokens?",
            (),
            category="unanswerable",
            answerable=False,
        ),
    ]

    report = evaluate_pipeline(pipeline, cases, k=2)

    assert report.cases == 2
    assert report.answerable_cases == 1
    assert report.unanswerable_cases == 1
    assert report.retrieval.hit_rate == 1.0
    assert report.abstention_accuracy == 1.0
    assert report.verified_rate == 1.0


@pytest.mark.parametrize(
    "content",
    [
        [{"question": "How?", "relevant_sources": "a.md"}],
        [{"question": "How?", "relevant_sources": 123}],
        [{"question": 123, "relevant_sources": ["a.md"]}],
    ],
)
def test_load_cases_rejects_non_list_sources_and_non_string_questions(
    tmp_path: Path, content: object
) -> None:
    path = tmp_path / "bad_cases.json"
    path.write_text(json.dumps(content), encoding="utf-8")

    with pytest.raises(ValueError):
        load_cases(path)


@pytest.mark.parametrize(
    ("case", "message"),
    [
        ({"question": "q", "relevant_sources": ["a"], "answerable": "false"}, "answerable"),
        ({"question": "q", "relevant_sources": [], "answerable": True}, "relevant"),
        ({"question": "q", "relevant_sources": []}, "relevant"),
    ],
)
def test_load_cases_rejects_ambiguous_answerability(
    tmp_path: Path, case: dict[str, object], message: str
) -> None:
    path = tmp_path / "cases.json"
    path.write_text(json.dumps([case]), encoding="utf-8")

    with pytest.raises(ValueError, match=message):
        load_cases(path)


def test_load_cases_accepts_unanswerable_case_without_sources(tmp_path: Path) -> None:
    path = tmp_path / "cases.json"
    path.write_text(
        json.dumps([{"question": "q", "relevant_sources": [], "answerable": False}]),
        encoding="utf-8",
    )

    assert load_cases(path)[0].answerable is False


class _FixedGenerator(Generator):
    def __init__(self, replies: dict[str, str]) -> None:
        self.replies = replies

    def generate(self, question: str, prompt: str, results: Sequence[SearchResult]) -> str:
        return self.replies[question]


def test_evaluate_pipeline_compares_answers_with_the_expected_facts() -> None:
    replies = {
        "q1": "Set `pool_mode` to\ntransaction and cap it at 60. [1]",
        "q2": "Set pool_mode to transaction and cap it at 600. [1]",
        "q3": NO_ANSWER,
        "q4": "Anything at all. [1]",
    }
    pipeline = RAGPipeline(generator=_FixedGenerator(replies))
    pipeline.ingest([Document(id="pg.md", text="q1 q2 q3 q4 pool_mode transaction 60")])
    facts = ("pool_mode to Transaction", "60")
    cases = [EvalCase(name, ("pg.md",), expected_facts=facts) for name in ("q1", "q2", "q3")]

    report = evaluate_pipeline(pipeline, [*cases, EvalCase("q4", ("pg.md",))])

    assert report.answer_accuracy == pytest.approx(1 / 3)


@pytest.mark.parametrize("reply", ["Use many. [3]", "Use 3.5.", "Use 3,000.", "Use 0.3."])
def test_evaluate_pipeline_does_not_find_a_number_inside_another(reply: str) -> None:
    pipeline = RAGPipeline(generator=_FixedGenerator({"q": reply}))
    pipeline.ingest([Document(id="a.md", text="q use 3")])

    report = evaluate_pipeline(pipeline, [EvalCase("q", ("a.md",), expected_facts=("3",))])

    assert report.answer_accuracy == 0.0


def test_evaluate_pipeline_has_no_answer_accuracy_without_expected_facts() -> None:
    pipeline = RAGPipeline(generator=_FixedGenerator({"q": "Yes. [1]"}))
    pipeline.ingest([Document(id="a.md", text="q yes")])

    assert evaluate_pipeline(pipeline, [EvalCase("q", ("a.md",))]).answer_accuracy is None


def test_load_cases_reads_expected_facts(tmp_path: Path) -> None:
    path = tmp_path / "cases.json"
    case = {"question": "q", "relevant_sources": ["a.md"], "expected_facts": ["60", "transaction"]}
    path.write_text(json.dumps([case]), encoding="utf-8")

    assert load_cases(path)[0].expected_facts == ("60", "transaction")


@pytest.mark.parametrize(
    "extra",
    [
        {"expected_facts": "60"},
        {"expected_facts": [60]},
        {"expected_facts": [" "]},
        {"expected_facts": ["60"], "answerable": False},
    ],
)
def test_load_cases_rejects_invalid_expected_facts(
    tmp_path: Path, extra: dict[str, object]
) -> None:
    path = tmp_path / "cases.json"
    path.write_text(
        json.dumps([{"question": "q", "relevant_sources": ["a.md"], **extra}]), encoding="utf-8"
    )

    with pytest.raises(ValueError, match="expected_facts"):
        load_cases(path)
