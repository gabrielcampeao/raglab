from collections.abc import Sequence

from scripts.benchmark_language_model import measure, summarize, wilson

from raglab import Generator, SearchResult


class _Scripted(Generator):
    def generate(self, question: str, prompt: str, results: Sequence[SearchResult]) -> str:
        if "HTTP status" in question:
            return "It returns HTTP 422 for a modified payload hash. [1]"
        return "I do not know. The provided context does not mention it [1]."


def test_every_question_is_answered_and_scored() -> None:
    rows = measure(_Scripted(), sources=3, context_tokens=260)
    summary = summarize(rows)

    assert len(rows) == 36
    assert summary["right answers"]["hits"] == 1
    assert summary["right answers"]["total"] == 20
    assert summary["refused: close question"] == {
        "hits": 12,
        "total": 12,
        "interval": [0.7575, 1.0],
    }
    assert summary["refused: unrelated question"]["total"] == 4
    assert summary["refused by mistake"]["hits"] == 19


def test_more_sources_bring_more_facts_to_the_model() -> None:
    small = summarize(measure(_Scripted(), sources=3, context_tokens=260))
    large = summarize(measure(_Scripted(), sources=8, context_tokens=1000))

    assert small["facts in the context"]["hits"] < large["facts in the context"]["hits"]


def test_wilson_interval_stays_between_zero_and_one() -> None:
    assert wilson(0, 10) == [0.0, 0.2775]
    assert wilson(16, 20) == [0.584, 0.9193]
