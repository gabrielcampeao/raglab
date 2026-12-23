"""Finds where each wrong answer went wrong."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

from raglab.evaluation import EvalCase, _contains_facts, wilson_interval
from raglab.generation import GenerationError
from raglab.models import SearchResult
from raglab.prompting import format_context
from raglab.refusal import opens_with_refusal

if TYPE_CHECKING:
    from raglab.pipeline import RAGPipeline

Outcome = Literal[
    "right",
    "not_in_documents",
    "filtered_out",
    "document_missed",
    "passage_missed",
    "answer_missed",
    "not_judged",
    "declined",
    "declined_with_more",
    "answered_anyway",
    "failed",
]

_LABELS: dict[Outcome, str] = {
    "right": "right",
    "not_in_documents": "wrong: the listed documents do not contain the fact",
    "filtered_out": "wrong: the injection filter removed the passage",
    "document_missed": "wrong: the search missed the document",
    "passage_missed": "wrong: the search found the document but not the passage",
    "answer_missed": "wrong: the generator had the fact and missed it",
    "not_judged": "not judged: the case lists no expected facts",
    "declined": "declined",
    "declined_with_more": "declined and then said more",
    "answered_anyway": "wrong: answered anyway",
    "failed": "failed: the generator returned an error",
}

_FIXES: dict[Outcome, str] = {
    "not_in_documents": "Add the missing page, or correct the expected facts of these questions.",
    "filtered_out": "Read the passage. If it is safe, reword the part that looks like an order.",
    "document_missed": "Try a neural embedder, and check the filters of these questions.",
    "passage_missed": "Send more passages, raise the token limit, or split along headings.",
    "answer_missed": "The search did its part. Try another language model or prompt.",
}


_READ: dict[Outcome, str] = {
    "answered_anyway": "The documents do not answer these, and the program did:",
    "declined_with_more": "Read what these added after declining:",
}


@dataclass(frozen=True)
class CaseDiagnosis:
    """What happened to one question.

    Attributes:
        question: Question that was asked.
        outcome: ``right``, the first step that lost a fact, or how a question without an
            answer in the documents was handled.
        declined: The program refused to answer.
        verified: The answer passed the grounding check.
        answer: Answer text, or the error of a failed request.
        sources: Documents whose passages reached the generator.
    """

    question: str
    outcome: Outcome
    declined: bool
    verified: bool
    answer: str
    sources: tuple[str, ...]


@dataclass(frozen=True)
class Diagnosis:
    """Result of :func:`diagnose`, one entry per question."""

    cases: tuple[CaseDiagnosis, ...]

    def count(self, outcome: Outcome) -> int:
        """Return how many questions ended with this outcome."""
        return sum(case.outcome == outcome for case in self.cases)

    @property
    def fix_first(self) -> Outcome | None:
        """The step that lost the most answers, or ``None`` when none did.

        On a tie the earlier step wins, because a later one cannot recover what it lost.
        """
        worst = max(_FIXES, key=self.count)
        return worst if self.count(worst) else None

    def summary(self) -> str:
        """Return the diagnosis as plain text."""
        lines = [f"{len(self.cases)} questions", ""]
        traps: tuple[Outcome, ...] = ("declined", "declined_with_more", "answered_anyway")
        answerable = [outcome for outcome in _LABELS if outcome not in traps]
        for title, outcomes in (
            ("The documents answer", answerable),
            ("The documents do not answer", traps),
        ):
            total = sum(self.count(outcome) for outcome in outcomes)
            if not total:
                continue
            lines.append(f"{title} {total}:")
            for outcome in outcomes:
                if self.count(outcome):
                    lines.append(f"  {self.count(outcome):>4}  {_LABELS[outcome]}")
            lines.append("")
        judged = [case for case in self.cases if case.outcome in ("right", *_FIXES)]
        if judged:
            low, high = wilson_interval(self.count("right"), len(judged))
            lines += [f"Right answers, 95% range: {low:.0%} to {high:.0%}", ""]
        shown = [case for case in self.cases if case.verified]
        held = [case for case in self.cases if not case.verified and case.outcome != "failed"]
        lines += [
            "If people only see answers that pass the check:",
            f"  {len(shown):>4}  shown: {_split(shown)}",
            f"  {len(held):>4}  held back: {_split(held)}",
        ]
        if self.fix_first:
            lines += [
                "",
                f"Fix first, {self.count(self.fix_first)} {_LABELS[self.fix_first]}",
                f"  {_FIXES[self.fix_first]}",
            ]
            lines += self._questions(self.fix_first)
        for outcome, title in _READ.items():
            if self.count(outcome):
                lines += ["", title, *self._questions(outcome)]
        return "\n".join(lines)

    def _questions(self, outcome: Outcome) -> list[str]:
        return [f"  * {case.question}" for case in self.cases if case.outcome == outcome]


def _split(cases: list[CaseDiagnosis]) -> str:
    right = sum(case.outcome == "right" for case in cases)
    declined = sum(case.declined for case in cases)
    unclear = sum(
        case.outcome in ("declined_with_more", "not_judged") and not case.declined for case in cases
    )
    wrong = len(cases) - right - declined - unclear
    return f"{right} right, {wrong} wrong, {declined} refusals, {unclear} to read"


def _holds(results: Iterable[SearchResult], names: Iterable[str], fact: str) -> bool:
    return _contains_facts(
        format_context([result for result in results if result.chunk.source in names]), [fact]
    )


def _where_lost(
    case: EvalCase,
    received: Sequence[SearchResult],
    indexed: Sequence[SearchResult],
    allowed: Sequence[SearchResult],
) -> Outcome:
    found = {result.chunk.source for result in received}
    lost: set[Outcome] = set()
    for fact in case.expected_facts:
        if _holds(received, case.relevant_sources, fact):
            continue
        if not _holds(indexed, case.relevant_sources, fact):
            lost.add("not_in_documents")
        elif not _holds(allowed, case.relevant_sources, fact):
            lost.add("filtered_out")
        elif any(name in found and _holds(allowed, [name], fact) for name in case.relevant_sources):
            lost.add("passage_missed")
        else:
            lost.add("document_missed")
    return next((outcome for outcome in _FIXES if outcome in lost), "answer_missed")


def diagnose(pipeline: RAGPipeline, cases: Iterable[EvalCase]) -> Diagnosis:
    """Answer every case and find which step lost each answer that is wrong.

    A right answer contains every expected fact. When one is missing, the facts are looked up
    in the relevant documents and in the passages the generator received from them. That tells
    a page nobody wrote from a search that missed it and from a generator that ignored it.
    The semantic cache is not used, because it can return the answer to another question.

    Args:
        pipeline: Pipeline to test, with its documents already ingested.
        cases: Labeled questions, for example from :func:`load_cases`.

    Raises:
        ValueError: If there are no cases, or if one names a source that is not indexed.
        GenerationError: If the generator failed on the first case. Later failures are counted.
    """
    indexed = [SearchResult(chunk=chunk, score=0.0) for chunk in pipeline.chunks]
    sanitizer = pipeline.sanitizer
    allowed = indexed if sanitizer is None else sanitizer.sanitize_results(indexed)
    names = {chunk.source for chunk in pipeline.chunks}

    results: list[CaseDiagnosis] = []
    for case in cases:
        unknown = sorted(set(case.relevant_sources) - names)
        if unknown:
            raise ValueError(
                f"The relevant source '{unknown[0]}' of '{case.question}' is not indexed. "
                f"Names look like '{min(names, default='')}'"
            )
        try:
            answer = pipeline.ask(case.question, filters=case.filter_map or None, use_cache=False)
        except GenerationError as error:
            if not results:
                raise
            results.append(CaseDiagnosis(case.question, "failed", False, False, str(error), ()))
            continue
        declined = answer.grounding.abstained
        opened = opens_with_refusal(answer.text)
        outcome: Outcome
        if declined and not case.answerable:
            outcome = "declined"
        elif not case.answerable:
            outcome = "declined_with_more" if opened else "answered_anyway"
        elif not case.expected_facts:
            outcome = "not_judged"
        elif not opened and _contains_facts(answer.text, case.expected_facts):
            outcome = "right"
        else:
            outcome = _where_lost(case, answer.sources, indexed, allowed)
        results.append(
            CaseDiagnosis(
                question=case.question,
                outcome=outcome,
                declined=declined,
                verified=answer.grounding.is_verified,
                answer=answer.text,
                sources=tuple(dict.fromkeys(result.chunk.source for result in answer.sources)),
            )
        )
    if not results:
        raise ValueError("At least one evaluation case is required")
    return Diagnosis(tuple(results))
