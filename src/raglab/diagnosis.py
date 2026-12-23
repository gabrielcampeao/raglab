"""Finds where each wrong answer went wrong."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

from raglab.evaluation import EvalCase, _contains_facts, wilson_interval
from raglab.generation import GenerationError
from raglab.prompting import format_context

if TYPE_CHECKING:
    from raglab.pipeline import RAGPipeline

Outcome = Literal[
    "right",
    "not_in_documents",
    "document_missed",
    "passage_missed",
    "answer_missed",
    "not_judged",
    "declined",
    "not_declined",
    "failed",
]

_LABELS: dict[Outcome, str] = {
    "right": "right",
    "not_in_documents": "wrong: the listed documents do not contain the fact",
    "document_missed": "wrong: the search missed the document",
    "passage_missed": "wrong: the search found the document but not the passage",
    "answer_missed": "wrong: the generator had the fact and missed it",
    "not_judged": "not judged: the case lists no expected facts",
    "declined": "declined",
    "not_declined": "not a plain refusal",
    "failed": "failed: the generator returned an error",
}

_FIXES: dict[Outcome, str] = {
    "not_in_documents": "Add the missing page, or correct the expected facts of these questions.",
    "document_missed": "Try a neural embedder, and check the filters of these questions.",
    "passage_missed": "Send more passages, raise the token limit, or split along headings.",
    "answer_missed": "The search did its part. Try another language model or prompt.",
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
        traps: tuple[Outcome, ...] = ("declined", "not_declined")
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
        if self.count("not_declined"):
            lines += ["", "Read these. The documents do not answer them, and the reply may:"]
            lines += self._questions("not_declined")
        return "\n".join(lines)

    def _questions(self, outcome: Outcome) -> list[str]:
        return [f"  * {case.question}" for case in self.cases if case.outcome == outcome]


def _split(cases: list[CaseDiagnosis]) -> str:
    right = sum(case.outcome == "right" for case in cases)
    declined = sum(case.declined for case in cases)
    unclear = sum(
        case.outcome in ("not_declined", "not_judged") and not case.declined for case in cases
    )
    wrong = len(cases) - right - declined - unclear
    return f"{right} right, {wrong} wrong, {declined} refusals, {unclear} to read"


def _where_lost(
    case: EvalCase, context: str, sources: set[str], texts: Mapping[str, str]
) -> Outcome:
    lost: set[Outcome] = set()
    for fact in case.expected_facts:
        if _contains_facts(context, [fact]):
            continue
        holders = {name for name in case.relevant_sources if _contains_facts(texts[name], [fact])}
        if not holders:
            lost.add("not_in_documents")
        elif holders & sources:
            lost.add("passage_missed")
        else:
            lost.add("document_missed")
    return next((outcome for outcome in _FIXES if outcome in lost), "answer_missed")


def diagnose(pipeline: RAGPipeline, cases: Iterable[EvalCase]) -> Diagnosis:
    """Answer every case and find which step lost each answer that is wrong.

    A right answer contains every expected fact. When one is missing, the facts are looked up
    in the relevant documents and in the passages the generator received. That tells a page
    nobody wrote from a search that missed it and from a generator that ignored it.

    Args:
        pipeline: Pipeline to test, with its documents already ingested.
        cases: Labeled questions, for example from :func:`load_cases`.

    Raises:
        ValueError: If there are no cases.
        GenerationError: If the generator failed on the first case. Later failures are counted.
    """
    pages: defaultdict[str, list[str]] = defaultdict(list)
    for chunk in pipeline.chunks:
        pages[chunk.source].append(chunk.text)
    texts = defaultdict(str, {name: "\n".join(parts) for name, parts in pages.items()})

    results: list[CaseDiagnosis] = []
    for case in cases:
        try:
            answer = pipeline.ask(case.question, filters=case.filter_map or None)
        except GenerationError as error:
            if not results:
                raise
            results.append(CaseDiagnosis(case.question, "failed", False, False, str(error), ()))
            continue
        declined = answer.grounding.abstained
        sources = tuple(dict.fromkeys(result.chunk.source for result in answer.sources))
        outcome: Outcome
        if not case.answerable:
            outcome = "declined" if declined else "not_declined"
        elif not case.expected_facts:
            outcome = "not_judged"
        elif not declined and _contains_facts(answer.text, case.expected_facts):
            outcome = "right"
        else:
            outcome = _where_lost(case, format_context(answer.sources), set(sources), texts)
        verified = answer.grounding.is_verified
        results.append(
            CaseDiagnosis(case.question, outcome, declined, verified, answer.text, sources)
        )
    if not results:
        raise ValueError("At least one evaluation case is required")
    return Diagnosis(tuple(results))
