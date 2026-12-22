"""Citation and grounding checks for generated answers."""

from __future__ import annotations

import re
from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass

from raglab.generation import NO_ANSWER
from raglab.models import SearchResult
from raglab.text import tokenize

_CITATION_PATTERN = re.compile(r"\[(\d+)\]")
_SEGMENT_SPLIT = re.compile(r"(?<=[.!?])\s+(?!\[)|(?<=\])\s+(?!\[)|\n+")
_BULLET = re.compile(r"(?m)^[ \t]*[-*\u2022][ \t]+")
_ORDERED_MARKER = re.compile(r"(?<![^\s*_])(\d{1,2})[.)][ \t]+(?!\[)")
_HEADING = re.compile(r"#{1,6}\s")
_NUMBER = re.compile(r"\d{1,3}(?:,\d{3})+(?!\d)(?:\.\d+)?|\d+(?:\.\d+)*")
_WHOLE_NUMBER = re.compile(r"^(\d+)\.0+$")
_ABSTENTION_PATTERN = re.compile(
    r"could not find an answer|insufficient context|not contain the answer"
    r"|(?:^|\b(?:i\s+am|we\s+are|i['\u2019]m|we['\u2019]re)\s+)unable\s+to\s+answer\b"
    r"|(?:^|\b(?:i|we)\s+)(?:cannot|can't|can\u2019t)\s+answer\s+(?:this|that|the\s+question|from|based)\b"
    r"|\b(?:i|we)\s+(?:do\s+not|don't|don\u2019t)\s+know\b"
)
_SOURCES = (
    r"(?:(?:provided|given|supplied|retrieved)\s+(?:documents?|sources?|information|text)"
    r"|context|passages?)(?:\s+provided)?"
)
_MISSING_PATTERN = re.compile(
    rf"\b{_SOURCES}\s+(?:do(?:es)?\s+not|don't|don\u2019t|doesn't|doesn\u2019t)\s+(?:\w+ly\s+)?"
    r"(?:contain|mention|provide|specify|include|state|say|give|address|cover|describe|explain)\b"
    r"|\bnot\s+(?:\w+ly\s+)?(?:contained|mentioned|provided|specified|included|stated|given"
    rf"|available|found|covered)\s+in\s+(?:(?:the|these|any\s+of\s+the)\s+)?(?:\w+\s+)?{_SOURCES}\b"
)
_LEADING_LINK = re.compile(r"^(?:therefore|thus|hence|unfortunately|sorry),?\s+")
_ADDED_CLAUSE = re.compile(
    r"\b(?:and|but|so|therefore|thus|hence|however|instead|although|though|while|yet|then|except"
    r"|only)\b|[:;]"
)


@dataclass(frozen=True)
class GroundingReport:
    """Result of :func:`verify_answer`.

    Attributes:
        abstained: The answer declined to answer.
        cited_indices: Source numbers cited in the answer.
        invalid_citations: Cited numbers with no matching source.
        grounded_sentences: Sentences supported by the sources they cite.
        total_sentences: Sentences checked.
        grounded_ratio: ``grounded_sentences / total_sentences``.
        unsupported_claims: Text of every sentence that is not supported.
    """

    abstained: bool
    cited_indices: tuple[int, ...]
    invalid_citations: tuple[int, ...]
    grounded_sentences: int
    total_sentences: int
    grounded_ratio: float
    unsupported_claims: tuple[str, ...] = ()

    @property
    def is_verified(self) -> bool:
        """True for a clean abstention, or when every sentence is grounded and no citation
        points outside the sources.
        """
        if self.invalid_citations:
            return False
        return self.abstained or 0 < self.total_sentences == self.grounded_sentences


class GroundingDetector(ABC):
    """Finds the parts of an answer that its sources do not support."""

    @abstractmethod
    def unsupported_spans(
        self, question: str, answer: str, contexts: Sequence[str]
    ) -> Sequence[tuple[int, int]]:
        """Return ``(start, end)`` character offsets into ``answer``, empty when all is well."""
        raise NotImplementedError


def _unique_ints(values: list[str]) -> tuple[int, ...]:
    seen: list[int] = []
    for raw in values:
        number = int(raw)
        if number not in seen:
            seen.append(number)
    return tuple(seen)


def _numbers(text: str) -> set[str]:
    plain = (match.replace(",", "") for match in _NUMBER.findall(text))
    return {_WHOLE_NUMBER.sub(r"\1", number) for number in plain}


def _source_text(result: SearchResult) -> str:
    return f"{result.chunk.metadata.get('section', '')}\n{result.chunk.text}".strip()


def _cited_texts(source_texts: Sequence[str], cited: tuple[int, ...]) -> list[str]:
    return [text for index, text in enumerate(source_texts, start=1) if not cited or index in cited]


def _reports_missing_answer(text: str) -> bool:
    plain = _LEADING_LINK.sub("", text.lower())
    if _ADDED_CLAUSE.search(plain):
        return False
    return any(pattern.search(plain) for pattern in (_ABSTENTION_PATTERN, _MISSING_PATTERN))


def _is_claim(text: str) -> bool:
    if not tokenize(text):
        return False
    is_label = _HEADING.match(text) is not None or text.rstrip("*_").endswith(":")
    return not is_label or bool(_numbers(text))


def _drop_list_markers(prose: str, seen: set[int]) -> str:
    text = _BULLET.sub("", prose)
    pieces: list[str] = []
    position = 0
    for marker in _ORDERED_MARKER.finditer(text):
        number = int(marker[1])
        line_start = text.rfind("\n", 0, marker.start()) + 1
        before = text[max(line_start, position) : marker.start()].rstrip("#*_ \t")
        if number - 1 in seen and (not before or before[-1] in ":;.!?])"):
            seen.add(number)
            pieces += [text[position : marker.start()], "\n" if before else ""]
            position = marker.end()
    return "".join([*pieces, text[position:]])


def _is_supported(claim: str, evidence: str, min_support: float) -> bool:
    terms = set(tokenize(claim))
    known = set(tokenize(evidence))
    if not known or len(terms & known) / len(terms) < min_support:
        return False
    return _numbers(claim) <= _numbers(evidence)


def _detect_unsupported(
    parts: Sequence[tuple[str, tuple[int, ...]]],
    claims: Sequence[int],
    source_texts: Sequence[str],
    question: str,
    detector: GroundingDetector,
) -> set[int]:
    answer = "\n".join(text for text, _ in parts)
    bounds: list[tuple[int, int]] = []
    position = 0
    for text, _ in parts:
        bounds.append((position, position + len(text)))
        position += len(text) + 1
    flagged: set[int] = set()
    for group in dict.fromkeys(parts[index][1] for index in claims):
        contexts = _cited_texts(source_texts, group)
        spans = (
            detector.unsupported_spans(question, answer, contexts)
            if contexts
            else [(0, len(answer))]
        )
        for index in claims:
            start, end = bounds[index]
            if parts[index][1] == group and any(low < end and high > start for low, high in spans):
                flagged.add(index)
    return flagged


def _split_claim_segments(text: str) -> list[str]:
    segments: list[str] = []
    prose_lines: list[str] = []
    fence_lines: list[str] = []
    in_fence = False
    seen_numbers = {0}

    def flush_prose() -> None:
        joined = _drop_list_markers("\n".join(prose_lines), seen_numbers).strip()
        prose_lines.clear()
        if not joined:
            return
        for part in _SEGMENT_SPLIT.split(joined):
            cleaned = part.strip()
            if cleaned:
                segments.append(cleaned)

    for line in text.splitlines():
        if line.lstrip().startswith("```"):
            if in_fence:
                fence_lines.append(line)
                segments.append("\n".join(fence_lines).strip())
                fence_lines.clear()
                in_fence = False
            else:
                flush_prose()
                fence_lines.append(line)
                in_fence = True
        elif in_fence:
            fence_lines.append(line)
        else:
            prose_lines.append(line)

    if fence_lines:
        segments.append("\n".join(fence_lines).strip())
    flush_prose()
    return segments


def verify_answer(
    answer_text: str,
    sources: Sequence[SearchResult],
    *,
    min_sentence_support: float = 0.4,
    question: str = "",
    detector: GroundingDetector | None = None,
) -> GroundingReport:
    """Check that an answer is supported by its sources.

    A sentence is supported when enough of its words and all of its numbers appear in the
    sources it cites, or in any source when it cites none. Headings and lines that only
    introduce a list are not counted. An answer whose every sentence says that the sources lack
    something is a refusal, with or without citations. This does not measure meaning. Pass a
    detector to replace the word and number check with a model that does.

    Args:
        answer_text: Generated answer.
        sources: Sources the answer was generated from, in citation order.
        min_sentence_support: Share of a sentence's content words that must appear in a source.
        question: Question that was asked. Only a detector reads it.
        detector: Optional :class:`GroundingDetector` that judges the claims.
    """
    stripped = answer_text.strip()
    cited_indices = _unique_ints(_CITATION_PATTERN.findall(stripped))
    invalid_citations = tuple(index for index in cited_indices if index < 1 or index > len(sources))
    parts = [
        (
            " ".join(_CITATION_PATTERN.sub("", segment).split()),
            _unique_ints(_CITATION_PATTERN.findall(segment)),
        )
        for segment in _split_claim_segments(stripped)
    ]
    claims = [index for index, (text, _) in enumerate(parts) if _is_claim(text)]

    abstained = (
        not stripped
        or stripped == NO_ANSWER
        or (bool(claims) and all(_reports_missing_answer(parts[index][0]) for index in claims))
    )

    if abstained and not invalid_citations:
        return GroundingReport(
            abstained=True,
            cited_indices=cited_indices,
            invalid_citations=(),
            grounded_sentences=0,
            total_sentences=0,
            grounded_ratio=1.0,
        )

    source_texts = [_source_text(source) for source in sources]
    flagged: set[int] = set()
    if detector is not None:
        flagged = _detect_unsupported(parts, claims, source_texts, question, detector)
    else:
        for index in claims:
            text, cited = parts[index]
            evidence = "\n".join(_cited_texts(source_texts, cited))
            if not _is_supported(text, evidence, min_sentence_support):
                flagged.add(index)
    unsupported = [parts[index][0] for index in claims if index in flagged]

    total_count = len(claims)
    grounded_count = total_count - len(unsupported)
    ratio = grounded_count / total_count if total_count else 0.0
    return GroundingReport(
        abstained=False,
        cited_indices=cited_indices,
        invalid_citations=invalid_citations,
        grounded_sentences=grounded_count,
        total_sentences=total_count,
        grounded_ratio=ratio,
        unsupported_claims=tuple(unsupported),
    )
