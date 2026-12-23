"""Recognizes an answer that only says that the documents do not answer the question."""

from __future__ import annotations

import re
from collections.abc import Iterator, Set

from raglab.text import normalize_token

CITATION = re.compile(r"\[(\d{1,9})\]")
_NOTE = re.compile(rf"{CITATION.pattern}|\[(?:none|no\s+(?:\w+\s+)?sources?)\]")
_SYMBOL = re.compile(
    r"[^\w\s.,;:!?()\[\]*#\"'`\u2013\u2014\u2022\u2026\u201c\u201d-]|([\"'`])[^\w\s]+\1"
)
_QUOTED_WORD = re.compile(r"([\"'`])(\w+(?:[./-]\w+)*)\1")
_TOKEN = re.compile(r"\w+(?:['./-]\w+)*|[^\w ]| {2,}")
_GIVEN = r"(?:provided|given|supplied|retrieved)"
_SOURCES = (
    rf"(?:{_GIVEN} (?:context|passages?|documents?|sources?|information|text)"
    rf"|(?:context|passages?)(?: {_GIVEN})?)"
)
_SAY = r"(?:contain|mention|provide|specify|include|state|say|give|address|cover|describe|explain)"
_SAID = r"(?:contained|mentioned|provided|specified|included|stated|given|available|found|covered)"
_DETAIL = r"(?:specific |exact )?(?:information|details?|answers?)\b"
_ANY_DETAIL = re.compile(rf"\bany (?={_DETAIL})")
_MISSING = re.compile(
    r"(?:i|we) (?:do not|don't) know\b"
    r"|(?:(?:i am|we are|i'm|we're) )?unable to answer\b"
    r"|(?:i|we) (?:cannot|can't) answer\b"
    rf"|(?:i|we) could not find (?=(?:an? |the |any )?{_DETAIL})"
    r"|insufficient (?:context|information)\b"
    rf"|(?:the|these) {_SOURCES} (?:do not|does not|don't|doesn't) (?:\w+ly )?{_SAY}\b"
)
_NOT_THERE = re.compile(
    rf"((?:it|this|that|the)\b.*?) (?:is|are|was|were) not (?:\w+ly )?{_SAID}"
    rf" in (?:the|these) {_SOURCES}"
)
_LEAD_IN = re.compile(rf"based on (?:the|these) {_SOURCES}")


def _words(text: str) -> frozenset[str]:
    return frozenset(text.split())


_JOINS = _words(
    "and but so as because since which if therefore thus hence however although though while yet "
    "unfortunately sorry"
)
_ASKS = _words("if whether what which who whom whose when where why how")
_BEFORE_A_QUESTION = _words("know say state specify mention explain")
_VERBS = _words(
    "is are was were be been being am do does did has have had can could will would shall should "
    "may might must"
)
_EXCEPTIONS = _words(
    "any no not never other than except besides beyond apart aside only just unless until"
)
_NEUTRAL = _words(
    "a an the this that these it its their our your of in on to for from about regarding or by "
    "with based provided given supplied retrieved context passage passages document documents "
    "source sources information text answer question enough sufficient specific exact detail "
    "details"
)


def _clauses(text: str) -> Iterator[list[str]]:
    clause: list[str] = []
    for token in [*_TOKEN.findall(_QUOTED_WORD.sub(r"\2", text)), "\n"]:
        asks = token in _ASKS and clause and clause[-1] in _BEFORE_A_QUESTION
        if asks or ((token[0].isalnum() or token[0] == "_") and token not in _JOINS):
            clause.append(token)
        elif clause:
            yield clause
            clause = []


def _read(answer: str) -> Iterator[list[str]]:
    for clause in _clauses(_NOTE.sub("", answer.lower().replace("\u2019", "'"))):
        if not _LEAD_IN.fullmatch(" ".join(clause)):
            yield clause


def opens_with_refusal(answer: str) -> bool:
    """Return ``True`` when the answer starts by saying that something is missing.

    Unlike :func:`is_refusal`, it does not look at what comes next, so it says what the model
    meant to do and not that the answer is safe to show.
    """
    text = " ".join(next(_read(answer), []))
    return bool(_MISSING.match(text) or _NOT_THERE.fullmatch(text))


def is_refusal(answer: str, question: str) -> bool:
    """Return ``True`` when every clause of the answer says that something is missing.

    A refusal is shown as verified, so it must not carry a claim. Each clause has to start
    with a known English way to say that the answer is not there. Its other words must come
    from the question or from a short list of neutral words. It cannot name an exception, as
    in "any owner other than Maria", report that nothing was found, as in "any risk", or take
    for granted what was asked, as in "why Maria was fired". When in doubt the answer is not
    a refusal and gets checked.
    """
    if _SYMBOL.search(_NOTE.sub("", answer)):
        return False
    words = {normalize_token(word) for word in set(_TOKEN.findall(question.lower())) - _EXCEPTIONS}
    asked = _NEUTRAL | (words - _VERBS)
    named = {word for word in asked if not any(letter.isdigit() for letter in word)}
    declined = False
    for clause in _read(answer):
        text = _ANY_DETAIL.sub("", " ".join(clause))
        missing, not_there = _MISSING.match(text), _NOT_THERE.fullmatch(text)
        if missing:
            rest = text[missing.end() :].split()
        elif not_there:
            rest = not_there[1].split()
        else:
            return False
        allowed: Set[str] = named
        if missing and rest and rest[0] in ("if", "whether"):
            rest, allowed = rest[1:], asked | _VERBS
        elif missing and rest and rest[0] in _ASKS & words:
            allowed = asked | _VERBS
        if not all(word in allowed or normalize_token(word) in allowed for word in rest):
            return False
        declined = True
    return declined
