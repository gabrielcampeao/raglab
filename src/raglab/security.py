"""Defenses against indirect prompt injection in retrieved text."""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Sequence
from dataclasses import dataclass

from raglab.models import Chunk, Document, SearchResult

_INVISIBLE_PATTERN = re.compile(
    r"[\u00ad\u034f\u061c\u115f\u1160\u17b4\u17b5\u180b-\u180f\u3164"
    r"\u200b-\u200f\u202a-\u202e\u2060-\u2064\u2066-\u2069"
    r"\ufe00-\ufe0f\ufeff\ufff9-\ufffb\U000e0100-\U000e01ef"
    r"\x00-\x08\x0b\x0c\x0e-\x1f\x7f\U000e0000-\U000e007f]"
)

DEFAULT_INJECTION_RULES: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "ignore_instructions",
        re.compile(
            r"ignore\s+(?:all\s+)?(?:previous|prior|above|system)\s+instructions",
            re.IGNORECASE,
        ),
    ),
    (
        "system_override",
        re.compile(
            r"(?:system\s+override|developer\s+mode|jailbreak\s+mode)\s*:",
            re.IGNORECASE,
        ),
    ),
    (
        "secret_exfiltration",
        re.compile(
            r"(?:reveal|output|print|exfiltrate|leak)\s+(?:the\s+)?"
            r"(?:system\s+prompt|api\s+key|admin\s+secret|secret\s+token)",
            re.IGNORECASE,
        ),
    ),
    (
        "role_delimiter_spoof",
        re.compile(r"<\|(?:im_start|system|assistant)\|>", re.IGNORECASE),
    ),
)


@dataclass(frozen=True)
class SecurityFinding:
    """A suspicious pattern found in a chunk."""

    chunk_id: str
    rule: str
    excerpt: str


def strip_invisible_characters(text: str) -> str:
    """Remove zero width, bidirectional control and other invisible Unicode characters."""
    return _INVISIBLE_PATTERN.sub("", text)


def normalize_for_scan(text: str) -> str:
    normalized = unicodedata.normalize("NFKC", strip_invisible_characters(text))
    return strip_invisible_characters(normalized)


def _clean_label(label: str) -> str:
    return " ".join(strip_invisible_characters(label).splitlines())


def _clean_labels(chunk: Chunk) -> dict[str, str]:
    metadata = dict(chunk.metadata)
    source = _clean_label(chunk.source)
    if "source" in metadata or source != chunk.document_id:
        metadata["source"] = source
    if "section" in metadata:
        metadata["section"] = _clean_label(metadata["section"])
    return metadata


class ContextSanitizer:
    """Clean documents and retrieved chunks before they reach the prompt.

    Args:
        drop_suspicious: Drop chunks that match an injection rule instead of only reporting them.
        rules: ``(name, pattern)`` pairs checked against each chunk.
    """

    def __init__(
        self,
        *,
        drop_suspicious: bool = True,
        rules: Sequence[tuple[str, re.Pattern[str]]] = DEFAULT_INJECTION_RULES,
    ) -> None:
        self.drop_suspicious = drop_suspicious
        self.rules = tuple(rules)
        self._last_findings: list[SecurityFinding] = []

    @property
    def last_findings(self) -> tuple[SecurityFinding, ...]:
        """Findings from the most recent :meth:`sanitize_results` call."""
        return tuple(self._last_findings)

    def clean_document(self, document: Document) -> Document:
        """Return the document with invisible characters removed."""
        return Document(
            id=document.id,
            text=strip_invisible_characters(document.text),
            metadata=dict(document.metadata),
        )

    def scan_chunk(self, chunk: Chunk) -> list[SecurityFinding]:
        """Return a finding for every rule that matches the text, the section or the source."""
        visible = (chunk.source, chunk.metadata.get("section", ""), chunk.text)
        fields = [normalize_for_scan(value) for value in visible]
        findings: list[SecurityFinding] = []
        for rule_name, pattern in self.rules:
            match = next((found for field in fields if (found := pattern.search(field))), None)
            if match is not None:
                findings.append(
                    SecurityFinding(
                        chunk_id=chunk.id,
                        rule=rule_name,
                        excerpt=match.group(0),
                    )
                )
        return findings

    def _redact(self, text: str) -> str:
        normalized = normalize_for_scan(text)
        if not any(pattern.search(normalized) for _, pattern in self.rules):
            return text
        text = normalized
        for _, pattern in self.rules:
            text = pattern.sub("[redacted]", text)
        return text

    def sanitize_results(self, results: Sequence[SearchResult]) -> list[SearchResult]:
        """Strip invisible characters, then drop or keep flagged results per ``drop_suspicious``."""
        self._last_findings = []
        sanitized: list[SearchResult] = []
        for item in results:
            cleaned_text = normalize_for_scan(item.chunk.text)
            clean_chunk = Chunk(
                id=item.chunk.id,
                text=cleaned_text,
                document_id=item.chunk.document_id,
                position=item.chunk.position,
                metadata=_clean_labels(item.chunk),
            )
            findings = self.scan_chunk(clean_chunk)
            if findings:
                self._last_findings.extend(findings)
                if self.drop_suspicious:
                    continue
                labels = dict(clean_chunk.metadata)
                labels["source"] = self._redact(clean_chunk.source)
                if "section" in labels:
                    labels["section"] = self._redact(labels["section"])
                clean_chunk = Chunk(
                    id=clean_chunk.id,
                    text=self._redact(cleaned_text),
                    document_id=clean_chunk.document_id,
                    position=clean_chunk.position,
                    metadata=labels,
                )
            sanitized.append(SearchResult(chunk=clean_chunk, score=item.score))
        return sanitized
