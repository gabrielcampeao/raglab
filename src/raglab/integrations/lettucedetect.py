"""Neural grounding check built on LettuceDetect."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from raglab.verification import GroundingDetector

DEFAULT_GROUNDING_MODEL = "KRLabsOrg/tinylettuce-ettin-17m-en"


def _load_detector_class() -> Any:
    try:
        from lettucedetect.models.inference import HallucinationDetector
    except ImportError as error:
        raise RuntimeError(
            "lettucedetect is not installed. It needs Python 3.11 or newer. "
            "Install it with: pip install 'raglab[lettucedetect]'"
        ) from error
    return HallucinationDetector


class LettuceGroundingDetector(GroundingDetector):
    """Find unsupported text with a small token classifier that runs on CPU.

    Requires the ``lettucedetect`` extra. The model reads the question, the sources and the
    answer together, so it can reject an answer that reuses the words of a source to say
    something else.

    Args:
        model_name: Hugging Face model id or local path of a LettuceDetect token classifier.
        min_confidence: Ignore spans the model is less sure about, between 0 and 1. The model
            only reports spans above 0.5, so lower values change nothing.
        device: ``'cpu'``, ``'cuda'`` or ``None`` to let the library choose.
        model: Already loaded model with a ``predict`` method. Skips loading.
    """

    def __init__(
        self,
        model_name: str = DEFAULT_GROUNDING_MODEL,
        *,
        min_confidence: float = 0.0,
        device: str | None = None,
        model: Any = None,
    ) -> None:
        if not 0.0 <= min_confidence <= 1.0:
            raise ValueError("min_confidence must be between 0 and 1")
        self.model_name = model_name
        self.min_confidence = min_confidence
        if model is None:
            detector_class = _load_detector_class()
            model = detector_class(method="transformer", model_path=model_name, device=device)
        self._model = model

    def unsupported_spans(
        self, question: str, answer: str, contexts: Sequence[str]
    ) -> list[tuple[int, int]]:
        """Return the character offsets the model marks as unsupported."""
        spans = self._model.predict(
            context=list(contexts),
            answer=answer,
            question=question or None,
            output_format="spans",
            min_confidence=self.min_confidence,
        )
        return [(int(span["start"]), int(span["end"])) for span in spans]
