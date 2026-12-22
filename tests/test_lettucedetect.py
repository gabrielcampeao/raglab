import builtins
import importlib.util
import os
from typing import Any

import pytest

from raglab import Chunk, SearchResult, verify_answer
from raglab.integrations import LettuceGroundingDetector


class _FakeModel:
    def __init__(self, spans: list[dict[str, Any]]) -> None:
        self.spans = spans
        self.calls: list[dict[str, Any]] = []

    def predict(self, **kwargs: Any) -> list[dict[str, Any]]:
        self.calls.append(kwargs)
        return self.spans


def test_detector_returns_character_offsets_from_the_model() -> None:
    model = _FakeModel([{"start": 4, "end": 9, "text": "wrong", "confidence": 0.9}])
    detector = LettuceGroundingDetector(model=model, min_confidence=0.7)

    spans = detector.unsupported_spans("Which mode?", "The wrong mode.", ["The right mode."])

    assert spans == [(4, 9)]
    assert model.calls == [
        {
            "context": ["The right mode."],
            "answer": "The wrong mode.",
            "question": "Which mode?",
            "output_format": "spans",
            "min_confidence": 0.7,
        }
    ]


def test_detector_sends_no_question_when_there_is_none() -> None:
    model = _FakeModel([])

    assert LettuceGroundingDetector(model=model).unsupported_spans("", "A.", ["B."]) == []
    assert model.calls[0]["question"] is None


def test_detector_rejects_an_invalid_confidence() -> None:
    with pytest.raises(ValueError, match="min_confidence"):
        LettuceGroundingDetector(model=_FakeModel([]), min_confidence=1.5)


def test_missing_library_gives_install_hint(monkeypatch: pytest.MonkeyPatch) -> None:
    real_import = builtins.__import__

    def fake_import(name: str, *args: Any, **kwargs: Any) -> Any:
        if name.startswith("lettucedetect"):
            raise ImportError(name)
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    with pytest.raises(RuntimeError, match="pip install lettucedetect"):
        LettuceGroundingDetector()


@pytest.mark.skipif(
    importlib.util.find_spec("lettucedetect") is None
    or os.environ.get("RAGLAB_MODEL_TESTS") != "1",
    reason="set RAGLAB_MODEL_TESTS=1 with lettucedetect installed to download the real model",
)
def test_real_model_rejects_a_swapped_fact_that_shares_every_other_word() -> None:
    text = "The capital of France is Paris. The population of France is 67 million."
    source = SearchResult(Chunk(id="fr#0", text=text, document_id="fr", position=0), 1.0)
    detector = LettuceGroundingDetector(device="cpu")

    right = verify_answer(
        "The capital of France is Paris. [1]",
        [source],
        question="What is the capital of France?",
        detector=detector,
    )
    wrong = verify_answer(
        "The capital of France is Lyon. [1]",
        [source],
        question="What is the capital of France?",
        detector=detector,
    )

    assert right.is_verified is True
    assert wrong.is_verified is False
