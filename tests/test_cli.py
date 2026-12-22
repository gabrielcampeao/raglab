from pathlib import Path

import pytest

from raglab import __version__
from raglab.cli import main
from raglab.pipeline import RAGPipeline


def test_ask_prints_answer_and_sources(
    examples_data: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code = main(["ask", "How long do I have to request a refund?", "--data", str(examples_data)])

    output = capsys.readouterr().out
    assert code == 0
    assert "Answer:" in output
    assert "30 days" in output
    assert "[1] refunds.md" in output


def test_ask_can_show_the_prompt(examples_data: Path, capsys: pytest.CaptureFixture[str]) -> None:
    code = main(
        [
            "ask",
            "Where is my data stored?",
            "--data",
            str(examples_data),
            "--retriever",
            "bm25",
            "--show-prompt",
        ]
    )

    output = capsys.readouterr().out
    assert code == 0
    assert output.startswith("Prompt:")
    assert "Question: Where is my data stored?" in output


def test_search_lists_ranked_chunks(
    examples_data: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code = main(["search", "keyboard shortcut new note", "--data", str(examples_data), "--k", "2"])

    lines = capsys.readouterr().out.splitlines()
    assert code == 0
    assert lines[0].startswith("[1] keyboard_shortcuts.md#")
    assert len([line for line in lines if line.startswith("[")]) == 2


def test_search_reports_when_nothing_matches(
    examples_data: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code = main(["search", "zebra", "--data", str(examples_data), "--retriever", "bm25"])

    assert code == 0
    assert "No matching chunks." in capsys.readouterr().out


def test_evaluate_prints_a_row_per_retriever(
    examples_dir: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code = main(
        [
            "evaluate",
            "--data",
            str(examples_dir / "data"),
            "--cases",
            str(examples_dir / "eval_cases.json"),
        ]
    )

    output = capsys.readouterr().out
    assert code == 0
    for name in ("dense", "tfidf", "bm25", "hybrid"):
        assert any(line.startswith(name) for line in output.splitlines())


def test_missing_data_directory_is_reported(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code = main(["ask", "Anything?", "--data", str(tmp_path / "missing")])

    assert code == 1
    assert "raglab: error: Directory not found" in capsys.readouterr().err


def test_empty_data_directory_is_reported(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code = main(["search", "Anything?", "--data", str(tmp_path)])

    assert code == 1
    assert "No .md or .txt files" in capsys.readouterr().err


def test_version_flag(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exit_info:
        main(["--version"])

    assert exit_info.value.code == 0
    assert __version__ in capsys.readouterr().out


def test_ask_supports_markdown_rerank_mmr_budget_and_trace(
    examples_data: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code = main(
        [
            "ask",
            "How long do I have to request a refund?",
            "--data",
            str(examples_data),
            "--markdown",
            "--rerank",
            "--mmr",
            "0.75",
            "--max-tokens",
            "180",
            "--show-trace",
        ]
    )

    output = capsys.readouterr().out
    assert code == 0
    assert "30 days" in output
    assert "Trace:" in output
    assert "Grounding:" in output


def test_cli_rejects_malformed_filter_key_or_value(
    examples_data: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["search", "refund", "--data", str(examples_data), "--filter", "kind="]) == 1
    assert "Invalid filter" in capsys.readouterr().err


def test_cli_evaluate_on_incident_copilot_reproduces_scoped_triage_hits(
    capsys: pytest.CaptureFixture[str],
) -> None:
    root = Path(__file__).resolve().parents[1] / "projects" / "incident_copilot"
    code = main(
        [
            "evaluate",
            "--data",
            str(root / "corpus"),
            "--cases",
            str(root / "benchmark.json"),
            "--markdown",
            "--rerank",
            "--mmr",
            "0.65",
        ]
    )

    output = capsys.readouterr().out
    assert code == 0
    hybrid_line = next(line for line in output.splitlines() if line.startswith("hybrid"))
    assert "1.00" in hybrid_line


def test_cli_ask_runs_against_qdrant_backend(capsys: pytest.CaptureFixture[str]) -> None:
    corpus = Path(__file__).resolve().parents[1] / "projects" / "incident_copilot" / "corpus"
    question = (
        "Workers emit SQLSTATE 53300 on Postgres connections. What is the immediate mitigation?"
    )
    code = main(
        [
            "ask",
            question,
            "--data",
            str(corpus),
            "--backend",
            "qdrant",
            "--filter",
            "kind=runbook",
            "--markdown",
            "--rerank",
        ]
    )

    output = capsys.readouterr().out
    assert code == 0
    assert "transaction" in output
    assert "postgres_pool_saturation.md" in output


def test_cli_ask_runs_against_hnsw_backend(capsys: pytest.CaptureFixture[str]) -> None:
    corpus = Path(__file__).resolve().parents[1] / "projects" / "incident_copilot" / "corpus"
    question = (
        "Workers emit SQLSTATE 53300 on Postgres connections. What is the immediate mitigation?"
    )
    code = main(
        [
            "ask",
            question,
            "--data",
            str(corpus),
            "--backend",
            "hnsw",
            "--filter",
            "kind=runbook",
            "--markdown",
            "--rerank",
            "--show-trace",
        ]
    )

    output = capsys.readouterr().out
    assert code == 0
    assert "transaction" in output
    assert "postgres_pool_saturation.md" in output
    assert "Trace:" in output

    search_code = main(
        [
            "search",
            "SQLSTATE 53300 PgBouncer",
            "--data",
            str(corpus),
            "--retriever",
            "dense",
            "--backend",
            "hnsw",
            "--k",
            "2",
        ]
    )
    search_output = capsys.readouterr().out
    assert search_code == 0
    assert "postgres_pool_saturation.md" in search_output


def test_unreadable_cases_file_is_reported(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    (tmp_path / "guide.md").write_text("Refunds take five days.", encoding="utf-8")
    code = main(["evaluate", "--data", str(tmp_path), "--cases", str(tmp_path)])

    assert code == 1
    assert "raglab: error:" in capsys.readouterr().err


def test_serve_allow_writes_requires_token_env(
    examples_data: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.delenv("RAGLAB_WRITE_TOKEN", raising=False)
    code = main(["serve", "--data", str(examples_data), "--port", "0", "--allow-writes"])
    assert code == 1
    assert "RAGLAB_WRITE_TOKEN" in capsys.readouterr().err


def test_serve_passes_write_token_to_server(
    examples_data: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import raglab.cli as cli

    captured: dict[str, object] = {}

    class _FakeServer:
        server_address = ("127.0.0.1", 1)

        def serve_forever(self) -> None:
            raise KeyboardInterrupt

        def server_close(self) -> None:
            captured["closed"] = True

    def fake_create_server(*args: object, **kwargs: object) -> _FakeServer:
        captured.update(kwargs)
        return _FakeServer()

    monkeypatch.setenv("RAGLAB_WRITE_TOKEN", "a-long-enough-token")
    monkeypatch.setattr(cli, "create_server", fake_create_server)
    assert main(["serve", "--data", str(examples_data), "--allow-writes"]) == 0
    assert captured["write_token"] == "a-long-enough-token"
    assert captured["closed"] is True


def test_serve_builds_then_reuses_the_index_file(
    examples_data: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    import raglab.cli as cli

    seen: list[int] = []

    class _FakeServer:
        server_address = ("127.0.0.1", 1)

        def serve_forever(self) -> None:
            raise KeyboardInterrupt

        def server_close(self) -> None:
            return None

    def fake_create_server(pipeline: RAGPipeline, **kwargs: object) -> _FakeServer:
        seen.append(len(pipeline.chunks))
        assert kwargs["index_path"] == index_file
        return _FakeServer()

    index_file = tmp_path / "index.json"
    monkeypatch.setattr(cli, "create_server", fake_create_server)
    assert main(["serve", "--data", str(examples_data), "--index-file", str(index_file)]) == 0
    assert index_file.is_file()
    empty = tmp_path / "empty"
    empty.mkdir()
    assert main(["serve", "--data", str(empty), "--index-file", str(index_file)]) == 0
    assert seen[0] == seen[1] > 0
    assert "Loaded" in capsys.readouterr().out


def test_ask_stream_prints_the_same_answer(
    examples_data: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    question = "How long do refunds take?"
    assert main(["ask", question, "--data", str(examples_data)]) == 0
    plain = capsys.readouterr().out
    assert main(["ask", question, "--data", str(examples_data), "--stream", "--show-prompt"]) == 0
    streamed = capsys.readouterr().out
    assert plain.split("Sources:")[0] in streamed
    assert "Prompt:" in streamed
    assert streamed.split("Sources:")[1] == plain.split("Sources:")[1]


def test_a_refusal_does_not_present_its_matches_as_sources(
    examples_data: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Listing sources under a refusal reads as if they supported an answer."""
    assert main(["ask", "Who won the 2022 World Cup?", "--data", str(examples_data)]) == 0
    refused = capsys.readouterr().out
    assert "could not find an answer" in refused
    assert "Sources:" not in refused
    assert "Closest documents, none of them answers the question:" in refused


def test_cli_embedding_cache_skips_embedding_on_the_second_run(
    examples_data: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import sqlite3
    from collections.abc import Sequence

    import raglab.cli as cli
    from raglab.embeddings import HashingEmbedder
    from raglab.vectormath import Vector

    embedded: list[int] = []

    class _Counting(HashingEmbedder):
        def embed(self, texts: Sequence[str]) -> list[Vector]:
            embedded.append(len(texts))
            return super().embed(texts)

    monkeypatch.setattr(cli, "HashingEmbedder", _Counting)
    cache = tmp_path / "vectors.sqlite"
    argv = ["search", "refund", "--data", str(examples_data), "--embedding-cache", str(cache)]
    assert main(argv) == 0
    first_run = sum(embedded)
    assert first_run > 0
    with sqlite3.connect(cache) as connection:
        stored = connection.execute("SELECT count(*) FROM embeddings").fetchone()[0]
    assert stored == first_run - 1

    embedded.clear()
    assert main(argv) == 0
    assert embedded == [1]


def test_cli_selects_neural_embedder_cross_encoder_and_dense_weight(
    examples_data: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    import raglab.cli as cli
    from raglab.embeddings import HashingEmbedder
    from raglab.reranking import CrossTermReranker

    chosen: dict[str, object] = {}

    class _FakeSentenceTransformer(HashingEmbedder):
        def __init__(self, model_name: str) -> None:
            super().__init__()
            chosen["model"] = model_name

    class _FakeCrossEncoder(CrossTermReranker):
        def __init__(self) -> None:
            super().__init__()
            chosen["reranker"] = True

    monkeypatch.setattr(cli, "SentenceTransformerEmbedder", _FakeSentenceTransformer)
    monkeypatch.setattr(cli, "CrossEncoderReranker", _FakeCrossEncoder)
    code = main(
        [
            "ask",
            "How long do refunds take?",
            "--data",
            str(examples_data),
            "--embedder",
            "sentence-transformers",
            "--embedding-model",
            "my/model",
            "--reranker",
            "cross-encoder",
            "--dense-weight",
            "0.5",
        ]
    )
    assert code == 0
    assert chosen == {"model": "my/model", "reranker": True}
    assert "refund" in capsys.readouterr().out.lower()

    assert main(["search", "refund", "--data", str(examples_data), "--dense-weight", "-1"]) == 1
    assert "weights must be finite and non negative" in capsys.readouterr().err
