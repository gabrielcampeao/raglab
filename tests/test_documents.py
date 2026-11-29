from pathlib import Path

import pytest

from raglab.documents import load_directory


def test_load_directory_reads_supported_files_recursively(tmp_path: Path) -> None:
    (tmp_path / "b.md").write_text("Beta", encoding="utf-8")
    (tmp_path / "nested").mkdir()
    (tmp_path / "nested" / "a.txt").write_text("Alpha", encoding="utf-8")
    (tmp_path / "image.png").write_bytes(b"\x89PNG")
    (tmp_path / "empty.md").write_text("   ", encoding="utf-8")

    documents = load_directory(tmp_path)

    assert [document.id for document in documents] == ["b.md", "nested/a.txt"]
    assert documents[1].text == "Alpha"
    assert documents[1].metadata == {"source": "nested/a.txt"}


def test_load_directory_accepts_custom_suffixes(tmp_path: Path) -> None:
    (tmp_path / "notes.rst").write_text("Restructured", encoding="utf-8")
    (tmp_path / "notes.md").write_text("Markdown", encoding="utf-8")

    documents = load_directory(tmp_path, suffixes=[".RST"])

    assert [document.id for document in documents] == ["notes.rst"]


def test_load_directory_raises_for_missing_directory(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_directory(tmp_path / "missing")


def test_load_directory_merges_optional_metadata_manifest(tmp_path: Path) -> None:
    import json

    (tmp_path / "runbooks").mkdir()
    (tmp_path / "runbooks" / "pg.md").write_text("Pool saturation fix.", encoding="utf-8")
    (tmp_path / "metadata.json").write_text(
        json.dumps({"runbooks/pg.md": {"kind": "runbook", "service": "postgres"}}),
        encoding="utf-8",
    )

    documents = load_directory(tmp_path)

    assert len(documents) == 1
    assert documents[0].metadata == {
        "source": "runbooks/pg.md",
        "kind": "runbook",
        "service": "postgres",
    }


def test_load_directory_skips_hidden_folders(tmp_path: Path) -> None:
    (tmp_path / "guide.md").write_text("Visible guide.", encoding="utf-8")
    hidden = tmp_path / ".cache"
    hidden.mkdir()
    (hidden / "notes.md").write_text("Should stay out.", encoding="utf-8")

    assert [doc.id for doc in load_directory(tmp_path)] == ["guide.md"]


def test_load_directory_names_file_with_invalid_encoding(tmp_path: Path) -> None:
    (tmp_path / "broken.txt").write_bytes(b"\xff\xfe\xfa bad bytes")

    with pytest.raises(ValueError, match=r"broken.txt"):
        load_directory(tmp_path)


def test_load_directory_keeps_dotfiles_in_visible_folders(tmp_path: Path) -> None:
    (tmp_path / ".onboarding.md").write_text("Onboarding notes.", encoding="utf-8")

    assert [doc.id for doc in load_directory(tmp_path)] == [".onboarding.md"]
