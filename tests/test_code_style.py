import ast
import io
import tokenize
from pathlib import Path

import pytest

SOURCE_FILES = sorted((Path(__file__).resolve().parents[1] / "src" / "raglab").rglob("*.py"))
DOCUMENTED_NODES = (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)


@pytest.mark.parametrize("path", SOURCE_FILES, ids=lambda path: path.name)
def test_source_files_have_no_comments_or_docstrings(path: Path) -> None:
    source = path.read_text(encoding="utf-8")
    comments = [
        token.start[0]
        for token in tokenize.generate_tokens(io.StringIO(source).readline)
        if token.type == tokenize.COMMENT
    ]
    docstrings = [
        getattr(node, "name", "module")
        for node in ast.walk(ast.parse(source))
        if isinstance(node, DOCUMENTED_NODES) and ast.get_docstring(node)
    ]

    assert comments == [], f"comments on lines {comments}"
    assert docstrings == [], f"docstrings in {docstrings}"
