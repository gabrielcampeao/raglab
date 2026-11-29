import ast
import inspect
import io
import textwrap
import tokenize
from pathlib import Path

import pytest

import raglab
import raglab.integrations

SOURCE_FILES = sorted((Path(__file__).resolve().parents[1] / "src" / "raglab").rglob("*.py"))
FUNCTION_NODES = (ast.FunctionDef, ast.AsyncFunctionDef)


def _private_docstrings(tree: ast.Module) -> list[str]:
    found: list[str] = []

    def visit(node: ast.AST, public_scope: bool) -> None:
        for child in ast.iter_child_nodes(node):
            if isinstance(child, (ast.ClassDef, *FUNCTION_NODES)):
                public = public_scope and not child.name.startswith("_")
                if not public and ast.get_docstring(child):
                    found.append(child.name)
                visit(child, public and isinstance(child, ast.ClassDef))

    visit(tree, True)
    return found


@pytest.mark.parametrize("path", SOURCE_FILES, ids=lambda path: path.name)
def test_source_files_have_no_comments_and_document_only_public_api(path: Path) -> None:
    source = path.read_text(encoding="utf-8")
    comments = [
        token.start[0]
        for token in tokenize.generate_tokens(io.StringIO(source).readline)
        if token.type == tokenize.COMMENT
    ]

    assert comments == [], f"comments on lines {comments}"
    assert _private_docstrings(ast.parse(source)) == []


def _public_objects() -> list[tuple[str, object]]:
    objects: list[tuple[str, object]] = []
    for module in (raglab, raglab.integrations):
        for name in module.__all__:
            value = getattr(module, name)
            is_own = getattr(value, "__module__", "").startswith("raglab")
            if is_own and (inspect.isclass(value) or inspect.isfunction(value)):
                objects.append((name, value))
    return objects


@pytest.mark.parametrize(("name", "value"), _public_objects(), ids=lambda item: str(item))
def test_public_api_is_documented(name: str, value: object) -> None:
    node = ast.parse(textwrap.dedent(inspect.getsource(value))).body[0]
    assert isinstance(node, (ast.ClassDef, *FUNCTION_NODES))
    assert ast.get_docstring(node), f"{name} has no docstring of its own"
