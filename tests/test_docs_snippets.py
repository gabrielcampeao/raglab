import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
DOCS = [ROOT / "README.md", ROOT / "CONTRIBUTING.md", *sorted((ROOT / "docs").glob("*.md"))]
FENCE = re.compile(r"```python\n(.*?)```", re.DOTALL)


def _snippets() -> list[tuple[str, str]]:
    found = []
    for path in DOCS:
        for index, match in enumerate(FENCE.finditer(path.read_text(encoding="utf-8"))):
            found.append((f"{path.name}#{index}", match.group(1)))
    return found


@pytest.mark.parametrize(("name", "code"), _snippets(), ids=lambda item: str(item)[:40])
def test_python_snippets_in_docs_compile(name: str, code: str) -> None:
    compile(code, name, "exec")


SHELL_FENCE = re.compile(r"```bash\n(.*?)```", re.DOTALL)
COLLAPSED_CONTINUATION = re.compile(r"\S {2,}-{1,2}[A-Za-z]")


def test_shell_snippets_keep_their_line_continuations() -> None:
    broken = [
        f"{path.name}: {line.strip()[:60]}"
        for path in DOCS
        for block in SHELL_FENCE.findall(path.read_text(encoding="utf-8"))
        for line in block.splitlines()
        if COLLAPSED_CONTINUATION.search(line)
    ]
    assert broken == []
