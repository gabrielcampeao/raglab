import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
FILES = [*(ROOT / "src").rglob("*.py"), ROOT / "README.md", *(ROOT / "docs").rglob("*.md")]
PYPI_INSTALL = re.compile(r"pip install ['\"]?raglab\b")


@pytest.mark.parametrize("path", FILES, ids=lambda path: path.relative_to(ROOT).as_posix())
def test_nothing_tells_the_reader_to_install_raglab_from_pypi(path: Path) -> None:
    assert PYPI_INSTALL.findall(path.read_text(encoding="utf-8")) == []
