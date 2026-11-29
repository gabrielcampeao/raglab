import json
import shutil
import subprocess
import threading
from pathlib import Path

import pytest

from raglab import Document, RAGPipeline
from raglab.server import _INSPECTOR_SCRIPT, create_server

HARNESS = Path(__file__).parent / "js" / "inspector_harness.mjs"


@pytest.mark.skipif(shutil.which("node") is None, reason="Node.js is needed to run the inspector")
def test_inspector_script_streams_renders_and_reports_errors(tmp_path: Path) -> None:
    pipeline = RAGPipeline()
    pipeline.ingest(
        [
            Document(
                id="refunds.md",
                text="You can request a full refund within 30 days. <script>alert(1)</script>",
                metadata={"source": "refunds.md", "kind": "policy"},
            )
        ]
    )
    server = create_server(pipeline, host="127.0.0.1", port=0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    script = tmp_path / "inspector.js"
    script.write_text(_INSPECTOR_SCRIPT, encoding="utf-8")
    try:
        completed = subprocess.run(
            [
                shutil.which("node") or "node",
                str(HARNESS),
                str(script),
                f"http://127.0.0.1:{server.server_address[1]}",
            ],
            capture_output=True,
            text=True,
            timeout=60,
            check=True,
        )
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)

    result = json.loads(completed.stdout)
    assert result["deltas"]
    assert "refund" in "".join(result["deltas"]).lower()
    assert 'class="badge' in result["html"]
    assert "[1] refunds.md" in result["html"]
    assert "<script>" not in result["html"]
    assert "&lt;script&gt;" in result["html"]
    assert result["error"] == "The question must not be empty"
    assert result["filteredHtml"] or result["filteredText"]
