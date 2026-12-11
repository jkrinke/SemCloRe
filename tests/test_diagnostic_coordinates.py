"""Regression for native point getter ownership beyond Python's small integer cache."""

import os
import subprocess
import sys
from pathlib import Path


def test_late_parse_error_survives_gc_and_json_serialization():
    """Keep a native failure isolated while testing real grammar diagnostic coordinates."""
    program = """
import gc, json
from semclore.extraction import TreeSitterExtractor
source = "// padding\\n" * 332 + (
    "class Broken { int bad( { return 0; } int good() { return 1; } }\\n"
)
data = source.encode()
for _ in range(20):
    result = TreeSitterExtractor("java").analyze(source)
    assert result.diagnostics
    gc.collect()
    for diagnostic in result.diagnostics:
        expected = data.count(b"\\n", 0, diagnostic["start_byte"]) + 1
        assert diagnostic["start_line"] == expected
        assert diagnostic["start_line"] >= 333
    json.dumps({"diagnostics": result.diagnostics})
    del result
    gc.collect()
"""
    environment = {**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parents[1] / "src")}
    result = subprocess.run(
        [sys.executable, "-X", "faulthandler", "-c", program],
        env=environment,
        capture_output=True,
        text=True,
        timeout=20,
    )
    assert result.returncode == 0, result.stderr
