"""Whole-file report coordinates use original LF bytes, across output modes."""

import hashlib
import json

import pytest

from semclore.bundle import BundleReader
from semclore.cli import main


@pytest.mark.parametrize("newline", ["\n", "\r\n", "\r", "\r\r\n"])
@pytest.mark.parametrize("trailing", [False, True])
@pytest.mark.parametrize("dialect", [None, "python2", "python3"])
def test_file_spans_preserve_lf_coordinates_and_record_identities(
    tmp_path, newline, trailing, dialect
):
    # Unicode separators inside a literal are not report line terminators either.
    source = 'a="café\u0085\u2028\u2029literal"' + newline + "b=1" + (newline if trailing else "")
    raw = source.encode()
    root = tmp_path / "input"
    root.mkdir()
    for name in ("a.py", "b.py"):
        (root / name).write_bytes(raw)
    reports = []
    for fmt in ("json", "bundle"):
        output = tmp_path / fmt
        args = [
            "detect",
            str(root),
            "--file",
            "--profile",
            "raw",
            "--primary",
            "exact",
            "--threshold",
            "1",
            "--no-include-source",
            "--groups",
            "none",
            "--format",
            fmt,
            "--output",
            str(output),
        ]
        if dialect is not None:
            args.extend(["--python-dialect", dialect])
        assert main(args) == 0
        if fmt == "json":
            report = json.loads((output / "results.json").read_text())
            units, pairs = report["units"], report["pairs"]
        else:
            reader = BundleReader(output)
            units, pairs = list(reader.records("units")), list(reader.records("pairs"))
            assert not list(reader.records("diagnostics"))
        assert len(units) == 2 and len(pairs) == 1
        assert pairs[0]["primary_score"] == 1
        for unit in units:
            assert (unit["start_byte"], unit["end_byte"]) == (0, len(raw))
            assert (unit["start_line"], unit["end_line"]) == (1, raw[:-1].count(b"\n") + 1)
            assert unit["end_point_line"] == raw.count(b"\n") + 1
            assert unit["end_column"] == len(raw) - raw.rfind(b"\n") - 1
            assert unit["physical_lines"] == len(source.splitlines())
            digest = hashlib.sha256(raw).hexdigest()
            assert (
                unit["source_hash"]
                == unit["original_bytes_hash"]
                == unit["comparison_hash"]
                == digest
            )
            identity = [unit["root"], unit["path"], "python", "file", 0, len(raw), digest]
            assert unit["id"] == hashlib.sha256(json.dumps(identity).encode()).hexdigest()
        reports.append((units, pairs))
    assert reports[0] == reports[1]


def test_parallel_file_extraction_preserves_serial_lf_spans(tmp_path):
    root = tmp_path / "input"
    root.mkdir()
    for name in ("a.py", "b.py"):
        (root / name).write_bytes(b"a=1\r\r\nb=2\r\r\n")
    reports = []
    for workers, fmt in ((1, "json"), (2, "bundle")):
        output = tmp_path / fmt
        assert (
            main(
                [
                    "detect",
                    str(root),
                    "--file",
                    "--profile",
                    "comments",
                    "--python-dialect",
                    "python2",
                    "--primary",
                    "exact",
                    "--threshold",
                    "1",
                    "--extraction-workers",
                    str(workers),
                    "--no-include-source",
                    "--groups",
                    "none",
                    "--format",
                    fmt,
                    "--output",
                    str(output),
                ]
            )
            == 0
        )
        if fmt == "json":
            report = json.loads((output / "results.json").read_text())
            reports.append((report["units"], report["pairs"]))
        else:
            reader = BundleReader(output)
            reports.append((list(reader.records("units")), list(reader.records("pairs"))))
    assert reports[0] == reports[1]
    assert all(unit["end_line"] == 2 for unit in reports[0][0])
