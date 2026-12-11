"""Explicit dialect recovery retains trustworthy methods and source failures."""

import hashlib
import json

import pytest

from semclore.cli import main
from semclore.extraction import TreeSitterExtractor


@pytest.mark.parametrize("dialect", ["python2", "python3"])
def test_dialect_error_outside_function_does_not_discard_valid_function(dialect):
    source = "def good():\n    return 1\n\nbroken = (\n"
    analysis = TreeSitterExtractor("python", python_dialect=dialect).analyze(source)
    assert [m.name for m in analysis.methods] == ["good"]
    assert any(d["node_type"] == "python_dialect" for d in analysis.diagnostics)
    method = analysis.methods[0]
    assert source.encode()[method.start : method.end] == b"def good():\n    return 1"


@pytest.mark.parametrize("dialect", ["python2", "python3"])
def test_methods_before_and_after_error_recover_with_original_ranges(dialect):
    source = "# café\ndef left():\n    return 1\nbroken = )\ndef right():\n    return 2\n"
    analysis = TreeSitterExtractor("python", python_dialect=dialect).analyze(source)
    assert [m.name for m in analysis.methods] == ["left", "right"]
    for method in analysis.methods:
        assert source.encode()[method.start : method.end].startswith(
            f"def {method.name}():".encode()
        )
    assert analysis.diagnostics


@pytest.mark.parametrize("dialect,wrong", [("python2", "x: int = 1"), ("python3", "print 1")])
def test_invalid_enclosing_class_is_excluded_including_valid_sibling_methods(dialect, wrong):
    source = (
        "class C:\n    def good(self):\n        return 1\n"
        f"    def bad(self):\n        {wrong}\n"
        "def sibling():\n    return 2\n"
    )
    analysis = TreeSitterExtractor("python", python_dialect=dialect).analyze(source)
    assert [m.name for m in analysis.methods] == ["sibling"]
    assert any(d["node_type"] == "python_dialect_region" for d in analysis.diagnostics)


def test_python2_recovery_masks_reserved_names_without_admitting_python3_syntax():
    source = (
        "def async(True):\n    await = True\n    return await\n"
        "def wrong(x: int):\n    return x\nbroken = (\n"
    )
    analysis = TreeSitterExtractor("python", python_dialect="python2").analyze(source)
    assert [m.name for m in analysis.methods] == ["async"]
    raw = source.encode()
    end = analysis.methods[0].end
    assert [(s.kind, raw[s.start : s.end]) for s in analysis.lexical if s.start < end] == [
        ("identifier", b"async"),
        ("identifier", b"True"),
        ("identifier", b"await"),
        ("identifier", b"True"),
        ("identifier", b"await"),
    ]


@pytest.mark.parametrize("dialect", ["python2", "python3"])
@pytest.mark.parametrize(
    "source",
    [
        "    def indented():\n        return 1\nbad = (\n",
        "from __future__ import print_function as\ndef good():\n    return 1\n",
        "from __future__ import print_function; @\ndef good():\n    return 1\n",
        'text = """\ndef ghost():\n    return 1\n',
    ],
)
def test_recovery_does_not_repair_indent_future_imports_or_unclosed_strings(dialect, source):
    analysis = TreeSitterExtractor("python", python_dialect=dialect).analyze(source)
    assert analysis.diagnostics and not analysis.methods
    if "__future__" in source:
        assert any(d["node_type"] == "python_dialect_context" for d in analysis.diagnostics)


def test_python2_recovery_backend_failure_retains_original_dialect_failure(monkeypatch):
    from semclore import python_dialects

    spans = python_dialects.python2_spans

    def unavailable(*args, **kwargs):
        if kwargs.get("recover"):
            raise SyntaxError("Recovery unavailable")
        return spans(*args, **kwargs)

    monkeypatch.setattr(python_dialects, "python2_spans", unavailable)
    analysis = TreeSitterExtractor("python", python_dialect="python2").analyze(
        "def good():\n    return 1\nbad = (\n"
    )
    assert not analysis.methods
    assert analysis.diagnostics[0]["node_type"] == "python_dialect"
    assert "Recovery unavailable" not in analysis.diagnostics[0]["reason"]


def test_dialect_recovery_changes_explicit_identities_only():
    from semclore.normalization import Normalization
    from semclore.python_dialects import dialect_metadata

    assert dialect_metadata("python2")["adapter_version"] == 8
    assert dialect_metadata("python3")["adapter_version"] == 3
    assert Normalization().version == 2


@pytest.mark.parametrize("future", ["print_function", "print_function as"])
def test_python2_recovery_does_not_drop_misplaced_future_context(future):
    source = f"bad = )\ndef good():\n    print 1\nfrom __future__ import {future}\nbad = (\n"
    analysis = TreeSitterExtractor("python", python_dialect="python2").analyze(source)
    assert analysis.diagnostics and not analysis.methods


@pytest.mark.parametrize("dialect", ["python2", "python3"])
def test_non_future_identifiers_in_errors_do_not_disable_method_recovery(dialect):
    source = "def left():\n    return 1\n__future__ = )\ndef right():\n    return 2\n"
    analysis = TreeSitterExtractor("python", python_dialect=dialect).analyze(source)
    assert [m.name for m in analysis.methods] == ["left", "right"]
    assert not any(d["node_type"] == "python_dialect_context" for d in analysis.diagnostics)


@pytest.mark.parametrize("dialect", ["python2", "python3"])
def test_future_prelude_preserves_imports_separated_by_comments_and_blank_lines(dialect):
    source = (
        "from __future__ import division\n# context\n\n"
        "from __future__ import print_function as printer\n"
        "def good():\n    print('value')\n    return print\nbad = (\n"
    )
    analysis = TreeSitterExtractor("python", python_dialect=dialect).analyze(source)
    assert [m.name for m in analysis.methods] == ["good"]
    assert not any(d["node_type"] == "python_dialect_context" for d in analysis.diagnostics)


def test_python2_classification_reuses_recovery_roles_for_reserved_names(tmp_path):
    inputs = tmp_path / "inputs"
    inputs.mkdir()
    source = "def async(True):\n    await = True\n    return await\nbad = (\n"
    for name in ("left.py", "right.py"):
        (inputs / name).write_text(source)
    output = tmp_path / "report"
    assert (
        main(
            [
                "detect",
                str(inputs),
                "--python-dialect",
                "python2",
                "--min-lines",
                "1",
                "--profile",
                "blind",
                "--primary",
                "exact",
                "--threshold",
                "1",
                "--classify-clones",
                "--format",
                "json",
                "--output",
                str(output),
            ]
        )
        == 3
    )
    report = json.loads((output / "results.json").read_text())
    assert [u["name"] for u in report["units"]] == ["async", "async"]
    assert report["pairs"][0]["clone_type"] == "T1"


@pytest.mark.parametrize("dialect", ["python2", "python3"])
@pytest.mark.parametrize("scope", ["full", "body"])
@pytest.mark.parametrize("newline", ["\n", "\r\n", "\r", "\r\r\n"])
def test_partial_json_and_parallel_bundle_preserve_context_spans_and_classification(
    tmp_path, dialect, scope, newline
):
    from semclore.bundle import BundleReader

    source = (
        "# café\nfrom __future__ import print_function as printer\nclass C:\n"
        '    @Wrap("é")\n    def good(self):\n        print("# literal é") # gone\n'
        "        return print\nbroken = (\n"
    ).replace("\n", newline)
    raw = source.encode()
    inputs = tmp_path / "inputs"
    inputs.mkdir()
    for name in ("left.py", "right.py"):
        (inputs / name).write_bytes(raw)
    records = []
    for fmt, workers in (("json", "1"), ("bundle", "2")):
        output = tmp_path / fmt
        assert (
            main(
                [
                    "detect",
                    str(inputs),
                    "--python-dialect",
                    dialect,
                    "--min-lines",
                    "1",
                    "--scope",
                    scope,
                    "--profile",
                    "blind",
                    "--preserve-calls",
                    "all",
                    "--primary",
                    "exact",
                    "--threshold",
                    "1",
                    "--secondary",
                    "line-lcs",
                    "--classify-clones",
                    "--groups",
                    "none",
                    "--extraction-workers",
                    workers,
                    "--format",
                    fmt,
                    "--include-source",
                    "--output",
                    str(output),
                ]
            )
            == 3
        )
        if fmt == "json":
            report = json.loads((output / "results.json").read_text())
        else:
            reader = BundleReader(output)
            report = {
                kind: list(reader.records(kind)) for kind in ("units", "pairs", "diagnostics")
            }
            report.update(reader.summary)
            assert reader.manifest["run"]["status"] == "partial"
        assert report["run"]["status"] == "partial"
        assert report["statistics"]["source_outcomes"]["parse_error"] == 2
        assert len(report["units"]) == 2
        for unit in report["units"]:
            assert unit["parse_status"] == "recovered-file"
            original = raw[unit["start_byte"] : unit["end_byte"]]
            assert unit["source_hash"] == hashlib.sha256(original).hexdigest()
            assert unit["start_line"] == raw[: unit["start_byte"]].count(b"\n") + 1
            assert "print(STR)" in unit["comparison_text"]
            assert "return ID" in unit["comparison_text"]
            assert "gone" not in unit["comparison_text"]
        assert len(report["pairs"]) == 1
        assert report["pairs"][0]["clone_type"] == "T1"
        assert report["pairs"][0]["secondary_scores"]["line-lcs"] == 1
        records.append({kind: report[kind] for kind in ("units", "pairs", "diagnostics")})
    assert records[0] == records[1]


@pytest.mark.parametrize("dialect", ["python2", "python3"])
def test_recovery_never_emits_file_units_and_strict_mode_still_aborts(tmp_path, dialect):
    path = tmp_path / "input.py"
    path.write_text("def good():\n    return 1\nbroken = (\n")
    output = tmp_path / "file"
    args = [
        "extract",
        str(path),
        "--python-dialect",
        dialect,
        "--min-lines",
        "1",
        "--format",
        "json",
    ]
    assert main([*args, "--file", "--output", str(output)]) == 3
    report = json.loads((output / "results.json").read_text())
    assert report["run"]["status"] == "partial" and not report["units"]
    strict = tmp_path / "strict"
    assert main([*args, "--parse-errors", "strict", "--output", str(strict)]) == 1
    assert not (strict / "results.json").exists()
