"""Exercise reported grammar gaps and their controls through the extraction CLI."""

import hashlib
import json

import pytest

from semclore.cli import main
from semclore.extraction import TreeSitterExtractor, _syntax_diagnostics


def extract(tmp_path, capsys, suffix, source, *options):
    path = tmp_path / ("sample." + suffix)
    path.write_bytes(source.encode())
    code = main(
        ["extract", str(path), "--min-lines", "1", "--include-source", "--output", "-", *options]
    )
    return code, json.loads(capsys.readouterr().out)


def check_unit(unit, source, method):
    raw = source.encode()
    start = raw.index(method.encode())
    assert (unit["start_byte"], unit["end_byte"]) == (start, start + len(method.encode()))
    assert unit["original_bytes_hash"] == hashlib.sha256(raw).hexdigest()
    assert unit["source"] == unit["comparison_text"] == method


@pytest.mark.parametrize(
    "prefix, separator, action, ending",
    [
        ("", "\n", "restore", ""),
        ("", "\n", "restore", "\n"),
        ("", "\r\n", "disable", " \t"),
        ("", "\r", "restore", " // comment"),
        ("\ufeff", "\n", "disable", " /* comment */"),
    ],
)
def test_final_csharp_pragma(tmp_path, capsys, prefix, separator, action, ending):
    method = "int M() => 1;"
    source = f"{prefix}class Café {{ {method} }}{separator}#pragma warning {action} CA1515{ending}"
    code, report = extract(tmp_path, capsys, "cs", source)
    assert code == 0 and not report["diagnostics"]
    (unit,) = report["units"]
    check_unit(unit, source, method)
    code, files = extract(tmp_path, capsys, "cs", source, "--file", "--strip-comments")
    assert code == 0 and not files["diagnostics"]
    assert files["units"][0]["end_byte"] == len(source.encode())
    file_unit = files["units"][0]
    assert file_unit["source"] == source
    raw = source.encode()
    assert file_unit["end_point_line"] == raw.count(b"\n") + 1
    assert file_unit["end_column"] == len(raw.rsplit(b"\n", 1)[-1])


def test_pragma_only_with_utf8_bom(tmp_path, capsys):
    code, report = extract(tmp_path, capsys, "cs", "\ufeff#pragma warning restore CA1515")
    assert code == 0 and not report["units"]
    assert [d["outcome"] for d in report["diagnostics"]] == ["no_methods"]


@pytest.mark.parametrize(
    "source",
    [
        "class C { int M( => 1; }\n#pragma warning restore CA1515",
        "class C {}\n#pragma warning restore CA1515,",
        "class C {} #pragma warning restore CA1515",
        "class C {} /* comment */ #pragma warning restore CA1515",
    ],
)
def test_final_pragma_retains_errors(tmp_path, capsys, source):
    code, report = extract(tmp_path, capsys, "cs", source)
    raw = source.encode()
    native = TreeSitterExtractor("c_sharp").parser.parse(raw)
    expected = _syntax_diagnostics(native.root_node, raw, "c_sharp")
    assert code == 3 and expected
    for actual, original in zip(report["diagnostics"], expected, strict=True):
        assert original.items() <= actual.items()


@pytest.mark.parametrize(
    "suffix,statement",
    [
        ("ts", 'type Entries = import("./model").Entry[];'),
        ("ts", 'const result = load<typeof import("./model")>();'),
        ("tsx", "const title = <span>Read & Write</span>;"),
        ("ts", 'export type * from "./types";'),
    ],
)
def test_reported_typescript_syntax(tmp_path, capsys, suffix, statement):
    # Exports belong at module scope. Put the other constructs inside the
    # function to verify that recovery cannot silently discard part of a unit.
    if statement.startswith("export"):
        method = "function read() { return 1; }"
        source = f"// café\n{statement}\n{method}\n"
    else:
        method = f"function read() {{ {statement} }}"
        source = f"// café\n{method}\n"
    code, report = extract(tmp_path, capsys, suffix, source)
    assert code == 0 and not report["diagnostics"]
    (unit,) = report["units"]
    check_unit(unit, source, method)
    code, report = extract(tmp_path, capsys, suffix, source, "--file", "--strip-comments")
    assert code == 0 and not report["diagnostics"]
    assert statement in report["units"][0]["comparison_text"]


@pytest.mark.parametrize(
    "suffix,method",
    [
        ("ts", 'async function read() { return import("./model"); }'),
        ("tsx", "function read() { return <span>Read &amp; Write {a & b}</span>; }"),
    ],
)
def test_typescript_control_units(tmp_path, capsys, suffix, method):
    source = f'export * from "./types";\n{method}\n'
    code, report = extract(tmp_path, capsys, suffix, source)
    assert code == 0 and not report["diagnostics"]
    (unit,) = report["units"]
    check_unit(unit, source, method)


def test_malformed_export_still_partial(tmp_path, capsys):
    code, report = extract(tmp_path, capsys, "ts", "export type * from ;\n")
    assert code == 3 and report["diagnostics"]
