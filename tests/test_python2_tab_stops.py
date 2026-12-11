"""Python 2 tab stops must survive the byte-aligned Tree-sitter syntax view."""

import hashlib
import json
from itertools import product
from types import SimpleNamespace

import pytest

from semclore.classification import CloneClassifier
from semclore.cli import main
from semclore.extraction import TreeSitterExtractor
from semclore.python_dialects import python2_indent_bytes


def test_equal_tab_stop_indents_do_not_create_a_parse_error():
    source = (
        "def f(flag):\n    if flag:\n    \tvalue = 1\n        value += 2\n"
        "    else:\n    \tvalue = 3\n    return value\n"
    )
    analysis = TreeSitterExtractor("python", python_dialect="python2").analyze(source)
    assert not analysis.diagnostics
    assert [method.name for method in analysis.methods] == ["f"]


def test_equivalent_tab_stop_indents_keep_the_same_block_structure():
    parser = TreeSitterExtractor("python", python_dialect="python2")
    classifier = CloneClassifier()
    for name, first in (("mixed", "    \t"), ("spaces", "        ")):
        source = f"def f(flag):\n    if flag:\n{first}value = 1\n        return value\n"
        analysis = parser.analyze(source)
        assert not analysis.diagnostics
        method = analysis.methods[0]
        unit = SimpleNamespace(id=name, start_byte=method.start, end_byte=method.end)
        classifier.prepare_file(source, "python", parser, analysis, [unit])
    assert classifier.classify("mixed", "spaces")["clone_type"] == "T1"


def test_short_whitespace_prefixes_preserve_bytes_and_logical_columns():
    def scanner_column(prefix):
        column = 0
        for char in prefix:
            column = column + 8 if char == 9 else 0 if char == 12 else column + 1
        return column

    for size in range(7):
        for characters in product((b" ", b"\t", b"\f"), repeat=size):
            prefix = b"".join(characters)
            original = prefix + b"pass\n"
            view = python2_indent_bytes(original, ())
            expected = len(prefix.split(b"\f")[-1].decode().expandtabs(8))
            assert len(view) == len(original)
            assert view[len(prefix) :] == b"pass\n"
            assert scanner_column(view[: len(prefix)]) == expected


def test_tab_stops_preserve_class_method_identity_and_constructor_flags():
    source = (
        "class C:\n    \tdef __init__(self):\n        \tself.value = 1\n"
        "        def f(self):\n                return self.value\n"
    )
    analysis = TreeSitterExtractor("python", python_dialect="python2").analyze(source)
    assert not analysis.diagnostics
    assert [(m.qualified_name, m.constructor, m.nested) for m in analysis.methods] == [
        ("C.__init__", True, False),
        ("C.f", False, False),
    ]


def test_reused_iterable_roles_protect_multiline_literal_bytes():
    source = 'def f():\n    if True:\n    \ttext = """one\n    \tinside\n    \t"""\n'
    parser = TreeSitterExtractor("python", python_dialect="python2")
    analysis = parser.analyze(source)
    raw = source.encode()
    tree = parser.parse(raw, lexical_spans=iter(analysis.lexical))
    literal = next(s for s in analysis.lexical if s.kind == "STR")
    assert tree.root_node.text[literal.start : literal.end] == raw[literal.start : literal.end]


@pytest.mark.parametrize("newline", ["\n", "\r\n", "\r", "\r\r\n"])
def test_literal_interiors_comments_and_continuations_stay_opaque(newline):
    source = (
        'def f(flag):\n    if flag:\n    \ttext = u"""é\n    \tinside\n    \t"""\n'
        "        value = 1\n"
        "        # comment with\ttab\n        return (\n    \ttext, value\n        )\n"
    ).replace("\n", newline)
    parser = TreeSitterExtractor("python", python_dialect="python2")
    analysis = parser.analyze(source)
    assert not analysis.diagnostics
    raw = source.encode()
    view = python2_indent_bytes(raw, analysis.lexical)
    for span in analysis.lexical:
        if span.kind in {"STR", "comment"}:
            assert view[span.start : span.end] == raw[span.start : span.end]
    assert len(view) == len(raw) and b"\f" in view
    assert b"\f" not in raw


@pytest.mark.parametrize("newline", ["\n", "\r\n", "\r", "\r\r\n"])
@pytest.mark.parametrize(
    "unit_kind,scope", [("method", "full"), ("method", "body"), ("file", "full")]
)
def test_tab_stops_in_json_and_parallel_bundle_preserve_source(tmp_path, newline, unit_kind, scope):
    from semclore.bundle import BundleReader

    source = (
        "# café\nclass C:\n    def f(self, flag):\n        if flag:\n"
        "            \tvalue = 1\n                value += 2\n        else:\n"
        "            \tvalue = 3\n        return value\n"
    ).replace("\n", newline)
    raw = source.encode()
    inputs = tmp_path / "inputs"
    inputs.mkdir()
    for name in ("left.py", "right.py"):
        (inputs / name).write_bytes(raw)
    reports = []
    for fmt, workers in (("json", "1"), ("bundle", "2")):
        output = tmp_path / fmt
        assert (
            main(
                [
                    "detect",
                    str(inputs),
                    "--python-dialect",
                    "python2",
                    f"--{unit_kind}",
                    "--scope",
                    scope,
                    "--profile",
                    "blind",
                    "--min-lines",
                    "1",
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
            == 0
        )
        if fmt == "json":
            report = json.loads((output / "results.json").read_text())
        else:
            reader = BundleReader(output)
            report = {
                **reader.summary,
                **{k: list(reader.records(k)) for k in ("units", "pairs", "diagnostics")},
            }
        assert report["run"]["status"] == "complete" and len(report["units"]) == 2
        for unit in report["units"]:
            original = raw[unit["start_byte"] : unit["end_byte"]]
            assert unit["source"].encode() == original
            assert hashlib.sha256(original).hexdigest() == unit["source_hash"]
            assert hashlib.sha256(raw).hexdigest() == unit["original_bytes_hash"]
            assert unit["parse_status"] == "clean" and "\f" not in unit["comparison_text"]
        assert len(report["pairs"]) == 1 and report["pairs"][0]["clone_type"] == "T1"
        assert report["pairs"][0]["secondary_scores"]["line-lcs"] == 1
        reports.append({k: report[k] for k in ("units", "pairs", "diagnostics")})
    assert reports[0] == reports[1]


@pytest.mark.parametrize("newline", ["\n", "\r\n", "\r"])
def test_escaped_literal_continuation_preserves_leading_literal_whitespace(newline):
    source = (
        "def f():\n    if True:\n    \tvalue = 'one\\\n    \ttwo'\n        return value\n"
    ).replace("\n", newline)
    parser = TreeSitterExtractor("python", python_dialect="python2")
    analysis = parser.analyze(source)
    assert not analysis.diagnostics
    raw = source.encode()
    view = python2_indent_bytes(raw, analysis.lexical)
    literal = next(s for s in analysis.lexical if s.kind == "STR")
    assert view[literal.start : literal.end] == raw[literal.start : literal.end]


def test_other_dialects_and_invalid_indentation_keep_their_failure_policies():
    source = (
        "def f(flag):\n    if flag:\n    \tvalue = 1\n        value += 2\n"
        "    else:\n    \tvalue = 3\n    return value\n"
    )
    for dialect in (None, "python3"):
        assert TreeSitterExtractor("python", python_dialect=dialect).analyze(source).diagnostics
    parser = TreeSitterExtractor("python", python_dialect="python2")
    invalid = parser.analyze("def f():\n    if True:\n    \tpass\n      return 1\n")
    assert invalid.diagnostics and not invalid.methods
    recovered = parser.analyze(source + "bad = (\n")
    assert recovered.diagnostics and [m.name for m in recovered.methods] == ["f"]
    # CRCRLF is two logical newlines; escaping only the first cannot continue a string.
    assert parser.analyze("value = 'one\\\r\r\n    \ttwo'\r\r\n").diagnostics
    assert not parser.analyze('text = """\n    \tdef ghost():\n        pass\n').methods
