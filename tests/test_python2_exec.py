"""Python 2 exec expressions retain original source and lexical identity."""

import hashlib
import json
from types import SimpleNamespace

import pytest

from semclore.classification import CloneClassifier
from semclore.cli import main
from semclore.extraction import TreeSitterExtractor


@pytest.mark.parametrize("operand", ["'pass' * 2", "'x = %r' % value"])
def test_python2_compound_exec_operand_is_not_a_parse_error(operand):
    source = f"def f():\n    exec {operand}\n"
    analysis = TreeSitterExtractor("python", python_dialect="python2").analyze(source)
    assert not analysis.diagnostics
    assert [m.name for m in analysis.methods] == ["f"]
    method = analysis.methods[0]
    assert source.encode()[method.start : method.end] == source.rstrip().encode()


@pytest.mark.parametrize(
    "operand",
    [
        "source + tail",
        "source | tail",
        "factory(value)",
        "namespace.code",
        "source[1:]",
        "(source if flag else tail)",
        "source in globals(), locals()",
        "(source, globals(), locals())",
        "'pass' * 2",
    ],
)
def test_exec_operand_forms_and_namespace_tokens_remain_valid(operand):
    source = f"def f(source, tail, value, flag, namespace):\n    exec {operand}\n"
    parser = TreeSitterExtractor("python", python_dialect="python2")
    analysis = parser.analyze(source)
    assert not analysis.diagnostics
    unit = SimpleNamespace(id="unit", start_byte=0, end_byte=analysis.methods[0].end)
    classifier = CloneClassifier()
    classifier.prepare_file(source, "python", parser, analysis, [unit])
    _, raw, normalized = classifier.sequences["unit"]
    assert raw.count("TOKEN:exec") == normalized.count("TOKEN:exec") == 1
    assert "TOKEN:exe" not in raw and "TOKEN:not" not in raw
    assert "LITERAL:exec_keyword" not in normalized


def test_exec_keyword_identity_and_whitespace_do_not_collapse_into_not():
    classifier = CloneClassifier()
    parser = TreeSitterExtractor("python", python_dialect="python2")
    for name, statement in (
        ("compact", "exec'pass'*2"),
        ("spaced", "exec 'pass' * 2"),
        ("negation", "not 'pass' * 2"),
    ):
        source = f"def f():\n    {statement}\n"
        analysis = parser.analyze(source)
        assert not analysis.diagnostics
        unit = SimpleNamespace(id=name, start_byte=0, end_byte=analysis.methods[0].end)
        classifier.prepare_file(source, "python", parser, analysis, [unit])
    assert classifier.classify("compact", "spaced")["clone_type"] == "T1"
    assert classifier.classify("compact", "negation")["clone_type"] not in {"T1", "T2"}


def test_exec_text_in_literals_comments_and_python3_identifiers_is_not_aliased():
    source = 'text = u"exec é" # exec\nexec text * 2\n'
    parser = TreeSitterExtractor("python", python_dialect="python2")
    analysis = parser.analyze(source)
    assert not analysis.diagnostics
    raw = source.encode()
    keywords = [s for s in analysis.lexical if s.kind == "exec_keyword"]
    assert len(keywords) == 1 and raw[keywords[0].start : keywords[0].end] == b"exec"
    assert keywords[0].start == raw.rindex(b"exec")
    modern = TreeSitterExtractor("python", python_dialect="python3").analyze("exec(code)\n")
    assert not modern.diagnostics
    assert not any(s.kind == "exec_keyword" for s in modern.lexical)
    assert TreeSitterExtractor("python").analyze("exec 'pass' * 2\n").diagnostics


@pytest.mark.parametrize("newline", ["\n", "\r\n", "\r", "\r\r\n"])
@pytest.mark.parametrize("unit,scope", [("method", "full"), ("method", "body"), ("file", "full")])
def test_exec_json_parallel_bundle_and_original_spans_agree(tmp_path, newline, unit, scope):
    from semclore.bundle import BundleReader

    source = (
        "# café\nclass C:\n    def f(self, value):\n"
        "        exec \"x = %r\" % value # gone\n        exec'pass'*2\n"
    ).replace("\n", newline)
    inputs = tmp_path / "inputs"
    inputs.mkdir()
    raw = source.encode()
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
                    "python2",
                    f"--{unit}",
                    "--scope",
                    scope,
                    "--min-lines",
                    "1",
                    "--profile",
                    "blind",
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
                    "--include-source",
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
        else:
            reader = BundleReader(output)
            report = {
                **reader.summary,
                **{k: list(reader.records(k)) for k in ("units", "pairs", "diagnostics")},
            }
        assert report["run"]["status"] == "complete" and len(report["units"]) == 2
        for record in report["units"]:
            original = raw[record["start_byte"] : record["end_byte"]]
            assert original == record["source"].encode()
            assert hashlib.sha256(original).hexdigest() == record["source_hash"]
            assert record["original_bytes_hash"] == hashlib.sha256(raw).hexdigest()
            assert record["parse_status"] == "clean"
            assert "exec STR % ID" in record["comparison_text"]
            assert "execSTR" in record["comparison_text"] or "exec STR" in record["comparison_text"]
            assert (
                "not" not in record["comparison_text"] and "gone" not in record["comparison_text"]
            )
        assert len(report["pairs"]) == 1
        assert report["pairs"][0]["clone_type"] == "T1"
        assert report["pairs"][0]["secondary_scores"]["line-lcs"] == 1
        records.append({k: report[k] for k in ("units", "pairs", "diagnostics")})
    assert records[0] == records[1]


def test_exec_recovery_keeps_source_errors_and_rejects_wrong_dialect():
    source = "def f():\n    exec 'pass' * 2\nbad = (\n"
    parser = TreeSitterExtractor("python", python_dialect="python2")
    analysis = parser.analyze(source)
    assert analysis.diagnostics and [m.name for m in analysis.methods] == ["f"]
    for text in ("exec\n", "exec value = 1\n"):
        assert parser.analyze(text).diagnostics
    modern = TreeSitterExtractor("python", python_dialect="python3").analyze(
        "def f():\n    exec 'pass' * 2\n"
    )
    assert modern.diagnostics and not modern.methods


@pytest.mark.parametrize(
    "statement",
    [
        "exec 'pass' * 2",
        "exec'pass'*2",
        "exec source in globals(), locals()",
    ],
)
def test_valid_exec_at_eof_retains_complete_keyword_and_operand_boundaries(statement):
    source = f"def f(source):\n    {statement}"
    parser = TreeSitterExtractor("python", python_dialect="python2")
    analysis = parser.analyze(source)
    assert not analysis.diagnostics
    method = analysis.methods[0]
    keyword = next(s for s in analysis.lexical if s.kind == "exec_keyword")
    assert keyword.end < method.end == len(source.encode())
    classifier = CloneClassifier()
    unit = SimpleNamespace(id="unit", start_byte=method.start, end_byte=method.end)
    classifier.prepare_file(source, "python", parser, analysis, [unit])
    assert "TOKEN:exec" in classifier.sequences["unit"][1]


@pytest.mark.parametrize("tail", ["exec", "exec\n"])
def test_incomplete_exec_keyword_never_becomes_a_method_boundary(tail):
    source = "def f():\n    " + tail
    analysis = TreeSitterExtractor("python", python_dialect="python2").analyze(source)
    assert analysis.diagnostics and not analysis.methods
