"""Python 2 compound operators retain their syntax, spelling and source positions."""

import hashlib
import json
from dataclasses import replace
from unittest.mock import patch

import pytest

from semclore.bundle import BundleReader
from semclore.cli import main
from semclore.extraction import TreeSitterExtractor
from semclore.normalization import Normalization, normalize
from semclore.python_dialects import dialect_metadata, validate_source
from semclore.python_whitespace import canonical_layout


def test_python2_not_equal_is_valid_source():
    source = "def compare(left, right):\n    return left <> right\n"
    analysis = TreeSitterExtractor("python", python_dialect="python2").analyze(source)
    assert not analysis.diagnostics
    assert [method.name for method in analysis.methods] == ["compare"]


def test_canonical_python2_not_equal_remains_one_operator():
    assert canonical_layout("result = left <> right\n", "python2") == "result = left <> right"


@pytest.mark.parametrize("dialect", ["python2", "python3"])
@pytest.mark.parametrize("gap", [" ", "\t", "\\\n", " # comment\n"])
def test_separated_comparison_tokens_are_not_a_compound_operator(dialect, gap):
    source = f"result = (left <{gap}> right)\n"
    analysis = TreeSitterExtractor("python", python_dialect=dialect).analyze(source)
    assert analysis.diagnostics


def test_python3_still_rejects_python2_not_equal():
    analysis = TreeSitterExtractor("python", python_dialect="python3").analyze("left <> right\n")
    assert analysis.diagnostics


@pytest.mark.parametrize("strip_comments", [False, True])
def test_canonical_layout_preserves_operator_spelling_and_opaque_contents(strip_comments):
    literal = 'u"""café <>\r\n    < >  """'
    source = "def compare(a, b):\n    value = " + literal + " # <> stays opaque\n    return a<>b\n"
    options = Normalization(
        python_dialect="python2",
        layout=True,
        python_whitespace="canonical",
        strip_comments=strip_comments,
    )
    text = normalize(source, "python", options)
    assert literal in text
    assert "return a <> b" in text
    assert ("# <> stays opaque" in text) is not strip_comments
    assert normalize(text, "python", options) == text
    # Synonymous operators are still distinct source spellings in this measure.
    assert text != normalize(source.replace("a<>b", "a!=b"), "python", options)


@pytest.mark.parametrize("dialect", ["python2", "python3-then-python2"])
@pytest.mark.parametrize("newline", ["\n", "\r\n", "\r\r\n"])
@pytest.mark.parametrize("unit,scope", [("method", "full"), ("method", "body"), ("file", "full")])
def test_strict_extraction_future_context_and_original_spans(
    tmp_path, dialect, newline, unit, scope
):
    source = newline.join(
        [
            "# café",
            "from __future__ import print_function",
            "class C:",
            "    def compare(self, left, right):",
            "        print(left <> right)",
            '        return u"<>"',
            "",
        ]
    )
    path = tmp_path / "input.py"
    path.write_bytes(source.encode())
    output = tmp_path / "report"
    assert (
        main(
            [
                "extract",
                str(path),
                "--" + unit,
                "--scope",
                scope,
                "--python-dialect",
                dialect,
                "--parse-errors",
                "strict",
                "--min-lines",
                "1",
                "--profile",
                "comments",
                "--layout",
                "--python-whitespace",
                "canonical",
                "--format",
                "json",
                "--output",
                str(output),
            ]
        )
        == 0
    )
    report = json.loads((output / "results.json").read_text())
    assert report["run"]["status"] == "complete"
    assert report["statistics"]["source_outcomes"]["with_units"] == 1
    (record,) = report["units"]
    raw = source.encode()
    start, end = record["start_byte"], record["end_byte"]
    assert raw[start:end] == record["source"].encode()
    assert record["original_bytes_hash"] == hashlib.sha256(raw).hexdigest()
    assert record["source_hash"] == hashlib.sha256(raw[start:end]).hexdigest()
    assert record["start_line"] == raw[:start].count(b"\n") + 1
    assert record["end_line"] == raw[:end].count(b"\n") + (not raw[:end].endswith(b"\n"))
    assert "left <> right" in record["comparison_text"]
    assert 'u"<>"' in record["comparison_text"]
    if dialect == "python3-then-python2":
        assert record["python_dialect"] == "python2"
        (selection,) = [
            d for d in report["diagnostics"] if d["node_type"] == "python_dialect_selection"
        ]
        assert [a["status"] for a in selection["python_dialect_selection"]["attempts"]] == [
            "rejected",
            "accepted",
        ]


def test_recovery_validates_the_compound_operator_with_future_context():
    source = (
        "from __future__ import print_function\n"
        "def compare(left, right):\n    print(left <> right)\n"
        "broken = (\n"
    )
    analysis = TreeSitterExtractor("python", python_dialect="python2").analyze(source)
    assert [m.name for m in analysis.methods] == ["compare"]
    assert any(d["node_type"] == "python_dialect" for d in analysis.diagnostics)
    (method,) = analysis.methods
    assert source.encode()[method.start : method.end].endswith(b"print(left <> right)")


def test_private_grammar_does_not_change_parso_global_tokenisation():
    import parso

    source = "left <> right\n"
    grammar = parso.load_grammar(version="2.7")
    before = list(grammar._tokenize(source))
    validate_source(source, "python2")
    assert list(grammar._tokenize(source)) == before
    assert "<>" not in [t.string for t in before]


@pytest.mark.parametrize("canonical", [False, True])
def test_adapter_change_invalidates_python2_and_policy_fingerprints_only(canonical):
    selected = Normalization(
        layout=canonical, python_whitespace="canonical" if canonical else "source"
    )

    def old_metadata(dialect):
        result = dialect_metadata(dialect)
        if dialect == "python2":
            result["adapter_version"] = 7
        return result

    for dialect in (None, "python3", "python2", "python3-then-python2"):
        options = replace(selected, python_dialect=dialect)
        current = options.fingerprint
        with patch("semclore.python_dialects.dialect_metadata", side_effect=old_metadata):
            prior = options.fingerprint
        assert (prior != current) == (dialect in {"python2", "python3-then-python2"})
    assert dialect_metadata("python2")["adapter_version"] == 8


def test_parallel_bundle_and_json_detection_preserve_operator_and_pair_identity(tmp_path):
    source = tmp_path / "sources"
    source.mkdir()
    (source / "a.py").write_text("def compare(a,b):\n    return a<>b\n")
    (source / "b.py").write_text("def compare ( a , b ) :\n  return a <> b\n")
    reports = []
    for workers, fmt in ((1, "json"), (2, "bundle")):
        output = tmp_path / fmt
        assert (
            main(
                [
                    "detect",
                    str(source),
                    "--python-dialect",
                    "python2",
                    "--min-lines",
                    "1",
                    "--profile",
                    "comments",
                    "--layout",
                    "--python-whitespace",
                    "canonical",
                    "--primary",
                    "exact",
                    "--threshold",
                    "1",
                    "--secondary",
                    "nicad-lcs",
                    "--classify-clones",
                    "--extraction-workers",
                    str(workers),
                    "--workers",
                    str(workers),
                    "--groups",
                    "none",
                    "--no-include-source",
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
            reports.append({k: report[k] for k in ("units", "pairs", "diagnostics")})
        else:
            reader = BundleReader(output)
            reports.append({k: list(reader.records(k)) for k in ("units", "pairs", "diagnostics")})
    assert reports[0] == reports[1]
    (pair,) = reports[0]["pairs"]
    assert pair["primary_score"] == 1 and pair["secondary_scores"]["nicad-lcs"] == 0
