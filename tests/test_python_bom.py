"""UTF-8 signatures belong to file input, not the Python source token stream."""

import hashlib
import json

import pytest

from semclore.bundle import BundleReader
from semclore.cli import main
from semclore.extraction import TreeSitterExtractor
from semclore.normalization import Normalization, normalize
from semclore.python_dialects import syntax_rejection, validate_source


@pytest.mark.parametrize("newline", ["\n", "\r\n", "\r", "\r\r\n"])
@pytest.mark.parametrize("prefix", ["", "x = 1{nl}"])
def test_syntax_errors_keep_original_unicode_columns_and_byte_locations(newline, prefix):
    source = "\ufeff" + prefix.format(nl=newline) + "café = )" + newline
    with pytest.raises(SyntaxError) as caught:
        validate_source(source, "python3")
    error = caught.value
    assert error.offset == (8 if prefix else 9)
    diagnostic = syntax_rejection(source, "python3", error)
    assert diagnostic["start_byte"] == source.encode().index(b")")
    assert diagnostic["start_line"] == source[: source.index(")")].count("\n") + 1
    if not prefix:
        assert error.text.startswith("\ufeffcafé")


@pytest.mark.parametrize(
    "body", ["\ufeffx = 1\n", "x = \ufeff1\n", "# coding: latin1\nx = 1\n", "x = 09\n"]
)
def test_signature_does_not_repair_other_invalid_file_contents(body):
    source = "\ufeff" + body
    with pytest.raises(SyntaxError):
        compile(source.encode(), "<synthetic-file>", "exec", 0, True)
    with pytest.raises(SyntaxError):
        validate_source(source, "python3")
    assert TreeSitterExtractor("python", python_dialect="python3").analyze(source).diagnostics


def test_indentation_failure_preserves_subclass_and_sentinel_end_offset():
    with pytest.raises(IndentationError) as caught:
        validate_source("\ufeff    x = 1\n", "python3")
    assert caught.value.offset == 5
    assert caught.value.end_offset == -1


def test_recovery_with_signature_keeps_valid_future_context_and_original_ranges():
    source = "\ufefffrom __future__ import annotations\ndef good():\n    return 1\nbad = )\n"
    analysis = TreeSitterExtractor("python", python_dialect="python3").analyze(source)
    assert analysis.diagnostics
    (method,) = analysis.methods
    assert method.name == "good"
    assert source.encode()[method.start : method.end] == b"def good():\n    return 1"


def test_raw_comparison_keeps_signature_and_only_host_lexical_identity_changes():
    source = "\ufeffx = 1\n"
    assert normalize(source, "python", Normalization()) == source
    assert (
        Normalization().fingerprint
        == "592cfb5323d6dfd1ec2feb3a40449c4157dda491981c2d5d0da737fbdc238494"
    )


@pytest.mark.parametrize("identifiers", ["blind", "consistent"])
def test_signature_does_not_disrupt_ast_call_and_soft_keyword_roles(identifiers):
    options = Normalization(
        identifiers=identifiers, python_soft_keywords="syntax", preserve_calls="all"
    )
    source = "def f(match):\n    return Call(match)\n"
    expected = normalize(source, "python", options)
    assert normalize("\ufeff" + source, "python", options) == expected
    assert "Call" in expected and "match" not in expected


def test_serial_json_and_parallel_bundle_keep_bom_occurrences_and_pair_identity(tmp_path):
    sources = tmp_path / "sources"
    sources.mkdir()
    raw = b"def f():\n    return 1\n"
    (sources / "a.py").write_bytes(b"\xef\xbb\xbf" + raw)
    (sources / "b.py").write_bytes(raw)
    reports = []
    for workers, fmt in ((1, "json"), (2, "bundle")):
        output = tmp_path / fmt
        assert (
            main(
                [
                    "detect",
                    str(sources),
                    "--python-dialect",
                    "python3",
                    "--file",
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
    assert len(reports[0]["units"]) == 2
    assert len({u["id"] for u in reports[0]["units"]}) == 2
    assert len({u["source_hash"] for u in reports[0]["units"]}) == 2
    assert all("source" not in u for u in reports[0]["units"])
    (pair,) = reports[0]["pairs"]
    assert pair["primary_score"] == 1


def test_python3_accepts_native_file_bom_without_changing_original_method_spans():
    raw = b"\xef\xbb\xbfdef f():\n    return 1\n"
    compile(raw, "<synthetic-file>", "exec", 0, True)
    analysis = TreeSitterExtractor("python", python_dialect="python3").analyze(raw.decode())
    assert not analysis.diagnostics
    assert [m.name for m in analysis.methods] == ["f"]
    method = analysis.methods[0]
    assert method.start == 3
    assert raw[method.start : method.end] == b"def f():\n    return 1"


@pytest.mark.parametrize("dialect", [None, "python3"])
def test_normalized_comparison_ignores_only_initial_signature_and_retains_literal(dialect):
    source = 'def f(x):\n    return """\ufeffcafé\n  \n text""" + x\n'
    selected = Normalization(
        layout=True, strip_comments=True, python_whitespace="canonical", python_dialect=dialect
    )
    assert normalize("\ufeff" + source, "python", selected) == normalize(source, "python", selected)
    assert '"""\ufeffcafé\n  \n text"""' in normalize("\ufeff" + source, "python", selected)


@pytest.mark.parametrize("dialect", ["python3", "python3-then-python2"])
@pytest.mark.parametrize("unit,scope", [("method", "full"), ("method", "body"), ("file", "full")])
def test_bom_extraction_and_fallback_keep_source_hashes_and_original_coordinates(
    tmp_path, dialect, unit, scope
):
    raw = '\ufeffdef f():\r\r\n    return "café"\r\r\n'.encode()
    path = tmp_path / "source.py"
    path.write_bytes(raw)
    output = tmp_path / "report"
    assert (
        main(
            [
                "extract",
                str(path),
                "--python-dialect",
                dialect,
                "--" + unit,
                "--scope",
                scope,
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
    assert report["statistics"]["source_outcomes"]["parse_error"] == 0
    record = report["units"][0]
    a, b = record["start_byte"], record["end_byte"]
    assert record["original_bytes_hash"] == hashlib.sha256(raw).hexdigest()
    assert record["source_hash"] == hashlib.sha256(raw[a:b]).hexdigest()
    assert raw[a:b] == record["source"].encode()
    assert record["start_line"] == raw[:a].count(b"\n") + 1
    assert record["end_line"] == raw[:b].count(b"\n") + (not raw[:b].endswith(b"\n"))
    assert a == (0 if unit == "file" else 3)
    assert "\ufeff" not in record["comparison_text"]
    assert path.read_bytes() == raw
    if dialect == "python3-then-python2":
        selection = next(
            d["python_dialect_selection"]
            for d in report["diagnostics"]
            if d.get("node_type") == "python_dialect_selection"
        )
        assert selection["selected_dialect"] == "python3"
        assert [(a["dialect"], a["status"]) for a in selection["attempts"]] == [
            ("python3", "accepted")
        ]
