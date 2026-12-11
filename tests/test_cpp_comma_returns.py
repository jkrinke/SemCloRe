"""Regression controls for parenthesised assignments in C++ return expressions."""

from types import SimpleNamespace

import pytest

from semclore.classification import CloneClassifier
from semclore.extraction import TreeSitterExtractor, _syntax_diagnostics
from semclore.normalization import Normalization, normalize
from semclore.rendering import render_syntax


def test_assignment_comma_return_preserves_original_method():
    source = "int f(int a){return (a=1,2);}\n"
    analysis = TreeSitterExtractor("cpp").analyze(source)
    assert not analysis.diagnostics
    (method,) = analysis.methods
    assert source.encode()[method.start : method.end] == source.rstrip().encode()


@pytest.mark.parametrize(
    "operator", ["=", "+=", "-=", "*=", "/=", "%=", "<<=", ">>=", "&=", "^=", "|="]
)
@pytest.mark.parametrize("newline", ["\n", "\r\n", "\r\r\n"])
@pytest.mark.parametrize("context", ["direct", "consequence", "alternative"])
def test_return_tokens_spans_and_representations_match_independent_c(operator, newline, context):
    expression = f"(a{operator}call(1,2), /* café */ b=2)"
    value = {
        "direct": f"({expression})",
        "consequence": f"flag ? {expression} : 0",
        "alternative": f"flag ? 0 : {expression}",
    }[context]
    source = ("// café\nint f(int a,int b,int flag){\nreturn " + value + ";}\n").replace(
        "\n", newline
    )
    raw = source.encode()
    cpp, c = TreeSitterExtractor("cpp"), TreeSitterExtractor("c")
    actual, reference = cpp.analyze(source), c.analyze(source)
    assert not actual.diagnostics and not reference.diagnostics
    assert actual.methods == reference.methods and actual.lexical == reference.lexical
    for method in actual.methods:
        assert method.start_line == raw[: method.start].count(b"\n") + 1
        assert method.end_line == raw[: method.end - 1].count(b"\n") + 1
    options = Normalization(strip_comments=True, identifiers="consistent", literals=True)
    assert normalize(source, "cpp", options, lexical_spans=actual.lexical) == normalize(
        source, "c", options, lexical_spans=reference.lexical
    )
    assert render_syntax(source, "cpp", options) == render_syntax(source, "c", options)
    sequences = []
    for language, parser, analysis in [("cpp", cpp, actual), ("c", c, reference)]:
        classifier = CloneClassifier()
        unit = SimpleNamespace(id="original", start_byte=0, end_byte=len(raw))
        classifier.prepare_file(source, language, parser, analysis, [unit])
        sequences.append(classifier.sequences["original"][1:])
    assert sequences[0] == sequences[1]


@pytest.mark.parametrize(
    "source",
    [
        "int f(){return (a=,2);}",
        "int f(){return (a=1,,2);}",
        "int f(){return (1=a,2);}",
        "int f(){return (call()=1,2);}",
        "int f(){return ((a+b)=1,2);}",
        "int f(){return (a=1,2);} int broken( {",
        "int f(){return (a=1,2)}",
        "int f(){return (a=[](){return 1;}(),2);}",
        "int f(){return (a=({int b=1;b;}),2);}",
        "int f(){return (a=call((b=1,2)),2);}",
        "int f(){int b=(a=1,2);return b;}",  # Variable initialisation is outside this scope.
    ],
)
def test_uncertain_components_and_unsupported_contexts_retain_original_errors(source):
    parser = TreeSitterExtractor("cpp")
    raw = source.encode()
    expected = _syntax_diagnostics(parser.parser.parse(raw).root_node, raw, "cpp")
    assert expected
    assert parser.analyze(source).diagnostics == expected


def test_loops_returns_and_both_conditional_branches_share_one_validation_batch():
    parser = TreeSitterExtractor("cpp")
    native, calls = parser.parser, []

    class MeasuredParser:
        def parse(self, data):
            calls.append(data)
            return native.parse(data)

    parser.parser = MeasuredParser()
    source = b"int f(int a){for((a=1,a=2);a<3;a++){}return a?(a=1,2):(a=3,4);}" * 32
    assert not parser.parse(source).root_node.has_error
    assert len(calls) == 3
    assert b"__SemCloReCommaValidation" in calls[1]


def test_clean_upstream_parser_does_not_run_fragment_validation():
    parser = TreeSitterExtractor("cpp")
    native, calls = TreeSitterExtractor("c").parser, []

    class FixedParser:
        def parse(self, data):
            calls.append(data)
            return native.parse(data)

    parser.parser = FixedParser()
    source = b"int f(int a){return (a=1,2);}"
    assert not parser.parse(source).root_node.has_error
    assert calls == [source]


def test_raw_literal_and_template_commas_are_not_replacement_separators():
    source = (
        "template<class T,class U> int call(){return 1;}\n"
        'int f(int a){const char *s=R"tag((a=1,2))tag";return (a=call<int,int>(),2);}'
    )
    analysis = TreeSitterExtractor("cpp").analyze(source)
    assert not analysis.diagnostics
    assert b'R"tag((a=1,2))tag"' in [
        source.encode()[s.start : s.end] for s in analysis.lexical if s.kind == "STR"
    ]
    assert "call < int , int > ( ) , 2" in render_syntax(source, "cpp", Normalization())


def test_clean_candidate_with_changed_owner_context_falls_back():
    parser = TreeSitterExtractor("cpp")
    native, calls = parser.parser, []

    class ChangedParser:
        def parse(self, data):
            calls.append(data)
            if b"|2" in data:
                # Equal-width replacement keeps expression offsets/roles clean;
                # a different surrounding statement must nevertheless be rejected.
                data = data.replace(b"return", b"throw ")
            return native.parse(data)

    parser.parser = ChangedParser()
    source = b"int f(int a){return (a=1,2);}"
    assert parser.parse(source).root_node.has_error
    assert calls[-1] == source and len(calls) == 4


def test_strict_json_and_bundle_keep_occurrences_scores_and_original_source(tmp_path):
    import hashlib
    import json

    from semclore.bundle import BundleReader
    from semclore.cli import main

    inputs = tmp_path / "inputs"
    inputs.mkdir()
    raw = "// café\r\nint f(int a){return (a=1,2);}\r\n".encode()
    for name in ("a.cpp", "b.cpp"):
        (inputs / name).write_bytes(raw)
    args = [
        "detect",
        str(inputs),
        "--min-lines",
        "1",
        "--primary",
        "exact",
        "--threshold",
        "1",
        "--secondary",
        "nicad-lcs",
        "--parse-errors",
        "strict",
        "--render",
        "syntax",
        "--include-source",
        "--groups",
        "none",
    ]
    for fmt in ("json", "bundle"):
        assert main([*args, "--format", fmt, "--output", str(tmp_path / fmt)]) == 0
    report = json.loads((tmp_path / "json/results.json").read_text())
    reader = BundleReader(tmp_path / "bundle")
    for kind in ("units", "pairs", "diagnostics"):
        assert list(reader.records(kind)) == report[kind]
    assert report["run"]["status"] == "complete" and not report["diagnostics"]
    assert len(report["units"]) == 2 and len({u["id"] for u in report["units"]}) == 2
    for unit in report["units"]:
        original = raw[unit["start_byte"] : unit["end_byte"]]
        assert unit["source"].encode() == original
        assert unit["source_hash"] == hashlib.sha256(original).hexdigest()
        assert unit["start_line"] == raw[: unit["start_byte"]].count(b"\n") + 1
    (pair,) = report["pairs"]
    assert pair["primary_score"] == 1 and pair["secondary_scores"]["nicad-lcs"] == 0
