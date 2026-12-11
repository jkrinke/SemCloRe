"""Parenthesised assignment/comma controls retain original C++ loop syntax."""

from types import SimpleNamespace

import pytest

from semclore.classification import CloneClassifier
from semclore.extraction import TreeSitterExtractor, _syntax_diagnostics
from semclore.normalization import Normalization, normalize
from semclore.rendering import render_syntax


@pytest.mark.parametrize("loop", ["do{}while(a=1,0);", "for(;a<3;(a=3,a++)){}"])
def test_assignment_comma_loop_control_is_accepted(loop):
    source = "int f(int a){" + loop + "return a;}"
    analysis = TreeSitterExtractor("cpp").analyze(source)
    assert not analysis.diagnostics
    assert len(analysis.methods) == 1


@pytest.mark.parametrize(
    "operator", ["=", "+=", "-=", "*=", "/=", "%=", "<<=", ">>=", "&=", "^=", "|="]
)
@pytest.mark.parametrize("newline", ["\n", "\r\n", "\r\r\n"])
@pytest.mark.parametrize("context", ["do", "update"])
@pytest.mark.parametrize("nested", [False, True])
def test_control_tokens_roles_and_original_spans_match_c(operator, newline, context, nested):
    expression = f"a{operator}call(1,2), /* café */ b=0"
    if nested:
        expression = "(" + expression + ")"
    loop = f"do{{}}while({expression});" if context == "do" else f"for(;a<3;({expression})){{}}"
    source = (
        "// café\nint f(int a,int b){\n" + loop + '\nconst char*s="a,b";return a;}\n'
    ).replace("\n", newline)
    raw = source.encode()
    cpp, c = TreeSitterExtractor("cpp").analyze(source), TreeSitterExtractor("c").analyze(source)
    assert not cpp.diagnostics and not c.diagnostics
    assert cpp.methods == c.methods and cpp.lexical == c.lexical
    for method in cpp.methods:
        assert raw[method.start : method.end].startswith(b"int f")
        assert method.start_line == raw[: method.start].count(b"\n") + 1
        assert method.end_line == raw[: method.end - 1].count(b"\n") + 1
    options = Normalization(strip_comments=True, identifiers="consistent", literals=True)
    assert normalize(source, "cpp", options, lexical_spans=cpp.lexical) == normalize(
        source, "c", options, lexical_spans=c.lexical
    )
    assert render_syntax(source, "cpp", options) == render_syntax(source, "c", options)
    sequences = []
    for language, analysis in [("cpp", cpp), ("c", c)]:
        classifier = CloneClassifier()
        unit = SimpleNamespace(id="original", start_byte=0, end_byte=len(raw))
        classifier.prepare_file(source, language, TreeSitterExtractor(language), analysis, [unit])
        sequences.append(classifier.sequences["original"][1:])
    assert sequences[0] == sequences[1]


@pytest.mark.parametrize(
    "source",
    [
        "int f(int a){do{}while(a=,0);return a;}",
        "int f(int a){do{}while(a=1,,0);return a;}",
        "int f(int a){do{}while(1=a,0);return a;}",
        "int f(int a){do{}while(call()=1,0);return a;}",
        "int f(int a){do{}while(a=1,0)return a;}",
        "int f(int a){for(;a<3;(a=,0)){}return a;}",
        "int f(int a){for(;a<3;(a=1,0){}return a;}",
        "int f(int a){do{}while(a=1,0);return a;}int bad( {",
        "int f(int a){do{}while(a=call((b=1,2)),0);return a;}",
        "int f(int a){do{}while(a=[](){return 1;}(),0);return a;}",
        # Recovery exposes multiple named children, rather than a complete
        # expression group. Keep this opaque template-call shape diagnostic.
        "template<class T,class U> int value(){return 1;}"
        "int f(int a){do{}while(a=value<int,int>(),0);return a;}",
        "#define REP(i,n) for(int i=0;i<n;++i)\nint f(int a){REP(i,3){}do{}while(a=1,0);return a;}",
    ],
)
def test_bad_components_mixed_errors_and_unsupported_operands_keep_diagnostics(source):
    parser = TreeSitterExtractor("cpp")
    raw = source.encode()
    expected = _syntax_diagnostics(parser.parser.parse(raw).root_node, raw, "cpp")
    assert expected
    assert parser.analyze(source).diagnostics == expected


def test_all_supported_contexts_share_a_single_validation_batch():
    parser = TreeSitterExtractor("cpp")
    native, calls = parser.parser, []

    class MeasuredParser:
        def parse(self, data):
            calls.append(data)
            return native.parse(data)

    parser.parser = MeasuredParser()
    source = b"int f(int a){for((a=1,a=2);a<3;(a=3,a++)){}do{}while(a=1,0);return(a=1,2);}"
    assert not parser.parse(source).root_node.has_error
    assert len(calls) == 3 and b"__SemCloReCommaValidation" in calls[1]


@pytest.mark.parametrize("replacement", [b"while    ", b"do; while"])
def test_clean_candidate_with_changed_loop_owner_or_body_falls_back(replacement):
    parser = TreeSitterExtractor("cpp")
    native, calls = parser.parser, []

    class ChangedParser:
        def parse(self, data):
            calls.append(data)
            if b"|0" in data:
                # Preserve condition positions but change the owner/body syntax;
                # clean parsing alone must not authorise this different context.
                data = data.replace(b"do{}while", replacement)
            return native.parse(data)

    parser.parser = ChangedParser()
    source = b"int f(int a){do{}while(a=1,0);return a;}"
    assert parser.parse(source).root_node.has_error
    assert calls[-1] == source and len(calls) == 4


def test_control_compatibility_bypasses_an_upstream_clean_parser():
    parser = TreeSitterExtractor("cpp")
    native, calls = TreeSitterExtractor("c").parser, []

    class FixedParser:
        def parse(self, data):
            calls.append(data)
            return native.parse(data)

    parser.parser = FixedParser()
    source = b"int f(int a){do{}while(a=1,0);for(;a<3;(a=3,a++)){}return a;}"
    assert not parser.parse(source).root_node.has_error
    assert calls == [source]


def test_template_and_raw_literal_commas_stay_original_in_loop_controls():
    source = (
        "template<class T,class U> int value(){return 1;}\n"
        'int f(int a){do{const char*s=R"tag((a=1,2))tag";}while(a=value<int,int>(),a=0);return a;}'
    )
    analysis = TreeSitterExtractor("cpp").analyze(source)
    assert not analysis.diagnostics
    assert b'R"tag((a=1,2))tag"' in [
        source.encode()[s.start : s.end] for s in analysis.lexical if s.kind == "STR"
    ]
    assert "value < int , int > ( ) , a = 0" in render_syntax(source, "cpp", Normalization())


@pytest.mark.parametrize("loop", ["do{}while(a=1,0);", "for(;a<3;(a=3,a++)){}"])
@pytest.mark.parametrize("rendering", ["source", "syntax"])
def test_strict_serial_json_and_spawn_bundle_preserve_occurrences_and_scores(
    tmp_path, loop, rendering
):
    import hashlib
    import json

    from semclore.bundle import BundleReader
    from semclore.cli import main

    inputs = tmp_path / "inputs"
    inputs.mkdir()
    raw = ("// café\r\nint f(int a){" + loop + "return a;}\r\n").encode()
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
        rendering,
        "--include-source",
        "--groups",
        "none",
        "--classify-clones",
    ]
    for fmt, workers in [("json", "1"), ("bundle", "2")]:
        assert (
            main(
                [
                    *args,
                    "--format",
                    fmt,
                    "--workers",
                    workers,
                    "--extraction-workers",
                    workers,
                    "--output",
                    str(tmp_path / fmt),
                ]
            )
            == 0
        )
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
    (pair,) = report["pairs"]
    assert pair["primary_score"] == 1 and pair["secondary_scores"]["nicad-lcs"] == 0
    assert pair["clone_type"] == "T1"
