"""Functional void conversions retain original comma operands and call boundaries."""

import pytest

from semclore.extraction import TreeSitterExtractor, _syntax_diagnostics
from semclore.normalization import Normalization, normalize
from semclore.rendering import render_syntax


def test_functional_void_conversion_accepts_a_parenthesised_comma_operand():
    source = "void f(int a,int b){return void((a=0,b=1));}"
    analysis = TreeSitterExtractor("cpp").analyze(source)
    assert not analysis.diagnostics
    (method,) = analysis.methods
    assert source.encode()[method.start : method.end] == source.encode()


@pytest.mark.parametrize("statement", ["return void({group});", "void({group});"])
@pytest.mark.parametrize("group", ["(a=0,b=1)", "((a=0,b=1))", "(a=step(1,2), /* café */ b=1,a)"])
@pytest.mark.parametrize("newline", ["\n", "\r\n", "\r\r\n"])
def test_original_conversion_spans_roles_and_delimiters(statement, group, newline):
    source = (
        '// café\nvoid f(int a,int b){\nconst char*s="a,b)";\n'
        + statement.format(group=group)
        + "\n}"
    ).replace("\n", newline)
    parser = TreeSitterExtractor("cpp")
    actual = parser.analyze(source)
    reference_parser = TreeSitterExtractor("c")
    native = reference_parser.parser

    class ConversionReference:
        def parse(self, data):
            # C has no functional void conversion; a same-width identifier call
            # provides an independent native comma tree. Consumers still receive
            # the original source and explicitly checked C++ keyword role.
            return native.parse(data.replace(b"void(", b"step("))

    reference_parser.parser = ConversionReference()
    reference = reference_parser.analyze(source)
    assert not actual.diagnostics and not reference.diagnostics
    assert actual.methods == reference.methods
    data = source.encode()
    # The independent C grammar reads `void(...)` as an identifier call rather
    # than a C++ primitive conversion. Only that known role differs; every
    # operand/literal/comment location must agree without using a repaired tree.
    assert actual.lexical == tuple(s for s in reference.lexical if data[s.start : s.end] != b"void")
    assert "void" not in [
        data[s.start : s.end].decode() for s in actual.lexical if s.kind.endswith("identifier")
    ]
    for method in actual.methods:
        assert method.start_line == data[: method.start].count(b"\n") + 1
        assert method.end_line == data[: method.end - 1].count(b"\n") + 1
    for identifiers in ["none", "consistent", "blind"]:
        options = Normalization(strip_comments=True, identifiers=identifiers, literals=True)
        # Source normalisation consumes detached original roles. Rendering the
        # independent grammar uses those same roles to avoid C's void-call role.
        expected = normalize(source, "c", options, lexical_spans=actual.lexical)
        assert normalize(source, "cpp", options, lexical_spans=actual.lexical) == expected
        assert render_syntax(source, "cpp", options, lexical_spans=actual.lexical) == render_syntax(
            source, "c", options, lexical_spans=actual.lexical, extractor=reference_parser
        )


@pytest.mark.parametrize(
    "source",
    [
        "void f(int a,int b){return void((a=,b=1));}",
        "void f(int a,int b){return void((a=0,,b=1));}",
        "void f(int a,int b){return void((1=a,b=1));}",
        "void f(int a,int b){return void((call()=0,b=1));}",
        "void f(int a,int b){return void((a=0,b=1);}",
        "void f(int a,int b){return void((a=0,b=1)));}",
        "void f(int a,int b){return void((a=0,b=1));}int broken( {",
        "void f(int a,int b){return step((a=0,b=1));}",
        "void f(int a,int b){return int((a=0,b=1));}",
        "void f(int a,int b){return Void((a=0,b=1));}",
        "void f(int a,int b){return ns::void_((a=0,b=1));}",
        "void f(int a,int b){return void((a=0,b=1),a);}",
        "void f(int a,int b){return void((a=[](){return 1;}(),b=1));}",
        "void f(int a,int b){return void((a=step((b=0,b=1)),b=1));}",
        'const char*s="void((a=0,b=1))";int broken( {',
        'const char*s=R"tag(void((a=0,b=1)))tag";int broken( {',
        "/* void((a=0,b=1)); */int broken( {",
        "#define EXPR void((a=0,b=1))\nint broken( {",
    ],
)
def test_unsupported_invalid_and_unrelated_sources_keep_original_diagnostics(source):
    parser = TreeSitterExtractor("cpp")
    raw = source.encode()
    expected = _syntax_diagnostics(parser.parser.parse(raw).root_node, raw, "cpp")
    assert expected
    assert parser.analyze(source).diagnostics == expected


@pytest.mark.parametrize(
    "before,after",
    [(b"void((", b"step(("), (b"void((", b"int (("), (b"b=1", b"b()"), (b"return ", b"throw  ")],
)
def test_clean_retry_cannot_change_conversion_or_operand_roles(before, after):
    parser = TreeSitterExtractor("cpp")
    native, calls = parser.parser, []
    raw = b"void f(int a,int b){return void((a=0,b=1));}"
    expected = _syntax_diagnostics(native.parse(raw).root_node, raw, "cpp")

    class ChangedParser:
        def parse(self, data):
            calls.append(data)
            if b"a=0|b=1" in data:
                assert before in data and len(before) == len(after)
                data = data.replace(before, after)
            return native.parse(data)

    parser.parser = ChangedParser()
    assert parser.analyze(raw.decode()).diagnostics == expected
    assert len(calls) == 4 and calls[-1] == raw


def test_many_disjoint_conversions_share_one_fragment_batch():
    parser = TreeSitterExtractor("cpp")
    native, calls = parser.parser, []

    class MeasuredParser:
        def parse(self, data):
            calls.append(data)
            return native.parse(data)

    parser.parser = MeasuredParser()
    raw = b"void f(int a,int b){void((a=0,b=1));}" * 128
    assert not parser.parse(raw).root_node.has_error
    assert len(calls) == 3 and b"__SemCloReCommaValidation" in calls[1]
    assert calls[2] == raw.replace(b"a=0,b=1", b"a=0|b=1")


def test_clean_native_parser_bypasses_void_recovery():
    parser = TreeSitterExtractor("cpp")
    native, calls = TreeSitterExtractor("c").parser, []

    class FixedParser:
        def parse(self, data):
            calls.append(data)
            return native.parse(data)

    parser.parser = FixedParser()
    raw = b"void f(int a,int b){return void((a=0,b=1));}"
    assert not parser.parse(raw).root_node.has_error
    assert calls == [raw]


@pytest.mark.parametrize("rendering", ["source", "syntax"])
def test_strict_json_html_and_spawn_bundle_keep_original_conversion_records(tmp_path, rendering):
    import hashlib
    import json

    from semclore.bundle import BundleReader
    from semclore.cli import main

    inputs = tmp_path / "inputs"
    inputs.mkdir()
    raw = (
        "// café\r\nvoid f(int a,int b){\r\nreturn void((a=0,/* comma,inside */b=1));\r\n}"
    ).encode()
    for name in ["a.cpp", "b.cpp"]:
        (inputs / name).write_bytes(raw)
    args = [
        "detect",
        str(inputs),
        "--force-language",
        "cpp",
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
    for fmt, workers in [("json", "1"), ("html", "1"), ("bundle", "2")]:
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
    bundle = BundleReader(tmp_path / "bundle")
    for kind in ["units", "pairs", "diagnostics"]:
        assert list(bundle.records(kind)) == report[kind]
    assert (tmp_path / "html/index.html").is_file()
    assert report["run"]["status"] == "complete" and not report["diagnostics"]
    assert report["run"]["extractors"]["cpp"]["adapter_version"] == "23"
    assert len(report["units"]) == 2 and len({u["id"] for u in report["units"]}) == 2
    for unit in report["units"]:
        original = raw[unit["start_byte"] : unit["end_byte"]]
        assert unit["source"].encode() == original
        assert unit["source_hash"] == hashlib.sha256(original).hexdigest()
        assert "void" in unit["comparison_text"] and "|" not in unit["comparison_text"]
    (pair,) = report["pairs"]
    assert pair["primary_score"] == 1 and pair["secondary_scores"]["nicad-lcs"] == 0
    assert pair["clone_type"] == "T1"
