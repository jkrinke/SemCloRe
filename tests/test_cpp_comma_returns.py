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
        "int f(){return (a=1,2);} int broken( {",
        "int f(){return (a=1,2)}",
    ],
)
def test_uncertain_components_and_unsupported_contexts_retain_original_errors(source):
    parser = TreeSitterExtractor("cpp")
    raw = source.encode()
    expected = _syntax_diagnostics(parser.parser.parse(raw).root_node, raw, "cpp")
    assert expected
    assert parser.analyze(source).diagnostics == expected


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


@pytest.mark.parametrize(
    "source",
    [
        "int f(){for(((i+j)=1,k=0);;){}}",
        "int f(){for((f()=1,j=0);;){}}",
        "int f(){for((i=({int x=1;x;}),j=0);;){}}",
        "int f(){for((i=[](){return 1;}(),j=0);;){}}",
        "int f(){for((i=call((a=1,b=2)),j=0);;){}}",
        "int f(){int b=(a=1,2);return b;}",
        "int f(){return ((a+b)=1,2);}",
        "int f(){return (a=({int b=1;b;}),2);}",
        "int f(){return (a=[](){return 1;}(),2);}",
        "int f(){return (a=call((b=1,2)),2);}",
        "int f(){return (call()=1,2);}",
        "int f(int a){do{}while(a=[](){return 1;}(),0);return a;}",
        "int f(int a){do{}while(a=call((b=1,2)),0);return a;}",
        "int f(int a){do{}while(call()=1,0);return a;}",
        "int f(int a){int b=(a=1,2);return b;}",
        "int f(int a){return -(a=1,2);}",
        "int f(int a){return 1+(a=[](){return 1;}(),2);}",
        "int f(int a){return 1+(a=call((b=1,2)),2);}",
        "int f(int a){return 1+(call()=1,2);}",
        "int f(int a){return call((a=1,2));}",
        "int f(int a,int b){return (a=combine(b,b),b=(b=1,2),a);}",
        "int f(int a,int b){return (a=combine(b,b),b=[](){return 2;}(),a);}",
        "int f(int a,int b){return (combine()=combine(b,b),b=a,a);}",
        "int f(int x,int y){return x?:(x=f(x,y),y=f(x,y),x);}",
        "int f(int x,int y){return x?y:(x=f(x,y),y=(y=1,2),x);}",
        "int f(int x,int y){return x?y:(x=f(x,y),y=[](){return 1;}(),x);}",
        "int f(int x,int y){return x?y:(x=f<int>(x,y),y=f<int>(x,y),x);}",
        "template<class T,class U> int value(){return 1;}"
        "int f(int a){do{}while(a=value<int,int>(),0);return a;}",
        "void f(int a,int b){return Void((a=0,b=1));}",
        "void f(int a,int b){return int((a=0,b=1));}",
        "void f(int a,int b){return ns::void_((a=0,b=1));}",
        "void f(int a,int b){return step((a=0,b=1));}",
        "void f(int a,int b){return void((a=0,b=1),a);}",
        "void f(int a,int b){return void((a=[](){return 1;}(),b=1));}",
        "void f(int a,int b){return void((a=step((b=0,b=1)),b=1));}",
        "void f(int a,int b){return void((call()=0,b=1));}",
        "struct V{int friend value(V a){return (a=1,2);}};",
        "int f(int n){return new int*[n];}int g(int a){return (a=1,2);}",
    ],
)
def test_extended_comma_contexts_preserve_function_bytes(source):
    """Syntax coverage includes expressions whose types depend on declarations."""
    parser = TreeSitterExtractor("cpp")
    analysis = parser.analyze(source)
    assert not analysis.diagnostics
    # Multi-function inputs must retain both definitions. The class wrapper
    # around the friend definition is outside its method range.
    expected = source.removeprefix("struct V{").removesuffix("};")
    assert "".join(source[m.start : m.end] for m in analysis.methods) == expected


@pytest.mark.parametrize(
    "source",
    [
        b"int f(int a){do{}while(a=1,0);for(;a<3;(a=3,a++)){}return a;}",
        b"int f(){for((i=1,j=0);;){}}",
        b"int f(int a,int*p){return 1+(a=1,2)+*(p=p,p);}",
        b"int f(int a,int b){return (a=combine(b,b),b=a,observe(b),a);}",
        b"int f(int a){return (a=1,2);}",
        b"void f(int a,int b){return void((a=0,b=1));}",
    ],
)
def test_native_comma_expressions_parse_once_with_original_bytes(source):
    parser = TreeSitterExtractor("cpp")
    native, calls = parser.parser, []

    class RecordingParser:
        def parse(self, data):
            calls.append(data)
            return native.parse(data)

    parser.parser = RecordingParser()
    assert not parser.analyze(source.decode()).diagnostics
    assert calls == [source]


@pytest.mark.parametrize(
    "literal",
    [
        "1",
        "'c'",
        '"s"',
        'R"(abc)"',
        '"a" "b"',
        "true",
        "false",
        "nullptr",
        "this",
    ],
)
@pytest.mark.parametrize("wrapper", ["{}", "(( /* target */ {}))"])
def test_invalid_comma_target_excludes_only_affected_function(literal, wrapper):
    target = wrapper.format(literal)
    source = f"int bad(){{return ({target}=a,2);}}\nint ok(){{return 1;}}"
    analysis = TreeSitterExtractor("cpp").analyze(source)
    (error,) = analysis.diagnostics
    assert source[error["start_byte"] : error["end_byte"]] == literal
    (method,) = analysis.methods
    assert source[method.start : method.end] == "int ok(){return 1;}"


def test_comma_right_operand_is_distinct_from_assignment_value():
    """A hidden assignment rule can leak its right field into the comma node."""
    raw = b"int f(int x){return (x = g(x), x);}"
    root = TreeSitterExtractor("cpp").parser.parse(raw).root_node
    assert TreeSitterExtractor("cpp").metadata["grammar_version"] == "0.23.4+semclore.1"
    assert not root.has_error
    body = root.named_children[0].child_by_field_name("body")
    statement = body.named_children[0]
    comma = statement.named_children[0].named_children[0]
    assert comma.type == "comma_expression"
    assignment = comma.child_by_field_name("left")
    assert assignment.type == "assignment_expression"
    assert assignment.child_by_field_name("right").text == b"g(x)"
    assert comma.child_by_field_name("right").text == b"x"


def test_unrelated_error_preserves_complete_comma_return():
    valid = "int f(int x){return (x=1,2);}"
    source = valid + " int broken( {"
    analysis = TreeSitterExtractor("cpp").analyze(source)
    assert analysis.diagnostics
    assert all(error["start_byte"] >= len(valid) for error in analysis.diagnostics)
    (method,) = analysis.methods
    assert source[method.start : method.end] == valid
