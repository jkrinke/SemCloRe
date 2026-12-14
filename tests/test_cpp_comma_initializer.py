"""Recover validated C++ loop initialisers while retaining original tokens."""

from types import SimpleNamespace

import pytest

from semclore.classification import CloneClassifier
from semclore.extraction import TreeSitterExtractor, _syntax_diagnostics
from semclore.normalization import Normalization, normalize
from semclore.rendering import render_syntax


def test_parenthesised_comma_assignment_initializer_is_accepted():
    source = "int f(){int i=1,j=0;for((i=i-1,j=0);i>=0;(i--,j++)){}return j;}\n"
    analysis = TreeSitterExtractor("cpp").analyze(source)
    assert not analysis.diagnostics
    (method,) = analysis.methods
    assert method.name == "f"
    assert source.encode()[method.start : method.end] == source.rstrip().encode()


@pytest.mark.parametrize(
    "operator", ["=", "+=", "-=", "*=", "/=", "%=", "<<=", ">>=", "&=", "^=", "|="]
)
@pytest.mark.parametrize("newline", ["\n", "\r\n", "\r\r\n"])
@pytest.mark.parametrize("nested", [False, True])
def test_original_tokens_roles_and_rendering_match_independent_c_grammar(operator, newline, nested):
    expression = f"(i{operator}call(1,2), /* café */ j=0)"
    if nested:
        expression = "(" + expression + ")"
    source = (
        "// café\nint f(void){int i=1,j=0;\nfor("
        + expression
        + ';i>=0;(i--,j++)){const char *s="a,b";}return j;}\n'
    ).replace("\n", newline)
    raw = source.encode()
    cpp, c = TreeSitterExtractor("cpp"), TreeSitterExtractor("c")
    actual, reference = cpp.analyze(source), c.analyze(source)
    assert not actual.diagnostics and not reference.diagnostics
    assert actual.methods == reference.methods
    assert actual.lexical == reference.lexical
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
    "expression",
    [
        "(i=1,j=0,k=2)",
        "(i=call(1,2),j=0)",
        "(a[i]=1,j=0)",
        "(s.x=1,j=0)",
        "(*p=1,j=0)",
        "((i)=1,j=0)",
        '(i=call("a,b",2),j=0)',
        "(i=flag?f():g(),j=h(1,2))",
    ],
)
def test_complete_expression_components_are_eligible(expression):
    source = "int f(){for(" + expression + ";i<2;i++){}return j;}"
    assert not TreeSitterExtractor("cpp").analyze(source).diagnostics


@pytest.mark.parametrize(
    "source",
    [
        "int f(){for((i=,j=0);;){}}",
        "int f(){for((i=1,,j=0);;){}}",
        "int f(){for((1=i,j=0);;){}}",
        "int f(){for((i=1,j=0);;){bad(}}",
        "int f(){for((i=1,j=0) i<2;i++){}}",
        "int f(){for((i=1,j=0);;){}} int bad( {",
    ],
)
def test_uncertain_or_unrelated_errors_keep_original_diagnostics(source):
    parser = TreeSitterExtractor("cpp")
    raw = source.encode()
    expected = _syntax_diagnostics(parser.parser.parse(raw).root_node, raw, "cpp")
    assert expected
    assert parser.analyze(source).diagnostics == expected


def test_include_repair_preserves_native_comma_expression():
    source = "#include <stdio.h> \t\nint f(){for((i=1,j=0);;){}}\n"
    parser = TreeSitterExtractor("cpp")
    assert not parser.analyze(source).diagnostics
    assert parser.metadata["adapter_version"] == "24"
    assert TreeSitterExtractor("c").metadata["adapter_version"] == "7"


def test_cpp_template_commas_and_raw_literal_contents_are_not_masked():
    source = (
        "template<class T,class U> int value(){return 1;}\n"
        'int f(){const char *s=R"tag((i=1,j=0))tag";'
        "for((i=value<int,int>(),j=0);i<2;i++){}return j;}\n"
    )
    analysis = TreeSitterExtractor("cpp").analyze(source)
    assert not analysis.diagnostics
    assert any(
        source.encode()[s.start : s.end] == b'R"tag((i=1,j=0))tag"'
        for s in analysis.lexical
        if s.kind == "STR"
    )
    text = render_syntax(source, "cpp", Normalization())
    assert "value < int , int > ( ) , j = 0" in text
