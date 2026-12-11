"""Parenthesised comma operands preserve surrounding operators and source roles."""

from types import SimpleNamespace

import pytest

from semclore.classification import CloneClassifier
from semclore.extraction import TreeSitterExtractor, _syntax_diagnostics
from semclore.normalization import Normalization, normalize
from semclore.rendering import render_syntax


@pytest.mark.parametrize(
    "source",
    [
        "int f(int a){return 1+(a=1,2);}",
        "int f(int a){return (a=1,2)+1;}",
        "int f(int*p){return *(p=p,p);}",
    ],
)
def test_parenthesised_assignment_comma_operand_is_accepted(source):
    analysis = TreeSitterExtractor("cpp").analyze(source)
    assert not analysis.diagnostics
    assert len(analysis.methods) == 1


def assert_original_roles_and_spans(source):
    """The C grammar parses these shared expressions without a parser-view repair."""
    raw = source.encode()
    cpp, c = TreeSitterExtractor("cpp").analyze(source), TreeSitterExtractor("c").analyze(source)
    assert not cpp.diagnostics and not c.diagnostics
    assert cpp.methods == c.methods and cpp.lexical == c.lexical
    for method in cpp.methods:
        assert raw[method.start : method.end].startswith(b"int")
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
    "operator",
    [
        "+",
        "-",
        "*",
        "/",
        "%",
        "<<",
        ">>",
        "&",
        "|",
        "^",
        "==",
        "!=",
        "<",
        ">",
        "<=",
        ">=",
        "&&",
        "||",
    ],
)
@pytest.mark.parametrize("side", ["left", "right"])
@pytest.mark.parametrize("newline", ["\n", "\r\n", "\r\r\n"])
def test_binary_operators_preserve_original_roles_and_spans(operator, side, newline):
    group = "(a=call(1,2), /* café */ b=0)"
    expression = f"{group}{operator}3" if side == "left" else f"3{operator}{group}"
    source = f'// café\nint f(int a,int b){{\nconst char*s="a,b";\nreturn {expression};\n}}'
    assert_original_roles_and_spans(source.replace("\n", newline))


@pytest.mark.parametrize("operator", ["*", "&"])
@pytest.mark.parametrize("nested", [False, True])
@pytest.mark.parametrize("newline", ["\n", "\r\n", "\r\r\n"])
def test_pointer_operators_preserve_original_roles_and_spans(operator, nested, newline):
    group = "(p=q, /* café */ p)"
    if nested:
        group = "(" + group + ")"
    result = "int" if operator == "*" else "int**"
    source = f"// café\n{result} f(int*p,int*q){{\nreturn {operator}{group};\n}}"
    assert_original_roles_and_spans(source.replace("\n", newline))


@pytest.mark.parametrize(
    "operator", ["=", "+=", "-=", "*=", "/=", "%=", "<<=", ">>=", "&=", "^=", "|="]
)
@pytest.mark.parametrize("side", ["left", "right"])
def test_assignment_operators_inside_binary_operands(operator, side):
    group = f"(a{operator}1,b=0)"
    expression = f"{group}+3" if side == "left" else f"3+{group}"
    assert_original_roles_and_spans(f"int f(int a,int b){{return {expression};}}")


@pytest.mark.parametrize(
    "source",
    [
        "int f(int a){return 1+(a=,2);}",
        "int f(int a){return 1+(a=1,,2);}",
        "int f(int a){return 1+(1=a,2);}",
        "int f(int a){return 1+(call()=1,2);}",
        "int f(int*p){return *(p=,p);}",
        "int f(int a){return 1+(a=1,2;}",
        "int f(int a){return 1+(a=1,2);}int bad( {",
        "int f(int a){return 1+(a=[](){return 1;}(),2);}",
        "int f(int a){return call((a=1,2));}",  # Direct call arguments are unsupported.
        "int f(int a){int b=(a=1,2);return b;}",
        "int f(int a){return -(a=1,2);}",  # Other unary contexts are separate.
        "int f(int a){return 1+(a=call((b=1,2)),2);}",
    ],
)
def test_invalid_opaque_and_unsupported_sources_keep_original_diagnostics(source):
    parser = TreeSitterExtractor("cpp")
    raw = source.encode()
    expected = _syntax_diagnostics(parser.parser.parse(raw).root_node, raw, "cpp")
    assert expected
    assert parser.analyze(source).diagnostics == expected


@pytest.mark.parametrize(
    "source,before,after",
    [
        (b"int f(int a){return x+(a=1,2);}", b"x+(", b"x-("),
        (b"int f(int a){return x+(a=1,2);}", b"x+(", b"1+("),
        (b"int f(int a){return x+(a=1,2);}", b"x+(a=1|2)", b"(a=1|2)+x"),
        (b"int f(int*p){return *(p=p,p);}", b"*(", b"&("),
        (b"int f(int*p){return *(p=p,p);}", b"*(", b"+("),
    ],
)
def test_clean_retry_with_changed_operator_sibling_or_field_falls_back(source, before, after):
    parser = TreeSitterExtractor("cpp")
    native, calls = parser.parser, []

    class ChangedParser:
        def parse(self, data):
            calls.append(data)
            if b"|2" in data or b"|p" in data:
                # Equal-width changes leave the group token signature intact.
                # The enclosing operator, sibling and field checks must reject them.
                assert before in data and len(before) == len(after)
                data = data.replace(before, after)
            return native.parse(data)

    parser.parser = ChangedParser()
    assert parser.parse(source).root_node.has_error
    assert calls[-1] == source and len(calls) == 4


def test_disjoint_operand_plans_use_one_validation_batch():
    parser = TreeSitterExtractor("cpp")
    native, calls = parser.parser, []

    class MeasuredParser:
        def parse(self, data):
            calls.append(data)
            return native.parse(data)

    parser.parser = MeasuredParser()
    source = b"int f(int a,int*p){return (a=1,2)+(a=3,4)+*(p=p,p);}"
    assert not parser.parse(source).root_node.has_error
    assert len(calls) == 3 and b"__SemCloReCommaValidation" in calls[1]


def test_nested_binary_owners_with_the_same_start_keep_their_full_identity():
    # Left-associative chains have an inner and outer binary owner starting at
    # the same token. The outer right operand must not be looked up on the inner.
    assert_original_roles_and_spans("int f(int a,int b,int c){return a&&b&&(c=1,2);}")


def test_upstream_clean_grammar_bypasses_operand_repair():
    parser = TreeSitterExtractor("cpp")
    native, calls = TreeSitterExtractor("c").parser, []

    class FixedParser:
        def parse(self, data):
            calls.append(data)
            return native.parse(data)

    parser.parser = FixedParser()
    source = b"int f(int a,int*p){return 1+(a=1,2)+*(p=p,p);}"
    assert not parser.parse(source).root_node.has_error
    assert calls == [source]


def test_template_delimiters_and_raw_literal_contents_are_preserved():
    source = (
        "template<class T,class U> int value(){return 1;}\n"
        'int f(int a){const char*s=R"tag((a=1,2))tag";'
        "return 1+(a=value<int,int>(),a=0);}"
    )
    analysis = TreeSitterExtractor("cpp").analyze(source)
    assert not analysis.diagnostics
    assert b'R"tag((a=1,2))tag"' in [
        source.encode()[s.start : s.end] for s in analysis.lexical if s.kind == "STR"
    ]
    assert "value < int , int > ( ) , a = 0" in render_syntax(source, "cpp", Normalization())


@pytest.mark.parametrize(
    "statement",
    ["a=1+(a=1,2);", "a=(a=1,2)+1;", "int*p=&a; a=*(p=p,p);"],
)
@pytest.mark.parametrize("rendering", ["source", "syntax"])
def test_strict_serial_json_and_spawn_bundle_preserve_operand_records(
    tmp_path, statement, rendering
):
    import hashlib
    import json

    from semclore.bundle import BundleReader
    from semclore.cli import main

    inputs = tmp_path / "inputs"
    inputs.mkdir()
    raw = ("// café\r\nint f(int a){" + statement + "return a;}\r\n").encode()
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
