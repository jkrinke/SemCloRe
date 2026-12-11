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
        "int f(){for((f()=1,j=0);;){}}",
        "int f(){for(((i+j)=1,k=0);;){}}",
        "int f(){for((i=1,j=0);;){bad(}}",
        "int f(){for((i=1,j=0) i<2;i++){}}",
        "int f(){for((i=1,j=0);;){}} int bad( {",
        "int f(){for((i=[](){return 1;}(),j=0);;){}}",  # Requires statement context.
        "int f(){for((i=({int x=1;x;}),j=0);;){}}",  # GNU statement expression.
        "int f(){for((i=call((a=1,b=2)),j=0);;){}}",  # Nested unresolved comma bug.
    ],
)
def test_uncertain_or_unrelated_errors_keep_original_diagnostics(source):
    parser = TreeSitterExtractor("cpp")
    raw = source.encode()
    expected = _syntax_diagnostics(parser.parser.parse(raw).root_node, raw, "cpp")
    assert expected
    assert parser.analyze(source).diagnostics == expected


def test_many_loops_use_one_fragment_batch_and_one_full_retry():
    parser = TreeSitterExtractor("cpp")
    native, calls = parser.parser, []

    class MeasuredParser:
        def parse(self, data):
            calls.append(data)
            return native.parse(data)

    parser.parser = MeasuredParser()
    source = b"int f(){int i=0,j=0;" + b"for((i=1,j=0);i<2;i++){}" * 128 + b"return j;}"
    assert not parser.parse(source).root_node.has_error
    assert len(calls) == 3
    assert len(calls[-1]) == len(source)
    assert b"__SemCloReCommaValidation" in calls[1]


@pytest.mark.parametrize(
    "source",
    [
        b"int f(){for((i=1,j=0);;){}}",
        b"int f(){do{}while(i=1,j=0);}",
        b"int f(){for(;;(i=1,j=0)){}}",
        b"int f(){return 1+(i=1,j=0);}",
        b"int f(){return *(i=1,j=0);}",
        b"void f(){return void((i=1,j=0));}",
    ],
)
def test_native_trees_are_released_between_validation_and_retries(source):
    import weakref

    parser = TreeSitterExtractor("cpp")
    native, previous = parser.parser, []

    class OwnedTree:
        def __init__(self, tree):
            self.root_node = tree.root_node

    class MeasuredParser:
        def parse(self, data):
            if previous:
                assert previous[-1]() is None
            tree = OwnedTree(native.parse(data))
            previous.append(weakref.ref(tree))
            return tree

    parser.parser = MeasuredParser()
    assert not parser.parse(source).root_node.has_error
    assert len(previous) == 3


def test_changed_lexical_roles_in_a_candidate_force_original_error_fallback():
    parser = TreeSitterExtractor("cpp")
    native, calls = parser.parser, []

    class ChangedParser:
        def parse(self, data):
            calls.append(data)
            if b"|j=0" in data:
                # A candidate interpreted as a call changes identifier roles;
                # a clean tree alone is insufficient evidence of equivalence.
                data = data.replace(b"j=0", b"j()")
            return native.parse(data)

    parser.parser = ChangedParser()
    original = b"int f(){for((i=1,j=0);;){}}"
    assert parser.parse(original).root_node.has_error
    assert calls[-1] == original and len(calls) == 4


def test_unexpected_fragment_wrapper_shape_falls_back_to_original_errors():
    parser = TreeSitterExtractor("cpp")
    native = parser.parser

    class ChangedParser:
        def parse(self, data):
            if b"__SemCloReCommaValidation" in data:
                return native.parse(b"void a(){} void b(){}")
            return native.parse(data)

    parser.parser = ChangedParser()
    assert parser.parse(b"int f(){for((i=1,j=0);;){}}").root_node.has_error


def test_clean_or_upstream_fixed_grammar_skips_fragment_probes():
    parser = TreeSitterExtractor("cpp")
    c_parser, calls = TreeSitterExtractor("c").parser, []

    class FixedParser:
        def parse(self, data):
            calls.append(data)
            # The C grammar already represents this C-compatible expression
            # correctly. Use its clean tree to model an upstream C++ fix.
            return c_parser.parse(data)

    parser.parser = FixedParser()
    source = b"int f(){for((i=1,j=0);;){}}"
    assert not parser.parse(source).root_node.has_error
    assert calls == [source]


def test_include_compatibility_and_comma_compatibility_compose():
    source = "#include <stdio.h> \t\nint f(){for((i=1,j=0);;){}}\n"
    parser = TreeSitterExtractor("cpp")
    assert not parser.analyze(source).diagnostics
    assert parser.metadata["adapter_version"] == "23"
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


@pytest.mark.parametrize(
    "source",
    [
        b"int f(){for((i=1,j=0);;){}}",
        b"int f(){do{}while(i=1,j=0);}",
        b"int f(){for(;;(i=1,j=0)){}}",
        b"int f(){return 1+(i=1,j=0);}",
        b"int f(){return *(i=1,j=0);}",
        b"void f(){return void((i=1,j=0));}",
    ],
)
def test_fallback_releases_nodes_as_well_as_the_tree_handle(source):
    """Native nodes retain their owning tree, even after deleting its handle."""
    import weakref

    parser = TreeSitterExtractor("cpp")
    native, previous = parser.parser, []

    class Node:
        def __init__(self, node, owner):
            self.node, self.owner = node, owner

        def __getattr__(self, name):
            value = getattr(self.node, name)
            if name in {"children", "named_children"}:
                return [Node(n, self.owner) for n in value]
            if name == "parent":
                return Node(value, self.owner) if value is not None else None
            return value

        def child_by_field_name(self, name):
            value = self.node.child_by_field_name(name)
            return Node(value, self.owner) if value is not None else None

    class Tree:
        def __init__(self, tree):
            self.tree = tree

        @property
        def root_node(self):
            return Node(self.tree.root_node, self)

    class MeasuredParser:
        def parse(self, data):
            if previous:
                assert previous[-1]() is None, "nodes still retain the previous native tree"
            if b"|j=0" in data:
                data = data.replace(b"j=0", b"j()")
            tree = Tree(native.parse(data))
            previous.append(weakref.ref(tree))
            return tree

    parser.parser = MeasuredParser()
    assert parser.parse(source).root_node.has_error
    assert len(previous) == 4
