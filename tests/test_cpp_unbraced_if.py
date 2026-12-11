"""A declaration can be the sole substatement of a C++ if."""

import pytest

from semclore.classification import CloneClassifier
from semclore.extraction import TreeSitterExtractor, _syntax_diagnostics
from semclore.normalization import Normalization
from semclore.rendering import render_syntax


def test_declaration_as_unbraced_if_consequence_preserves_method():
    source = "void f(int x){if(x) int local=0;}"
    analysis = TreeSitterExtractor("cpp").analyze(source)
    assert not analysis.diagnostics
    (method,) = analysis.methods
    assert (method.start, method.end) == (0, len(source.encode()))


@pytest.mark.parametrize("newline", ["\n", "\r\n", "\r\r\n"])
def test_original_tokens_roles_and_lines(newline):
    from types import SimpleNamespace

    source = ('// café\nvoid f(int x){\nif(x)int local=call("é{}");\nelse x++;\n}').replace(
        "\n", newline
    )
    raw = source.encode()
    parser = TreeSitterExtractor("cpp")
    analysis = parser.analyze(source)
    assert not analysis.diagnostics
    (method,) = analysis.methods
    assert (method.start, method.end) == (raw.index(b"void"), len(raw))
    assert (method.start_line, method.end_line) == (2, 5)
    roles = {(raw[s.start : s.end], s.kind) for s in analysis.lexical}
    assert (b"call", "call_identifier") in roles
    assert ('"é{}"'.encode(), "STR") in roles
    rendered = render_syntax(source, "cpp", Normalization(strip_comments=True))
    assert "int local = call" in rendered
    classifier = CloneClassifier()
    classifier.prepare_file(
        source,
        "cpp",
        parser,
        analysis,
        [SimpleNamespace(id="f", start_byte=method.start, end_byte=method.end)],
    )
    tokens = classifier.sequences["f"][1]
    assert tokens.count("TOKEN:{") == tokens.count("TOKEN:}") == 1
    assert tokens.count("TOKEN:else") == 1


@pytest.mark.parametrize(
    "body",
    [
        "if(x) int a=0;",
        "if(x) char a;",
        "if(x)int a=call();",
        "if(x) int a=0; else x++;",
        "if(x) if(x>1) int a=0; else x++;",
    ],
)
def test_primitive_declaration_controls(body):
    parser = TreeSitterExtractor("cpp")
    assert not parser.analyze("void f(int x){" + body + "}").diagnostics


def test_dangling_else_stays_on_the_nearest_if():
    raw = b"void f(int x){if(x) if(x>1) int a=0; else ++x;}"
    parser = TreeSitterExtractor("cpp")
    (function,) = parser.parse(raw).root_node.named_children
    (outer,) = function.child_by_field_name("body").named_children
    inner = outer.child_by_field_name("consequence")
    assert inner.type == "if_statement"
    assert outer.child_by_field_name("alternative") is None
    assert inner.child_by_field_name("alternative").text == b"else ++x;"
    declaration = inner.child_by_field_name("consequence")
    assert declaration.type == "declaration"
    assert declaration.text == b"int a=0;"
    assert declaration.parent.type == "if_statement"
    assert declaration.parent.start_byte == raw.index(b"if(x>1)")
    assert declaration.start_byte == raw.index(b"int a=0;")
    assert declaration.end_byte == raw.index(b"int a=0;") + len(b"int a=0;")
    alternative = inner.child_by_field_name("alternative")
    assert alternative.start_byte == raw.index(b"else")
    assert alternative.end_byte == raw.rindex(b";") + 1
    assert [n.type for n in inner.named_children] == [
        "condition_clause",
        "declaration",
        "else_clause",
    ]


@pytest.mark.parametrize(
    "body",
    [
        "while(x) int a=0;",
        "for(auto i : values) int a=0;",
        "if(x) int a=0,b=1;",
        "if(x) int *p=nullptr;",
        "if(x) int a=0",
        "if(x) int a=; else x++;",
        "if(x) int a=0; x = ;",
        "if(x) int a=0; else int b=1;",
    ],
)
def test_other_contexts_and_unrelated_errors_keep_diagnostics(body):
    source = "void f(int x){" + body + "}"
    raw = source.encode()
    parser = TreeSitterExtractor("cpp")
    expected = _syntax_diagnostics(parser.parser.parse(raw).root_node, raw, "cpp")
    assert expected
    assert parser.analyze(source).diagnostics == expected


@pytest.mark.parametrize("phase", ["batch", "retry"])
def test_modified_parser_view_falls_back_without_retaining_a_native_tree(phase):
    import weakref

    raw = b"void f(int x){if(x) int a=0; else x++;}"
    parser = TreeSitterExtractor("cpp")
    native = parser.parser
    expected = _syntax_diagnostics(native.parse(raw).root_node, raw, "cpp")
    refs = []

    class Tree:
        def __init__(self, tree):
            self.root_node = tree.root_node

    class AlteredParser:
        def parse(self, data):
            if refs:
                assert refs[-1]() is None
            if (phase == "batch" and b"semclore_validation" in data) or (
                phase == "retry" and b"if(x) {int" in data
            ):
                data = data.replace(b"a=0", b"a=1")
            tree = Tree(native.parse(data))
            refs.append(weakref.ref(tree))
            return tree

    parser.parser = AlteredParser()
    assert parser.analyze(raw.decode()).diagnostics == expected
    assert len(refs) == (3 if phase == "batch" else 4)


def test_clean_source_skips_probe_and_disjoint_branches_share_one_batch():
    parser = TreeSitterExtractor("cpp")
    native = parser.parser
    calls = []

    class TracedParser:
        def parse(self, data):
            calls.append(data)
            return native.parse(data)

    parser.parser = TracedParser()
    clean = b"void f(int x){if(x){int a=0;}}"
    assert not parser.parse(clean).root_node.has_error
    assert calls == [clean]
    calls.clear()
    raw = b"void f(int x){" + b"if(x)int a=0;" * 32 + b"}"
    assert not parser.parse(raw).root_node.has_error
    assert len(calls) == 3 and calls[1].count(b"{int a=0;}") == 32
