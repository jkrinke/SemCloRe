"""A primitive declaration can be the sole body of a C++ for loop."""

from types import SimpleNamespace

import pytest

from semclore.classification import CloneClassifier
from semclore.extraction import TreeSitterExtractor, _syntax_diagnostics
from semclore.normalization import Normalization
from semclore.rendering import render_syntax


def test_declaration_as_unbraced_for_body_preserves_method():
    source = "void f(int x){for(;x;) int local=0;}"
    analysis = TreeSitterExtractor("cpp").analyze(source)
    assert not analysis.diagnostics
    (method,) = analysis.methods
    assert (method.start, method.end) == (0, len(source.encode()))


@pytest.mark.parametrize("newline", ["\n", "\r\n", "\r\r\n"])
def test_original_header_body_and_tokens_survive_projection(newline):
    source = ('// café\nvoid f(int x){\nfor(int i=0;i<x;++i) int a=call("é");\n}').replace(
        "\n", newline
    )
    raw = source.encode()
    parser = TreeSitterExtractor("cpp")
    analysis = parser.analyze(source)
    assert not analysis.diagnostics
    (method,) = analysis.methods
    assert (method.start, method.end) == (raw.index(b"void"), len(raw))
    assert (method.start_line, method.end_line) == (2, 4)
    root = parser.parse(raw).root_node
    function = root.named_children[-1]
    (loop,) = function.child_by_field_name("body").named_children

    for field, text in [
        ("initializer", b"int i=0;"),
        ("condition", b"i<x"),
        ("update", b"++i"),
        ("body", 'int a=call("é");'.encode()),
    ]:
        node = loop.child_by_field_name(field)
        assert node.start_byte == raw.index(text)
        assert raw[node.start_byte : node.end_byte] == text
        assert node.parent.type == "for_statement"
    assert loop.child_by_field_name("body").type == "declaration"
    assert (b"call", "call_identifier") in {
        (raw[span.start : span.end], span.kind) for span in analysis.lexical
    }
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
    assert tokens.count("TOKEN:;") == 3
    rendered = render_syntax(source, "cpp", Normalization(strip_comments=True))
    assert "for ( int i = 0 ; i < x ; ++ i )" in rendered.splitlines()
    assert "int a = call" in rendered


def test_loop_body_and_if_consequence_share_one_validation_batch():
    parser = TreeSitterExtractor("cpp")
    native = parser.parser
    calls = []

    class TracedParser:
        def parse(self, data):
            calls.append(data)
            return native.parse(data)

    parser.parser = TracedParser()
    raw = b"void f(int x){if(x)for(;;)int a=0;else ++x; if(x) int b=1;}"
    assert not parser.parse(raw).root_node.has_error
    assert len(calls) == 3
    assert b"{int a=0;}" in calls[1] and b"{int b=1;}" in calls[1]
    (function,) = parser.parse(raw).root_node.named_children
    first, second = function.child_by_field_name("body").named_children
    assert first.child_by_field_name("consequence").type == "for_statement"
    assert first.child_by_field_name("alternative").text == b"else ++x;"
    assert second.child_by_field_name("consequence").type == "declaration"


@pytest.mark.parametrize(
    "body",
    [
        "for(;x;) int a=0,b=1;",
        "for(;x;) int *a=nullptr;",
        "for(;x;) int a=0",
        "for(;x; int a=0;",
        "for(;x;) int a=0; x = ;",
        "for(auto i:values) int a=0;",
        "do int a=0; while(x);",
    ],
)
def test_unsupported_for_shapes_and_unrelated_errors_keep_diagnostics(body):
    source = "void f(int x){" + body + "}"
    raw = source.encode()
    parser = TreeSitterExtractor("cpp")
    expected = _syntax_diagnostics(parser.parser.parse(raw).root_node, raw, "cpp")
    assert expected
    assert parser.analyze(source).diagnostics == expected


def test_retry_with_changed_loop_header_keeps_original_diagnostic():
    raw = b"void f(int x){for(;x;) int a=0;}"
    parser = TreeSitterExtractor("cpp")
    native = parser.parser
    expected = _syntax_diagnostics(native.parse(raw).root_node, raw, "cpp")
    calls = []

    class ChangedHeader:
        def parse(self, data):
            calls.append(data)
            if b"for(;x;) {int" in data:
                data = data.replace(b"for(;x;)", b"for(;1;)")
            return native.parse(data)

    parser.parser = ChangedHeader()
    assert parser.analyze(raw.decode()).diagnostics == expected
    assert len(calls) == 4 and calls[-1] == raw
