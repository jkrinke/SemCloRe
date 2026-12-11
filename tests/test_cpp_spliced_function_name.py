"""A line-spliced C++ function name has original bounds and a logical spelling."""

import pytest

from semclore.extraction import TreeSitterExtractor


@pytest.mark.parametrize("newline", ["\n", "\r\n"])
def test_spliced_function_name_preserves_source_span(newline):
    source = "int ma\\" + newline + "in(){return 0;}"
    analysis = TreeSitterExtractor("cpp").analyze(source)
    assert not analysis.diagnostics
    (method,) = analysis.methods
    assert method.name == method.qualified_name == "main"
    assert (method.start, method.end) == (0, len(source.encode()))
    assert (method.start_line, method.end_line) == (1, 2)


@pytest.mark.parametrize("raw", [b"int i\\\nf(){return 0;}", b"int __\\\nasm__(){return 0;}"])
def test_split_reserved_keyword_is_not_accepted_as_a_name(raw):
    from semclore.extraction import _syntax_diagnostics

    parser = TreeSitterExtractor("cpp")
    expected = _syntax_diagnostics(parser.parser.parse(raw).root_node, raw, "cpp")
    assert expected
    assert parser.analyze(raw.decode()).diagnostics == expected


@pytest.mark.parametrize("newline", ["\n", "\r\n"])
def test_namespace_name_keeps_one_original_comparison_atom(newline):
    from types import SimpleNamespace

    from semclore.classification import CloneClassifier
    from semclore.normalization import Normalization, normalize
    from semclore.rendering import render_syntax

    physical = "he\\" + newline + "lp"
    source = "// café" + newline + "namespace ns{int " + physical + "(int n){return n;}}"
    raw = source.encode()
    parser = TreeSitterExtractor("cpp")
    result = parser.analyze(source)
    assert not result.diagnostics
    (method,) = result.methods
    assert (method.name, method.qualified_name) == ("help", "ns::help")
    assert raw[method.start : method.end] == ("int " + physical + "(int n){return n;}").encode()
    start = raw.index(physical.encode())
    end = start + len(physical.encode())
    assert (start, end, "identifier") in {(s.start, s.end, s.kind) for s in result.lexical}
    classifier = CloneClassifier()
    classifier.prepare_file(
        source,
        "cpp",
        parser,
        result,
        [SimpleNamespace(id="f", start_byte=method.start, end_byte=method.end)],
    )
    tokens = classifier.sequences["f"][1]
    assert "TOKEN:" + physical in tokens
    assert "TOKEN:he" not in tokens and "TOKEN:lp" not in tokens
    assert normalize(source, "cpp", Normalization(), lexical_spans=result.lexical) == source
    syntax = render_syntax(source, "cpp", Normalization())
    escaped = physical.replace("\\", "\\\\").replace("\r", "\\r").replace("\n", "\\n")
    assert escaped in syntax and " help " not in syntax


def test_original_boundary_splices_and_multiple_internal_splices():
    raw = b"int \\\r\nm\\\r\na\\\r\ni\\\r\nn\\\r\n(){return 0;}"
    parser = TreeSitterExtractor("cpp")
    result = parser.analyze(raw.decode())
    assert not result.diagnostics
    (method,) = result.methods
    assert method.name == "main" and method.end == len(raw) and method.end_line == 6
    name_start = raw.index(b"m\\")
    name_end = raw.index(b"n\\") + 1
    assert (name_start, name_end) in {
        (s.start, s.end) for s in result.lexical if s.kind == "identifier"
    }


@pytest.mark.parametrize(
    "source",
    [
        "int ma\\\n in(){return 0;}",
        "int ma\\\n/* separator */in(){return 0;}",
        "int bad ma\\\nin(){return 0;}",
        "int *ma\\\nin(){return nullptr;}",
        "int i\\\nnt(){return 0;}",
        "int ma\\\nin(){return +;}",
        "int ma\\\nin(){return 0;} int f(){return +;}",
        'const char *s=R"x(int ma\\\nin(){})x"; int f(){return +;}',
    ],
)
def test_unqualified_shapes_preserve_native_diagnostics(source):
    from semclore.extraction import _syntax_diagnostics

    raw = source.encode()
    p = TreeSitterExtractor("cpp")
    expected = _syntax_diagnostics(p.parser.parse(raw).root_node, raw, "cpp")
    assert expected
    assert p.analyze(source).diagnostics == expected


def test_disjoint_names_share_one_retry_and_clean_sources_bypass_it():
    p = TreeSitterExtractor("cpp")
    native = p.parser
    calls = []

    class Instrumented:
        def parse(self, data):
            calls.append(data)
            return native.parse(data)

    p.parser = Instrumented()
    clean = b"int \\\nf(){return 0;}"
    assert not p.parse(clean).root_node.has_error and calls == [clean]
    calls.clear()
    raw = b"int fo\\\no(){return 0;} int ba\\\r\nr(){return 1;}"
    result = p.analyze(raw.decode())
    assert not result.diagnostics
    assert [m.name for m in result.methods] == ["foo", "bar"]
    assert calls == [raw, b"int foo(){return 0;} int bar(){return 1;}"]


def test_poisoned_full_retry_releases_tree_and_restores_diagnostics():
    import weakref

    from semclore.extraction import _syntax_diagnostics

    p = TreeSitterExtractor("cpp")
    raw = b"int ma\\\nin(){return 0;}"
    native = p.parser
    expected = _syntax_diagnostics(native.parse(raw).root_node, raw, "cpp")
    refs = []

    class Owned:
        def __init__(self, tree):
            self.root_node = tree.root_node

    class Instrumented:
        def parse(self, data):
            assert not refs or refs[-1]() is None
            tree = Owned(native.parse(data.replace(b"main()", b"gain()")))
            refs.append(weakref.ref(tree))
            return tree

    p.parser = Instrumented()
    assert p.analyze(raw.decode()).diagnostics == expected
    assert len(refs) == 3
