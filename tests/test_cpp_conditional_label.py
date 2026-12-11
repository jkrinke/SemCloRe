"""A label followed by a conditional directive can hide its enclosing method."""

from types import SimpleNamespace

import pytest

from semclore.classification import CloneClassifier
from semclore.extraction import TreeSitterExtractor
from semclore.normalization import Normalization
from semclore.rendering import render_syntax


def test_cpp_extracts_method_with_label_before_ifdef():
    source = (
        b"void work(int);\n"
        b"void f(int n){\nagain:\n#ifdef TRACE\n work(n);\n#else\n // idle\n"
        b"#endif\n if (n < 0) goto again;\n}\n"
    )

    analysis = TreeSitterExtractor("cpp").analyze(source.decode())

    assert analysis.diagnostics == ()
    (method,) = analysis.methods
    assert method.name == "f"
    assert source[method.start : method.end] == source.split(b"\n", 1)[1].rstrip(b"\n")


@pytest.mark.parametrize("newline", [b"\n", b"\r\n", b"\r\r\n"])
@pytest.mark.parametrize("alternate", [b"", b"#else\n --n;\n"])
def test_label_retry_preserves_directives_and_original_tokens(newline, alternate):
    raw = (
        b"void f(int n){\nagain:\n#ifdef TRACE\n work(n);\n"
        + alternate
        + b"#endif\n if (n < 0) goto again;\n}\n"
    ).replace(b"\n", newline)
    parser = TreeSitterExtractor("cpp")
    analysis = parser.analyze(raw.decode())
    assert analysis.diagnostics == ()
    (method,) = analysis.methods
    assert (method.start, method.end) == (0, len(raw.rstrip(b"\r\n")))
    assert method.end_line == raw[: method.end].count(b"\n") + 1

    root = parser.parse(raw).root_node
    body = root.named_children[0].child_by_field_name("body")
    label, conditional, following = body.named_children
    assert label.type == "labeled_statement"
    assert [node.text for node in label.children] == [b"again", b":"]
    assert label.end_byte == raw.index(b":") + 1
    assert conditional.type == "preproc_ifdef"
    assert conditional.start_byte == raw.index(b"#ifdef")
    assert conditional.end_byte == raw.index(b"#endif") + len(b"#endif")
    assert conditional.prev_named_sibling.text == b"again:"
    assert following.prev_named_sibling.start_byte == conditional.start_byte

    classifier = CloneClassifier()
    classifier.prepare_file(
        raw.decode(),
        "cpp",
        parser,
        analysis,
        [SimpleNamespace(id="f", start_byte=method.start, end_byte=method.end)],
    )
    assert classifier.sequences["f"][1].count("TOKEN:;") == raw.count(b";")
    rendered = render_syntax(raw.decode(), "cpp", Normalization(), extractor=parser)
    assert rendered.splitlines()[2:4] == ["again :", "#ifdef TRACE"]
    assert "#endif" in rendered.splitlines()
    assert ("#else" in rendered.splitlines()) == bool(alternate)
    assert rendered.count(";") == raw.count(b";")


@pytest.mark.parametrize(
    "tail",
    [
        b"#ifdef TRACE\n work(n);\n#endif\n}\n",
        b"#ifdef TRACE\n work(n);\n#elif OTHER\n stop();\n#endif\n ++n;\n}\n",
        b"#ifdef TRACE\n work(n);\n#endif\n ++n;\n @\n}\n",
        b"#ifdef TRACE\n work(n);\n ++n;\n}\n",
    ],
)
def test_label_retry_requires_a_complete_group_and_isolated_error(tail):
    source = b"void f(int n){\nagain:\n" + tail
    parser = TreeSitterExtractor("cpp")
    native = parser.parser.parse(source)
    assert native.root_node.has_error
    assert parser.parse(source).root_node.type == native.root_node.type
    assert parser.parse(source).root_node.has_error


def test_label_retry_preserves_error_when_template_parse_changes_outside_group():
    source = (
        b"template<class, class> struct Duo {}; template<class> struct Wrap {};\n"
        b"using A = int; void work(int);\n"
        b"void f(int n){\nagain:\n#ifdef TRACE\n work(n);\n#else\n // idle\n"
        b"#endif\n Wrap<Duo<A,A>> item;\n}\n"
    )
    parser = TreeSitterExtractor("cpp")
    retry = source.replace(b"again:", b"again:;", 1)

    assert not parser.parser.parse(retry).root_node.has_error
    (diagnostic,) = parser.analyze(source.decode()).diagnostics
    assert source[diagnostic["start_byte"] : diagnostic["end_byte"]] == b"#ifdef"


def test_label_retry_does_not_guess_directive_header_with_comment():
    source = b"void f(int n){\nagain:\n#ifdef TRACE // explanation\n work(n);\n#endif\n ++n;\n}\n"
    (diagnostic,) = TreeSitterExtractor("cpp").analyze(source.decode()).diagnostics
    assert source[diagnostic["start_byte"] : diagnostic["end_byte"]] == b"#ifdef"
