"""Brace-initialised pointer allocations retain their enclosing method."""

from types import SimpleNamespace

import pytest

from semclore.classification import CloneClassifier
from semclore.extraction import TreeSitterExtractor, _syntax_diagnostics
from semclore.normalization import Normalization
from semclore.rendering import render_syntax


def test_extract_method_with_brace_initialised_pointer_array():
    source = "void f(int n){auto p=new int*[n]{nullptr};p=p;}"
    analysis = TreeSitterExtractor("cpp").analyze(source)
    assert not analysis.diagnostics
    (method,) = analysis.methods
    assert source.encode()[method.start : method.end] == source.encode()


def test_clean_empty_initializer_bypasses_repair():
    parser = TreeSitterExtractor("cpp")
    source = b"void f(int n){auto p=new int*[n]{};p=p;}"
    native = parser.parser
    calls = []

    class TracedParser:
        def parse(self, data):
            calls.append(data)
            return native.parse(data)

    parser.parser = TracedParser()
    assert not parser.parse(source).root_node.has_error
    assert calls == [source]


@pytest.mark.parametrize("initializer", ["nullptr", "new int(1)", "nullptr, nullptr"])
@pytest.mark.parametrize("newline", ["\n", "\r\n", "\r\r\n"])
def test_initializer_and_original_star_survive_in_consumers(initializer, newline):
    source = (
        "// café\nvoid f(int n){\nauto p=new int*[n]{/* café */" + initializer + "};\np=p;\n}"
    ).replace("\n", newline)
    raw = source.encode()
    parser = TreeSitterExtractor("cpp")
    analysis = parser.analyze(source)
    assert not analysis.diagnostics
    (method,) = analysis.methods
    assert method.start == raw.index(b"void f") and method.end == len(raw)
    assert method.start_line == 2 and method.end_line == 5
    rendered = render_syntax(source, "cpp", Normalization(strip_comments=True))
    assert "new int * [ n ]" in rendered
    expected = {
        "nullptr": "nullptr",
        "new int(1)": "new int ( 1 )",
        "nullptr, nullptr": "nullptr , nullptr",
    }
    assert expected[initializer] in rendered
    unit = SimpleNamespace(id="f", start_byte=method.start, end_byte=method.end)
    classifier = CloneClassifier()
    classifier.prepare_file(source, "cpp", parser, analysis, [unit])
    assert classifier.sequences["f"][1].count("TOKEN:*") == 1


@pytest.mark.parametrize(
    "allocation",
    [
        "new int*[n+1]{nullptr}",
        "new int* /* gap */ [n]{nullptr}",
        "new (arena) int*[n]{nullptr}",
        "new int*[n]{nullptr,,nullptr}",
        "new int*[n]{nullptr; broken(}",
        "new int*[n]{nullptr",
    ],
)
def test_unqualified_initializers_keep_native_diagnostics(allocation):
    raw = ("void f(int n){auto p=" + allocation + ";p=p;}").encode()
    parser = TreeSitterExtractor("cpp")
    expected = _syntax_diagnostics(parser.parser.parse(raw).root_node, raw, "cpp")
    assert expected
    assert parser.analyze(raw.decode()).diagnostics == expected


def test_unrelated_error_rolls_back_the_source():
    raw = b"void f(int n){auto p=new int*[n]{nullptr};p=p;} int bad( {"
    parser = TreeSitterExtractor("cpp")
    expected = _syntax_diagnostics(parser.parser.parse(raw).root_node, raw, "cpp")
    assert len(expected) > 1
    assert parser.analyze(raw.decode()).diagnostics == expected


def test_retry_keeps_exact_initializer_bytes():
    raw = b"void f(int n){auto p=new int*[n]{nullptr};p=p;}"
    parser = TreeSitterExtractor("cpp")
    native = parser.parser
    expected = _syntax_diagnostics(native.parse(raw).root_node, raw, "cpp")
    calls = []

    class ChangedInitializer:
        def parse(self, data):
            calls.append(data)
            if b"int [n]" in data:
                data = data.replace(b"nullptr", b"0      ")
            return native.parse(data)

    parser.parser = ChangedInitializer()
    assert parser.analyze(raw.decode()).diagnostics == expected
    assert calls == [raw, raw.replace(b"int*", b"int "), raw]
