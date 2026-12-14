"""Exercise reported grammar gaps and their controls through the extraction CLI."""

import hashlib
import json

import pytest

from semclore.cli import main
from semclore.extraction import TreeSitterExtractor, _syntax_diagnostics


def extract(tmp_path, capsys, suffix, source, *options):
    path = tmp_path / ("sample." + suffix)
    path.write_bytes(source.encode())
    code = main(
        ["extract", str(path), "--min-lines", "1", "--include-source", "--output", "-", *options]
    )
    return code, json.loads(capsys.readouterr().out)


def check_unit(unit, source, method):
    raw = source.encode()
    start = raw.index(method.encode())
    assert (unit["start_byte"], unit["end_byte"]) == (start, start + len(method.encode()))
    assert unit["original_bytes_hash"] == hashlib.sha256(raw).hexdigest()
    assert unit["source"] == unit["comparison_text"] == method


@pytest.mark.parametrize(
    "prefix, separator, action, ending",
    [
        ("", "\n", "restore", ""),
        ("", "\n", "restore", "\n"),
        ("", "\r\n", "disable", " \t"),
        ("", "\r", "restore", " // comment"),
        ("\ufeff", "\n", "disable", " /* comment */"),
    ],
)
def test_final_csharp_pragma(tmp_path, capsys, prefix, separator, action, ending):
    method = "int M() => 1;"
    source = f"{prefix}class Café {{ {method} }}{separator}#pragma warning {action} CA1515{ending}"
    code, report = extract(tmp_path, capsys, "cs", source)
    assert code == 0 and not report["diagnostics"]
    (unit,) = report["units"]
    check_unit(unit, source, method)
    code, files = extract(tmp_path, capsys, "cs", source, "--file", "--strip-comments")
    assert code == 0 and not files["diagnostics"]
    assert files["units"][0]["end_byte"] == len(source.encode())
    file_unit = files["units"][0]
    assert file_unit["source"] == source
    raw = source.encode()
    assert file_unit["end_point_line"] == raw.count(b"\n") + 1
    assert file_unit["end_column"] == len(raw.rsplit(b"\n", 1)[-1])


def test_pragma_only_with_utf8_bom(tmp_path, capsys):
    code, report = extract(tmp_path, capsys, "cs", "\ufeff#pragma warning restore CA1515")
    assert code == 0 and not report["units"]
    assert [d["outcome"] for d in report["diagnostics"]] == ["no_methods"]


@pytest.mark.parametrize(
    "source",
    [
        "class C { int M( => 1; }\n#pragma warning restore CA1515",
        "class C {}\n#pragma warning restore CA1515,",
        "class C {} #pragma warning restore CA1515",
        "class C {} /* comment */ #pragma warning restore CA1515",
    ],
)
def test_final_pragma_retains_errors(tmp_path, capsys, source):
    code, report = extract(tmp_path, capsys, "cs", source)
    raw = source.encode()
    native = TreeSitterExtractor("c_sharp").parser.parse(raw)
    expected = _syntax_diagnostics(native.root_node, raw, "c_sharp")
    assert code == 3 and expected
    for actual, original in zip(report["diagnostics"], expected, strict=True):
        assert original.items() <= actual.items()


@pytest.mark.parametrize(
    "suffix,statement",
    [
        ("ts", 'type Entries = import("./model").Entry[];'),
        ("ts", 'const result = load<typeof import("./model")>();'),
        ("tsx", "const title = <span>Read & Write</span>;"),
        ("ts", 'export type * from "./types";'),
    ],
)
def test_reported_typescript_syntax(tmp_path, capsys, suffix, statement):
    # Exports belong at module scope. Put the other constructs inside the
    # function to verify that recovery cannot silently discard part of a unit.
    if statement.startswith("export"):
        method = "function read() { return 1; }"
        source = f"// café\n{statement}\n{method}\n"
    else:
        method = f"function read() {{ {statement} }}"
        source = f"// café\n{method}\n"
    code, report = extract(tmp_path, capsys, suffix, source)
    assert code == 0 and not report["diagnostics"]
    (unit,) = report["units"]
    check_unit(unit, source, method)
    code, report = extract(tmp_path, capsys, suffix, source, "--file", "--strip-comments")
    assert code == 0 and not report["diagnostics"]
    assert statement in report["units"][0]["comparison_text"]


@pytest.mark.parametrize(
    "suffix,method",
    [
        ("ts", 'async function read() { return import("./model"); }'),
        ("tsx", "function read() { return <span>Read &amp; Write {a & b}</span>; }"),
    ],
)
def test_typescript_control_units(tmp_path, capsys, suffix, method):
    source = f'export * from "./types";\n{method}\n'
    code, report = extract(tmp_path, capsys, suffix, source)
    assert code == 0 and not report["diagnostics"]
    (unit,) = report["units"]
    check_unit(unit, source, method)


def test_malformed_export_still_partial(tmp_path, capsys):
    code, report = extract(tmp_path, capsys, "ts", "export type * from ;\n")
    assert code == 3 and report["diagnostics"]


@pytest.mark.parametrize("options", [(), ("--python-dialect", "python3")])
def test_python_starred_operands(tmp_path, capsys, options):
    methods = {
        "subscript": "def subscript(array, items):\n    return array[*(item for item in items)]",
        "assignment": (
            "def assignment(endpoint):\n    host, *rest = endpoint, *[]\n    return host, rest"
        ),
        "returned": "def returned(items):\n    return *[None] * 3, *items",
    }
    source = "# café\n" + "\n\n".join(methods.values()) + "\n"
    code, report = extract(tmp_path, capsys, "py", source, *options)
    assert code == 0 and not report["diagnostics"]
    assert sorted(unit["name"] for unit in report["units"]) == sorted(methods)
    for unit in report["units"]:
        check_unit(unit, source, methods[unit["name"]])


def test_python_star_unpacks_entire_product():
    # A clean tree with multiplication outside the splat would change the operand.
    source = b"def f(items):\n    return *[None] * 3, *items\n"
    function = TreeSitterExtractor("python").parse(source).root_node.named_children[0]
    statement = function.child_by_field_name("body").named_children[0]
    first, second = statement.named_children[0].named_children
    assert first.type == second.type == "list_splat"
    (operand,) = first.named_children
    assert operand.type == "binary_operator"
    assert source[operand.start_byte : operand.end_byte] == b"[None] * 3"


@pytest.mark.parametrize(
    "body,options",
    [
        ("return *[None] *, *items", ()),
        ("return *[None] *, *items", ("--python-dialect", "python3")),
        ("return *[None] * 3, *items", ("--python-dialect", "python2")),
    ],
)
def test_invalid_or_out_of_dialect_starred_return(tmp_path, capsys, body, options):
    source = f"def f(items):\n    {body}\n"
    code, report = extract(tmp_path, capsys, "py", source, *options)
    assert code == 3 and not report["units"]
    assert any(d["severity"] == "error" for d in report["diagnostics"])


def test_python2_call_unpacking(tmp_path, capsys):
    method = "def f(items):\n    print items\n    return g(*items)"
    code, report = extract(tmp_path, capsys, "py", method + "\n", "--python-dialect", "python2")
    assert code == 0 and not report["diagnostics"]
    (unit,) = report["units"]
    check_unit(unit, method + "\n", method)


@pytest.mark.parametrize("quote", ['"', "'"])
@pytest.mark.parametrize(
    "query",
    [
        "a=1&b=2&c=3",
        "a=1&amp;b=2&amp;c=3",
        "a=1&#38;b=2",
        "a=1&&b=2&",
        "a&<!--",
        "a&//path",
        "a&&amp;b",
        "q=café&x=1",
    ],
)
def test_tsx_quoted_attribute_ampersands(tmp_path, capsys, quote, query):
    url = f"https://example.org/?{query}"
    method = (
        "export function Link() {\n"
        '  const label = "café";\n'
        f"  return <a href={quote}{url}{quote} title={quote}Go{quote}>{{label}}</a>;\n"
        "}"
    )
    source = f"// café\n{method}\n"
    code, report = extract(tmp_path, capsys, "tsx", source)
    assert code == 0 and not report["diagnostics"]
    (unit,) = report["units"]
    check_unit(unit, source, method)
    code, report = extract(tmp_path, capsys, "tsx", source, "--file", "--strip-comments")
    assert code == 0 and not report["diagnostics"]
    (file_unit,) = report["units"]
    assert file_unit["comparison_text"] == f" \n{method}\n"
    assert (file_unit["start_byte"], file_unit["end_byte"]) == (0, len(source.encode()))
    assert report["run"]["extractors"]["typescript:tsx"]["grammar_version"] == "0.23.2+semclore.3"


@pytest.mark.parametrize("attribute", ['"a&b', "'a&b", '"a&b" title='])
def test_tsx_malformed_attribute_remains_partial(tmp_path, capsys, attribute):
    source = f"function Link() {{ return <a href={attribute}>Go</a>; }}"
    code, report = extract(tmp_path, capsys, "tsx", source)
    assert code == 3 and report["run"]["status"] == "partial"
    assert not report["units"]
    error = report["diagnostics"][0]
    assert error["reason"] == "parse error" and error["node_type"] == "ERROR"
    assert 0 <= error["start_byte"] < error["end_byte"] <= len(source.encode())


@pytest.mark.parametrize("quote", ['"', "'"])
@pytest.mark.parametrize(
    "value",
    [
        "",
        " ",
        "é",
        " & ",
        "x & y",
        "x&2",
        "x&amp;y",
        "a&#x26;b",
        "a&#38;b",
        "&&",
        "&",
        "?a=1&b=2&c=3",
        "x&<!--",
        "& <!--",
        "&\n<!--",
        "/*&amp;*/",
        "a\n b",
        "a && b",
        "&amp;&",
        "&amp;&amp;",
        "a&unknown;b",
        "a//b",
        "a/*c*/b",
        "a&b&c",
        "a& b",
        "a&=2",
        "a&foo",
        "a&é",
        "a&0",
        "a& #",
    ],
)
def test_tsx_attribute_boundaries(quote, value):
    """Keep whitespace, punctuation and comment-like text inside the attribute."""
    method = (
        f'export function Link() {{ return <a href={quote}{value}{quote} title="link">Go</a>; }}'
    )
    analysis = TreeSitterExtractor("typescript", variant="tsx").analyze(method)
    assert not analysis.diagnostics
    (region,) = analysis.methods
    assert (region.start, region.end) == (0, len(method.encode()))
    strings = [
        method.encode()[span.start : span.end] for span in analysis.lexical if span.kind == "STR"
    ]
    assert strings == [f"{quote}{value}{quote}".encode(), b'"link"']


def test_tsx_raw_ampersand_does_not_consume_character_references():
    parser = TreeSitterExtractor("typescript", variant="tsx")
    source = b"""<a title="it's &raw&&amp;&#x26;&#X26;&AMP;" />;"""
    root = parser.parser.parse(source).root_node
    assert not root.has_error
    nodes, references = [root], []
    while nodes:
        node = nodes.pop()
        if node.type == "html_character_reference":
            references.append(node.text)
        nodes.extend(reversed(node.named_children))
    assert references == [b"&amp;", b"&#x26;", b"&#X26;", b"&AMP;"]


@pytest.mark.parametrize("quote", ['"', "'"])
@pytest.mark.parametrize(
    "url",
    [
        "//example.org/a.js",
        "https://example.org/a.js",
        "//example.org/a.js?a=1&b=2",
        "//example.org/a.js?a=1&amp;b=2",
        "a&amp;//example.org/a.js",
    ],
)
def test_tsx_protocol_relative_url_keeps_following_attribute(tmp_path, capsys, quote, url):
    """A comment token must not swallow the closing quote or the next attribute."""
    value = f"{quote}{url}{quote}"
    method = f'export const Demo = () => <Script src={value} crossOrigin="anonymous" />;'
    source = f"// café\n{method}\n"
    code, report = extract(tmp_path, capsys, "tsx", source)
    assert code == 0 and not report["diagnostics"]
    (unit,) = report["units"]
    check_unit(unit, source, method)

    analysis = TreeSitterExtractor("typescript", variant="tsx").analyze(source)
    raw = source.encode()
    assert [raw[s.start : s.end] for s in analysis.lexical if s.kind == "STR"] == [
        value.encode(),
        b'"anonymous"',
    ]
    code, report = extract(tmp_path, capsys, "tsx", source, "--file", "--strip-comments")
    assert code == 0 and not report["diagnostics"]
    assert report["units"][0]["comparison_text"] == f" \n{method}\n"


def test_tsx_protocol_relative_url_does_not_hide_real_comments():
    source = '<Script src="//cdn.example/a.js" />; // outside\n/* after */'
    root = TreeSitterExtractor("typescript", variant="tsx").parser.parse(source.encode()).root_node
    assert not root.has_error
    assert [node.text for node in root.named_children if node.type == "comment"] == [
        b"// outside",
        b"/* after */",
    ]
