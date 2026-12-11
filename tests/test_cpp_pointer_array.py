"""Pointer-array new expressions retain original tokens and source locations."""

import pytest

from semclore.extraction import TreeSitterExtractor


@pytest.mark.parametrize(
    "source",
    [
        "int** f(int n){return new int*[n];}",
        "int** f(int n){int**p;p=new int*[n];return p;}",
    ],
)
def test_pointer_array_allocation_is_accepted(source):
    analysis = TreeSitterExtractor("cpp").analyze(source)
    assert not analysis.diagnostics
    (method,) = analysis.methods
    assert method.name == "f"
    assert source.encode()[method.start : method.end] == source.encode()


@pytest.mark.parametrize("typ", ["int", "unsigned long", "T", "ns::T", "Box<int>"])
@pytest.mark.parametrize("stars", ["*", "**"])
@pytest.mark.parametrize(
    "context", ["return {expr};", "p={expr};return p;", "auto p={expr};return p;"]
)
def test_types_pointer_depth_and_allocation_contexts(typ, stars, context):
    source = "int f(int n){" + context.format(expr=f"new {typ}{stars}[n]") + "}"
    assert not TreeSitterExtractor("cpp").analyze(source).diagnostics


@pytest.mark.parametrize("newline", ["\n", "\r\n", "\r\r\n"])
def test_original_tokens_roles_spans_rendering_and_classification(newline):
    from types import SimpleNamespace

    from semclore.classification import CloneClassifier
    from semclore.normalization import Normalization, normalize
    from semclore.rendering import render_syntax

    source = (
        '// café\nint** f(int n){\nconst char*s="*[not an allocation]";\n'
        'n=length("a,b",n);return new int**[n+1];\n}'
    ).replace("\n", newline)
    data = source.encode()
    parser = TreeSitterExtractor("cpp")
    analysis = parser.analyze(source)
    assert not analysis.diagnostics
    (method,) = analysis.methods
    assert data[method.start : method.end] == data[data.index(b"int** f") :]
    assert method.start_line == 2
    assert method.end_line == data.count(b"\n") + 1
    roles = {(data[s.start : s.end], s.kind) for s in analysis.lexical}
    assert (b"length", "call_identifier") in roles
    assert (b'"a,b"', "STR") in roles
    assert (b'"*[not an allocation]"', "STR") in roles
    options = Normalization(strip_comments=True)
    normalized = normalize(source, "cpp", options, lexical_spans=analysis.lexical)
    assert "new int**[n+1]" in normalized
    rendered = render_syntax(source, "cpp", options)
    assert "new int * * [ n + 1 ]" in rendered
    classifier = CloneClassifier()
    unit = SimpleNamespace(id="f", start_byte=method.start, end_byte=method.end)
    classifier.prepare_file(source, "cpp", parser, analysis, [unit])
    raw_tokens = classifier.sequences["f"][1]
    assert raw_tokens.count("TOKEN:*") == 5  # return type, local string pointer, allocation
    assert "TOKEN:new" in raw_tokens and 'TOKEN:"a,b"' in raw_tokens
    assert parser.metadata["adapter_version"] == "23"


@pytest.mark.parametrize(
    "source",
    [
        "int f(int n){return new int*[n+];}",
        "int f(int n){return new int*[n;}",
        "int f(int n){return new int*[n]];}",
        "int f(int n){return new int*&[n];}",
        "int f(int n){return new int* /* gap */ [n];}",
        "int f(int n){return new (arena) int*[n];}",
        "int f(int n){return new int*[n];}int broken( {",
        "#define EACH(i,n) for(int i=0;i<n;++i)\nint f(int n){EACH(k,n)n+=k;return new int*[n];}",
        "int f(int n){return new int*[n];}int g(int a){return (a=1,2);}",
        'const char*s="new int*[n]";int broken( {',
        'const char*s=R"tag(new int*[n])tag";int broken( {',
        "/* new int*[n] */ int broken( {",
        "#define ALLOC new int*[n]\nint broken( {",
    ],
)
def test_invalid_unsupported_and_unrelated_errors_remain_exact(source):
    from semclore.extraction import _syntax_diagnostics

    parser = TreeSitterExtractor("cpp")
    data = source.encode()
    expected = _syntax_diagnostics(parser.parser.parse(data).root_node, data, "cpp")
    assert expected
    assert parser.analyze(source).diagnostics == expected


def test_many_allocations_use_one_retry_and_release_failed_tree():
    import weakref

    parser = TreeSitterExtractor("cpp")
    native, previous, calls = parser.parser, [], []

    class OwnedTree:
        def __init__(self, tree):
            self.root_node = tree.root_node

    class MeasuredParser:
        def parse(self, data):
            assert not previous or previous[-1]() is None
            tree = OwnedTree(native.parse(data))
            previous.append(weakref.ref(tree))
            calls.append(data)
            return tree

    parser.parser = MeasuredParser()
    source = b"".join(f"int f{i}(int n){{return new int*[n];}}".encode() for i in range(128))
    assert not parser.parse(source).root_node.has_error
    assert len(calls) == 2
    assert len(calls[1]) == len(source)


@pytest.mark.parametrize(
    "before,after", [(b"new int ", b"new Foo "), (b"[n]", b"[x]"), (b"return", b"throw ")]
)
def test_changed_clean_retry_falls_back_with_original_diagnostics(before, after):
    from semclore.extraction import _syntax_diagnostics

    parser = TreeSitterExtractor("cpp")
    native, calls = parser.parser, []
    source = b"int** f(int n){return new int*[n];}"
    expected = _syntax_diagnostics(native.parse(source).root_node, source, "cpp")

    class ChangedParser:
        def parse(self, data):
            calls.append(data)
            if b"new int [n]" in data:
                data = data.replace(before, after)
            return native.parse(data)

    parser.parser = ChangedParser()
    assert parser.analyze(source.decode()).diagnostics == expected
    assert len(calls) == 3
    assert calls[-1] == source


def test_clean_native_parse_bypasses_workaround():
    parser = TreeSitterExtractor("cpp")
    native, calls = parser.parser, []

    class FixedParser:
        def parse(self, data):
            calls.append(data)
            return native.parse(data.replace(b"int*[n]", b"int [n]"))

    parser.parser = FixedParser()
    assert not parser.parse(b"int** f(int n){return new int*[n];}").root_node.has_error
    assert len(calls) == 1


@pytest.mark.parametrize(
    "source",
    [
        'int f(){return new int**[length("a,b",n)];}',
        "int f(int n){p=new int * \n * [n];return p;}",
        "int f(int n){p=new int*[n];p=new int*[n];return 0;}",
    ],
)
def test_fragmented_recovery_is_not_guessed(source):
    from semclore.extraction import _syntax_diagnostics

    parser = TreeSitterExtractor("cpp")
    data = source.encode()
    expected = _syntax_diagnostics(parser.parser.parse(data).root_node, data, "cpp")
    assert expected
    assert parser.analyze(source).diagnostics == expected


def test_wrapper_exposes_only_original_coordinate_api():
    parser = TreeSitterExtractor("cpp")
    root = parser.parse(b"int** f(int n){return new int*[n];}").root_node
    assert root.parent is None
    assert root.prev_named_sibling is None
    assert root.child_by_field_name("unknown") is None
    with pytest.raises(AttributeError):
        _ = root.start_point


def test_inserted_punctuation_has_consistent_parent_and_named_sibling():
    parser = TreeSitterExtractor("cpp")
    root = parser.parse(b"int*** f(int n){return new int**[n];}").root_node
    pending = [root]
    while pending:
        node = pending.pop()
        if node.type == "new_expression":
            stars = [child for child in node.children if child.type == "*"]
            assert len(stars) == 2
            typ = node.child_by_field_name("type")
            assert typ is not None
            assert [n.type for n in node.children if n.is_named] == [
                n.type for n in node.named_children
            ]
            for star in stars:
                assert not star.is_named
                assert star.parent.type == "new_expression"
                assert star.prev_named_sibling.start_byte == typ.start_byte
                assert star.child_by_field_name("unknown") is None
            return
        pending.extend(node.children)
    pytest.fail("No allocation node exposed")


@pytest.mark.parametrize("prefix", [" \t\n", "\ufeff// café\n"])
def test_native_text_validation_handles_leading_and_trailing_layout(prefix):
    source = prefix + "int** f(int n){return new int*[n];}\n \t"
    assert not TreeSitterExtractor("cpp").analyze(source).diagnostics


@pytest.mark.parametrize("rendering", ["source", "syntax"])
@pytest.mark.parametrize(
    "source",
    [
        b"int** f(int n){\r\nreturn new int*[n];\r\n}",
        b"void f(int n){\r\nauto p=new int*[n];\r\np=p;\r\n}",
    ],
)
def test_strict_serial_json_and_spawn_bundle_preserve_pointer_allocations(
    tmp_path, rendering, source
):
    import hashlib
    import json

    from semclore.bundle import BundleReader
    from semclore.cli import main

    inputs = tmp_path / "inputs"
    inputs.mkdir()
    for name in ["a.cpp", "b.cpp"]:
        (inputs / name).write_bytes(source)
    args = [
        "detect",
        str(inputs),
        "--force-language",
        "cpp",
        "--min-lines",
        "1",
        "--primary",
        "exact",
        "--threshold",
        "1",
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
    for kind in ["units", "pairs", "diagnostics"]:
        assert list(reader.records(kind)) == report[kind]
    assert report["run"]["status"] == "complete" and not report["diagnostics"]
    assert len(report["units"]) == 2 and len({u["id"] for u in report["units"]}) == 2
    for unit in report["units"]:
        assert unit["source"].encode() == source
        assert unit["source_hash"] == hashlib.sha256(source).hexdigest()
        assert unit["start_byte"] == 0 and unit["end_byte"] == len(source)
        assert unit["start_line"] == 1 and unit["end_line"] == source.count(b"\n") + 1
    (pair,) = report["pairs"]
    assert pair["primary_score"] == 1 and pair["clone_type"] == "T1"
