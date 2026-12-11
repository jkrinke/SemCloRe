"""Non-leading friend definitions preserve their original keyword and spans."""

import pytest

from semclore.extraction import TreeSitterExtractor


@pytest.mark.parametrize(
    "source",
    [
        "struct V{int x;V friend operator+(V a,V b){return {a.x+b.x};}};",
        "struct V{int friend value(V a){return 1;}};",
    ],
)
def test_nonleading_friend_definition_is_accepted(source):
    analysis = TreeSitterExtractor("cpp").analyze(source)
    assert not analysis.diagnostics
    assert len(analysis.methods) == 1
    method = analysis.methods[0]
    assert b"friend" in source.encode()[method.start : method.end]


@pytest.mark.parametrize("owner", ["struct", "class", "union"])
@pytest.mark.parametrize("typ", ["int", "V", "const V"])
@pytest.mark.parametrize("newline", ["\n", "\r\n", "\r\r\n"])
def test_types_and_class_owners_preserve_native_reference_roles(owner, typ, newline):
    # Equal-width inline provides a separately parsed token/span reference, never
    # an emitted source spelling or a substitute for compiler validity checks.
    source = f"// café\n{owner} V{{public:\n{typ} friend value(V a){{return a;}}\n}};".replace(
        "\n", newline
    )
    parser = TreeSitterExtractor("cpp")
    actual = parser.analyze(source)
    reference = parser.analyze(source.replace("friend", "inline"))
    assert not actual.diagnostics and not reference.diagnostics
    assert actual.methods == reference.methods
    assert actual.lexical == reference.lexical
    (method,) = actual.methods
    raw = source.encode()
    assert raw[method.start : method.end] == f"{typ} friend value(V a){{return a;}}".encode()
    assert method.start_line == raw[: method.start].count(b"\n") + 1 == 3
    assert method.end_line == raw[: method.end - 1].count(b"\n") + 1


@pytest.mark.parametrize(
    "source",
    [
        "template<class T> struct V{V friend value(V a){return a;}};",
        "struct Outer{struct V{int friend value(V a){return 1;}};};",
        "namespace ns{struct V{int friend value(V a){return 1;}};}",
        "struct V{inline int friend value(V a){return 1;}};",
        "struct V{V const friend operator+(V a,V b){return a;}};",
        "struct V{auto friend value(V a)->int{return 1;}};",
        "struct V{V friend* value(V* a){return a;}};",
        "struct V{V friend& value(V& a){return a;}};",
        "struct V{int /* comment */ friend value(V a){return 1;}};",
        "struct V{int friend /* comment */ value(V a){return 1;}};",
    ],
)
def test_template_namespace_nested_and_comment_contexts(source):
    assert not TreeSitterExtractor("cpp").analyze(source).diagnostics


def test_original_keyword_survives_normalization_rendering_and_classification():
    from types import SimpleNamespace

    from semclore.classification import CloneClassifier
    from semclore.normalization import Normalization, normalize
    from semclore.rendering import render_syntax

    source = (
        'struct V{int friend value(V a){const char*s="friend inline";'
        "/* friend */return call(a,1);}};"
    )
    parser = TreeSitterExtractor("cpp")
    analysis = parser.analyze(source)
    assert not analysis.diagnostics
    raw = source.encode()
    pos = raw.index(b"friend")
    assert not any(s.start <= pos < s.end for s in analysis.lexical)
    assert (b"call", "call_identifier") in {
        (raw[s.start : s.end], s.kind) for s in analysis.lexical
    }
    options = Normalization(strip_comments=True, identifiers="consistent", literals=True)
    normalized = normalize(source, "cpp", options, lexical_spans=analysis.lexical)
    assert "friend" in normalized
    rendered = render_syntax(source, "cpp", options)
    assert "friend" in rendered and "inline" not in rendered
    unit = SimpleNamespace(
        id="f", start_byte=analysis.methods[0].start, end_byte=analysis.methods[0].end
    )
    classifier = CloneClassifier()
    classifier.prepare_file(source, "cpp", parser, analysis, [unit])
    assert "TOKEN:friend" in classifier.sequences["f"][1]
    assert "TOKEN:friend" in classifier.sequences["f"][2]
    assert "TOKEN:inline" not in classifier.sequences["f"][1]
    assert parser.metadata["adapter_version"] == "23"


@pytest.mark.parametrize(
    "source",
    [
        "int friend f(){return 1;}",
        "struct V{const V& friend value(V a){return a;}};",
        "void outer(){struct V{int friend value(V a){return 1;}};}",
        "struct V{friend int friend value(V a){return 1;}};",
        "struct V{int friend friend value(V a){return 1;}};",
        "struct V{int friend value(V a);};",
        "struct V{int friend value(V a){return @;}};",
        "struct V{int friend value(V a){return (a=1,2);}};",
        "struct V{int friend value(V a){return new int*[n];}};",
        "struct V{int friend value(V a){return 1;}};int broken( {",
        "#define EACH(i,n) for(int i=0;i<n;++i)\n"
        "struct V{int friend value(V a){EACH(k,3)k++;return 1;}};",
        'const char*s="int friend f(){return 1;}";int broken( {',
        'const char*s=R"tag(struct V{int friend f(){return 1;}};)tag";int broken( {',
        "/* struct V{int friend f(){return 1;}}; */ int broken( {",
        "#define BODY int friend f(){return 1;}\nint broken( {",
    ],
)
def test_unsupported_and_unrelated_errors_keep_original_diagnostics(source):
    from semclore.extraction import _syntax_diagnostics

    parser = TreeSitterExtractor("cpp")
    data = source.encode()
    expected = _syntax_diagnostics(parser.parser.parse(data).root_node, data, "cpp")
    assert expected
    assert parser.analyze(source).diagnostics == expected


def test_many_definitions_use_one_retry_and_release_failed_native_tree():
    import weakref

    parser = TreeSitterExtractor("cpp")
    native, previous, calls = parser.parser, [], []

    class Tree:
        def __init__(self, tree):
            self.root_node = tree.root_node

    class MeasuredParser:
        def parse(self, data):
            assert not previous or previous[-1]() is None
            tree = Tree(native.parse(data))
            previous.append(weakref.ref(tree))
            calls.append(data)
            return tree

    parser.parser = MeasuredParser()
    source = b"".join(
        f"struct V{i}{{int friend f{i}(V{i} a){{return 1;}}}};".encode() for i in range(128)
    )
    assert not parser.parse(source).root_node.has_error
    assert len(calls) == 2 and len(calls[1]) == len(source)


@pytest.mark.parametrize(
    "before,after",
    [(b"return 1", b"return 2"), (b"int inline", b"int static"), (b"value", b"other")],
)
def test_changed_clean_retry_restores_original_diagnostics(before, after):
    from semclore.extraction import _syntax_diagnostics

    parser = TreeSitterExtractor("cpp")
    native, calls = parser.parser, []
    source = b"struct V{int friend value(V a){return 1;}};"
    expected = _syntax_diagnostics(native.parse(source).root_node, source, "cpp")

    class ChangedParser:
        def parse(self, data):
            calls.append(data)
            if b"int inline" in data:
                data = data.replace(before, after)
            return native.parse(data)

    parser.parser = ChangedParser()
    assert parser.analyze(source.decode()).diagnostics == expected
    assert calls[-1] == source and len(calls) == 3


def test_clean_native_trees_bypass_compatibility():
    parser = TreeSitterExtractor("cpp")
    native, calls = parser.parser, []

    class FixedParser:
        def parse(self, data):
            calls.append(data)
            return native.parse(data.replace(b"friend", b"inline"))

    parser.parser = FixedParser()
    assert not parser.parse(b"struct V{int friend value(V a){return 1;}};").root_node.has_error
    assert len(calls) == 1


@pytest.mark.parametrize(
    "source",
    [
        "struct V{friend int value(V a){return 1;}};",
        "struct V{long long friend value(V a){return 1;}};",
    ],
)
def test_existing_clean_spellings_use_one_native_parse(source):
    parser = TreeSitterExtractor("cpp")
    native, calls = parser.parser, []
    assert not native.parse(source.encode()).root_node.has_error

    class MeasuredParser:
        def parse(self, data):
            calls.append(data)
            return native.parse(data)

    parser.parser = MeasuredParser()
    assert not parser.analyze(source).diagnostics
    assert calls == [source.encode()]


def test_existing_empty_macro_compatibility_composes():
    source = "#ifdef FLAG\n#define TRACE(...) \n#endif\nstruct V{int friend value(V a){return 1;}};"
    assert not TreeSitterExtractor("cpp").analyze(source).diagnostics


@pytest.mark.parametrize("reject", [False, True])
def test_native_handles_are_released_before_retry_and_fallback(reject):
    import weakref

    parser = TreeSitterExtractor("cpp")
    native, previous = parser.parser, []

    class Tree:
        def __init__(self, tree):
            self.root_node = tree.root_node

    class MeasuredParser:
        def parse(self, data):
            assert not previous or previous[-1]() is None
            if reject and b"inline" in data:
                data = data.replace(b"return 1", b"return @")
            tree = Tree(native.parse(data))
            previous.append(weakref.ref(tree))
            return tree

    parser.parser = MeasuredParser()
    assert (
        parser.parse(b"struct V{int friend value(V a){return 1;}};").root_node.has_error == reject
    )
    assert len(previous) == (3 if reject else 2)


@pytest.mark.parametrize("rendering", ["source", "syntax"])
def test_strict_serial_json_and_parallel_bundle_preserve_friend_source(tmp_path, rendering):
    import hashlib
    import json

    from semclore.bundle import BundleReader
    from semclore.cli import main

    source = b"struct V{\r\nint friend value(V a){return 1;}\r\n};"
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
    assert len(report["units"]) == len({u["id"] for u in report["units"]}) == 2
    for unit in report["units"]:
        fragment = source[unit["start_byte"] : unit["end_byte"]]
        assert fragment == b"int friend value(V a){return 1;}"
        assert unit["source"].encode() == fragment
        assert unit["source_hash"] == hashlib.sha256(fragment).hexdigest()
        assert unit["start_line"] == unit["end_line"] == 2
        assert "friend" in unit["comparison_text"] and "inline" not in unit["comparison_text"]
    (pair,) = report["pairs"]
    assert pair["primary_score"] == 1 and pair["clone_type"] == "T1"


@pytest.mark.parametrize("template", ["", "template<class T> "])
def test_rendering_uses_only_the_exact_original_member_context(template):
    from semclore.normalization import Normalization
    from semclore.rendering import render_syntax

    fragment = template + "int friend value(V a){return 1;}"
    source = "// café\r\nint outside;struct V{" + fragment + "};int after;"
    start = source.encode().index(fragment.encode())
    context = (source, start, start + len(fragment.encode()))
    result = render_syntax(fragment, "cpp", Normalization(), source_context=context)
    reference = render_syntax(fragment.replace(" friend ", " inline ", 1), "cpp", Normalization())
    assert result == reference.replace(" inline ", " friend ", 1)
    assert "outside" not in result and "after" not in result and "struct" not in result
    with pytest.raises(ValueError, match="error-free"):
        render_syntax(fragment, "cpp", Normalization())
    with pytest.raises(ValueError, match="context"):
        render_syntax(fragment[:-1], "cpp", Normalization(), source_context=context)
    for bounds in [(start - 1, context[2]), (start, context[2] + 1), (-1, context[2])]:
        with pytest.raises(ValueError, match="context"):
            render_syntax(fragment, "cpp", Normalization(), source_context=(source, *bounds))


@pytest.mark.parametrize("kind", ["global", "broken_context", "literal", "partial"])
def test_invalid_or_invented_friend_context_cannot_authorize_rendering(kind):
    from semclore.normalization import Normalization
    from semclore.rendering import render_syntax

    fragment = "int friend value(V a){return 1;}"
    source = "struct V{" + fragment + "};"
    if kind == "global":
        source = fragment
    elif kind == "broken_context":
        source += "int bad( {"
    elif kind == "literal":
        source = 'const char*s=R"tag(' + fragment + ')tag";'
    elif kind == "partial":
        fragment = fragment[:-1]
    start = source.encode().index(fragment.encode())
    with pytest.raises(ValueError, match="error-free"):
        render_syntax(
            fragment,
            "cpp",
            Normalization(),
            source_context=(source, start, start + len(fragment.encode())),
        )


def test_member_context_allows_only_restored_horizontal_indentation():
    from semclore.normalization import Normalization
    from semclore.rendering import render_syntax

    fragment = "int friend value(V a){return 1;}"
    source = "    struct V{" + fragment + "};"
    start = source.encode().index(fragment.encode())
    context = (source, start, start + len(fragment.encode()))
    expected = render_syntax(fragment, "cpp", Normalization(), source_context=context)
    assert (
        render_syntax(" \t" + fragment, "cpp", Normalization(), source_context=context) == expected
    )
    for prefix in ["x", ";", "\n"]:
        with pytest.raises(ValueError, match="context"):
            render_syntax(prefix + fragment, "cpp", Normalization(), source_context=context)
