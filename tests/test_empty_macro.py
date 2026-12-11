"""Empty macro replacement lists must not swallow following directives."""

import pytest

from semclore.extraction import TreeSitterExtractor


@pytest.mark.parametrize("language", ["c", "cpp"])
def test_empty_function_macro_with_trailing_space_keeps_endif(language):
    source = (
        "#ifdef FLAG\n#define TRACE(...) use(__VA_ARGS__)\n#else\n"
        "#define TRACE(...) \n#endif\nint f(void){return 0;}\n"
    )
    analysis = TreeSitterExtractor(language).analyze(source)
    assert not analysis.diagnostics
    assert [method.name for method in analysis.methods] == ["f"]


@pytest.mark.parametrize("language", ["c", "cpp"])
@pytest.mark.parametrize("newline", ["\n", "\r\n", "\r\r\n"])
@pytest.mark.parametrize("gap", [" ", "\t", " \t  "])
@pytest.mark.parametrize("parameters", ["()", "(x)", "(...)"])
def test_original_atoms_spans_and_both_conditional_arms_survive(language, newline, gap, parameters):
    from semclore.normalization import Normalization, normalize
    from semclore.rendering import render_syntax

    source = (
        '// café\n#ifdef FLAG\nint left(void){const char*s="café";return s[0];}\n'
        "#else\nint right(void){/* retained */return 2;}\n#define TRACE"
        + parameters
        + gap
        + "\n#endif\nint after(void){return 3;}\n"
    ).replace("\n", newline)
    raw = source.encode()
    parser = TreeSitterExtractor(language)
    analysis = parser.analyze(source)
    assert not analysis.diagnostics
    assert [m.name for m in analysis.methods] == ["left", "right", "after"]
    for method in analysis.methods:
        assert method.start == raw.index(("int " + method.name).encode())
        assert raw[method.start : method.end].endswith(b"}")
        assert method.start_line == raw[: method.start].count(b"\n") + 1
        assert method.end_line == raw[: method.end - 1].count(b"\n") + 1
    atoms = [raw[s.start : s.end] for s in analysis.lexical]
    assert '"café"'.encode() in atoms and b"/* retained */" in atoms
    normalized = normalize(
        source, language, Normalization(strip_comments=True), lexical_spans=analysis.lexical
    )
    assert "#define TRACE" + parameters + gap in normalized
    rendered = render_syntax(source, language, Normalization(strip_comments=True))
    assert "#endif" in rendered and "TRACE" in rendered
    assert parser.metadata["adapter_version"] == ("23" if language == "cpp" else "7")


@pytest.mark.parametrize("language", ["c", "cpp"])
@pytest.mark.parametrize("header", ["#if defined(FLAG)", "#ifdef FLAG", "#ifndef FLAG"])
@pytest.mark.parametrize("prefix", ["", "\ufeff", " \t"])
def test_directive_headers_and_legitimate_prefixes(language, header, prefix):
    source = prefix + header + "\n#define TRACE(...) \t\n#endif\nint f(void){return 0;}"
    assert not TreeSitterExtractor(language).analyze(source).diagnostics


@pytest.mark.parametrize("language", ["c", "cpp"])
@pytest.mark.parametrize(
    "source",
    [
        "#ifdef FLAG\n#define TRACE(...) \nint f(void){return 0;}\n",
        "#ifdef FLAG\n#define TRACE( \n#endif\nint f(void){return 0;}\n",
        "#ifdef FLAG\n#define TRACE \n#endif\nint f(void){return 0;}\n",
        "#ifdef FLAG\n#define TRACE(...) \n#endif junk\nint f(void){return 0;}\n",
        "#ifdef FLAG\nint x; #define TRACE(...) \n#endif\nint f(void){return 0;}\n",
        "#ifdef FLAG\nint x;\\\n#define TRACE(...) \n#endif\nint f(void){return 0;}\n",
        '#ifdef FLAG\nconst char*s="broken\n#define TRACE(...) \n#endif\n',
        "#ifdef FLAG\n#define TRACE(...) \n#endif\nint broken( {\n",
        "#define EACH(i,n) for(int i=0;i<n;++i)\n#ifdef FLAG\n"
        "#define TRACE(...) \n#endif\nint f(void){EACH(i,3){}return 0;}\n",
    ],
)
def test_invalid_unsupported_or_mixed_error_sources_keep_original_diagnostics(language, source):
    from semclore.extraction import _syntax_diagnostics

    parser = TreeSitterExtractor(language)
    data = source.encode()
    expected = _syntax_diagnostics(parser._parse_view(data).root_node, data, language)
    assert expected
    assert parser.analyze(source).diagnostics == expected


def test_raw_literal_and_comment_directive_text_stays_opaque():
    source = (
        "/* #define TRACE(...) \n#endif */\n"
        'const char*s=R"tag(#define TRACE(...) \n#endif)tag";\n'
        "#ifdef FLAG\n#define TRACE(...) \n#endif\nint f(){return 0;}"
    )
    analysis = TreeSitterExtractor("cpp").analyze(source)
    assert not analysis.diagnostics
    atoms = [source.encode()[s.start : s.end] for s in analysis.lexical]
    assert b'R"tag(#define TRACE(...) \n#endif)tag"' in atoms
    assert b"/* #define TRACE(...) \n#endif */" in atoms


@pytest.mark.parametrize("language", ["c", "cpp"])
def test_existing_include_and_string_splice_compatibility_compose(language):
    source = (
        "#include <stddef.h> \t\n#ifdef FLAG\n#define TRACE(...) \n#endif\n"
        'int f(void){const char*s="a\\\r\nb";return s[0];}'
    )
    assert not TreeSitterExtractor(language).analyze(source).diagnostics


def test_existing_cpp_comma_compatibility_composes_without_partial_repair():
    source = "#ifdef FLAG\n#define TRACE(...) \n#endif\nint f(int a){return (a=1,2);}"
    assert not TreeSitterExtractor("cpp").analyze(source).diagnostics


@pytest.mark.parametrize("change", ["parameters", "branch", "literal"])
def test_clean_but_changed_candidate_falls_back(change):
    parser = TreeSitterExtractor("cpp")
    native, calls = parser.parser, []
    source = (
        b'#ifdef FLAG\n#else\n#define TRACE(a,b) \n#endif\nint f(){const char*s="hi";return 0;}'
    )

    class ChangedParser:
        def parse(self, data):
            calls.append(data)
            if b"(a,b)\n\n" in data:
                if change == "parameters":
                    data = data.replace(b"(a,b)", b"(...)")
                elif change == "branch":
                    data = data.replace(b"#else", b"     ")
                else:
                    data = data.replace(b'"hi"', b"1234")
            return native.parse(data)

    parser.parser = ChangedParser()
    assert parser.parse(source).root_node.has_error
    assert calls[-1] == source and len(calls) == 3


def test_clean_upstream_parser_bypasses_retry():
    parser = TreeSitterExtractor("cpp")
    native, calls = parser.parser, []

    class FixedParser:
        def parse(self, data):
            calls.append(data)
            return native.parse(data.replace(b"(...) \n", b"(...)\r\n"))

    parser.parser = FixedParser()
    source = b"#ifdef FLAG\n#define TRACE(...) \n#endif\nint f(){return 0;}"
    assert not parser.parse(source).root_node.has_error
    assert calls == [source]


def test_many_definitions_with_one_diagnosed_macro_use_one_native_retry():
    parser = TreeSitterExtractor("cpp")
    native, calls = parser.parser, []

    class MeasuredParser:
        def parse(self, data):
            calls.append(data)
            return native.parse(data)

    parser.parser = MeasuredParser()
    source = (
        b"#define OTHER(...) use(__VA_ARGS__)\n" * 128
        + b"#ifdef FLAG\n#define TRACE(...) \n#endif\nint f(){return 0;}"
    )
    assert not parser.parse(source).root_node.has_error
    assert len(calls) == 2


@pytest.mark.parametrize("reject", [False, True])
def test_native_trees_are_released_before_retry_or_fallback(reject):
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
                return Node(value, self.owner) if value else None
            return value

        def child_by_field_name(self, name):
            value = self.node.child_by_field_name(name)
            return Node(value, self.owner) if value else None

    class Tree:
        def __init__(self, tree):
            self.tree = tree

        @property
        def root_node(self):
            return Node(self.tree.root_node, self)

    class MeasuredParser:
        def parse(self, data):
            if previous:
                assert previous[-1]() is None, "native nodes retain the prior full tree"
            if reject and b"(...)\n\n" in data:
                data = data.replace(b"#else", b"     ")
            tree = Tree(native.parse(data))
            previous.append(weakref.ref(tree))
            return tree

    parser.parser = MeasuredParser()
    source = b"#ifdef FLAG\n#else\n#define TRACE(...) \n#endif\nint f(){return 0;}"
    assert parser.parse(source).root_node.has_error == reject
    assert len(previous) == (3 if reject else 2)


def test_multiple_definitions_hidden_in_an_opaque_error_are_not_guessed():
    from semclore.extraction import _syntax_diagnostics

    parser = TreeSitterExtractor("cpp")
    source = b"#ifdef FLAG\n#define TRACE(...) \n#endif\n" * 2 + b"int f(){return 0;}"
    expected = _syntax_diagnostics(parser._parse_view(source).root_node, source, "cpp")
    assert expected and parser.analyze(source.decode()).diagnostics == expected


@pytest.mark.parametrize("language", ["c", "cpp"])
@pytest.mark.parametrize("rendering", ["source", "syntax"])
@pytest.mark.parametrize(
    "block",
    [
        "#ifdef FLAG\r\n#define TRACE(...) use(__VA_ARGS__)\r\n#else\r\n"
        "#define TRACE(...) \t\r\n#endif\r\n",
        "#define A() \r\n#define TRACE(...) \t\r\n#if FLAG\r\nreturn a;\r\n"
        "#else\r\nreturn a;\r\n#endif\r\n",
    ],
)
def test_strict_serial_json_and_spawn_bundle_preserve_original_directives(
    tmp_path, language, rendering, block
):
    import hashlib
    import json

    from semclore.bundle import BundleReader
    from semclore.cli import main
    from semclore.normalization import Normalization
    from semclore.rendering import render_syntax

    source = "int f(int a){\r\n" + block + "return a;\r\n}"
    raw = source.encode()
    inputs = tmp_path / "inputs"
    inputs.mkdir()
    for name in ["a", "b"]:
        (inputs / (name + "." + language)).write_bytes(raw)
    args = [
        "detect",
        str(inputs),
        "--force-language",
        language,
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
    for kind in ["units", "pairs", "diagnostics"]:
        assert list(reader.records(kind)) == report[kind]
    assert report["run"]["status"] == "complete" and not report["diagnostics"]
    assert len(report["units"]) == 2 and len({u["id"] for u in report["units"]}) == 2
    for unit in report["units"]:
        assert unit["source"].encode() == raw
        assert unit["source_hash"] == hashlib.sha256(raw).hexdigest()
        assert unit["start_byte"] == 0 and unit["end_byte"] == len(raw)
        assert unit["start_line"] == 1 and unit["end_line"] == raw.count(b"\n") + 1
    (pair,) = report["pairs"]
    assert (
        pair["primary_score"] == 1
        and pair["secondary_scores"]["nicad-lcs"] == 0
        and pair["clone_type"] == "T1"
    )
    assert "#define TRACE(...) \t" in render_syntax(source, language, Normalization())


@pytest.mark.parametrize("language", ["c", "cpp"])
@pytest.mark.parametrize("prefix", ["", "#define FIRST(...) \n#define SECOND(...) \t\n"])
def test_classification_roles_match_the_original_no_space_spelling(language, prefix):
    from types import SimpleNamespace

    from semclore.classification import CloneClassifier

    original = (
        "int f(int a){\n#ifdef FLAG\n#define TRACE(...) use(__VA_ARGS__)\n#else\n"
        '#define TRACE(...) \t\n#endif\nconst char*s="café";return a+s[0];}'
    )
    original = prefix + original
    reference = original.replace("(...) \t\n", "(...)\n").replace("(...) \n", "(...)\n")
    sequences = []
    for source in [original, reference]:
        parser = TreeSitterExtractor(language)
        analysis = parser.analyze(source)
        assert not analysis.diagnostics
        unit = SimpleNamespace(id="unit", start_byte=0, end_byte=len(source.encode()))
        classifier = CloneClassifier()
        classifier.prepare_file(source, language, parser, analysis, [unit])
        sequences.append(classifier.sequences["unit"][1:])
    assert sequences[0] == sequences[1]


def test_unresolved_combinations_keep_the_original_diagnostics():
    from semclore.extraction import _syntax_diagnostics

    source = (
        "#ifdef FLAG\n#define TRACE(...) \n#endif\n"
        'int f(int a){const char*s="a\\\r\nb";return (a=1,2);}'
    )
    parser = TreeSitterExtractor("cpp")
    raw = source.encode()
    expected = _syntax_diagnostics(parser._parse_view(raw).root_node, raw, "cpp")
    assert expected and parser.analyze(source).diagnostics == expected
