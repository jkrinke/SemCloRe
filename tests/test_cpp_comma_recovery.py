"""Balanced original parentheses survive truncated native comma recovery."""

from types import SimpleNamespace

import pytest

from semclore.classification import CloneClassifier
from semclore.extraction import TreeSitterExtractor, _syntax_diagnostics
from semclore.normalization import Normalization, normalize
from semclore.rendering import render_syntax


def test_complete_original_comma_return_is_not_a_missing_parenthesis():
    source = (
        "int combine(int,int);void observe(int);"
        "int f(int a,int b){return (a=combine(b,b),b=a,observe(b),a);}"
    )
    analysis = TreeSitterExtractor("cpp").analyze(source)
    assert not analysis.diagnostics
    (method,) = analysis.methods
    assert source.encode()[method.start : method.end].endswith(b"observe(b),a);}")


@pytest.mark.parametrize("statement", ["return {group};", "{group};return a;"])
@pytest.mark.parametrize("callee", ["combine", "step", "h", "apply_value"])
@pytest.mark.parametrize("newline", ["\n", "\r\n", "\r\r\n"])
def test_original_return_and_statement_roles_match_independent_c(statement, callee, newline):
    group = f"(a={callee}(b,b),/* café */b=a,observe(b),a)"
    source = (
        f"int {callee}(int,int);void observe(int);\n"
        'int f(int a,int b){const char*s="),not,a,separator";\n'
        + statement.format(group=group)
        + "\n}"
    ).replace("\n", newline)
    cpp, c = TreeSitterExtractor("cpp"), TreeSitterExtractor("c")
    actual, reference = cpp.analyze(source), c.analyze(source)
    assert not actual.diagnostics and not reference.diagnostics
    assert actual.methods == reference.methods and actual.lexical == reference.lexical
    data = source.encode()
    for method in actual.methods:
        assert method.start_line == data[: method.start].count(b"\n") + 1
        assert method.end_line == data[: method.end - 1].count(b"\n") + 1
    options = Normalization(strip_comments=True, identifiers="consistent", literals=True)
    assert normalize(source, "cpp", options, lexical_spans=actual.lexical) == normalize(
        source, "c", options, lexical_spans=reference.lexical
    )
    assert render_syntax(source, "cpp", options) == render_syntax(source, "c", options)
    sequences = []
    for language, parser, analysis in [("cpp", cpp, actual), ("c", c, reference)]:
        classifier = CloneClassifier()
        unit = SimpleNamespace(id="f", start_byte=0, end_byte=len(data))
        classifier.prepare_file(source, language, parser, analysis, [unit])
        sequences.append(classifier.sequences["f"][1:])
    assert sequences[0] == sequences[1]


@pytest.mark.parametrize(
    "group",
    [
        "(a=combine(b,b),b=a,observe(b),a)",
        "(a=combine(b,b),b=(a+2),a)",
        "(a=combine(b,b),b=items[a,b],a)",
        "(a=combine(b,b),b=(int)values[2],a)",
        "(a=combine(b,b),b=flag?3:4,a)",
    ],
)
def test_component_and_delimiter_nesting_is_independently_validated(group):
    source = "int f(int a,int b){return " + group + ";}"
    assert not TreeSitterExtractor("cpp").analyze(source).diagnostics


@pytest.mark.parametrize(
    "source",
    [
        "int f(int a,int b){return (a=combine(b,b),b=,a);}",
        "int f(int a,int b){return (a=combine(b,b),,b=a,a);}",
        "int f(int a,int b){return (1=combine(b,b),b=a,a);}",
        "int f(int a,int b){return (combine()=combine(b,b),b=a,a);}",
        "int f(int a,int b){return (a=combine(b,b),b=a,a;}",
        "int f(int a,int b){return (a=combine(b,b),b=a,a));}",
        "int f(int a,int b){return ((a=combine(b,b),b=a,a);}",
        "int f(int a,int b){return (a=combine(b,b),b=a,a)}",
        "int f(int a,int b){return (a=combine(b,b),b=a,a);}int broken( {",
        "int f(int a,int b){return (a=combine(b,b),b=[](){return 2;}(),a);}",
        "int f(int a,int b){return (a=combine(b,b),b=(b=1,2),a);}",
        "#define EACH(i,n) for(int i=0;i<n;++i)\n"
        "int f(int a,int b){EACH(k,3)k++;return (a=combine(b,b),b=a,a);}",
        'const char*s="(a=combine(b,b),b=a,a)";int broken( {',
        'const char*s=R"tag((a=combine(b,b),b=a,a))tag";int broken( {',
        "/* return (a=combine(b,b),b=a,a); */ int broken( {",
        "#define EXPR (a=combine(b,b),b=a,a)\nint broken( {",
    ],
)
def test_malformed_opaque_and_unrelated_errors_are_retained(source):
    parser = TreeSitterExtractor("cpp")
    data = source.encode()
    expected = _syntax_diagnostics(parser.parser.parse(data).root_node, data, "cpp")
    assert expected
    assert parser.analyze(source).diagnostics == expected


def test_many_recoveries_share_the_existing_fragment_batch_and_release_trees():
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
    source = b"int f(int a,int b){return (a=combine(b,b),b=a,observe(b),a);}" * 128
    assert not parser.parse(source).root_node.has_error
    assert len(calls) == 3 and b"__SemCloReCommaValidation" in calls[1]
    assert len(calls[2]) == len(source)


@pytest.mark.parametrize("atom", [r'"a,b)"', r"'('", r'R"tag(a,b)(;)tag"', r'u8"café),"'])
def test_opaque_literal_contents_do_not_supply_delimiters(atom):
    source = f"int f(int a,int b){{return (a=combine({atom},b),b=a,observe(b),a);}}"
    parser = TreeSitterExtractor("cpp")
    analysis = parser.analyze(source)
    assert not analysis.diagnostics
    data = source.encode()
    assert atom.encode() in [data[s.start : s.end] for s in analysis.lexical if s.kind == "STR"]
    assert "combine" in render_syntax(source, "cpp", Normalization())


def test_original_comments_outside_group_and_line_comments_inside_are_retained():
    source = (
        "int f(int a,int b){return /* before */ (a=combine(b,b),// inner\n"
        " b=a,observe(b),a) /* after */;}"
    )
    parser = TreeSitterExtractor("cpp")
    analysis = parser.analyze(source)
    assert not analysis.diagnostics
    rendered = render_syntax(source, "cpp", Normalization())
    for text in ["/* before */", "// inner", "/* after */"]:
        assert text in rendered


def test_clean_upstream_parser_bypasses_new_recovery():
    parser = TreeSitterExtractor("cpp")
    native, calls = TreeSitterExtractor("c").parser, []

    class FixedParser:
        def parse(self, data):
            calls.append(data)
            return native.parse(data)

    parser.parser = FixedParser()
    source = b"int f(int a,int b){return (a=combine(b,b),b=a,observe(b),a);}"
    assert not parser.parse(source).root_node.has_error
    assert calls == [source]


def test_retry_changes_only_the_outer_comma_tokens():
    parser = TreeSitterExtractor("cpp")
    native, calls = parser.parser, []

    class MeasuredParser:
        def parse(self, data):
            calls.append(data)
            return native.parse(data)

    parser.parser = MeasuredParser()
    source = b"int f(int a,int b){return (a=combine(b,b),b=a,observe(b),a);}"
    assert not parser.parse(source).root_node.has_error
    assert calls[2] == b"int f(int a,int b){return (a=combine(b,b)|b=a|observe(b)|a);}"


def test_existing_and_recovered_groups_share_one_validation_batch():
    parser = TreeSitterExtractor("cpp")
    native, calls = parser.parser, []

    class MeasuredParser:
        def parse(self, data):
            calls.append(data)
            return native.parse(data)

    parser.parser = MeasuredParser()
    source = (
        b"int f(int a,int b){for((a=1,b=2);a<3;a++){}return (a=combine(b,b),b=a,observe(b),a);}"
    )
    assert not parser.parse(source).root_node.has_error
    assert len(calls) == 3 and b"__SemCloReCommaValidation" in calls[1]


@pytest.mark.parametrize("before,after", [(b"return ", b"throw  "), (b"observe(b)", b"observe(1)")])
def test_changed_clean_retry_is_rejected_and_releases_native_handles(before, after):
    import weakref

    parser = TreeSitterExtractor("cpp")
    native, previous, calls = parser.parser, [], []
    source = b"int f(int a,int b){return (a=combine(b,b),b=a,observe(b),a);}"
    expected = _syntax_diagnostics(native.parse(source).root_node, source, "cpp")

    class Tree:
        def __init__(self, tree):
            self.root_node = tree.root_node

    class ChangedParser:
        def parse(self, data):
            assert not previous or previous[-1]() is None
            calls.append(data)
            if b"|" in data and b"__SemCloReCommaValidation" not in data:
                data = data.replace(before, after)
            tree = Tree(native.parse(data))
            previous.append(weakref.ref(tree))
            return tree

    parser.parser = ChangedParser()
    assert parser.analyze(source.decode()).diagnostics == expected
    assert len(calls) == 4 and calls[-1] == source


@pytest.mark.parametrize("rendering", ["source", "syntax"])
def test_strict_json_and_spawned_bundle_preserve_original_recovered_expression(tmp_path, rendering):
    import hashlib
    import json

    from semclore.bundle import BundleReader
    from semclore.cli import main

    source = b"int f(int a,int b){\r\nreturn (a=combine(b,b),b=a,observe(b),a);\r\n}"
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
        assert (
            unit["source"].encode() == source
            and unit["source_hash"] == hashlib.sha256(source).hexdigest()
        )
        assert unit["start_byte"] == 0 and unit["end_byte"] == len(source)
        assert unit["start_line"] == 1 and unit["end_line"] == 3
        assert "|" not in unit["comparison_text"]
    (pair,) = report["pairs"]
    assert pair["primary_score"] == 1 and pair["clone_type"] == "T1"
