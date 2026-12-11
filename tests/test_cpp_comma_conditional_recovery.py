"""Paired-close recovery in an original conditional alternative."""

import weakref
from types import SimpleNamespace

import pytest

from semclore.classification import CloneClassifier
from semclore.extraction import TreeSitterExtractor, _syntax_diagnostics
from semclore.normalization import Normalization, normalize
from semclore.rendering import render_syntax


def test_balanced_conditional_alternative_is_recovered():
    source = "int f(int x,int y){return x?y:(x=f(x,y),y=f(x,y),x);}"
    analysis = TreeSitterExtractor("cpp").analyze(source)
    assert not analysis.diagnostics
    assert len(analysis.methods) == 1


@pytest.mark.parametrize("prefix", ["x?y:", "!x?y:!y?x:x<=y?x:", "x?f(x,y):"])
@pytest.mark.parametrize("newline", ["\n", "\r\n", "\r\r\n"])
@pytest.mark.parametrize("suffix", ["x", "f(x,y)"])
def test_original_conditional_roles_and_representations_match_c(prefix, newline, suffix):
    source = (
        "/* café */\nint f(int x,int y){\nreturn "
        + prefix
        + "(x=f(x,y),/* a,b) */y=f(x,y),"
        + suffix
        + ");\n}"
    ).replace("\n", newline)
    cpp, c = TreeSitterExtractor("cpp"), TreeSitterExtractor("c")
    actual, reference = cpp.analyze(source), c.analyze(source)
    assert not actual.diagnostics and not reference.diagnostics
    assert actual.methods == reference.methods and actual.lexical == reference.lexical
    options = Normalization(strip_comments=True, identifiers="consistent", literals=True)
    assert normalize(source, "cpp", options, lexical_spans=actual.lexical) == normalize(
        source, "c", options, lexical_spans=reference.lexical
    )
    assert render_syntax(source, "cpp", options) == render_syntax(source, "c", options)
    sequences = []
    for language, parser, analysis in [("cpp", cpp, actual), ("c", c, reference)]:
        classifier = CloneClassifier()
        classifier.prepare_file(
            source,
            language,
            parser,
            analysis,
            [SimpleNamespace(id="f", start_byte=0, end_byte=len(source.encode()))],
        )
        sequences.append(classifier.sequences["f"][1:])
    assert sequences[0] == sequences[1]


@pytest.mark.parametrize(
    "source",
    [
        "int f(int x,int y){return x?y:(0=f(x,y),y=f(x,y),x);}",
        "int f(int x,int y){return x?y:(x=f(x,y),y=,x);}",
        "int f(int x,int y){return x?y:(x=f(x,y),,y=f(x,y),x);}",
        "int f(int x,int y){return x?y:(x=f(x,y),y=f(x,y),x;}",
        "int f(int x,int y){return x?y:(x=f(x,y),y=f(x,y),x));}",
        "int f(int x,int y){return x?:(x=f(x,y),y=f(x,y),x);}",
        "int f(int x,int y){return x?y:(x=f(x,y),y=f(x,y),x);}int broken( {",
        "int f(int x,int y){return x?y:(x=f(x,y),y=(y=1,2),x);}",
        "int f(int x,int y){return x?y:(x=f(x,y),y=[](){return 1;}(),x);}",
        "int f(int*a,int x){return (a[x^(1<<x))];}",
        "int f(int x,int y){return x?y:(x=f<int>(x,y),y=f<int>(x,y),x);}",
    ],
)
def test_invalid_or_unsupported_sources_keep_exact_native_diagnostics(source):
    parser = TreeSitterExtractor("cpp")
    data = source.encode()
    expected = _syntax_diagnostics(parser.parser.parse(data).root_node, data, "cpp")
    assert expected
    assert parser.analyze(source).diagnostics == expected


@pytest.mark.parametrize("atom", [r'"),a,b"', r'R"tag(a,b)(;)tag"', r'u8"café),"'])
def test_conditional_prefix_and_components_keep_opaque_literals(atom):
    source = f"int f(int x,int y){{return check({atom})?y:(x=f(x,y),y=use({atom},y),x);}}"
    cpp, c = TreeSitterExtractor("cpp").analyze(source), TreeSitterExtractor("c").analyze(source)
    assert not cpp.diagnostics
    if not atom.startswith('R"'):
        assert cpp.lexical == c.lexical and cpp.methods == c.methods
    else:
        # C has no raw-string syntax; check the independently known original
        # atom spans directly instead of treating that grammar as an oracle.
        data = source.encode()
        assert (
            sum(data[t.start : t.end] == atom.encode() for t in cpp.lexical if t.kind == "STR") == 2
        )
        assert len(cpp.methods) == 1 and cpp.methods[0].end == len(data)


def test_old_and_new_contexts_share_a_batch_and_release_native_trees():
    parser = TreeSitterExtractor("cpp")
    native = parser.parser
    previous = []
    calls = []

    class Tree:
        def __init__(self, tree):
            self.root_node = tree.root_node

    class Measured:
        def parse(self, data):
            assert not previous or previous[-1]() is None
            tree = Tree(native.parse(data))
            previous.append(weakref.ref(tree))
            calls.append(data)
            return tree

    parser.parser = Measured()
    source = (
        b"int f(int x,int y){for((x=f(x,y),y=x);x;--x){}return x?y:(x=f(x,y),y=f(x,y),x);}" * 64
    )
    assert not parser.parse(source).root_node.has_error
    assert len(calls) == 3
    # Only parser-view separators change; all calls retain their original commas.
    assert b"f(x,y)" in calls[-1] and len(calls[-1]) == len(source)


@pytest.mark.parametrize("before,after", [(b"x?y:", b"0?y:"), (b"return", b"throw ")])
def test_changed_ancestor_prefix_is_rejected(before, after):
    parser = TreeSitterExtractor("cpp")
    native = parser.parser
    source = b"int f(int x,int y){return x?y:(x=f(x,y),y=f(x,y),x);}"
    expected = _syntax_diagnostics(native.parse(source).root_node, source, "cpp")
    calls = []

    class Changed:
        def parse(self, data):
            calls.append(data)
            if b"|" in data and b"__SemCloReCommaValidation" not in data:
                data = data.replace(before, after)
            return native.parse(data)

    parser.parser = Changed()
    assert parser.analyze(source.decode()).diagnostics == expected
    assert len(calls) == 4 and calls[-1] == source


def test_existing_return_recovery_composes_with_conditional_alternative():
    source = (
        "int f(int x,int y){return x?x=f(x,y),y=x,x:(x=f(x,y),y=x,x);}"
        "int g(int x,int y){return x?y:(x=f(x,y),y=f(x,y),x);}"
    )
    assert not TreeSitterExtractor("cpp").analyze(source).diagnostics


@pytest.mark.parametrize("rendering", ["source", "syntax"])
def test_strict_json_and_spawned_bundle_preserve_conditional_alternative(tmp_path, rendering):
    import hashlib
    import json

    from semclore.bundle import BundleReader
    from semclore.cli import main

    source = b"int f(int a,int b){\r\nreturn a?b:(a=combine(b,b),b=combine(a,b),a);\r\n}"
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
