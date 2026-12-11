"""Keep include-whitespace compatibility separate from original source evidence."""

import pytest

from semclore.extraction import TreeSitterExtractor
from semclore.include_whitespace import include_whitespace_view


@pytest.mark.parametrize("language", ["c", "cpp"])
def test_include_trailing_space_is_not_a_source_parse_failure(language):
    source = "#include <stdio.h> \nint f(void) { return 1; }\n"
    analysis = TreeSitterExtractor(language).analyze(source)
    assert not analysis.diagnostics
    assert [method.name for method in analysis.methods] == ["f"]


@pytest.mark.parametrize("language", ["c", "cpp"])
@pytest.mark.parametrize("newline", ["\n", "\r\n", "\r\r\n"])
@pytest.mark.parametrize("tail", [" ", "\t", " \t  "])
@pytest.mark.parametrize("header", ["<stdio.h>", '"header.h"', "HEADER", "H(HEADER)"])
def test_complete_include_paths_keep_original_method_and_lexical_spans(
    language, newline, tail, header
):
    source = (
        "// café\n/* leading */ #include " + header + " /* retained */" + tail + "\n"
        'int f(void) { const char *s = "café"; return 1; }\n'
    ).replace("\n", newline)
    raw = source.encode()
    parser = TreeSitterExtractor(language)
    analysis = parser.analyze(source)
    assert not analysis.diagnostics
    (method,) = analysis.methods
    assert method.start == raw.index(b"int f")
    assert method.end == raw.rindex(b"}") + 1
    assert method.start_line == raw[: method.start].count(b"\n") + 1
    assert method.end_line == raw[: method.end - 1].count(b"\n") + 1
    atoms = [raw[span.start : span.end] for span in analysis.lexical]
    assert b"/* retained */" in atoms
    assert '"café"'.encode() in atoms
    assert parser.metadata["adapter_version"] == ("23" if language == "cpp" else "7")


@pytest.mark.parametrize("prefix", ["", "\xef\xbb\xbf", "/* first\nlast */ "])
def test_include_whitespace_at_eof_has_an_aligned_implicit_terminator(prefix):
    # The byte-valued prefix exercises a UTF-8 BOM without decoding it as Latin-1.
    data = prefix.encode("latin-1") + b'#include "header.h" \t'
    parser = TreeSitterExtractor("cpp")
    root = parser.parser.parse(data).root_node
    view = include_whitespace_view(data, root)
    assert view is not None and len(view) == len(data)
    assert all(
        left == right or left in b" \t" and right == 10
        for left, right in zip(data, view, strict=True)
    )
    assert not parser.parse(data).root_node.has_error


@pytest.mark.parametrize(
    "source",
    [
        '#include "unterminated \n',
        "#include <stdio.h> junk \n",
        "#include \n",
        "int x; #include <stdio.h> \n",
        "int x;\\\n#include <stdio.h> \n",
        'const char *s = "broken\n#include <stdio.h> \n',
        "#include_next <stdio.h> \n",
        '#include H("header.h") \n',  # A separate grammar limitation, even without spaces.
        "#include <stdio.h>",  # No whitespace: outside this compatibility case.
    ],
)
def test_incomplete_or_non_directive_context_does_not_trigger_a_retry(source):
    parser = TreeSitterExtractor("cpp")
    data = source.encode()
    root = parser.parser.parse(data).root_node
    assert include_whitespace_view(data, root) is None
    assert parser.parse(data).root_node.has_error == root.has_error


def test_retry_keeps_unrelated_errors_and_opaque_literal_contents():
    source = (
        "#include <stdio.h> \t\n"
        'const char *s = R"tag(first\n#include <wrong> \t\nlast)tag";\n'
        "int broken( {\n"
    )
    raw = source.encode()
    parser = TreeSitterExtractor("cpp")
    analysis = parser.analyze(source)
    assert analysis.diagnostics
    assert not any(d["node_type"] == "preproc_include" for d in analysis.diagnostics)
    assert all(
        d["start_line"] == raw[: d["start_byte"]].count(b"\n") + 1 for d in analysis.diagnostics
    )
    literal = next(span for span in analysis.lexical if span.kind == "STR")
    assert raw[literal.start : literal.end] == b'R"tag(first\n#include <wrong> \t\nlast)tag"'


def test_clean_or_upstream_fixed_parsers_do_not_retry():
    parser = TreeSitterExtractor("cpp")
    native = parser.parser
    calls = []

    class FixedParser:
        def parse(self, data):
            calls.append(data)
            # Simulate a fixed grammar with an equal-width, already-accepted
            # CRLF view. The adapter must trust a clean result and do no retry.
            return native.parse(data.replace(b"> \n", b">\r\n"))

    parser.parser = FixedParser()
    data = b"#include <stdio.h> \nint f(void){return 1;}\n"
    assert not parser.parse(data).root_node.has_error
    assert calls == [data]


def test_many_includes_require_at_most_one_additional_parse():
    parser = TreeSitterExtractor("cpp")
    native = parser.parser
    calls = []

    class MeasuredParser:
        def parse(self, data):
            calls.append(data)
            return native.parse(data)

    parser.parser = MeasuredParser()
    data = b"#include <stdio.h> \t\n" * 128 + b"int f(void){return 1;}\n"
    assert not parser.parse(data).root_node.has_error
    assert len(calls) == 2
    assert len(calls[0]) == len(calls[1]) == len(data)


def test_retry_releases_the_first_tree_before_allocating_another():
    import weakref

    parser = TreeSitterExtractor("cpp")
    native = parser.parser
    first = []

    class OwnedTree:
        def __init__(self, tree):
            self.root_node = tree.root_node

    class MeasuredParser:
        def parse(self, data):
            if not first:
                tree = OwnedTree(native.parse(data))
                first.append(weakref.ref(tree))
                return tree
            assert first[0]() is None, "Do not retain two complete native trees during retry"
            return native.parse(data)

    parser.parser = MeasuredParser()
    assert not parser.parse(b"#include <stdio.h> \n").root_node.has_error


@pytest.mark.parametrize("language", ["c", "cpp"])
def test_strict_cli_preserves_source_hash_spans_and_syntax_directives(tmp_path, language):
    import hashlib
    import json

    from semclore.cli import main

    # An empty synthetic header makes this valid preprocessing within a function.
    # The test checks original directive bytes, not expansion of a system header.
    (tmp_path / "header.h").write_text("")
    source = 'int f(void) {\n#include "header.h" \t\nreturn 1;\n}\n'
    path = tmp_path / ("fixture." + language)
    path.write_bytes(source.encode())
    output = tmp_path / "report"
    assert (
        main(
            [
                "extract",
                str(path),
                "--force-language",
                language,
                "--min-lines",
                "1",
                "--parse-errors",
                "strict",
                "--profile",
                "comments",
                "--layout-literals",
                "normalize",
                "--render",
                "syntax",
                "--threshold",
                "1",
                "--format",
                "json",
                "--output",
                str(output),
            ]
        )
        == 0
    )
    report = json.loads((output / "results.json").read_text())
    (unit,) = report["units"]
    original = source.encode()[unit["start_byte"] : unit["end_byte"]]
    assert unit["source"].encode() == original
    assert unit["source_hash"] == hashlib.sha256(original).hexdigest()
    assert '#include "header.h" \t' in unit["comparison_text"]
    assert not report["diagnostics"]


@pytest.mark.parametrize("language", ["c", "cpp"])
@pytest.mark.parametrize("rendering", ["source", "syntax"])
@pytest.mark.parametrize("unit", ["method", "file"])
def test_classification_and_parallel_bundle_keep_the_same_original_records(
    tmp_path, language, rendering, unit
):
    import json

    from semclore.bundle import BundleReader
    from semclore.cli import main

    inputs = tmp_path / "inputs"
    inputs.mkdir()
    for name in ("a", "b"):
        (inputs / (name + "." + language)).write_text(
            'int f(void){\n#include "header.h" \t\nreturn 1;\n}\n'
        )
    results = []
    for fmt, workers in (("json", "1"), ("bundle", "2")):
        output = tmp_path / fmt
        assert (
            main(
                [
                    "detect",
                    str(inputs),
                    "--force-language",
                    language,
                    *(["--file"] if unit == "file" else []),
                    "--min-lines",
                    "1",
                    "--parse-errors",
                    "strict",
                    "--profile",
                    "comments",
                    "--layout-literals",
                    "normalize",
                    "--render",
                    rendering,
                    "--primary",
                    "exact",
                    "--threshold",
                    "1",
                    "--secondary",
                    "nicad-lcs",
                    "--classify-clones",
                    "--groups",
                    "none",
                    "--no-include-source",
                    "--workers",
                    workers,
                    "--extraction-workers",
                    workers,
                    "--format",
                    fmt,
                    "--output",
                    str(output),
                ]
            )
            == 0
        )
        if fmt == "json":
            report = json.loads((output / "results.json").read_text())
            assert report["run"]["status"] == "complete"
            data = {kind: report[kind] for kind in ("units", "pairs", "diagnostics")}
        else:
            reader = BundleReader(output)
            assert reader.manifest["run"]["status"] == "complete"
            data = {kind: list(reader.records(kind)) for kind in ("units", "pairs", "diagnostics")}
        assert len(data["units"]) == 2 and not data["diagnostics"]
        (pair,) = data["pairs"]
        assert pair["clone_type"] == "T1"
        assert pair["secondary_scores"]["nicad-lcs"] == 0
        results.append(data)
    assert results[0] == results[1]
