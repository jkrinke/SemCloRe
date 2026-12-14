"""Original literal bytes remain authoritative across a parser-only splice view."""

import pytest

from semclore.extraction import TreeSitterExtractor
from semclore.normalization import Normalization, normalize
from semclore.rendering import render_syntax


@pytest.mark.parametrize("language", ["c", "cpp"])
def test_crlf_string_continuation_does_not_hide_a_method(language):
    source = 'int f(void) { return "a\\\r\nb"[0]; }\r\n'
    analysis = TreeSitterExtractor(language).analyze(source)
    assert not analysis.diagnostics
    assert [method.name for method in analysis.methods] == ["f"]
    assert normalize(source, language, Normalization()) == source
    escaped = '"a\\\r\nb"'.replace("\\", "\\\\").replace("\r", "\\r").replace("\n", "\\n")
    assert escaped in render_syntax(source, language, Normalization())


@pytest.mark.parametrize("language", ["c", "cpp"])
@pytest.mark.parametrize("prefix", ["", "L", "u", "U", "u8"])
def test_prefixed_literals_keep_original_utf8_and_lf_spans(language, prefix):
    literal = prefix + '"café\\\r\n  next\\\r\nlast"'
    source = "// café\r\nint f(void){return " + literal + "[0];}\r\nint g(void){return 2;}\r\n"
    raw = source.encode()
    parser = TreeSitterExtractor(language)
    analysis = parser.analyze(source)
    assert not analysis.diagnostics
    assert [m.name for m in analysis.methods] == ["f", "g"]
    for m in analysis.methods:
        assert m.start_line == raw[: m.start].count(b"\n") + 1
        assert m.end_line == raw[: m.end - 1].count(b"\n") + 1
        assert raw[m.body_start : m.body_end].startswith(b"{")
    assert literal.encode() in [raw[s.start : s.end] for s in analysis.lexical if s.kind == "STR"]
    assert parser.metadata["adapter_version"] == ("24" if language == "cpp" else "7")


@pytest.mark.parametrize("language", ["c", "cpp"])
@pytest.mark.parametrize("slashes", [1, 2, 3, 4, 5])
def test_backslash_runs_are_validated_after_original_phase_two_splicing(language, slashes):
    literal = '"a' + "\\" * slashes + '\r\nb"'
    source = "int f(void){return " + literal + "[0];}"
    parser = TreeSitterExtractor(language)
    result = parser.analyze(source)
    assert not result.diagnostics
    assert literal.encode() in [
        source.encode()[s.start : s.end] for s in result.lexical if s.kind == "STR"
    ]


@pytest.mark.parametrize("language", ["c", "cpp"])
@pytest.mark.parametrize(
    "source",
    [
        'int f(){return "a\\\r\nb\nc"[0];}',  # Unescaped logical newline.
        'int f(){return "a\\\\\r\n"[0];}',  # Splicing leaves an escaped closing quote.
        'int f(){return "a\\\r\nb[0];}',  # Missing closing quote.
        'int f(){return "a\\\r\nb"[0];} int x=;',  # Unrelated source error.
        'int f(){return "a\r\nb"[0];}',  # No continuation backslash.
        'int f(){return "a\\ \r\nb"[0];}',  # Horizontal gap is not this splice.
    ],
)
def test_unrelated_or_invalid_syntax_keeps_original_diagnostics(language, source):
    from semclore.extraction import _syntax_diagnostics

    parser = TreeSitterExtractor(language)
    raw = source.encode()
    expected = _syntax_diagnostics(parser.parser.parse(raw).root_node, raw, language)
    # Clean raw parses stay clean even where a compiler would reject the spelling;
    # the adapter is not a general string-validity checker.
    assert parser.analyze(source).diagnostics == expected


@pytest.mark.parametrize("language", ["c", "cpp"])
def test_opaque_contexts_are_never_reinterpreted(language):
    from semclore.c_crlf_splices import prepare_c_crlf_splices

    source = '// "a\\\r\nb"\r\n/* "x\\\r\ny" */\r\nint f(){return 1;}'
    if language == "cpp":
        source += 'const char *s=R"tag(a\\\r\nb)tag";'
    parser = TreeSitterExtractor(language)
    raw = source.encode()
    assert prepare_c_crlf_splices(raw, parser.parser.parse(raw).root_node) == ()
    result = parser.analyze(source)
    assert not result.diagnostics
    assert normalize(source, language, Normalization()) == source


def test_clean_and_upstream_fixed_parses_bypass_the_retry():
    parser = TreeSitterExtractor("c")
    native = parser.parser
    calls = []

    class FixedParser:
        def parse(self, data):
            calls.append(data)
            return native.parse(data.replace(b"\\\r\n", b" \\\n"))

    parser.parser = FixedParser()
    raw = b'int f(){return "a\\\r\nb"[0];}'
    assert not parser.parse(raw).root_node.has_error
    assert calls == [raw]


def test_batched_literal_proofs_use_three_parses_regardless_of_literal_count():
    parser = TreeSitterExtractor("cpp")
    native = parser.parser
    calls = []

    class CountedParser:
        def parse(self, data):
            calls.append(data)
            return native.parse(data)

    parser.parser = CountedParser()
    source = "\n".join(f'int f{i}(){{return "a\\\r\nb"[0];}}' for i in range(100))
    result = parser.analyze(source)
    assert not result.diagnostics and len(result.methods) == 100
    assert len(calls) == 3
    # Every real source LF stays at its original position in the full retry.
    assert [i for i, b in enumerate(calls[0]) if b == 10] == [
        i for i, b in enumerate(calls[2]) if b == 10
    ]
    assert len(calls[0]) == len(calls[2])


def test_rejected_candidate_atom_bounds_restore_original_tree():
    parser = TreeSitterExtractor("c")
    native = parser.parser
    calls = []
    raw = b'int f(){return "a\\\r\nb"[0];}'

    class WrongBoundsParser:
        def parse(self, data):
            calls.append(data)
            if len(calls) == 3:
                return native.parse(b'int f(){return "X"[0];}')
            return native.parse(data)

    parser.parser = WrongBoundsParser()
    assert parser.parse(raw).root_node.has_error
    assert len(calls) == 4 and calls[-1] == raw


def test_failed_full_tree_and_literal_batch_are_released_before_next_parse():
    import weakref

    parser = TreeSitterExtractor("cpp")
    native = parser.parser
    previous = []

    class OwnedTree:
        def __init__(self, tree):
            self.root_node = tree.root_node

    class MeasuredParser:
        def parse(self, data):
            assert all(ref() is None for ref in previous)
            tree = OwnedTree(native.parse(data))
            previous.append(weakref.ref(tree))
            return tree

    parser.parser = MeasuredParser()
    assert not parser.parse(b'int f(){return "a\\\r\nb"[0];}').root_node.has_error


@pytest.mark.parametrize("language", ["c", "cpp"])
def test_include_whitespace_and_literal_splices_share_original_coordinates(language):
    source = '#include <stddef.h> \t\r\nint f(){return "a\\\r\nb"[0];}'
    assert not TreeSitterExtractor(language).analyze(source).diagnostics


@pytest.mark.parametrize("language", ["c", "cpp"])
@pytest.mark.parametrize("rendering", ["source", "syntax"])
def test_serial_json_and_spawn_bundle_keep_original_spans_scores_and_classification(
    tmp_path, language, rendering
):
    import hashlib
    import json

    from semclore.bundle import BundleReader
    from semclore.cli import main

    inputs = tmp_path / "inputs"
    inputs.mkdir()
    source = '// café\r\nint f(void){return "a\\\r\nb"[0];}\r\n'
    raw = source.encode()
    for name in ("a", "b"):
        (inputs / (name + "." + language)).write_bytes(raw)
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
                    "--min-lines",
                    "1",
                    "--parse-errors",
                    "strict",
                    "--render",
                    rendering,
                    "--primary",
                    "exact",
                    "--threshold",
                    "1",
                    "--secondary",
                    "nicad-lcs",
                    "--classify-clones",
                    "--no-include-source",
                    "--groups",
                    "none",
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
            records = {k: report[k] for k in ("units", "pairs", "diagnostics")}
        else:
            reader = BundleReader(output)
            records = {k: list(reader.records(k)) for k in ("units", "pairs", "diagnostics")}
        assert len(records["units"]) == 2 and not records["diagnostics"]
        for unit in records["units"]:
            assert unit["original_bytes_hash"] == hashlib.sha256(raw).hexdigest()
            assert (
                unit["source_hash"]
                == hashlib.sha256(raw[unit["start_byte"] : unit["end_byte"]]).hexdigest()
            )
        (pair,) = records["pairs"]
        assert pair["primary_score"] == 1 and pair["secondary_scores"]["nicad-lcs"] == 0
        assert pair["clone_type"] == "T1"
        results.append(records)
    assert results[0] == results[1]


@pytest.mark.parametrize("language", ["c", "cpp"])
def test_original_atom_fragment_rejection_preserves_diagnostics(language):
    from semclore.extraction import _syntax_diagnostics

    source = 'int f(){return "a\\\r\n\\uX"[0];}'
    parser = TreeSitterExtractor(language)
    raw = source.encode()
    expected = _syntax_diagnostics(parser.parser.parse(raw).root_node, raw, language)
    assert expected and parser.analyze(source).diagnostics == expected


def test_quote_scan_does_not_cross_logical_newlines_or_accept_non_string_openers():
    from semclore.c_crlf_splices import _literal_end

    assert _literal_end(b'R"tag(a\\\r\nb)tag"', 0) is None
    assert _literal_end(b'"a\\\r\nb\nc"', 0) is None
    assert _literal_end(b'"a\\\r\nb', 0) is None
    atom = b'"a\\\r\n\\"quoted\\"\\\r\nend"'
    assert _literal_end(atom + b"; trailing", 0) == len(atom)
