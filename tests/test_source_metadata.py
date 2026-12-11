"""Source-wide work must be bounded independently of the method count."""

import hashlib
import tracemalloc
from dataclasses import replace
from types import SimpleNamespace

import pytest
from hypothesis import given
from hypothesis import strategies as st

from semclore import engine
from semclore.extraction import LexicalSpan, TreeSitterExtractor
from semclore.normalization import Normalization
from semclore.parallel_extraction import SourceSettings
from semclore.source_lines import LFLineIndex


@pytest.fixture(params=["\n", " "], ids=["lf", "single-line"])
def measured_units(monkeypatch, request):
    work = dict(raw_hashes=0, lexical_visits=0, lf_scanned_bytes=0, rfind_search_bytes=0)

    class Bytes(bytes):
        def __getitem__(self, key):
            value = super().__getitem__(key)
            return Bytes(value) if isinstance(key, slice) else value

        def count(self, sub, *args):
            if sub == b"\n":
                work["lf_scanned_bytes"] += len(self)
            return super().count(sub, *args)

        def rfind(self, sub, *args):
            if sub in {b"\n", b"\r"}:
                work["rfind_search_bytes"] += args[1] if len(args) == 2 else len(self)
            return super().rfind(sub, *args)

    class Source(str):
        def encode(self, *args, **kwargs):
            return Bytes(super().encode(*args, **kwargs))

    newline = request.param
    source = Source(
        "class Example {"
        + newline
        + "".join(f"int f{i}() {{ return {i}; }}" + newline for i in range(4))
        + "}"
        + newline
    )
    raw = source.encode()
    parser = TreeSitterExtractor("java")
    analysis = parser.analyze(source)

    class Lexical(tuple):
        def __iter__(self):
            for span in super().__iter__():
                work["lexical_visits"] += 1
                yield span

    analysis = replace(analysis, lexical=Lexical(analysis.lexical))
    digest = engine.digest

    def measured(value):
        if value is raw:
            work["raw_hashes"] += 1
        return digest(value)

    monkeypatch.setattr(engine, "digest", measured)
    settings = SourceSettings(
        unit="method",
        encoding="utf-8",
        max_file_bytes=2_000_000,
        min_lines=1,
        max_lines=2500,
        include_nested=True,
        include_constructors=True,
        scope="full",
        normalization=Normalization(strip_comments=True),
        rendering="source",
        brace_style="separate",
        line_filter="none",
        parse_errors="skip-affected",
        classify=False,
    )
    units = engine.make_units(
        settings,
        "fixture",
        "Example.java",
        source,
        raw,
        SimpleNamespace(st_dev=1, st_ino=1),
        "java",
        analysis,
        [],
        dict(methods_extracted=0, methods_filtered=dict(nested=0, constructor=0, size=0)),
        extractor=parser,
    )
    assert len(units) == 4
    return work, len(analysis.lexical), bytes(raw), units


def test_physical_source_is_hashed_once(measured_units):
    work, _, _, _ = measured_units
    assert work["raw_hashes"] == 1


def test_lexical_ranges_are_indexed_once(measured_units):
    work, spans, _, _ = measured_units
    assert work["lexical_visits"] <= spans


def test_line_lookup_does_not_repeat_source_prefix_scans(measured_units):
    work, _, raw, units = measured_units
    assert work["lf_scanned_bytes"] <= 2 * len(raw)
    for unit in units:
        assert unit.start_line == raw[: unit.start_byte].count(b"\n") + 1
        assert unit.end_line == raw[: unit.end_byte - 1].count(b"\n") + 1
        assert unit.end_point_line == raw[: unit.end_byte].count(b"\n") + 1


def test_column_and_indentation_lookup_avoid_prefix_searches(measured_units):
    work, _, raw, _ = measured_units
    assert work["rfind_search_bytes"] <= 2 * len(raw)


@given(st.binary(max_size=100), st.booleans())
def test_index_matches_original_lf_and_indentation_positions(data, universal):
    index = LFLineIndex(data, universal_indentation=universal)
    for offset in range(len(data) + 1):
        start = data.rfind(b"\n", 0, offset) + 1
        assert index.line_at(offset) == data[:offset].count(b"\n") + 1
        assert index.column_at(offset) == offset - start
        if universal:
            start = max(start, data.rfind(b"\r", 0, offset) + 1)
        assert index.indentation_start(offset) == start


def test_comment_only_sources_do_not_construct_method_line_indexes(monkeypatch):
    from semclore import extraction

    def unwanted(*args, **kwargs):
        raise AssertionError("A source without methods needs no method line index")

    monkeypatch.setattr(extraction, "LFLineIndex", unwanted)
    analysis = TreeSitterExtractor("java").analyze("/* no methods */\n")
    assert not analysis.methods and not analysis.diagnostics


def test_one_whole_file_unit_needs_no_line_index(monkeypatch):
    def unwanted(*args, **kwargs):
        raise AssertionError("One whole-file unit needs only scalar endpoint metadata")

    monkeypatch.setattr(engine, "LFLineIndex", unwanted)
    source = "/* café */\nclass Example {}\n"
    settings = SourceSettings(
        unit="file",
        encoding="utf-8",
        max_file_bytes=2_000_000,
        min_lines=1,
        max_lines=2500,
        include_nested=True,
        include_constructors=True,
        scope="full",
        normalization=Normalization(),
        rendering="source",
        brace_style="separate",
        line_filter="none",
        parse_errors="skip-affected",
        classify=False,
    )
    units = engine.make_units(
        settings,
        "fixture",
        "Example.java",
        source,
        source.encode(),
        SimpleNamespace(st_dev=1, st_ino=1),
        "java",
        None,
        [],
        {},
    )
    assert len(units) == 1
    assert (units[0].start_line, units[0].end_line, units[0].end_point_line) == (1, 2, 3)
    assert units[0].end_column == 0


def test_line_index_storage_stays_within_per_position_budget():
    data = b"\n" * 20_000
    filename = LFLineIndex.__init__.__code__.co_filename
    started = not tracemalloc.is_tracing()
    if started:
        tracemalloc.start()
    try:
        before = tracemalloc.take_snapshot().filter_traces([tracemalloc.Filter(True, filename)])
        index = LFLineIndex(data, universal_indentation=True)
        after = tracemalloc.take_snapshot().filter_traces([tracemalloc.Filter(True, filename)])
        retained = sum(max(0, row.size_diff) for row in after.compare_to(before, "lineno"))
        assert index.line_at(len(data)) == len(data) + 1
        assert retained < 16 * len(data)
    finally:
        if started:
            tracemalloc.stop()


@pytest.mark.parametrize("newline", ["\n", "\r\n", "\r", "\r\r\n"])
@pytest.mark.parametrize("encoding", ["utf-8", "latin-1"])
@pytest.mark.parametrize("scope", ["full", "body"])
@pytest.mark.parametrize("unit", ["method", "file"])
@pytest.mark.parametrize(
    "language,dialect",
    [
        ("c", None),
        ("cpp", None),
        ("java", None),
        ("python", None),
        ("python", "python2"),
        ("python", "python3"),
    ],
)
def test_all_unit_records_match_linear_metadata_reference(
    monkeypatch, newline, encoding, scope, unit, language, dialect
):
    from semclore import extraction

    if language == "python":
        source = (
            '# café\ndef outer(n):\n    def inner(x):\n        return "café"\n    return inner(n)\n'
        )
    elif language == "java":
        source = '/* café */\nclass Example {\n  Example() {}\n  String f() { return "café"; }\n}\n'
    else:
        source = '/* café */\nconst char *f() {\n  return "café";\n}\nint g() { return 1; }\n'
    source = source.replace("\n", newline)
    raw = source.encode(encoding)
    settings = SourceSettings(
        unit=unit,
        encoding=encoding,
        max_file_bytes=2_000_000,
        min_lines=1,
        max_lines=2500,
        include_nested=True,
        include_constructors=True,
        scope=scope,
        normalization=Normalization(strip_comments=True, python_dialect=dialect),
        rendering="source",
        brace_style="separate",
        line_filter="none",
        parse_errors="skip-affected",
        classify=False,
    )

    def records():
        parser = TreeSitterExtractor(language, python_dialect=dialect)
        analysis = parser.analyze(source)
        assert not analysis.diagnostics and analysis.methods
        units = engine.make_units(
            settings,
            "fixture",
            "source",
            source,
            raw,
            SimpleNamespace(st_dev=1, st_ino=1),
            language,
            analysis,
            [],
            dict(methods_extracted=0, methods_filtered=dict(nested=0, constructor=0, size=0)),
            extractor=parser,
        )
        assert units
        for item in units:
            assert item.original_bytes_hash == hashlib.sha256(raw).hexdigest()
            assert item.source_hash == hashlib.sha256(item.source.encode("utf-8")).hexdigest()
        return list(engine._unit_records(units, True))

    actual = records()

    class LinearLines:
        def __init__(self, data, *, universal_indentation=False):
            self.data, self.universal = data, universal_indentation

        def line_at(self, offset):
            return self.data[:offset].count(b"\n") + 1

        def column_at(self, offset):
            return offset - (self.data.rfind(b"\n", 0, offset) + 1)

        def indentation_start(self, offset):
            start = self.data.rfind(b"\n", 0, offset) + 1
            return max(start, self.data.rfind(b"\r", 0, offset) + 1) if self.universal else start

    monkeypatch.setattr(engine, "LFLineIndex", LinearLines)
    monkeypatch.setattr(extraction, "LFLineIndex", LinearLines)
    # Force the original full-file lexical scan, retaining its containment test.
    monkeypatch.setattr(engine, "bisect_left", lambda starts, offset: 0)
    monkeypatch.setattr(engine, "bisect_right", lambda starts, offset: len(starts))
    assert actual == records()


@pytest.mark.parametrize("supplied", ["unordered", "zero-width", "reversed"])
def test_supplied_span_order_and_error_boundaries_match_full_scan(monkeypatch, supplied):
    source = "class Example { int f(){return 1;} int g(){return 2;} }"
    raw = source.encode()
    parser = TreeSitterExtractor("java")
    analysis = parser.analyze(source)
    lexical = analysis.lexical[::-1]
    if supplied != "unordered":
        end = analysis.methods[0].end
        lexical += (
            LexicalSpan(end, end, "comment")
            if supplied == "zero-width"
            else LexicalSpan(len(raw) + 1, end - 1, "comment"),
        )
    analysis = replace(analysis, lexical=lexical)
    settings = SourceSettings(
        unit="method",
        encoding="utf-8",
        max_file_bytes=2_000_000,
        min_lines=1,
        max_lines=2500,
        include_nested=True,
        include_constructors=True,
        scope="full",
        normalization=Normalization(strip_comments=True),
        rendering="source",
        brace_style="separate",
        line_filter="none",
        parse_errors="skip-affected",
        classify=False,
    )

    def result():
        diagnostics = []
        units = engine.make_units(
            settings,
            "fixture",
            "Example.java",
            source,
            raw,
            SimpleNamespace(st_dev=1, st_ino=1),
            "java",
            analysis,
            diagnostics,
            dict(methods_extracted=0, methods_filtered=dict(nested=0, constructor=0, size=0)),
            extractor=parser,
        )
        return list(engine._unit_records(units, True)), diagnostics

    actual = result()
    monkeypatch.setattr(engine, "bisect_left", lambda starts, offset: 0)
    monkeypatch.setattr(engine, "bisect_right", lambda starts, offset: len(starts))
    assert actual == result()
