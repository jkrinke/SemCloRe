"""Directive lookup must scale without changing opaque source boundaries."""

import re

import pytest
from hypothesis import given
from hypothesis import strategies as st

from semclore import rendering
from semclore.extraction import LexicalSpan
from semclore.normalization import Normalization


@pytest.mark.parametrize("language", ["c", "cpp"])
def test_directive_ranges_are_not_rescanned_for_every_tree_node(monkeypatch, language):
    source = (
        "int f(void) { int x=0;\n"
        + "".join(f"#line {i + 1}\nx++;\n" for i in range(4))
        + "return x; }\n"
    )
    visits = 0

    class Ranges(list):
        def __iter__(self):
            nonlocal visits
            for item in super().__iter__():
                visits += 1
                yield item

    original = rendering._directives

    def measured(data, spans):
        return Ranges(original(data, spans))

    monkeypatch.setattr(rendering, "_directives", measured)
    result = rendering.render_syntax(source, language, Normalization())
    assert sum(line.startswith("#line") for line in result.splitlines()) == 4
    assert visits <= 3 * 4


def test_protected_spans_are_not_rescanned_for_every_directive():
    comparisons = 0

    class Position(int):
        def __le__(self, other):
            nonlocal comparisons
            comparisons += 1
            return super().__le__(other)

    data = b"".join(b"/* note */\n#define A%d %d\n" % (i, i) for i in range(16))
    spans = tuple(
        LexicalSpan(Position(m.start()), m.end(), "comment")
        for m in re.finditer(rb"/\*.*?\*/", data)
    )
    assert len(rendering._directives(data, spans)) == 16
    assert comparisons <= 4 * len(spans)


@given(
    st.lists(st.tuples(st.integers(0, 40), st.integers(0, 40)), max_size=20),
    st.integers(0, 45),
    st.integers(0, 45),
)
def test_index_matches_linear_containment_for_arbitrary_order_and_overlap(ranges, a, b):
    intervals = [(min(x, y), max(x, y)) for x, y in ranges]
    start, end = min(a, b), max(a, b)
    assert rendering._RangeIndex(intervals).contains(start, end) == any(
        left <= start and end <= right for left, right in intervals
    )


def test_containment_endpoints_and_longer_earlier_intervals():
    index = rendering._RangeIndex([(12, 15), (0, 20), (5, 7)])
    assert index.contains(6, 12)
    assert index.contains(20, 20)
    assert not index.contains(20, 21)
    empty = rendering._RangeIndex([(3, 3)])
    assert empty.contains(3, 3)
    assert not empty.contains(3, 4)
    assert not rendering._RangeIndex([]).contains(0, 0)


@pytest.mark.parametrize("language", ["c", "cpp"])
@pytest.mark.parametrize("brace_style", ["separate", "attached-control"])
@pytest.mark.parametrize(
    "options",
    [
        Normalization(),
        Normalization(strip_comments=True),
        Normalization(strip_comments=True, identifiers="blind", literals=True),
        Normalization(identifiers="consistent", preserve_calls="all"),
    ],
)
def test_rendered_text_matches_original_linear_lookup(monkeypatch, language, brace_style, options):
    source = (
        "#define PLUS(x) ((x) + \\\n  1)\n"
        "int café(int x) {\n#ifdef FIRST\nreturn PLUS(x);\n#else\n"
        'const char *s = "/* literal */";\n/*\n#define HIDDEN 0\n*/\n'
        "#line 9\nif(x) { x = Call(x); } return x;\n#endif\n}\n"
    ).replace("\n", "\r\n")
    if language == "cpp":
        source += 'const char *s = R"tag(\n#define ALSO_HIDDEN 0\n)tag";\n'
    actual = rendering.render_syntax(source, language, options, brace_style=brace_style)

    class Linear:
        def __init__(self, ranges):
            self.ranges = list(ranges)

        def contains(self, start, end):
            return any(a <= start and end <= b for a, b in self.ranges)

    # Substitute the former lookup rule while sharing the parser, edits and
    # renderer. This compares full output, including opaque macro/literal text.
    monkeypatch.setattr(rendering, "_RangeIndex", Linear)
    expected = rendering.render_syntax(source, language, options, brace_style=brace_style)
    assert actual == expected
    assert "#ifdef " in actual and "#else" in actual and "#endif" in actual
