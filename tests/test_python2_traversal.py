"""Wide Python 2 syntax trees must not repeatedly search sibling lists."""

import re

import pytest

from semclore import python_dialects


@pytest.mark.parametrize("size", [256, 1024])
def test_wide_python2_tree_has_bounded_sibling_searches_and_exact_spans(monkeypatch, size):
    source = "values = [u'é', " + ", ".join(map(str, range(size))) + "] # café\r\n"
    searched = 0
    parse = python_dialects._parse2

    class CountedChildren(list):
        def index(self, value):
            nonlocal searched
            result = super().index(value)
            searched += result + 1
            return result

    def counted_parse(text):
        tree = parse(text)
        pending = [tree]
        while pending:
            node = pending.pop()
            if hasattr(node, "children"):
                node.children = CountedChildren(node.children)
                pending.extend(node.children)
        return tree

    monkeypatch.setattr(python_dialects, "_parse2", counted_parse)
    spans = python_dialects.python2_spans(source)
    raw = source.encode()
    assert [(s.start, s.end) for s in spans if s.kind == "NUM"] == [
        match.span() for match in re.finditer(rb"\b[0-9]+\b", raw)
    ]
    assert [(s.kind, raw[s.start : s.end]) for s in spans if s.kind != "NUM"] == [
        ("identifier", b"values"),
        ("STR", "u'é'".encode()),
        ("comment", "# café".encode()),
    ]
    # Count inspected siblings instead of wall time, independent of host load.
    assert searched <= 8 * size, f"Scanned {searched} siblings for {size} numbers"
