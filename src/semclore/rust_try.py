"""Explicit, removable try!-macro compatibility; no Rust edition inference.

The parser-only identifier _ry has exactly the original keyword's byte width.
A complete clean parse and matching macro-name spans are required; consumers
always read original try bytes, including during normalization/classification.
"""

import re
from bisect import bisect_right

from semclore.rust_whitespace import parse_rust_whitespace, prepare_rust_whitespace

_PATTERN = re.compile(rb"(?<![\w#\x80-\xff])try(?=[ \t\r\n]*!)")


def _walk(root):
    pending = [root]
    while pending:
        node = pending.pop()
        yield node
        pending.extend(reversed(node.children))


def prepare_rust_try(data, root, lexical):
    """Detach eligible name positions without retaining the failed native tree.

    Macro token trees are opaque Rust token streams, not parsed call sites. They
    and complete native literal/comment atoms must never authorize a replacement.
    Merge nested shields before indexed containment checks.
    """
    if not root.has_error:
        return ()
    ranges = [(s.start, s.end) for s in lexical(root) if s.kind in {"STR", "comment"}]
    ranges.extend((n.start_byte, n.end_byte) for n in _walk(root) if n.type == "token_tree")
    merged: list[tuple[int, int]] = []
    for lo, hi in sorted(ranges):
        if merged and lo <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(hi, merged[-1][1]))
        else:
            merged.append((lo, hi))
    starts = [lo for lo, _ in merged]
    positions = []
    for match in _PATTERN.finditer(data):
        index = bisect_right(starts, match.start()) - 1
        if index >= 0 and match.start() < merged[index][1]:
            continue
        positions.append(match.start())
    return tuple(positions)


def _matches(tree, positions):
    """Keep native candidate nodes scoped before any original-source fallback."""
    expected = set(positions)
    for node in _walk(tree.root_node):
        if node.type != "macro_invocation":
            continue
        name = node.child_by_field_name("macro")
        while name is not None and name.child_by_field_name("name") is not None:
            name = name.child_by_field_name("name")
        if name is not None and name.type == "identifier" and name.end_byte == name.start_byte + 3:
            expected.discard(name.start_byte)
    return not expected


def parse_rust_try(parser, data, positions, lexical):
    """Compose explicit name compatibility with default macro-gap compatibility.

    Both helpers return original-coordinate nodes. An unrelated remaining error
    restores the original parse and its diagnostics; no partial repaired tree is
    treated as complete. No source file, macro body or edition label is changed.
    """
    view = bytearray(data)
    for position in positions:
        view[position] = ord("_")
    raw = bytes(view)
    tree = parser.parse(raw)
    edits = prepare_rust_whitespace(raw, tree.root_node, lexical)
    if edits:
        del tree
        tree = parse_rust_whitespace(parser, raw, edits)
    if not tree.root_node.has_error and _matches(tree, positions):
        return tree
    del tree
    return parser.parse(data)
