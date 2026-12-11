"""Removable Rust macro-spacing compatibility with original-coordinate nodes.

Upstream PR297 separates macro_rules/! and $/name in the grammar. Until a fixed
release is available, only those diagnosed, whitespace-separated atoms are parsed
compactly. Original bytes remain the sole extraction and comparison source.
"""

import re
from bisect import bisect_left
from dataclasses import dataclass

from semclore.source_coordinates import DeletedCoordinates as _Coordinates
from semclore.source_coordinates import ProjectedTree as _Tree

_PATTERN = re.compile(
    rb"(?<![\w\x80-\xff])macro_rules(?P<bang>[ \t\r\n\f]+)!"
    rb"|\$(?P<name>[ \t\r\n\f]+)[A-Za-z_]\w*(?![\w\x80-\xff])"
)


def _walk(root):
    pending = [root]
    while pending:
        node = pending.pop()
        yield node
        pending.extend(reversed(node.children))


@dataclass(frozen=True)
class _Edit:
    start: int
    end: int
    atom_start: int
    atom_end: int
    kind: str


def prepare_rust_whitespace(data, root, lexical):
    """Detach candidate gaps without keeping any failed native tree alive.

    Native literal/comment atoms shield apparent macro syntax inside their text.
    Reject a match touching a shield, not just one starting inside it. Unicode
    names and comment-separated atoms remain outside this narrow compatibility.
    """
    if not root.has_error:
        return ()
    protected = sorted((s.start, s.end) for s in lexical(root) if s.kind in {"STR", "comment"})
    starts = [lo for lo, _ in protected]
    edits = []
    for match in _PATTERN.finditer(data):
        index = bisect_left(starts, match.end()) - 1
        if index >= 0 and protected[index][1] > match.start():
            continue
        group = "bang" if match.group("bang") is not None else "name"
        lo, hi = match.span(group)
        edits.append(
            _Edit(
                lo,
                hi,
                match.start(),
                match.end(),
                "macro_rules!" if group == "bang" else "metavariable",
            )
        )
    return tuple(edits)


def _matches(tree, coordinates, edits):
    """Require every compacted gap to lie in the intended native grammar atom."""
    expected = {(e.atom_start, e.atom_end, e.kind) for e in edits}
    for node in _walk(tree.root_node):
        if node.type in {"macro_rules!", "metavariable"}:
            expected.discard(
                (coordinates.start(node.start_byte), coordinates.end(node.end_byte), node.type)
            )
    return not expected


def parse_rust_whitespace(parser, data, edits):
    """Retry once; otherwise reparse original bytes with original diagnostics.

    Removal is confined to the two grammar atoms, not general whitespace
    normalisation. No native offset may reach a downstream source slice without
    mapping back to the original snapshot. Candidate nodes remain scoped inside
    _matches so failed retries release both tree handles and nodes before fallback.
    """
    parts, position = [], 0
    for edit in edits:
        parts.append(data[position : edit.start])
        position = edit.end
    parts.append(data[position:])
    view = b"".join(parts)
    coordinates = _Coordinates(data, edits)
    tree = parser.parse(view)
    if not tree.root_node.has_error and _matches(tree, coordinates, edits):
        return _Tree(tree, coordinates)
    del tree
    return parser.parse(data)
