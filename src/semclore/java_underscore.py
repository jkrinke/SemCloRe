"""Explicit underscore-identifier compatibility without Java version inference.

A same-width parser-only identifier avoids the grammar's reserved/unnamed token.
Original source bytes supply names, tokens, hashes and report coordinates. This
is not Java 8 validation; modern unnamed-pattern/lambda contexts stay untouched.
"""

from bisect import bisect_right


def _walk(root):
    pending = [root]
    while pending:
        node = pending.pop()
        yield node
        pending.extend(reversed(node.children))


def _unsupported(node):
    """Do not reinterpret modern patterns or forbidden lambda parameters as names."""
    ancestor = node.parent
    while ancestor is not None:
        if ancestor.type.endswith("_pattern") or ancestor.type == "pattern":
            return True
        if ancestor.type == "lambda_expression":
            parameters = ancestor.child_by_field_name("parameters")
            # Unexpected native field shape cannot establish an ordinary name;
            # reject the whole context rather than guessing parameter ownership.
            if parameters is None or parameters.start_byte <= node.start_byte < parameters.end_byte:
                return True
        ancestor = ancestor.parent
    return False


def prepare_java_underscore(data, root, lexical):
    """Detach exposed single-byte underscore tokens, shielding literals/comments.

    Even clean trees can classify variable declarations as underscore_pattern,
    leaving identifier normalization inconsistent with references. Active mode
    therefore checks clean sources too; disabled mode never invokes this helper.
    Escaped spellings and larger identifiers are deliberately not rewritten.
    """
    protected = sorted((s.start, s.end) for s in lexical(root) if s.kind in {"STR", "comment"})
    starts = [lo for lo, _ in protected]
    positions = []
    for node in _walk(root):
        if node.children or data[node.start_byte : node.end_byte] != b"_":
            continue
        index = bisect_right(starts, node.start_byte) - 1
        if index >= 0 and node.start_byte < protected[index][1]:
            continue
        if _unsupported(node):
            return ()
        positions.append(node.start_byte)
    return tuple(positions)


def _matches(tree, positions):
    """Require every replaced token to be an ordinary original-coordinate name."""
    expected = set(positions)
    for node in _walk(tree.root_node):
        if node.start_byte not in expected or node.end_byte != node.start_byte + 1:
            continue
        if node.type not in {"identifier", "type_identifier"} or _unsupported(node):
            continue
        expected.discard(node.start_byte)
    return not expected


def parse_java_underscore(parser, data, positions):
    """Accept only an entirely clean retry; otherwise restore exact original errors.

    Node checks return before fallback allocation, so rejected candidate nodes
    cannot retain their native tree. No renamed text is exposed to consumers.
    """
    view = bytearray(data)
    for position in positions:
        view[position] = ord("X")
    tree = parser.parse(bytes(view))
    if not tree.root_node.has_error and _matches(tree, positions):
        return tree
    del tree
    return parser.parse(data)
