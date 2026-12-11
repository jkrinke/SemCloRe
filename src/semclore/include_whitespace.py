"""Removable compatibility view for Tree-sitter's immediate include newline.

The pinned C/C++ grammars reject horizontal whitespace after a complete include
path (or its trailing block comment). Retry only that diagnosed grammar shape;
never trim the source, preprocess it or suppress diagnostics after parsing.
"""

import re

_TRAILING = re.compile(rb"[ \t]+(?=\r?\n|\Z)")


def _directive_prefix(data: bytes, node) -> bool:
    """Require a directive line, allowing only leading whitespace and comments.

    Tree-sitter also recognises include nodes after ordinary code on the same
    line. Those are not legitimate preprocessor directives. An escaped preceding
    newline is likewise not a reliable directive boundary, so leave it alone.
    Comments come from the existing tree, keeping string contents opaque.
    """
    start = data.rfind(b"\n", 0, node.start_byte) + 1
    if start:
        before_lf = start - 1
        if data[before_lf - 1 : before_lf] == b"\r":
            before_lf -= 1
        if data[before_lf - 1 : before_lf] == b"\\":
            return False
    elif data.startswith(b"\xef\xbb\xbf"):
        start = 3
    cursor, sibling = node.start_byte, node.prev_sibling
    while data[start:cursor].strip(b" \t"):
        if sibling is None or sibling.type != "comment" or sibling.has_error:
            return False
        if data[sibling.end_byte : cursor].strip(b" \t"):
            return False
        cursor, sibling = max(start, sibling.start_byte), sibling.prev_sibling
    return True


def include_whitespace_view(data: bytes, root) -> bytes | None:
    """Mask only diagnosed include suffixes, preserving every byte position.

    Turn trailing spaces/tabs outside the complete path/comment into blank-line
    terminators in the parser view. The first LF satisfies the grammar's immediate
    newline; remaining terminators are empty lines. Original bytes still supply
    all source slices, lexical atoms, hashes and LF-based report coordinates.

    Clean parses need no retry, including grammars fixed upstream. Remove this
    helper and its single parser call site once replacement grammars pass the
    include regression/negative controls without the compatibility view.
    """
    view = None
    pending = [root] if root.has_error else []
    while pending:
        node = pending.pop()
        # Recovery inside an explicit error is not enough evidence to reinterpret
        # source. In particular, never rescue include-like text in broken literals.
        if node.is_error or node.is_missing:
            continue
        if node.type == "preproc_include":
            path = node.child_by_field_name("path")
            if path is None or path.has_error or path.is_missing:
                continue
            if any(child.has_error or child.is_missing for child in node.children):
                continue
            suffix = _TRAILING.match(data, node.end_byte)
            if suffix is not None and _directive_prefix(data, node):
                if view is None:
                    view = bytearray(data)
                view[suffix.start() : suffix.end()] = b"\n" * (suffix.end() - suffix.start())
            continue
        pending.extend(child for child in node.children if child.has_error)
    return bytes(view) if view is not None else None
