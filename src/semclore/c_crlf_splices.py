"""Removable C/C++ ordinary-string CRLF-splice grammar compatibility.

Only diagnosed native string atoms are eligible. Independent batched parsing of
phase-two-spliced original atoms proves their literal boundaries before a full
retry. The view keeps byte widths and LF positions; source text is never edited.
"""

import re
from dataclasses import dataclass

_SPLICE = re.compile(rb"\\\r?\n")
_OPENER = re.compile(rb'(?:u8|u|U|L)?"')
_OPAQUE = {"raw_string_literal", "char_literal", "comment", "preproc_arg", "system_lib_string"}


def _strings(root):
    """Treat native literals/comments as atoms, including error-recovered strings."""
    pending = [root]
    while pending:
        node = pending.pop()
        if node.type == "string_literal":
            yield node
        elif node.type not in _OPAQUE:
            pending.extend(reversed(node.children))


@dataclass(frozen=True)
class _Literal:
    start: int
    end: int
    positions: tuple[int, ...]
    spliced: bytes


def _literal_end(data: bytes, start: int):
    """Find the original closing quote after phase-two splicing, before escaping.

    Error recovery may truncate a native string at its first physical newline.
    Start only at a native ordinary-string opener; reject unspliced newlines and
    respect logical escaped quotes even when several physical splices intervene.
    Fragment validation still independently proves the resulting complete atom.
    """
    opener = _OPENER.match(data, start)
    if opener is None:
        return None
    cursor, escaped = opener.end(), False
    while cursor < len(data):
        splice = _SPLICE.match(data, cursor)
        if splice is not None:
            cursor = splice.end()
            continue
        byte = data[cursor]
        if byte in (10, 13):
            return None
        if escaped:
            escaped = False
        elif byte == 92:
            escaped = True
        elif byte == 34:
            return cursor + 1
        cursor += 1
    return None


def prepare_c_crlf_splices(data: bytes, root) -> tuple[_Literal, ...]:
    """Detach diagnosed ordinary-string bounds without retaining native trees.

    A raw string's backslashes/newlines are contents, not translation-phase-two
    splices. Directive token trees and character literals are outside this repair.
    Clean/upstream-fixed trees bypass the adapter completely.
    """
    if not root.has_error:
        return ()
    plans: list[_Literal] = []
    for node in _strings(root):
        if not node.has_error or node.is_missing or plans and node.start_byte < plans[-1].end:
            continue
        end = _literal_end(data, node.start_byte)
        if end is None:
            continue
        atom = data[node.start_byte : end]
        positions = tuple(
            node.start_byte + match.start() for match in re.finditer(rb"\\\r\n", atom)
        )
        if positions:
            plans.append(_Literal(node.start_byte, end, positions, _SPLICE.sub(b"", atom)))
    return tuple(plans)


def _valid_originals(parser, plans):
    """Prove each original atom remains one complete string after line splicing.

    This guards escaped quotes and even backslash runs: moving a parser escape
    alone could otherwise turn an unterminated original into a clean view. Batch
    every atom into one fragment parse, avoiding one native parse per literal.
    This is lexical/syntax validation, not compilation or escape-value evaluation.
    """
    batch = bytearray(b"void semclore_splices(void){\n")
    expected = []
    for plan in plans:
        batch.extend(b"(void)")
        start = len(batch)
        batch.extend(plan.spliced)
        expected.append((start, len(batch)))
        batch.extend(b";\n")
    batch.extend(b"}\n")
    tree = parser.parse(bytes(batch))
    return (
        not tree.root_node.has_error
        and [(node.start_byte, node.end_byte) for node in _strings(tree.root_node)] == expected
    )


def _matches(root, plans):
    """All edited bytes must still belong to the same original opaque atom."""
    actual = {(node.start_byte, node.end_byte) for node in _strings(root)}
    return all((plan.start, plan.end) in actual for plan in plans)


def parse_c_crlf_splices(parser, data: bytes, plans):
    """Return a clean, atom-checked view or restore original parser diagnostics.

    Replace backslash/CR with space/backslash, leaving LF at its original byte.
    Virtual padding is internal to an opaque native string; every consumer reads
    its contents from the original snapshot. Independent original-atom validation
    precedes the retry, so this cannot legitimise a newly closed string spelling.
    Remove this helper and its parser hook only after released upstream grammars
    pass the source, token, literal, span and negative regression controls.
    """
    if _valid_originals(parser, plans):
        view = bytearray(data)
        for plan in plans:
            for position in plan.positions:
                view[position : position + 2] = bytes((32, 92))
        tree = parser.parse(bytes(view))
        if not tree.root_node.has_error and _matches(tree.root_node, plans):
            return tree
        del tree  # Release the rejected candidate before restoring the full source.
    return parser.parse(data)
