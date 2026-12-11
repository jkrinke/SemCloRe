"""Experimental syntax-to-line rendering for C, C++ and Java comparison text.

Rendering defines a comparison representation, not compilable replacement code
or an implementation of another detector's grammar. Syntax controls line breaks;
lexical edits control names, comments and literals. Preprocessor directives remain
opaque logical lines, including every conditional branch. Version, brace policy
and line filter participate in cache identity because they change scored text.
"""

from __future__ import annotations

import re
from bisect import bisect_right
from collections.abc import Iterable
from itertools import accumulate
from typing import TYPE_CHECKING

from semclore.cpp_friend import sized_friend_keyword
from semclore.extraction import LexicalSpan, TreeSitterExtractor
from semclore.models import ConfigError
from semclore.normalization import Normalization, lexical_edits

if TYPE_CHECKING:
    from tree_sitter import Node

# Rendering support is narrower than extraction support; keep that distinction
# explicit in discovery, validation and documentation.
LANGUAGES = frozenset({"c", "cpp", "java"})
VERSION = "syntax-lines-v3"
CONTROL_NODES = frozenset(
    {
        "if_statement",
        "while_statement",
        "for_statement",
        "enhanced_for_statement",
        "for_range_loop",
        "do_statement",
        "switch_statement",
        "switch_expression",
        "synchronized_statement",
        "catch_clause",
    }
)


class _RangeIndex:
    """Answer the existing inclusive containment test without scanning all ranges.

    Prefix maximum ends preserve the original ``any`` semantics even for nested,
    overlapping or unsorted supplied spans: the last starting interval need not
    be the longest one. A zero-width query retains the old endpoint behaviour;
    point membership in a half-open protected span uses [point, point + 1].
    """

    def __init__(self, ranges: Iterable[tuple[int, int]]):
        ordered = sorted(ranges)
        self.starts = tuple(start for start, _ in ordered)
        self.ends = tuple(accumulate((end for _, end in ordered), max))

    def contains(self, start: int, end: int) -> bool:
        """Whether any interval starts at/before start and ends at/after end."""
        index = bisect_right(self.starts, start) - 1
        return index >= 0 and self.ends[index] >= end


def _directives(data: bytes, spans: tuple[LexicalSpan, ...]) -> list[tuple[int, int]]:
    """Collect complete logical C/C++ directive lines as opaque comparison atoms.

    Keep continuations and all conditional branches without evaluating preprocessing.
    Exclude spans inside protected literals/comments so a hash character in quoted
    text cannot become a directive. Macro expansion and conditional selection belong
    to a build environment and are deliberately outside this representation.
    """
    protected = _RangeIndex((s.start, s.end) for s in spans if s.kind in {"STR", "comment"})
    result: list[tuple[int, int]] = []
    for match in re.finditer(rb"(?m)^[ \t]*#[^\r\n]*", data):
        start = match.start() + match.group().index(b"#")
        if (result and start < result[-1][1]) or protected.contains(start, start + 1):
            continue
        end = match.end()
        while end > start and data[end - 1 : end] == b"\\":
            newline = re.match(rb"\r\n|\r|\n", data[end:])
            if newline is None:
                break
            line_start = end + newline.end()
            following = re.search(rb"\r\n|\r|\n", data[line_start:])
            end = line_start + following.start() if following else len(data)
        # Parsers may include the final CR/LF in preproc_arg node spans. Include
        # that terminator in the opaque range to avoid emitting the body twice.
        final_newline = re.match(rb"\r\n|\r|\n", data[end:])
        if final_newline is not None:
            end += final_newline.end()
        result.append((start, end))
    return result


def _control_brace(node) -> bool:
    """Identify a control body's brace without attaching method/initializer braces."""
    parent = node.parent
    ancestor = parent.parent if parent is not None else None
    if ancestor is not None and ancestor.type == "else_clause":
        ancestor = ancestor.parent
    return ancestor is not None and ancestor.type in CONTROL_NODES


def _in_for_header(node) -> bool:
    """Distinguish header separators from statements within a loop body."""
    ancestor = node.parent
    while ancestor is not None:
        if ancestor.type in {"for_statement", "enhanced_for_statement", "for_range_loop"}:
            body = ancestor.child_by_field_name("body")
            if body is not None and node.end_byte <= body.start_byte:
                return True
        ancestor = ancestor.parent
    return False


def filter_comparison_lines(text: str) -> str:
    """Remove blank and standalone closing-brace comparison lines.

    This operates on renderer output, not arbitrary original source. It changes the
    line sequence used for comparison, not extraction bounds or report locations.
    Terminators such as }; and lines with other syntax remain comparison evidence.
    """
    return "\n".join(line for line in text.split("\n") if line.strip() not in {"", "}"})


def _friend_context(source, adapter, context):
    """Render an extracted friend only in its verified original class context.

    An isolated friend definition is not a compilation unit. Do not invent a
    class wrapper or infer validity from supplied lexical spans: require a clean
    original source, an exact byte slice and the complete class-member definition.
    Only the selected node is traversed, so enclosing source is never emitted.
    """
    original, start, end = context
    data = original.encode("utf-8")
    if not (0 <= start <= end <= len(data)):
        raise ValueError("Syntax rendering source context does not match original slice")
    fragment, supplied = data[start:end], source.encode("utf-8")
    padding = supplied[: len(supplied) - len(fragment)]
    if not supplied.endswith(fragment) or padding.strip(b" \t"):
        raise ValueError("Syntax rendering source context does not match original slice")
    # Layout profiles may restore a horizontal indentation prefix before a sliced
    # member. It contributes no tokens; only original member bytes may follow it.
    tree = adapter.parse(data)
    if tree.root_node.has_error:
        return None
    pending = [tree.root_node]
    while pending:
        function = pending.pop()
        pending.extend(reversed(function.children))
        if function.type != "function_definition":
            continue
        selected = function
        while selected.parent is not None and selected.parent.type == "template_declaration":
            selected = selected.parent
        if (selected.start_byte, selected.end_byte) != (start, end):
            continue
        parent = selected.parent
        if parent is None or parent.type != "field_declaration_list":
            continue
        # The ordinary extractor independently validates non-local class scope;
        # this guard also constrains direct callers of the rendering function.
        ancestor, local = parent, False
        while ancestor is not None:
            local |= ancestor.type == "compound_statement"
            ancestor = ancestor.parent
        if local:
            continue
        typ = function.child_by_field_name("type")
        declarator = function.child_by_field_name("declarator")
        if typ is None or declarator is None:
            continue
        if any(sized_friend_keyword(child, data=data) for child in typ.children) or any(
            child.type in {"storage_class_specifier", "friend"}
            and data[child.start_byte : child.end_byte] == b"friend"
            and typ.end_byte <= child.start_byte < child.end_byte <= declarator.start_byte
            for child in function.children
        ):
            return selected, start - len(padding), original
    return None


def _sized_friend_fragment(root, data):
    """Inspect only top-level headers, without rescanning ordinary unit bodies."""
    pending = list(root.named_children)
    while pending:
        node = pending.pop()
        if node.type == "template_declaration":
            pending.extend(node.named_children)
        elif node.type == "function_definition":
            typ = node.child_by_field_name("type")
            if typ is not None and any(
                sized_friend_keyword(child, data=data, require_class=False)
                and not sized_friend_keyword(child, data=data)
                for child in typ.children
            ):
                return True
    return False


def _syntax_root(
    source: str, adapter: TreeSitterExtractor, source_context=None
) -> tuple[Node, int, str]:
    """Reuse exact original C++ friend context or an isolated Java constructor.

    A record body accepts ordinary and compact constructors. Traverse only that
    body and translate its byte coordinates back to the original snippet; neither
    the synthetic type nor its braces may become comparison or lexical evidence.
    Requiring one constructor (plus comments) prevents this fallback from accepting
    unrelated members or repairing malformed compilation units.
    """
    data = source.encode("utf-8")
    root = adapter.parse(data).root_node
    # A sliced sized-return friend may parse cleanly as a fictitious global
    # function whose return type contains a name `friend`. Prefer its verified
    # original class context before lexical analysis can rename that keyword.
    sized_fragment = adapter.language == "cpp" and _sized_friend_fragment(root, data)
    if not root.has_error and not sized_fragment:
        return root, 0, source
    if adapter.language == "cpp" and source_context is not None:
        # No failed fragment nodes survive while the complete original source
        # is reparsed. Returned context nodes own only the successful native tree.
        del root
        contextual = _friend_context(source, adapter, source_context)
        if contextual is not None:
            return contextual
    if adapter.language == "java":
        prefix = "record __SemCloReContext__() {\n"
        contextual = prefix + source + "\n}"
        wrapped = adapter.parse(contextual.encode("utf-8")).root_node
        if not wrapped.has_error and len(wrapped.named_children) == 1:
            body = wrapped.named_children[0].child_by_field_name("body")
            if body is not None:
                members = [
                    child
                    for child in body.named_children
                    if child.type not in {"line_comment", "block_comment"}
                ]
                if len(members) == 1 and members[0].type in {
                    "constructor_declaration",
                    "compact_constructor_declaration",
                }:
                    return body, len(prefix.encode("utf-8")), contextual
    raise ValueError("Syntax rendering requires an error-free original parse")


def render_syntax(
    source: str,
    language: str,
    options: Normalization,
    *,
    lexical_spans: tuple[LexicalSpan, ...] | None = None,
    extractor: TreeSitterExtractor | None = None,
    brace_style: str = "separate",
    source_context: tuple[str, int, int] | None = None,
) -> str:
    """Render supported syntax into deterministic comparison lines.

    source is a complete C/C++/Java unit; lexical_spans, if provided, refer to that
    same UTF-8 snapshot. Reuse extractor when available, but reject uncertain syntax
    rather than guessing token boundaries. Share lexical_edits with normal source
    normalization. brace_style changes control-body brace placement; the caller may
    apply closing-brace filtering separately. source_context optionally supplies the
    original source and exact byte range of an extracted non-leading C++ friend
    definition; it never contributes enclosing tokens to the comparison. Returned
    text is not promised to compile.
    """
    if language not in LANGUAGES:
        raise ConfigError(f"Experimental syntax rendering does not support {language}")
    if options.python_whitespace == "canonical":
        raise ConfigError("Canonical Python whitespace requires source rendering")
    if options.preserves_layout_literals:
        raise ConfigError("Literal-preserving layout requires source rendering")
    options.validate_language(language)
    if brace_style not in {"separate", "attached-control"}:
        raise ConfigError("Brace style must be separate or attached-control")
    if extractor is not None and extractor.language != language:
        raise ConfigError("Syntax renderer and extractor languages differ")
    if (
        extractor is not None
        and getattr(extractor, "java_underscore_identifiers", False)
        != options.java_underscore_identifiers
    ):
        raise ConfigError("Syntax renderer and extractor Java compatibility policies differ")
    adapter = extractor
    if adapter is None:
        adapter = (
            TreeSitterExtractor(language, java_underscore_identifiers=True)
            if options.java_underscore_identifiers
            else TreeSitterExtractor(language)
        )
    root, offset, contextual = _syntax_root(source, adapter, source_context)
    data = source.encode("utf-8")
    spans = lexical_spans
    if spans is None:
        spans = tuple(
            LexicalSpan(span.start - offset, span.end - offset, span.kind)
            for span in adapter.analyze(contextual).lexical
            if offset <= span.start and span.end <= offset + len(data)
        )
    return _render_syntax_tree(data, language, options, root, offset, spans, brace_style)


def _render_syntax_tree(data, language, options, root, offset, spans, brace_style) -> str:
    """Render a validated tree whose offsets address the original unit snapshot."""
    edits = {
        (start, end): replacement
        for start, end, replacement in lexical_edits(data.decode("utf-8"), spans, options)
    }
    atomic = {(span.start, span.end) for span in spans}
    directives = _directives(data, spans) if language in {"c", "cpp"} else []
    # Reuse one index throughout the traversal. Generated sources can contain
    # thousands of #line directives; a full scan per node is quadratic work.
    directive_index = _RangeIndex(directives)
    leaves, pending = [], [root]
    boundaries = set()
    while pending:
        node = pending.pop()
        start, end = node.start_byte - offset, node.end_byte - offset
        if end <= 0 or start >= len(data):
            continue
        if directive_index.contains(start, end):
            continue
        # Unbraced control bodies also begin comparison lines. Use fields rather
        # than text matching so ternaries, calls and parenthesized values survive.
        if node.type in CONTROL_NODES:
            for field in ("body", "consequence", "alternative"):
                body = node.child_by_field_name(field)
                if body is not None:
                    boundaries.add(body.start_byte - offset)
        address = (start, end)
        if address in atomic or not node.children:
            leaves.append(node)
        else:
            pending.extend(reversed(node.children))

    lines: list[str] = []
    current: list[str] = []

    def flush():
        """Join tokens with deterministic spacing without emitting empty lines."""
        if current:
            lines.append(" ".join(current))
            current.clear()

    consumed = set()
    tokens: list[tuple[int, Node | None, str, bool]] = []
    for node in leaves:
        address = (node.start_byte - offset, node.end_byte - offset)
        atom = edits.get(address, data[address[0] : address[1]]).decode("utf-8")
        if address in edits:
            consumed.add(address)
        # Removed comments project to whitespace; retained literal interiors are
        # escaped so a multiline literal remains a single comparison atom.
        if not atom.strip():
            continue
        opaque = address in atomic
        tokens.append((address[0], node, atom, opaque))
    for start, end in directives:
        fragment = data[start:end]
        for (a, b), replacement in reversed(list(edits.items())):
            if start <= a and b <= end:
                fragment = fragment[: a - start] + replacement + fragment[b - start :]
                consumed.add((a, b))
        atom = fragment.decode("utf-8").replace("\r\n", "\n").replace("\r", "\n").rstrip("\n")
        tokens.append((start, None, atom, True))
    tokens.sort(key=lambda item: item[0])
    for index, (start, element, atom, opaque) in enumerate(tokens):
        # Directives always occupy their own comparison atom. Their opaque text
        # is escaped below so macro continuations cannot become structural lines.
        attached = (
            brace_style == "attached-control"
            and not opaque
            and atom == "{"
            and _control_brace(element)
        )
        if element is None or (
            not attached and (start in boundaries or (not opaque and atom in {"{", "}", "else"}))
        ):
            flush()
        if opaque:
            atom = atom.replace("\\", "\\\\").replace("\r", "\\r").replace("\n", "\\n")
        current.append(atom)
        attach_else = (
            brace_style == "attached-control"
            and atom == "else"
            and index + 1 < len(tokens)
            and tokens[index + 1][2] == "{"
            and _control_brace(tokens[index + 1][1])
        )
        if element is None or (
            not opaque
            and (
                atom == "{"
                or (atom == "else" and not attach_else)
                or (atom == ";" and not _in_for_header(element))
                or (atom == "}" and (index + 1 == len(tokens) or tokens[index + 1][2] != ";"))
                or (
                    atom == ":"
                    and element.parent is not None
                    and element.parent.type
                    in {"case_statement", "switch_label", "labeled_statement"}
                )
            )
        ):
            flush()
    flush()
    if consumed != set(edits):
        raise ValueError("Syntax rendering could not project all lexical edits onto tokens")
    return "\n".join(lines)
