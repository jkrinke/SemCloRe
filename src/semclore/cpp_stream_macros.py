"""Recover one bare local stream-setup statement using original comparison tokens."""

import re
from dataclasses import dataclass
from hashlib import sha256

from semclore.cpp_local_macros import (
    IDENTIFIER,
    LIMIT,
    OBJECT_HEADER,
    Ineligible,
    MacroRecovery,
    _require_local_binding,
    _validate_coverage,
    bounds,
    directive_inventory,
    has_pragma_operator,
    opaque_spans,
    preceded_by_splice,
    require,
    shape_inside,
    tokens,
    tree_walk,
)
from semclore.source_coordinates import ProjectedNode, ProjectedTree

_NAME = re.compile(IDENTIFIER, re.ASCII)
_LINE_TAIL = re.compile(rb"[ \t\r]*(?://[^\n]*)?")
_STREAM_CALL = re.compile(
    rb"(?:(?:std :: )?(?:ios_base|ios) :: sync_with_stdio"
    rb"|(?:std :: )?(?:cin|cout) (?:\. sync_with_stdio|\. tie))"
    rb" \( (?:0 |false |nullptr |NULL )?\) ;"
)


@dataclass(frozen=True)
class _Statement:
    start: int
    cut: int
    end: int
    line_end: int
    definition: tuple[int, int]
    outline: tuple


def _outline(root, excluded, project):
    """Record fields and original spans outside the one malformed declaration."""
    pending = [(root, None, 0)]
    result = []
    while pending:
        node, field, depth = pending.pop()
        if node in excluded:
            continue
        result.append((depth, field, node.type, project(node.start_byte), project(node.end_byte)))
        pending.extend(
            (child, node.field_name_for_child(index), depth + 1)
            for index, child in reversed(list(enumerate(node.children)))
        )
    return tuple(result)


def _bind_statement(data, root, declaration):
    start, end = bounds(declaration)
    match = _NAME.match(data, start, end)
    if match is None or match[0].startswith(b"__"):
        raise Ineligible("unsupported-stream-name")
    name = match[0]
    cut = match.end()
    line_start = data.rfind(b"\n", 0, start) + 1
    line_end = data.find(b"\n", cut, end)
    previous = declaration.prev_sibling
    # The first statement can share a physical line with the block opener.
    # Bind that brace to this block instead of accepting arbitrary line prefixes.
    first_in_block = (
        previous is not None
        and previous.type == "{"
        and line_start <= previous.start_byte
        and data[previous.start_byte : previous.end_byte] == b"{"
        and not data[previous.end_byte : start].strip(b" \t")
    )
    require(
        line_end >= cut
        and (not data[line_start:start].strip(b" \t") or first_in_block)
        and _LINE_TAIL.fullmatch(data[cut:line_end]) is not None
        and not data[cut:line_end].rstrip(b"\r \t").endswith(b"\\")
        and not preceded_by_splice(data, start),
        "stream-site-not-standalone",
    )

    definitions = []
    for node in tree_walk(root):
        if node.type == "preproc_def":
            symbol = node.child_by_field_name("name")
            if symbol is not None and data[symbol.start_byte : symbol.end_byte] == name:
                definitions.append(node)
    require(len(definitions) == 1, "stream-definition-not-unique")
    (definition,) = definitions
    d0, d1 = bounds(definition)
    body = definition.child_by_field_name("value")
    require(
        body is not None and definition.parent.type == "translation_unit" and d1 <= start,
        "stream-definition-not-before-use-or-conditional",
    )
    b0, b1 = bounds(body)
    header = OBJECT_HEADER.fullmatch(data[d0:b0])
    require(
        d1 - d0 <= LIMIT
        and header is not None
        and header[1] == name
        and not preceded_by_splice(data, d0)
        and not data[b1:d1].strip()
        and not any(separator in data[b0:b1].rstrip(b"\r") for separator in (b"\n", b"\r")),
        "unsupported-stream-definition",
    )
    directives, groups = directive_inventory(data, opaque_spans(root))
    _require_local_binding(data, name, (d0, d1), b0, start, directives, groups)
    # A pragma operator can restore a macro binding without a directive line.
    # Scan logical source before the call, including earlier macro definitions
    # that could supply the operator. This guard does not expand such macros.
    require(
        not has_pragma_operator(data, start),
        "possible-stream-pragma-operator",
    )
    require(not shape_inside(groups, start, end), "conditional-stream-invocation")

    # The replacement text must supply complete, recognised stream calls.
    # The parser will use a statement surrogate, independent of their spelling.
    words = [token.text for token in tokens(data, b0, b1)]
    known = {symbol for _, kind, symbol in directives if kind == b"define"}
    require(
        words and words[-1] == b";" and not any(word in known for word in words),
        "stream-replacement-not-complete-or-dependent",
    )
    cursor = 0
    for index, word in enumerate(words):
        if word == b";":
            require(
                _STREAM_CALL.fullmatch(b" ".join(words[cursor : index + 1])) is not None,
                "unsupported-stream-call",
            )
            cursor = index + 1
    return _Statement(start, cut, end, line_end, (d0, d1), _outline(root, (declaration,), int))


def prepare_stream_macro(data, root, diagnostics):
    """Bind a sole diagnosed identifier inside a compound-statement declaration."""
    if len(diagnostics) != 1 or b"#" not in data or not hasattr(root, "field_name_for_child"):
        return None
    (diagnostic,) = diagnostics
    if diagnostic["node_type"] != "ERROR":
        return None
    error_span = (diagnostic["start_byte"], diagnostic["end_byte"])
    pending = [root]
    while pending:
        node = pending.pop()
        if node.is_error and bounds(node) == error_span:
            parent = node.parent
            if (
                [child.type for child in node.children] == ["identifier"]
                and parent is not None
                and parent.type == "declaration"
                and parent.parent is not None
                and parent.parent.type == "compound_statement"
            ):
                try:
                    return _bind_statement(data, root, parent)
                except Ineligible:
                    return None
        pending.extend(child for child in node.children if child.has_error)
    return None


class _Coordinates:
    def __init__(self, cut):
        self.cut = cut

    def start(self, offset):
        return offset - (offset > self.cut)

    end = start

    def hidden(self, child):
        return child.type == ";" and bounds(child) == (self.cut, self.cut + 1)


class _Node(ProjectedNode):
    @property
    def text(self):
        return self._owner.data[self.start_byte : self.end_byte]

    @property
    def is_named(self):
        return self._node.is_named

    @property
    def children(self):
        return [
            self._owner.wrap(child)
            for child in self._node.children
            if not self._owner.coordinates.hidden(child)
        ]


class _View(ProjectedTree):
    def __init__(self, extractor, data, start, cut):
        scratch = data[:cut] + b";" + data[cut:]
        tree = extractor.parse(scratch)
        require(
            not tree.root_node.has_error and hasattr(tree.root_node, "field_name_for_child"),
            "stream-parser-view-rejected",
        )
        super().__init__(tree, _Coordinates(cut))
        self.data, self.lo, self.end = data, start, cut
        self.call = tokens(data, start, cut)

    def wrap(self, node):
        return _Node(node, self) if node is not None else None


def _validate_split(view, statement):
    """Prove the edit splits only the diagnosed node in the original block."""
    start, cut, end = statement.start, statement.cut, statement.end
    root = view._tree.root_node
    expressions = [
        node
        for node in tree_walk(root)
        if node.type == "expression_statement" and bounds(node) == (start, cut + 1)
    ]
    require(len(expressions) == 1, "stream-site-not-one-expression")
    (expression,) = expressions
    require(
        expression.parent.type == "compound_statement"
        and [child.type for child in expression.children] == ["identifier", ";"],
        "stream-site-not-a-bare-identifier-statement",
    )
    following = expression.next_named_sibling
    while following is not None and following.type == "comment":
        following = following.next_named_sibling
    require(
        following is not None
        and following.type == "declaration"
        and following.start_byte > statement.line_end
        and following.end_byte == end + 1,
        "stream-following-declaration-drift",
    )
    # Comments that were children of the malformed declaration can now be
    # siblings. Exempt that exact split range, while checking the whole outline.
    split = [
        child
        for child in expression.parent.children
        if start <= child.start_byte < child.end_byte <= end + 1
    ]
    require(
        all(child in (expression, following) or child.type == "comment" for child in split)
        and _outline(root, split, view.coordinates.start) == statement.outline,
        "stream-source-outline-drift",
    )


def recover_stream_macro(extractor, data, statement, methods):
    """Return detached method coordinates, comparison, and original binding evidence."""
    from semclore.extraction import _MethodCollector
    from semclore.normalization import Normalization
    from semclore.rendering import _render_syntax_tree

    try:
        view = _View(extractor, data, statement.start, statement.cut)
        _validate_split(view, statement)
        recovered = list(_MethodCollector("cpp", data, ()).collect(view.root_node))
        for original in methods:
            require(original in recovered, "stream-prior-method-drift")
            recovered.remove(original)
        require(len(recovered) == 1, "stream-recovery-not-one-method")
        (method,) = recovered
        require(
            method.start
            <= method.body_start
            <= statement.start
            < statement.end
            <= method.body_end
            <= method.end,
            "stream-site-not-owned-by-method",
        )
        start, end = method.start, method.end
        fragment = data[start:end]
        sliced = _View(extractor, fragment, statement.start - start, statement.cut - start)
        # Reparse the exact method independently. The full-file view alone
        # could rely on enclosing syntax that cannot be represented by the unit.
        matching = [
            item
            for item in _MethodCollector("cpp", fragment, ()).collect(sliced.root_node)
            if (item.start, item.end) == (0, len(fragment))
        ]
        require(
            len(matching) == 1
            and (matching[0].body_start, matching[0].body_end)
            == (method.body_start - start, method.body_end - start),
            "stream-independent-method-span-drift",
        )
        lexical = _validate_coverage(fragment, sliced)
        comparison = _render_syntax_tree(
            fragment,
            "cpp",
            Normalization(strip_comments=True),
            sliced.root_node,
            0,
            lexical,
            "separate",
        )
    except (ValueError, SyntaxError):
        return None
    d0, d1 = statement.definition
    metadata = dict(
        policy="stream-statement-v1",
        invocation_span=(statement.start, statement.cut),
        definition_span=statement.definition,
        definition_sha256=sha256(data[d0:d1]).hexdigest(),
        conditional_selection=None,
        external_macro_values=None,
    )
    return tuple(sorted((*methods, method), key=lambda item: item.start)), MacroRecovery(
        (start, end), comparison, metadata
    )
