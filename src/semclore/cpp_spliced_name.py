"""Recover a diagnosed ASCII function name split across physical lines."""

import re
from dataclasses import dataclass

from semclore.source_coordinates import DeletedCoordinates, ProjectedNode, ProjectedTree

_SPLICE = re.compile(rb"\\\r?\n")
_IDENTIFIER = re.compile(rb"[A-Za-z_][A-Za-z_0-9]*")
_FRAGMENT = re.compile(rb"[A-Za-z_0-9]+")
_TRIVIA = re.compile(rb"(?:[ \t\r\n\f\v]|\\\r?\n)*")

# The pinned grammar can alias reserved spellings to identifier nodes in a
# declarator. Joining fragments must never admit an actual keyword as a name.
_KEYWORDS = frozenset(
    b"""alignas alignof and and_eq asm auto bitand bitor bool break case catch char
    char8_t char16_t char32_t class compl concept const const_cast consteval
    constexpr constinit continue co_await co_return co_yield decltype default
    delete do double dynamic_cast else enum explicit export extern false float
    for friend goto if inline int long mutable namespace new noexcept not not_eq
    nullptr operator or or_eq private protected public register reinterpret_cast
    requires return short signed sizeof static static_assert static_cast struct
    switch template this thread_local throw true try typedef typeid typename
    union unsigned using virtual void volatile wchar_t while xor xor_eq""".split()
)


def _bounds(node):
    return node.start_byte, node.end_byte


@dataclass(frozen=True)
class _Gap:
    start: int
    end: int


@dataclass(frozen=True)
class _Name:
    owner: tuple[int, int]
    declarator: tuple[int, int]
    error: tuple[int, int]
    last_fragment: tuple[int, int]
    start: int
    end: int
    spelling: bytes
    gaps: tuple[_Gap, ...]


def _plan(data, node):
    typ = node.child_by_field_name("type")
    decl = node.child_by_field_name("declarator")
    body = node.child_by_field_name("body")
    if (
        typ is None
        or typ.has_error
        or decl is None
        or decl.type != "function_declarator"
        or decl.has_error
        or body is None
        or body.type != "compound_statement"
        or body.has_error
    ):
        return None
    name = decl.child_by_field_name("declarator")
    params = decl.child_by_field_name("parameters")
    if (
        name is None
        or name.type != "identifier"
        or name.start_byte != decl.start_byte
        or params is None
        or not _TRIVIA.fullmatch(data[name.end_byte : params.start_byte])
    ):
        return None
    between = [
        c for c in node.children if typ.end_byte <= c.start_byte and c.end_byte <= name.start_byte
    ]
    if len(between) != 1 or not between[0].is_error:
        return None
    error = between[0]
    fragments = [*error.children, name]
    if (
        not error.children
        or _bounds(error) != (fragments[0].start_byte, fragments[-2].end_byte)
        or not _TRIVIA.fullmatch(data[typ.end_byte : error.start_byte])
        or any(
            c.type != "identifier"
            or c.has_error
            or not _FRAGMENT.fullmatch(data[c.start_byte : c.end_byte])
            for c in fragments
        )
    ):
        return None
    gaps = []
    for left, right in zip(fragments, fragments[1:], strict=False):
        start, end = left.end_byte, right.start_byte
        # Only physical line continuations may join fragments. An intervening
        # space or comment would leave separate tokens after C++ line splicing.
        if start >= end or not _SPLICE.fullmatch(data[start:end]):
            return None
        gaps.append(_Gap(start, end))
    spelling = b"".join(data[c.start_byte : c.end_byte] for c in fragments)
    # The new repair should also decline implementation-reserved spellings.
    # For example, the pinned grammar aliases GNU __asm__ as a name here.
    if (
        not _IDENTIFIER.fullmatch(spelling)
        or spelling in _KEYWORDS
        or b"__" in spelling
        or (spelling.startswith(b"_") and spelling[1:2].isupper())
    ):
        return None
    return _Name(
        _bounds(node),
        _bounds(decl),
        _bounds(error),
        _bounds(name),
        error.start_byte,
        name.end_byte,
        spelling,
        tuple(gaps),
    )


def _outline(root, plans, *, coordinates=None):
    """Preserve all native fields and bounds except the proven name fragments."""
    errors = {p.error for p in plans}
    fragments = {p.last_fragment for p in plans}
    names = {(p.start, p.end) for p in plans}
    declarators = {p.declarator: p.start for p in plans}
    result, pending = [], [(root, None, 0)]
    while pending:
        node, field, depth = pending.pop()
        start, end = _bounds(node)
        if coordinates is None:
            if node.is_error and (start, end) in errors:
                continue
            if node.type == "identifier" and (start, end) in fragments:
                continue
            if node.type == "function_declarator":
                start = declarators.get((start, end), start)
        else:
            start, end = coordinates.start(start), coordinates.end(end)
            if node.type == "identifier" and (start, end) in names:
                continue
        result.append((depth, field, node.type, start, end))
        pending.extend(
            (child, node.field_name_for_child(i), depth + 1)
            for i, child in reversed(list(enumerate(node.children)))
        )
    return tuple(result)


def prepare_cpp_spliced_name(data, root):
    """Detach only complete function-name plans covering every native error."""
    if not root.has_error or not _SPLICE.search(data):
        return None
    plans, errors, pending = [], [], [root]
    while pending:
        node = pending.pop()
        children = [c for c in node.children if c.has_error]
        if node.is_error or node.is_missing or not children:
            errors.append(_bounds(node))
        pending.extend(children)
        if node.type == "function_definition" and (plan := _plan(data, node)) is not None:
            plans.append(plan)
    if not plans or sorted(errors) != sorted(p.error for p in plans):
        return None
    plans.sort(key=lambda p: p.start)
    if any(a.end > b.start for a, b in zip(plans, plans[1:], strict=False)):
        return None
    return tuple(plans), _outline(root, plans)


class _Node(ProjectedNode):
    @property
    def is_named(self):
        return self._node.is_named

    @property
    def text(self):
        return self._owner.coordinates.data[self.start_byte : self.end_byte]

    @property
    def logical_name(self):
        if self.type == "identifier":
            return self._owner.names.get((self.start_byte, self.end_byte))
        return None


class _Tree(ProjectedTree):
    def __init__(self, tree, coordinates, plans):
        super().__init__(tree, coordinates)
        self.names = {(p.start, p.end): p.spelling.decode("ascii") for p in plans}

    def wrap(self, node):
        return _Node(node, self) if node is not None else None


def _matches(tree, view, plans, outline, coordinates):
    root = tree.root_node
    if (
        root.has_error
        or root.text != view
        or _outline(root, plans, coordinates=coordinates) != outline
    ):
        return False
    projected = _Tree(tree, coordinates, plans)
    expected = {p.owner: p for p in plans}
    pending = [projected.root_node]
    while pending:
        node = pending.pop()
        pending.extend(node.children)
        if (
            node.type != "function_definition"
            or (plan := expected.pop(_bounds(node), None)) is None
        ):
            continue
        decl = node.child_by_field_name("declarator")
        name = decl.child_by_field_name("declarator") if decl is not None else None
        if (
            name is None
            or name.type != "identifier"
            or _bounds(name) != (plan.start, plan.end)
            or name._node.text != plan.spelling
        ):
            return False
    return not expected


def parse_cpp_spliced_name(parser, data, repair):
    """Delete only name-internal splice bytes in the parser view, or roll back."""
    plans, outline = repair
    gaps = tuple(g for plan in plans for g in plan.gaps)
    coordinates = DeletedCoordinates(data, gaps)
    parts, cursor = [], 0
    for gap in gaps:
        parts.append(data[cursor : gap.start])
        cursor = gap.end
    parts.append(data[cursor:])
    view = b"".join(parts)
    tree = parser.parse(view)
    if _matches(tree, view, plans, outline, coordinates):
        return _Tree(tree, coordinates, plans)
    del tree
    return parser.parse(data)
