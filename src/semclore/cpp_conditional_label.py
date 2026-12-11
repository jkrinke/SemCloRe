"""Recover an isolated C++ label before a flat, complete #ifdef group."""

import re
from dataclasses import dataclass

from semclore.source_coordinates import ProjectedNode, ProjectedTree

_DIRECTIVE = re.compile(rb"[ \t]*#[ \t]*(else|endif)[ \t]*(?:\r?\n)?")
_HEADER = re.compile(rb"[ \t]+[A-Za-z_]\w*[ \t]*\r?\n", re.ASCII)


def _bounds(node):
    return node.start_byte, node.end_byte


def _walk(root):
    pending = [root]
    while pending:
        node = pending.pop()
        yield node
        pending.extend(reversed(node.children))


@dataclass(frozen=True)
class _Group:
    label: int
    cut: int
    opening: int
    alternative: int | None
    closing: tuple[int, int]
    end: int
    scope: tuple[int, int]


def _directive(data, node):
    if node.type != "preproc_call":
        return None
    match = _DIRECTIVE.fullmatch(data[node.start_byte : node.end_byte])
    return match[1] if match else None


def _group(data, error):
    label = error.parent
    if label is None or label.type != "labeled_statement":
        return None
    scope = label.parent
    if scope is None or scope.type != "compound_statement":
        return None
    children = label.children
    if (
        [c.type for c in children[:3]] != ["statement_identifier", ":", "ERROR"]
        or children[2] != error
        or [c.type for c in error.children] != ["#ifdef"]
        or data[error.start_byte : error.end_byte] != b"#ifdef"
    ):
        return None
    cut = children[1].end_byte
    gap = data[cut : error.start_byte]
    line_end = data.find(b"\n", error.end_byte)
    if (
        gap.strip(b" \t\r\n")
        or b"\n" not in gap
        or line_end < 0
        or not _HEADER.fullmatch(data[error.end_byte : line_end + 1])
    ):
        return None

    # The broken parse leaves the directive tail as siblings of the label.
    # Accept only an ordinary flat group with a separately visible terminator.
    siblings = scope.children
    index = siblings.index(label)
    alternative = None
    for offset, sibling in enumerate(siblings[index + 1 :], start=index + 1):
        word = _directive(data, sibling)
        if word == b"endif":
            # Require a following statement in the same block so an inactive
            # group cannot leave a dangling label in the original C++ source.
            following = next((n for n in siblings[offset + 1 :] if n.type != "comment"), None)
            if following is None or following.type == "}" or following.type.startswith("preproc_"):
                return None
            hash_start = data.index(b"#", sibling.start_byte, sibling.end_byte)
            keyword_end = sibling.end_byte
            while data[keyword_end - 1 : keyword_end] in {b" ", b"\t", b"\r", b"\n"}:
                keyword_end -= 1
            return _Group(
                label.start_byte,
                cut,
                error.start_byte,
                alternative,
                (hash_start, keyword_end),
                sibling.end_byte,
                _bounds(scope),
            )
        if word == b"else" and alternative is None:
            alternative = data.index(b"#", sibling.start_byte, sibling.end_byte)
        elif any(n.type.startswith("preproc_") for n in _walk(sibling)):
            return None
    return None


def _outline(root, group, project):
    """Retain original fields, order and spans outside the diagnosed group."""
    pending = [(root, None, 0)]
    result = []
    while pending:
        node, field, depth = pending.pop()
        lo, hi = map(project, _bounds(node))
        result.append((depth, field, node.type, lo, hi))
        scope = node.type == "compound_statement" and (lo, hi) == group.scope
        for index, child in reversed(list(enumerate(node.children))):
            start, end = map(project, _bounds(child))
            if scope and group.label <= start < end <= group.end:
                continue
            pending.append((child, node.field_name_for_child(index), depth + 1))
    return result


def prepare_cpp_conditional_label(data, root):
    """Keep only detached offsets and structure before the full-source retry."""
    if not root.has_error or b"#ifdef" not in data:
        return None
    pending = [root]
    error = None
    while pending:
        node = pending.pop()
        if node.is_error or node.is_missing:
            if error is not None or node.is_missing:
                return None
            error = node
        pending.extend(child for child in node.children if child.has_error)
    if error is None:
        return None
    group = _group(data, error)
    return (group, _outline(root, group, lambda offset: offset)) if group is not None else None


class _InsertedSemicolon:
    def __init__(self, cut):
        self.cut = cut

    def start(self, offset):
        return offset - (offset > self.cut)

    end = start

    def hidden(self, node):
        return node.type == "expression_statement" and _bounds(node) == (self.cut, self.cut + 1)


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
            self._owner.wrap(n)
            for n in self._node.children
            if not self._owner.coordinates.hidden(n)
        ]

    @property
    def named_children(self):
        return [
            self._owner.wrap(n)
            for n in self._node.named_children
            if not self._owner.coordinates.hidden(n)
        ]


class _Tree(ProjectedTree):
    def __init__(self, tree, data, coordinates):
        super().__init__(tree, coordinates)
        self.data = data

    def wrap(self, node):
        return _Node(node, self) if node is not None else None


def _accepted(root, view, group, outline, coordinates):
    if root.has_error or root.text != view:
        return False
    project = coordinates.start
    if _outline(root, group, project) != outline:
        return False
    scope = next(
        (
            n
            for n in _walk(root)
            if n.type == "compound_statement" and tuple(map(project, _bounds(n))) == group.scope
        ),
        None,
    )
    if scope is None:
        return False
    # Prove the synthetic statement belongs to the original label, and the
    # unmodified directive group is its next sibling with the same boundaries.
    recovered = [n for n in scope.children if group.label <= project(n.start_byte) < group.end]
    if [n.type for n in recovered] != ["labeled_statement", "preproc_ifdef"]:
        return False
    label, conditional = recovered
    if (
        [n.type for n in label.children] != ["statement_identifier", ":", "expression_statement"]
        or not coordinates.hidden(label.children[-1])
        or label.start_byte != group.label
        or project(label.children[1].end_byte) != group.cut
        or project(conditional.start_byte) != group.opening
    ):
        return False
    kinds = {"preproc_if", "preproc_ifdef", "preproc_elif", "preproc_elifdef", "preproc_else"}
    nested = [n for n in _walk(conditional) if n.type in kinds]
    if group.alternative is None:
        if nested != [conditional]:
            return False
    elif (
        len(nested) != 2
        or nested[1].type != "preproc_else"
        or project(nested[1].start_byte) != group.alternative
        or conditional.child_by_field_name("alternative") != nested[1]
    ):
        return False
    opening, *_, closing = conditional.children
    return (
        opening.type == "#ifdef"
        and closing.type == "#endif"
        and tuple(map(project, _bounds(closing))) == group.closing
    )


def parse_cpp_conditional_label(parser, data, repair):
    group, outline = repair
    view = data[: group.cut] + b";" + data[group.cut :]
    coordinates = _InsertedSemicolon(group.cut)
    tree = parser.parse(view)
    if _accepted(tree.root_node, view, group, outline, coordinates):
        return _Tree(tree, data, coordinates)
    del tree
    return parser.parse(data)
