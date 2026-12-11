"""Recover diagnosed primitive declarations in selected unbraced C++ bodies."""

from bisect import bisect_left
from dataclasses import dataclass

_BODY_FIELDS = {"if_statement": "consequence", "for_statement": "body"}


def _bounds(node):
    return node.start_byte, node.end_byte


def _walk(root):
    pending = [root]
    while pending:
        node = pending.pop()
        yield node
        pending.extend(reversed(node.children))


@dataclass(frozen=True)
class _Branch:
    owner: tuple[int, int]
    error: tuple[int, int]
    consequence: tuple[int, int]
    owner_type: str

    @property
    def body_field(self):
        return _BODY_FIELDS[self.owner_type]

    @property
    def declaration(self):
        return self.error[0], self.consequence[1]


def _header_end(data, node):
    if node.type == "if_statement":
        condition = node.child_by_field_name("condition")
        return condition if condition is not None and not condition.has_error else None

    # The classic for grammar exposes the header's closing parenthesis as a
    # direct child. Its condition can be absent and does not delimit the body.
    closes = [child for child in node.children if child.type == ")"]
    if len(closes) != 1:
        return None
    close = closes[0]
    if close.is_missing or data[close.start_byte : close.end_byte] != b")":
        return None
    return close


def _find_branch(data, node):
    header = _header_end(data, node)
    branch = node.child_by_field_name(_BODY_FIELDS[node.type])
    if (
        header is None
        or branch is None
        or branch.type != "expression_statement"
        or branch.has_error
        or not branch.children
        or branch.children[-1].type != ";"
        or data[branch.end_byte - 1 : branch.end_byte] != b";"
    ):
        return None
    # Accept just the rejected primitive between the complete header and
    # its apparent statement. Comments inside the declaration are permitted.
    gap = [
        child
        for child in node.children
        if header.end_byte <= child.start_byte and child.end_byte <= branch.start_byte
    ]
    if len(gap) != 1 or not gap[0].is_error:
        return None
    error = gap[0]
    if (
        len(error.children) != 1
        or error.children[0].type != "primitive_type"
        or _bounds(error.children[0]) != _bounds(error)
        or not header.end_byte <= error.start_byte < error.end_byte <= branch.start_byte
        or data[header.end_byte : error.start_byte].strip()
        or data[error.end_byte : branch.start_byte].strip()
    ):
        return None
    return _Branch(_bounds(node), _bounds(error), _bounds(branch), node.type)


def _outline(root, branches=(), project=lambda offset: offset, *, retry=False):
    """Detach field-aware structure, with one placeholder per repaired branch.

    Retaining parent bounds, field names and child order distinguishes an inner
    if's else from an outer if's else, even when all source tokens are identical.
    """
    owners = {(b.owner_type, *b.owner): b for b in branches}
    result = []
    pending: list[tuple] = [(root, None, 0)]
    while pending:
        node, field, depth = pending.pop()
        if node is None:
            body_field, bounds = field
            result.append((depth, body_field, "validated_declaration", *bounds))
            continue
        lo, hi = map(project, _bounds(node))
        result.append((depth, field, node.type, lo, hi))
        branch = owners.get((node.type, lo, hi))
        for index, child in reversed(list(enumerate(node.children))):
            child_field = node.field_name_for_child(index)
            if branch is not None:
                if not retry and _bounds(child) == branch.error and child.is_error:
                    continue
                if child_field == branch.body_field:
                    # A detached tuple occupies the same child slot in both trees.
                    pending.append((None, (child_field, branch.declaration), depth + 1))
                    continue
            pending.append((child, child_field, depth + 1))
    return tuple(result)


def prepare_cpp_unbraced_if(data, root):
    """Release the failed tree before any isolated declaration or file retry."""
    if not root.has_error:
        return None
    branches, errors = [], []
    pending = [root]
    while pending:
        node = pending.pop()
        child_errors = [c for c in node.children if c.has_error]
        if node.is_error or node.is_missing or not child_errors:
            errors.append(_bounds(node))
        pending.extend(child_errors)
        if node.type in _BODY_FIELDS:
            branch = _find_branch(data, node)
            if branch is not None:
                branches.append(branch)
    if not branches or sorted(errors) != sorted(b.error for b in branches):
        return None
    branches.sort(key=lambda b: b.declaration)
    if any(
        a.declaration[1] >= b.declaration[0] for a, b in zip(branches, branches[1:], strict=False)
    ):
        return None
    return tuple(branches), _outline(root, branches)


def _single_declaration(nodes, lo, hi):
    """Admit one primitive variable declarator with complete original bounds."""
    if len(nodes) != 1:
        return None
    node = nodes[0]
    if node.type != "declaration" or _bounds(node) != (lo, hi):
        return None
    typ = node.child_by_field_name("type")
    declarations = node.children_by_field_name("declarator")
    if typ is None or typ.type != "primitive_type" or len(declarations) != 1:
        return None
    name = declarations[0]
    if name.type == "init_declarator":
        name = name.child_by_field_name("declarator")
    return node if name is not None and name.type == "identifier" else None


def _validated_declarations(parser, data, branches):
    """Validate every original declaration in isolation in one native batch."""
    view = bytearray(b"void semclore_validation(){\n")
    positions = []
    for branch in branches:
        lo, hi = branch.declaration
        view.extend(b"{")
        start = len(view)
        view.extend(data[lo:hi])
        positions.append((start, len(view), lo))
        view.extend(b"}\n")
    view.extend(b"}")
    raw = bytes(view)
    tree = parser.parse(raw)
    root = tree.root_node
    if root.has_error or root.text != raw or len(root.named_children) != 1:
        return None
    body = root.named_children[0].child_by_field_name("body")
    if body is None or len(body.named_children) != len(positions):
        return None
    signatures = []
    for block, (start, end, original) in zip(body.named_children, positions, strict=True):
        if block.type != "compound_statement" or _bounds(block) != (start - 1, end + 1):
            return None
        declaration = _single_declaration(block.named_children, start, end)
        if declaration is None:
            return None
        signatures.append(
            _outline(declaration, project=lambda k, shift=original - start: k + shift)
        )
    return signatures


class _Tree:
    def __init__(self, tree, data, inserted):
        self.tree, self.data, self.inserted = tree, data, tuple(inserted)
        self.synthetic = frozenset(inserted)

    def project(self, offset):
        # A synthetic byte occupies no width in the original source.
        return offset - bisect_left(self.inserted, offset)

    def is_synthetic_block(self, node):
        return (
            node is not None
            and node.type == "compound_statement"
            and (node.start_byte in self.synthetic)
        )

    def wrap(self, node):
        if self.is_synthetic_block(node):
            # Validation established the only named child is the declaration.
            # Consumers see the original declaration in the control body slot.
            (node,) = node.named_children
        return _Node(node, self) if node is not None else None

    @property
    def root_node(self):
        return self.wrap(self.tree.root_node)


class _Node:
    """Keep native ownership while exposing original coordinates and tokens."""

    def __init__(self, node, owner):
        self.node, self.owner = node, owner

    @property
    def start_byte(self):
        return self.owner.project(self.node.start_byte)

    @property
    def end_byte(self):
        return self.owner.project(self.node.end_byte)

    @property
    def text(self):
        return self.owner.data[self.start_byte : self.end_byte]

    @property
    def children(self):
        return [self.owner.wrap(n) for n in self.node.children]

    @property
    def named_children(self):
        return [self.owner.wrap(n) for n in self.node.named_children]

    @property
    def parent(self):
        parent = self.node.parent
        if self.owner.is_synthetic_block(parent):
            parent = parent.parent
        return self.owner.wrap(parent)

    @property
    def prev_named_sibling(self):
        # Use the block's slot when finding siblings of the projected branch.
        parent = self.node.parent
        slot = parent if self.owner.is_synthetic_block(parent) else self.node
        return self.owner.wrap(slot.prev_named_sibling)

    def child_by_field_name(self, name):
        return self.owner.wrap(self.node.child_by_field_name(name))

    def __getattr__(self, name):
        if name in {"type", "is_named", "is_missing", "is_error", "has_error"}:
            return getattr(self.node, name)
        raise AttributeError(name)


def _matches(root, view, branches, outline, signatures, project):
    # Only the two synthetic braces and the independently parsed declaration
    # may occupy the repaired body. Every surrounding field must match.
    if (
        root.has_error
        or root.text != view
        or _outline(root, branches, project, retry=True) != outline
    ):
        return False
    owners = {(n.type, *map(project, _bounds(n))): n for n in _walk(root) if n.type in _BODY_FIELDS}
    for branch, expected in zip(branches, signatures, strict=True):
        owner = owners.get((branch.owner_type, *branch.owner))
        body = owner.child_by_field_name(branch.body_field) if owner is not None else None
        if body is None or body.type != "compound_statement":
            return False
        if tuple(map(project, _bounds(body))) != branch.declaration:
            return False
        declaration = _single_declaration(
            body.named_children, body.start_byte + 1, body.end_byte - 1
        )
        if declaration is None or _outline(declaration, project=project) != expected:
            return False
    return True


def parse_cpp_unbraced_if(parser, data, repair):
    branches, outline = repair
    signatures = _validated_declarations(parser, data, branches)
    if signatures is None:
        return parser.parse(data)
    view, inserted, cursor = bytearray(), [], 0
    for branch in branches:
        lo, hi = branch.declaration
        for offset, brace in [(lo, b"{"), (hi, b"}")]:
            view.extend(data[cursor:offset])
            inserted.append(len(view))
            view.extend(brace)
            cursor = offset
    view.extend(data[cursor:])
    raw = bytes(view)
    tree = _Tree(parser.parse(raw), data, inserted)
    if _matches(tree.tree.root_node, raw, branches, outline, signatures, tree.project):
        return tree
    del tree
    return parser.parse(data)
