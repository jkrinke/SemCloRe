"""Removable, branch-preserving C# constructor-initialiser compatibility.

Validate directives and every complete branch independently, then graft detached
original-coordinate syntax onto a clean constructor skeleton. No conditional is
executed and no branch is selected as the source/comparison population.
"""

import re
from bisect import bisect_right
from dataclasses import dataclass

_DIRECTIVE = re.compile(rb"^[ \t]*#(if|elif|else|endif)\b[^\r\n]*", re.MULTILINE)


def _walk(root):
    pending = [root]
    while pending:
        node = pending.pop()
        yield node
        pending.extend(reversed(node.children))


def _bounds(node):
    return (node.start_byte, node.end_byte) if node is not None else None


def _blank(data):
    """Preserve every byte position and physical terminator in a parse-only mask."""
    return re.sub(rb"[^\r\n]", b" ", data)


@dataclass(frozen=True)
class _Plan:
    region: tuple[int, int]
    directives: tuple[tuple[int, int], ...]
    branches: tuple[tuple[int, int], ...]


def prepare_csharp_conditional(data, root, lexical):
    """Find flat complete groups; the later skeleton must prove ctor ownership.

    Recovery may lose the constructor body entirely for a Boolean condition.
    Therefore failed native declaration boundaries cannot be our authority. Only
    native opaque spans are reused here; independent clean skeleton/fragment
    parses must establish all callable and expression boundaries afterwards.
    """
    if not root.has_error:
        return ()
    opaque = sorted((s.start, s.end) for s in lexical(root) if s.kind in {"STR", "comment"})
    starts = [lo for lo, _ in opaque]

    def shield(position):
        index = bisect_right(starts, position) - 1
        return index >= 0 and position < opaque[index][1]

    directives = [m for m in _DIRECTIVE.finditer(data) if not shield(m.start())]
    plans, index = [], 0
    while index < len(directives):
        if directives[index].group(1) != b"if":
            index += 1
            continue
        end, depth, nested = index + 1, 1, False
        while end < len(directives):
            kind = directives[end].group(1)
            if kind == b"if":
                depth += 1
                nested = True
            elif kind == b"endif":
                depth -= 1
                if not depth:
                    break
            end += 1
        group = directives[index : end + 1]
        index = end + 1
        kinds = [m.group(1) for m in group]
        if (
            nested
            or depth
            or len(kinds) < 3
            or kinds != [b"if", *([b"elif"] * (len(kinds) - 3)), b"else", b"endif"]
        ):
            continue
        if any(
            data[data.rfind(b"\n", 0, m.start()) + 1 : m.start()].strip(b" \t\r") for m in group
        ):
            continue
        branches = tuple((a.end(), b.start()) for a, b in zip(group, group[1:], strict=False))
        if any(not data[a:b].lstrip().startswith((b":", b"//", b"/*")) for a, b in branches):
            continue
        plans.append(
            _Plan(
                (group[0].start(), group[-1].end()),
                tuple((m.start(), m.end()) for m in group),
                branches,
            )
        )
    return tuple(plans)


@dataclass(frozen=True)
class _Detached:
    """Primitive fragment syntax; no native node/tree or wrapper text escapes."""

    type: str
    start_byte: int
    end_byte: int
    is_named: bool
    children: tuple = ()
    fields: tuple = ()
    has_error: bool = False
    is_error: bool = False
    is_missing: bool = False
    parent: None = None

    @property
    def named_children(self):
        return tuple(n for n in self.children if n.is_named)

    def child_by_field_name(self, name):
        return next((self.children[i] for field, i in self.fields if field == name), None)


def _detach(root, shift=0):
    """Postorder copying avoids Python recursion limits on nested expressions."""
    copies: dict[int, _Detached] = {}
    pending = [(root, False)]
    while pending:
        node, closing = pending.pop()
        children = node.children
        if not closing:
            pending.append((node, True))
            pending.extend((n, False) for n in reversed(children))
            continue
        fields = tuple(
            (name, i) for i in range(len(children)) if (name := node.field_name_for_child(i))
        )
        copies[node.id] = _Detached(
            node.type,
            node.start_byte + shift,
            node.end_byte + shift,
            node.is_named,
            tuple(copies[n.id] for n in children),
            fields,
        )
    return copies[root.id]


def _directives(parser, data, plans):
    view = bytearray(_blank(data))
    for plan in plans:
        for lo, hi in plan.directives:
            view[lo:hi] = data[lo:hi]
    tree = parser.parse(bytes(view))
    if tree.root_node.has_error:
        return None
    expected = set()
    for plan in plans:
        for lo, hi in plan.directives:
            start = lo + data[lo:hi].index(b"#")
            directive = _DIRECTIVE.match(data, lo, hi)
            if directive is None:
                return None
            keyword = b"#" + directive.group(1)
            expected.add((start, start + len(keyword), keyword.decode()))
    actual = {
        (n.start_byte, n.end_byte, n.type)
        for n in _walk(tree.root_node)
        if n.type in {"#if", "#elif", "#else", "#endif"}
    }
    if actual != expected:
        return None
    # The grammar admits integer/string expressions in #if, whereas C# allows
    # only Boolean symbols/literals/operators. Do not turn that extra permissive
    # grammar coverage into acceptance of an invalid original conditional header.
    for node in _walk(tree.root_node):
        if node.type not in {"preproc_if", "preproc_elif"}:
            continue
        condition = node.child_by_field_name("condition")
        if condition is None:
            return None
        for part in _walk(condition):
            if part.is_named and part.type not in {
                "identifier",
                "boolean_literal",
                "binary_expression",
                "unary_expression",
                "parenthesized_expression",
                "comment",
            }:
                return None
    # Flatten only directive structure, retaining comments as complete atoms.
    # Initializer trees are inserted between these original-coordinate tokens.
    tokens = []
    for node in _walk(tree.root_node):
        if not node.children:
            tokens.append(_detach(node))
    return tokens


def _initializers(parser, data, plans):
    """Validate every arm in one batch, with exact authored wrapper boundaries."""
    batch, fragments = bytearray(), []
    for plan in plans:
        for lo, hi in plan.branches:
            batch.extend(b"class __M{__M()")
            start = len(batch)
            batch.extend(data[lo:hi])
            end = len(batch)
            batch.extend(b"{}}\n")
            fragments.append((lo, start, end))
    tree = parser.parse(bytes(batch))
    classes = tree.root_node.named_children
    if tree.root_node.has_error or len(classes) != len(fragments):
        return None
    results = []
    for cls, (original, start, end) in zip(classes, fragments, strict=True):
        body = cls.child_by_field_name("body")
        constructors = (
            [n for n in body.named_children if n.type == "constructor_declaration"] if body else []
        )
        if cls.type != "class_declaration" or len(constructors) != 1:
            return None
        constructor = constructors[0]
        if _bounds(constructor.child_by_field_name("body")) != (end, end + 2):
            return None
        # Capture maximal original fragment nodes (including leading/trailing
        # comments), never authored class/name/parameter/body wrapper tokens.
        roots, pending = [], [cls]
        while pending:
            node = pending.pop()
            if start <= node.start_byte and node.end_byte <= end:
                roots.append(node)
            elif node.end_byte > start and node.start_byte < end:
                pending.extend(reversed(node.children))
        if sum(n.type == "constructor_initializer" for n in roots) != 1 or any(
            n.type not in {"constructor_initializer", "comment"} for n in roots
        ):
            return None
        # Detached arms cannot contribute extra callable declarations with lost
        # enclosing scopes. Leave such unusually complex contexts diagnosed.
        if any(
            n.type.endswith(("_declaration", "_statement")) for root in roots for n in _walk(root)
        ):
            return None
        results.append(tuple(_detach(n, original - start) for n in roots))
    return results


class _Node:
    """Original-byte skeleton nodes, exposing only operations used by consumers."""

    def __init__(self, node, owner):
        self._node, self._owner = node, owner

    @property
    def children(self):
        children = [self._owner.wrap(n) for n in self._node.children]
        group = (
            self._owner.groups.get(self._node.start_byte)
            if self._node.type == "constructor_declaration"
            else None
        )
        return sorted([*children, group], key=lambda n: n.start_byte) if group else children

    @property
    def named_children(self):
        return [n for n in self.children if n.is_named]

    @property
    def parent(self):
        return self._owner.wrap(self._node.parent)

    def child_by_field_name(self, name):
        return self._owner.wrap(self._node.child_by_field_name(name))

    def __getattr__(self, name):
        if name in {
            "type",
            "start_byte",
            "end_byte",
            "is_named",
            "has_error",
            "is_error",
            "is_missing",
        }:
            return getattr(self._node, name)
        raise AttributeError(name)


class _Tree:
    def __init__(self, tree, groups):
        self._tree, self.groups = tree, groups

    def wrap(self, node):
        return _Node(node, self) if node is not None else None

    @property
    def root_node(self):
        return self.wrap(self._tree.root_node)


def _skeleton_owners(tree, plans):
    """Prove every removed group lies between a real ctor's parameters and body."""
    starts = [p.region[0] for p in plans]
    owners = {}
    for node in _walk(tree.root_node):
        if node.type != "constructor_declaration":
            continue
        parameters = node.child_by_field_name("parameters")
        body = node.child_by_field_name("body")
        if parameters is None or body is None:
            continue
        index = bisect_right(starts, parameters.end_byte - 1)
        if index >= len(plans) or plans[index].region[1] > body.start_byte:
            continue
        # Exactly one complete group can replace the otherwise absent initializer.
        # A surviving initializer or two groups in one header must not be merged.
        if (index + 1 < len(plans) and plans[index + 1].region[0] < body.start_byte) or any(
            n.type == "constructor_initializer" for n in node.named_children
        ):
            return None
        owners[node.start_byte] = index
    return owners if len(owners) == len(plans) else None


def parse_csharp_conditional(parser, data, plans):
    """Batch-check directives and arms, then graft all arms onto a clean skeleton.

    Native trees are released between phases. Groups contain detached original
    tokens only, so returning a failed check never retains a fragment tree during
    the original-source fallback parse. No branch cross-product is constructed.
    """
    tokens = _directives(parser, data, plans)
    arms = _initializers(parser, data, plans) if tokens is not None else None
    if arms is None:
        return parser.parse(data)
    groups: dict[int, _Detached] = {}
    index = 0
    starts = [n.start_byte for n in tokens]
    for plan in plans:
        # Groups are disjoint; indexed slicing avoids quadratic work when a
        # generated file contains many conditional constructors and directives.
        left = bisect_right(starts, plan.region[0] - 1)
        right = bisect_right(starts, plan.region[1] - 1)
        children = list(tokens[left:right])
        for _ in plan.branches:
            children.extend(arms[index])
            index += 1
        groups[len(groups)] = _Detached(
            "preproc_if",
            plan.region[0],
            plan.region[1],
            True,
            tuple(sorted(children, key=lambda n: n.start_byte)),
        )
    view = bytearray(data)
    for plan in plans:
        lo, hi = plan.region
        view[lo:hi] = _blank(data[lo:hi])
    tree = parser.parse(bytes(view))
    owners = _skeleton_owners(tree, plans) if not tree.root_node.has_error else None
    if owners is not None:
        return _Tree(tree, {start: groups[index] for start, index in owners.items()})
    del tree
    return parser.parse(data)
