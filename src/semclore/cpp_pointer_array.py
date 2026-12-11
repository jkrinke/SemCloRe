"""Removable compatibility for diagnosed C++ pointer-array new expressions.

The native grammar stops `new T*[n]` at T and recovers the pointer/array tail as
lambda syntax. Blank only independently located star tokens in a parser view;
require a clean array allocation with unchanged type, surroundings and opaque
atoms. Original stars are exposed as syntax leaves, never removed from outputs.
"""

import re
from dataclasses import dataclass, replace

_POINTERS = re.compile(rb"(?:[ \t\r\n\f]*\*)+[ \t\r\n\f]*(?=\[)")
_OPAQUE = {"comment", "string_literal", "raw_string_literal", "char_literal", "preproc_arg"}


def _walk(root):
    pending = [root]
    while pending:
        node = pending.pop()
        yield node
        if node.type not in _OPAQUE:
            pending.extend(reversed(node.children))


def _inside(node, regions):
    return any(lo <= node.start_byte and node.end_byte <= hi for lo, hi in regions)


def _signature(root, data, lexical, regions=()):
    """Detach original token types/roles/bytes, treating opaque atoms as indivisible."""
    roles = {(s.start, s.end): s.kind for s in lexical(root)}
    result, pending = [], [root]
    while pending:
        node = pending.pop()
        if _inside(node, regions):
            continue
        bounds = (node.start_byte, node.end_byte)
        role = roles.get(bounds)
        if role is not None or not node.children:
            result.append((*bounds, node.type, role, data[bounds[0] : bounds[1]]))
        else:
            pending.extend(reversed(node.children))
    return tuple(result)


def _structure(root, plans, *, original=False, splits=()):
    """Keep syntax outside each allocation, including enclosing statement roles.

    A failed assignment/init declarator can stop at the truncated allocation.
    Only that exact endpoint is allowed to extend to the validated array end.
    All other outside node types, boundaries and traversal order must survive.
    """
    regions = tuple((p.start, p.end) for p in plans)
    extensions = {p.prefix_end: p.end for p in plans if p.initializer is None} if original else {}
    result, pending, seen = [], [root], set()
    while pending:
        node = pending.pop()
        split = next((s for s in splits if _inside(node, (s.owner,))), None) if splits else None
        if split is not None:
            # Native recovery merges two statements; the retry separates them.
            # Reserve one position in their unchanged compound scope, then check
            # both complete statement trees against independent fragments below.
            if split.owner not in seen:
                result.append(("split_statements", *split.owner))
                seen.add(split.owner)
            continue
        if _inside(node, regions):
            continue
        result.append((node.type, node.start_byte, extensions.get(node.end_byte, node.end_byte)))
        pending.extend(reversed(node.children))
    return tuple(result)


@dataclass(frozen=True)
class _Allocation:
    start: int
    prefix_end: int
    end: int
    bracket: int
    stars: tuple[int, ...]
    prefix_tokens: tuple
    initializer: tuple[int, int] | None = None
    array_end: int | None = None
    tail_tokens: tuple = ()
    initializer_error: tuple[int, int] | None = None


@dataclass(frozen=True)
class _Split:
    """Two original semicolon-delimited statements merged by native recovery."""

    owner: tuple[int, int]
    scope: tuple[int, int]
    fragments: tuple[tuple[int, int], ...]
    error: tuple[int, int]
    owner_type: str
    # Populated only by independent native fragment validation, never by the
    # damaged full tree or the eventual full-source retry.
    expected: tuple = ()


@dataclass(frozen=True)
class _Repair:
    allocations: tuple[_Allocation, ...]
    outside_tokens: tuple
    outside_structure: tuple
    splits: tuple[_Split, ...] = ()


def _allocation(allocation, match, end, data, lexical):
    """Use a complete native type prefix; do not infer names or declarators."""
    typ = allocation.child_by_field_name("type")
    if (
        typ is None
        or typ.end_byte != allocation.end_byte
        or allocation.child_by_field_name("placement") is not None
        or allocation.child_by_field_name("arguments") is not None
        or allocation.child_by_field_name("declarator") is not None
    ):
        return None
    return _Allocation(
        allocation.start_byte,
        allocation.end_byte,
        end,
        match.end(),
        tuple(i for i in range(match.start(), match.end()) if data[i] == ord("*")),
        _signature(allocation, data, lexical),
    )


def _fragmented(data, error, lexical):
    """Recognise a complete one-name array capture and an absorbed semicolon.

    This covers recovery as a binary/pointer expression followed by an identifier
    expression. It is deliberately limited to ordinary compound-statement children:
    a for-header separator or a dangling controlled statement cannot authorise
    splitting. Complex/missing captures remain outside this extension.
    """
    children = [n for n in error.children if n.type != "comment"]
    if len(children) != 2:
        return None
    capture, separator = children
    if (
        capture.type != "lambda_capture_specifier"
        or capture.has_error
        or separator.type != ";"
        or separator.is_missing
        or separator.end_byte != error.end_byte
        or data[capture.start_byte : capture.start_byte + 1] != b"["
        or data[capture.end_byte - 1 : capture.end_byte] != b"]"
        or data[capture.end_byte : separator.start_byte].strip()
    ):
        return None
    names = [n for n in capture.named_children if n.type != "comment"]
    if len(names) != 1 or names[0].type != "identifier":
        return None
    owner = error.parent
    while owner is not None and owner.type not in {
        "declaration",
        "expression_statement",
        "return_statement",
    }:
        owner = owner.parent
    if owner is None or owner.parent is None or owner.parent.type != "compound_statement":
        return None
    last = owner.children[-1]
    if last.type != ";" or last.is_missing or last.start_byte <= separator.end_byte:
        return None
    following = [
        n
        for n in _walk(owner)
        if n.start_byte >= separator.end_byte and n.type != "comment" and not n.children
    ]
    if not following or following[0].type != "identifier":
        return None
    candidates = []
    for node in _walk(owner):
        if node.type != "new_expression" or node.has_error or node.end_byte > error.start_byte:
            continue
        match = _POINTERS.match(data, node.end_byte, capture.start_byte + 1)
        if match is None or match.end() != capture.start_byte:
            continue
        stars = [i for i in range(match.start(), match.end()) if data[i] == ord("*")]
        if error.start_byte not in {stars[0], capture.start_byte}:
            continue
        plan = _allocation(node, match, capture.end_byte, data, lexical)
        if plan is not None:
            candidates.append(plan)
    if len(candidates) != 1:
        return None
    split = _Split(
        (owner.start_byte, owner.end_byte),
        (owner.parent.start_byte, owner.parent.end_byte),
        ((owner.start_byte, separator.end_byte), (separator.end_byte, owner.end_byte)),
        (error.start_byte, error.end_byte),
        owner.type,
    )
    return candidates[0], split


def _initialised(data, binary, lexical):
    """Recognise a complete array tail misread as a lambda with a broken body.

    The apparent multiplication must consist of an allocation prefix, pointer
    stars, a complete one-name capture and a real brace group. A clean lambda
    or one containing other statements cannot supply an initializer plan.
    """
    left = binary.child_by_field_name("left")
    right = binary.child_by_field_name("right")
    operator = binary.child_by_field_name("operator")
    if (
        left is None
        or left.type != "new_expression"
        or left.has_error
        or right is None
        or not right.has_error
        or operator is None
        or operator.type != "*"
    ):
        return None
    while right.type == "pointer_expression":
        operator = right.child_by_field_name("operator")
        argument = right.child_by_field_name("argument")
        if operator is None or operator.type != "*" or argument is None:
            return None
        right = argument
    if right.type != "lambda_expression" or right.end_byte != binary.end_byte:
        return None
    capture = right.child_by_field_name("captures")
    body = right.child_by_field_name("body")
    if (
        capture is None
        or capture.has_error
        or capture.start_byte != right.start_byte
        or body is None
        or body.type != "compound_statement"
        or body.end_byte != right.end_byte
        or data[capture.start_byte : capture.start_byte + 1] != b"["
        or data[capture.end_byte - 1 : capture.end_byte] != b"]"
        or data[body.start_byte : body.start_byte + 1] != b"{"
        or data[body.end_byte - 1 : body.end_byte] != b"}"
        or not body.children
        or body.children[-1].is_missing
        or [c.type for c in right.children if c.type != "comment"]
        != ["lambda_capture_specifier", "compound_statement"]
    ):
        return None
    if [n.type for n in capture.named_children if n.type != "comment"] != ["identifier"]:
        return None
    members = [n for n in body.named_children if n.type != "comment"]
    if len(members) != 1:
        return None
    member = members[0]
    if member.is_error:
        error = member
    elif member.type == "expression_statement":
        error = member.children[-1]
        if not error.is_missing or error.type != ";":
            return None
    else:
        return None
    # Bind only the diagnosed fake lambda body, not arbitrary errors occurring
    # anywhere within the candidate allocation or its enclosing statement.
    if any(n != error and (n.is_error or n.is_missing) for n in _walk(body)):
        return None
    match = _POINTERS.match(data, left.end_byte, capture.start_byte + 1)
    if match is None or match.end() != capture.start_byte or left.start_byte != binary.start_byte:
        return None
    plan = _allocation(left, match, body.end_byte, data, lexical)
    if plan is None:
        return None
    # Dropping only a zero-width missing semicolon lets us compare original
    # token kinds, roles and bytes across the false lambda and initializer.
    missing = ((error.start_byte, error.end_byte),) if error.is_missing else ()
    tokens = _signature(right, data, lexical, missing)
    if error.is_error and len(error.children) == 1:
        child = error.children[0]
        bounds = (error.start_byte, error.end_byte)
        if (child.start_byte, child.end_byte) == bounds:
            # An opaque literal can cover the entire ERROR wrapper. Its lexical
            # role is still valid, but its token type belongs to the intact child.
            tokens = tuple(
                (*token[:2], child.type, *token[3:])
                if token[:2] == bounds and token[2] == "ERROR"
                else token
                for token in tokens
            )
    return replace(
        plan,
        initializer=(body.start_byte, body.end_byte),
        array_end=capture.end_byte,
        tail_tokens=tokens,
        initializer_error=(error.start_byte, error.end_byte),
    )


def prepare_cpp_pointer_array(data, root, lexical):
    """Recognise complete adjacent new-expression/error pairs, detaching offsets.

    This deliberately excludes pointer qualifiers, comment-separated pointer
    tokens, placement new and unrelated failures. A diagnosed false lambda may
    also supply a brace initializer. Clean parses bypass compatibility.
    """
    if not root.has_error:
        return None
    plans, errors, splits = [], [], []
    for node in _walk(root):
        children = node.children
        if (
            node.is_error
            or node.is_missing
            or (node.has_error and not any(c.has_error for c in children))
        ):
            errors.append((node.start_byte, node.end_byte))
        if node.type == "binary_expression" and node.has_error:
            initialised = _initialised(data, node, lexical)
            if initialised is not None:
                plans.append(initialised)
        if not node.is_error or node.parent is None:
            continue
        fragmented = _fragmented(data, node, lexical)
        if fragmented is not None:
            plan, split = fragmented
            plans.append(plan)
            splits.append(split)
            continue
        match = _POINTERS.match(data, node.start_byte, node.end_byte)
        if match is None or data[node.end_byte - 1 : node.end_byte] != b"]":
            continue
        # The truncated allocation may be inside an assignment preceding ERROR.
        # Do not scan arbitrary preceding source text or an opaque macro body.
        candidates = [
            n
            for child in node.parent.children
            if child.end_byte <= node.start_byte
            for n in _walk(child)
            if n.type == "new_expression"
            and not n.has_error
            and not data[n.end_byte : node.start_byte].strip()
        ]
        if len(candidates) != 1:
            continue
        allocation = candidates[0]
        plan = _allocation(allocation, match, node.end_byte, data, lexical)
        if plan is not None:
            plans.append(plan)
    plans.sort(key=lambda p: p.start)
    if not plans or any(a.end > b.start for a, b in zip(plans, plans[1:], strict=False)):
        return None
    splits.sort(key=lambda s: s.owner)
    if any(a.owner[1] > b.owner[0] for a, b in zip(splits, splits[1:], strict=False)):
        return None
    split_errors = {s.error for s in splits}
    split_errors.update(p.initializer_error for p in plans if p.initializer_error is not None)
    if any(
        (lo, hi) not in split_errors
        and not any(p.initializer is None and p.prefix_end <= lo <= hi <= p.end for p in plans)
        for lo, hi in errors
    ):
        return None
    regions = tuple((p.start, p.end) for p in plans)
    return _Repair(
        tuple(plans),
        _signature(root, data, lexical, regions),
        _structure(root, plans, original=True, splits=splits),
        tuple(splits),
    )


def _matches(root, data, repair, lexical, view):
    """Keep native retry handles local so fallback can release the entire tree."""
    if root.has_error or root.text != view[root.start_byte : root.end_byte]:
        return False
    plans = repair.allocations
    regions = tuple((p.start, p.end) for p in plans)
    if (
        _signature(root, data, lexical, regions) != repair.outside_tokens
        or _structure(root, plans, splits=repair.splits) != repair.outside_structure
    ):
        return False
    if any(_split_structure(root, split) != split.expected for split in repair.splits):
        return False
    allocations = {(n.start_byte, n.end_byte): n for n in _walk(root) if n.type == "new_expression"}
    for plan in plans:
        node = allocations.get((plan.start, plan.end))
        if node is None:
            return False
        declarator = node.child_by_field_name("declarator")
        typ = node.child_by_field_name("type")
        if (
            typ is None
            or typ.end_byte != plan.prefix_end
            or declarator is None
            or declarator.type != "new_declarator"
            or (declarator.start_byte, declarator.end_byte)
            != (plan.bracket, plan.array_end or plan.end)
            or _signature(node, data, lexical, ((plan.prefix_end, plan.end),)) != plan.prefix_tokens
        ):
            return False
        if plan.initializer is not None:
            initializer = node.child_by_field_name("arguments")
            if (
                initializer is None
                or initializer.type != "initializer_list"
                or (initializer.start_byte, initializer.end_byte) != plan.initializer
                or _signature(node, data, lexical, ((plan.start, plan.bracket),))
                != plan.tail_tokens
            ):
                return False
    return True


def _statement_structure(nodes, shift=0):
    """Detach all token/node bounds and field roles within one statement group."""
    result, pending = [], list(reversed(nodes))
    while pending:
        node = pending.pop()
        fields = tuple(
            (field, child.type, child.start_byte + shift, child.end_byte + shift)
            for i, child in enumerate(node.children)
            if (field := node.field_name_for_child(i)) is not None
        )
        result.append((node.type, node.start_byte + shift, node.end_byte + shift, fields))
        pending.extend(reversed(node.children))
    return tuple(result)


def _split_structure(root, split):
    for node in _walk(root):
        if node.type == "compound_statement" and (node.start_byte, node.end_byte) == split.scope:
            children = [n for n in node.children if _inside(n, (split.owner,))]
            return _statement_structure(children)
    return None


def _validated_splits(parser, data, repair):
    """Validate separate original statements in one native batch, then release it.

    Only pointer stars in the first component use the existing parser-only mask.
    The following statement is parsed verbatim in its own compound scope, without
    borrowing a delimiter or expression from its neighbour. Synthetic wrapper
    syntax never reaches extraction/rendering/classification or source identities.
    """
    if not repair.splits:
        return repair
    batch = bytearray(b"void __SemCloRePointerValidation(){\n")
    components = []
    stars = {p for allocation in repair.allocations for p in allocation.stars}
    for index, split in enumerate(repair.splits):
        for part, (lo, hi) in enumerate(split.fragments):
            block = len(batch)
            batch.extend(b"{\n")
            start = len(batch)
            fragment = bytearray(data[lo:hi])
            for star in stars:
                if part == 0 and lo <= star < hi:
                    fragment[star - lo] = ord(" ")
            batch.extend(fragment)
            end = len(batch)
            batch.extend(b"\n}")
            components.append((index, part, lo, start, end, block, len(batch)))
            batch.extend(b"\n")
    batch.extend(b"}")
    batch_view = bytes(batch)
    tree = parser.parse(batch_view)
    if tree.root_node.has_error or tree.root_node.text != batch_view:
        return None
    blocks = {
        (n.start_byte, n.end_byte): n
        for n in _walk(tree.root_node)
        if n.type == "compound_statement"
    }
    expected: list[list[tuple]] = [[] for _ in repair.splits]
    for index, part, lo, start, end, block, close in components:
        node = blocks.get((block, close))
        if node is None:
            return None
        children = [n for n in node.children if n.type not in {"{", "}"}]
        statements = [n for n in children if n.type != "comment"]
        kind = repair.splits[index].owner_type if part == 0 else "expression_statement"
        if len(statements) != 1 or statements[0].type != kind:
            return None
        if not children or any(n.start_byte < start or n.end_byte > end for n in children):
            return None
        expected[index].extend(_statement_structure(children, lo - start))
    return replace(
        repair,
        splits=tuple(
            replace(s, expected=tuple(e)) for s, e in zip(repair.splits, expected, strict=True)
        ),
    )


@dataclass(frozen=True)
class _Star:
    """A validated original punctuation leaf omitted only from the parser view."""

    start_byte: int
    parent: "_Node"
    type: str = "*"
    has_error: bool = False
    is_error: bool = False
    is_missing: bool = False
    children: tuple = ()
    named_children: tuple = ()
    is_named: bool = False

    @property
    def prev_named_sibling(self):
        # Pointer punctuation is anonymous; the type is the preceding named child
        # for every star, including allocations with several pointer levels.
        return self.parent.child_by_field_name("type")

    @property
    def end_byte(self):
        return self.start_byte + 1

    def child_by_field_name(self, name):
        return None


class _Node:
    """Expose the consumer API while keeping native offsets and ownership intact."""

    def __init__(self, node, owner):
        self._node, self._owner = node, owner

    @property
    def children(self):
        children = [self._owner.wrap(n) for n in self._node.children]
        positions = self._owner.stars.get((self.start_byte, self.end_byte), ())
        if self.type == "new_expression" and positions:
            children.extend(_Star(p, self) for p in positions)
            children.sort(key=lambda n: n.start_byte)
        return children

    @property
    def named_children(self):
        return [self._owner.wrap(n) for n in self._node.named_children]

    @property
    def parent(self):
        return self._owner.wrap(self._node.parent)

    @property
    def prev_named_sibling(self):
        return self._owner.wrap(self._node.prev_named_sibling)

    def child_by_field_name(self, name):
        return self._owner.wrap(self._node.child_by_field_name(name))

    def __getattr__(self, name):
        if name in {
            "type",
            "start_byte",
            "end_byte",
            "has_error",
            "is_error",
            "is_missing",
            "is_named",
        }:
            return getattr(self._node, name)
        raise AttributeError(name)


class _Tree:
    def __init__(self, tree, plans):
        self._tree = tree
        self.stars = {(p.start, p.end): p.stars for p in plans}

    def wrap(self, node):
        return _Node(node, self) if node is not None else None

    @property
    def root_node(self):
        return self.wrap(self._tree.root_node)


def parse_cpp_pointer_array(parser, data, repair, lexical):
    """Use one full retry; reject any changed context or remaining source error.

    Masking is confined to original star bytes. The wrapper reinserts those leaves
    for token-based consumers; all slices, IDs, hashes and lines use original data.
    Remove this module and its hook once native grammars pass the fidelity and
    negative controls unaided. Native/type/constant-expression validity is not
    established by syntax acceptance.
    """
    repair = _validated_splits(parser, data, repair)
    if repair is None:
        return parser.parse(data)
    view = bytearray(data)
    for plan in repair.allocations:
        for position in plan.stars:
            view[position] = ord(" ")
    parser_view = bytes(view)
    tree = parser.parse(parser_view)
    if _matches(tree.root_node, data, repair, lexical, parser_view):
        return _Tree(tree, repair.allocations)
    del tree
    return parser.parse(data)
