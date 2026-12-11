"""Removable byte-aligned compatibility for non-leading C++ friend definitions.

The pinned grammar rejects `V friend f(...) {...}` inside a class although the
specifier order is legal. A diagnosed friend token becomes an equal-width inline
specifier in the parser view only. Consumers always read the original friend
bytes; no keyword is deleted or moved and no C++ binding/type validity is claimed.
"""

from dataclasses import dataclass

_OPAQUE = {"comment", "string_literal", "raw_string_literal", "char_literal", "preproc_arg"}


def _walk(root):
    pending = [root]
    while pending:
        node = pending.pop()
        yield node
        if node.type not in _OPAQUE:
            pending.extend(reversed(node.children))


def _bounds(node):
    return (node.start_byte, node.end_byte) if node is not None else None


def _class_body(function):
    """Require a non-local class body, without crossing another callable body.

    Do not turn a global friend or a duplicate leading friend into a member
    definition. Local classes cannot define friends; keep them outside this fix.
    Templates between the function and its class remain part of the original AST.
    """
    parent = function.parent
    while parent is not None:
        if parent.type in {"compound_statement", "friend_declaration"}:
            return None
        if parent.type == "field_declaration_list":
            owner = parent.parent
            if owner is None or owner.type not in {
                "class_specifier",
                "struct_specifier",
                "union_specifier",
            }:
                return None
            ancestor = owner.parent
            while ancestor is not None:
                if ancestor.type == "compound_statement":
                    return None
                ancestor = ancestor.parent
            return parent
        parent = parent.parent
    return None


def _fields(function):
    return tuple(
        _bounds(function.child_by_field_name(name)) for name in ("type", "declarator", "body")
    )


def sized_friend_keyword(node, *, data=None, require_class=True):
    """Recognise one native-clean keyword hidden inside a sized return type.

    The grammar can read ``unsigned long friend`` as a sized type ending in a
    type name. Only the literal reserved keyword in a complete function header
    qualifies; ordinary type names, fields and opaque atoms remain untouched.
    Rendering may inspect a sliced definition before verifying its original
    class context, but lexical consumers must require the non-local class.
    """
    if node.type != "type_identifier":
        return False
    typ = node.parent
    if typ is None or typ.type != "sized_type_specifier":
        return False
    # Mapped parser nodes omit native text. Consumers of those views supply
    # original bytes rather than exposing a masked parser spelling.
    spelling = data[node.start_byte : node.end_byte] if data is not None else node.text
    if spelling != b"friend":
        return False
    parts = [child for child in typ.children if child.type != "comment"]
    if (
        len(parts) < 2
        or (parts[-1].type, _bounds(parts[-1])) != (node.type, _bounds(node))
        or any(child.type not in {"signed", "unsigned", "short", "long"} for child in parts[:-1])
    ):
        return False
    function = typ.parent
    if (
        function is None
        or function.type not in {"function_definition", "field_declaration"}
        or typ.has_error
        or _bounds(function.child_by_field_name("type")) != _bounds(typ)
        or function.child_by_field_name("declarator") is None
    ):
        return False
    declarator = function.child_by_field_name("declarator")
    # Body errors cannot change a complete header's keyword role. This also
    # keeps signatures stable across independent compatibility retries.
    if declarator.has_error:
        return False
    if function.type == "field_declaration":
        # A named field is not a friend function declaration. No body exists
        # here, so a function declarator supplies that proof. Unwrap only return
        # pointer/reference syntax; an ordinary field or array cannot qualify.
        while declarator.type in {"pointer_declarator", "reference_declarator"}:
            children = [c for c in declarator.named_children if c.type != "comment"]
            nested = declarator.child_by_field_name("declarator")
            declarator = (
                nested if nested is not None else (children[0] if len(children) == 1 else None)
            )
            if declarator is None:
                return False
        if declarator.type != "function_declarator":
            return False
    elif function.child_by_field_name("body") is None:
        return False
    return not require_class or _class_body(function) is not None


def _snapshot(root, data, lexical, positions):
    """Detach all unmodified syntax and token roles; opaque atoms stay whole.

    Only the rejected token's subtree is excluded. Everything else, including
    function/class boundaries, body syntax, calls and literal contents, must be
    identical after retry. No original native nodes escape preparation.
    """
    regions = {(p, p + 6) for p in positions}
    structure, tokens = [], []
    roles = {(span.start, span.end): span.kind for span in lexical(root)}
    pending = [root]
    while pending:
        node = pending.pop()
        bounds = _bounds(node)
        if bounds in regions:
            continue
        structure.append((node.type, *bounds))
        role = roles.get(bounds)
        if role is not None or not node.children:
            tokens.append((*bounds, node.type, role, data[bounds[0] : bounds[1]]))
        else:
            pending.extend(reversed(node.children))
    return tuple(structure), tuple(tokens)


@dataclass(frozen=True)
class _Friend:
    position: int
    function: tuple[int, int]
    class_body: tuple[int, int]
    fields: tuple


@dataclass(frozen=True)
class _Repair:
    friends: tuple[_Friend, ...]
    snapshot: tuple


def prepare_cpp_friend(data, root, lexical):
    """Accept only exact rejected friend tokens after a complete return type."""
    if not root.has_error or b"friend" not in data:
        return None
    plans, errors = [], []
    for node in _walk(root):
        children = node.children
        if (
            node.is_error
            or node.is_missing
            or (node.has_error and not any(child.has_error for child in children))
        ):
            errors.append(_bounds(node))
        function = node.parent
        if (
            not node.is_error
            or data[node.start_byte : node.end_byte] != b"friend"
            or function is None
            or function.type != "function_definition"
        ):
            continue
        typ = function.child_by_field_name("type")
        declarator = function.child_by_field_name("declarator")
        body = function.child_by_field_name("body")
        owner = _class_body(function)
        if (
            typ is None
            or typ.has_error
            or declarator is None
            or declarator.has_error
            or body is None
            or body.has_error
            or owner is None
            or not typ.end_byte <= node.start_byte < node.end_byte <= declarator.start_byte
        ):
            continue
        plans.append(_Friend(node.start_byte, _bounds(function), _bounds(owner), _fields(function)))
    if not plans or len({p.function for p in plans}) != len(plans):
        return None
    # Every original failure must be this exact keyword, including multiplicity.
    # Missing tokens, other error spans and unexposed recovery remain diagnosed.
    expected = [(p.position, p.position + 6) for p in plans]
    if sorted(errors) != sorted(expected):
        return None
    return _Repair(tuple(plans), _snapshot(root, data, lexical, [p.position for p in plans]))


def _matches(root, data, repair, lexical, view):
    """Validate the complete retry before allowing any original error to vanish."""
    if root.has_error or root.text != view[root.start_byte : root.end_byte]:
        return False
    if _snapshot(root, data, lexical, [p.position for p in repair.friends]) != repair.snapshot:
        return False
    functions = {_bounds(n): n for n in _walk(root) if n.type == "function_definition"}
    for plan in repair.friends:
        function = functions.get(plan.function)
        if (
            function is None
            or _fields(function) != plan.fields
            or _bounds(_class_body(function)) != plan.class_body
        ):
            return False
        # The replacement must remain a plain, non-identifier keyword atom. Its
        # original spelling therefore survives identifier/literal abstraction too.
        if not any(
            child.type == "storage_class_specifier"
            and _bounds(child) == (plan.position, plan.position + 6)
            and len(child.children) == 1
            and child.children[0].type == "inline"
            and not child.children[0].children
            and child.text == b"inline"
            for child in function.children
        ):
            return False
    return True


def parse_cpp_friend(parser, data, repair, lexical):
    """Retry once, releasing failed native handles before any fallback parse.

    Only six-byte friend tokens change in the parser view; all output text comes
    from the original source. Require a clean full tree rather than combining
    arbitrary partial repairs. Clean upstream parses bypass this module. Remove
    the module/hook when released grammars pass fidelity and negative tests alone.
    """
    view = bytearray(data)
    for plan in repair.friends:
        view[plan.position : plan.position + 6] = b"inline"
    parser_view = bytes(view)
    tree = parser.parse(parser_view)
    if _matches(tree.root_node, data, repair, lexical, parser_view):
        return tree
    del tree
    return parser.parse(data)
