"""Removable, byte-aligned compatibility for swallowed empty-macro newlines.

The pinned C/C++ grammars can read the next physical line as the replacement
of an empty function-like macro with trailing horizontal whitespace. Do not
expand macros, choose conditional arms or repair incomplete source: require a
clean full retry.
"""

import re
from dataclasses import dataclass

# Every eligible repair has a nonempty horizontal gap immediately before LF,
# optionally separated by CR bytes. Match its last horizontal byte only: a '+'
# repetition would backtrack quadratically on long unrelated whitespace runs.
_EMPTY_TAIL = re.compile(rb"[ \t]\r*\n")

_OPAQUE = {
    "comment",
    "string_literal",
    "raw_string_literal",
    "char_literal",
    "system_lib_string",
    "preproc_arg",
}


def _walk(root):
    pending = [root]
    while pending:
        node = pending.pop()
        yield node
        if not node.is_error and not node.is_missing and node.type not in _OPAQUE:
            pending.extend(reversed(node.children))


def _tokens(root):
    """Detach parameter/header syntax without retaining native node handles."""
    if root is None:
        return ()
    pending, result = [root], []
    while pending:
        node = pending.pop()
        if node.children:
            pending.extend(reversed(node.children))
        else:
            result.append((node.type, node.start_byte, node.end_byte))
    return tuple(result)


def _headers(root):
    """Detach visible macro/conditional headers, including every real arm marker.

    A swallowed #else can put subsequent native nodes in the wrong arm. Preserve
    the original header tokens rather than trusting those provisional parents;
    a clean final parse must reconstruct nesting from the unchanged directives.
    """
    result = []
    for node in _walk(root):
        if node.type in {
            "preproc_def",
            "preproc_function_def",
            "preproc_if",
            "preproc_ifdef",
            "preproc_else",
            "preproc_elif",
            "preproc_elifdef",
        }:
            result.append(
                (
                    node.type,
                    node.start_byte,
                    tuple(
                        _tokens(node.child_by_field_name(field))
                        for field in ("name", "parameters", "condition")
                    ),
                )
            )
        elif (
            node.type
            in {"#if", "#ifdef", "#ifndef", "#else", "#elif", "#elifdef", "#elifndef", "#endif"}
            and not node.is_missing
        ):
            result.append((node.type, node.start_byte, node.end_byte))
    return tuple(result)


@dataclass(frozen=True)
class _Macro:
    start: int
    name: tuple
    parameters: tuple
    gap: tuple[int, int]
    line_end: int
    swallowed: tuple[int, int]


@dataclass(frozen=True)
class _Repair:
    macros: tuple[_Macro, ...]
    atoms: tuple
    headers: tuple


def prepare_empty_macros(data: bytes, root) -> _Repair | None:
    """Recognise actual definition nodes with an empty original physical tail.

    Ignore error/literal interiors, object macros, nonempty replacements, explicit
    continuations and non-directive prefixes. The native replacement must start
    after an unescaped physical LF, with only whitespace before its first token.
    Even a clean native tree can silently swallow a complete function this way.
    """
    # Rendering reparses each method. Most such inputs cannot contain this
    # defect, so reject absent necessary byte witnesses before touching the CST.
    # These are a superset, not a lexer: native/header/opaque guards below still
    # decide eligibility, including definitions hidden in comments or literals.
    if b"define" not in data or _EMPTY_TAIL.search(data) is None:
        return None
    plans, atoms = [], []
    for node in _walk(root):
        if node.type in _OPAQUE and not node.has_error:
            atoms.append((node.type, node.start_byte, node.end_byte))
        if node.type != "preproc_function_def":
            continue
        name = node.child_by_field_name("name")
        params = node.child_by_field_name("parameters")
        value = node.child_by_field_name("value")
        if (
            name is None
            or params is None
            or value is None
            or name.has_error
            or params.has_error
            or name.is_missing
            or params.is_missing
        ):
            continue
        # Native parameter nodes can also cross an unescaped physical newline.
        # Their apparent closing ')' is not proof of a complete directive header.
        # Multiline headers (including real continuations) stay outside this fix.
        header = data[node.start_byte : params.end_byte]
        if b"\n" in header or b"\r" in header:
            continue
        line = data.rfind(b"\n", 0, node.start_byte) + 1
        prefix = data[line : node.start_byte]
        if line == 0:
            prefix = prefix.removeprefix(b"\xef\xbb\xbf")
        if prefix.strip(b" \t"):
            continue
        if line and data[: line - 1].rstrip(b" \t\r").endswith(b"\\"):
            continue
        end = data.find(b"\n", params.end_byte)
        if end < 0:
            continue
        tail = data[params.end_byte : end].rstrip(b"\r")
        if not tail or tail.strip(b" \t") or value.start_byte <= end:
            continue
        if data[end + 1 : value.start_byte].strip(b" \t\r\n"):
            continue
        plans.append(
            _Macro(
                node.start_byte,
                _tokens(name),
                _tokens(params),
                (params.end_byte, params.end_byte + len(tail)),
                end,
                (value.start_byte, value.end_byte),
            )
        )
    if not plans:
        return None
    # Only cross-line replacements are reclassified. Preserve every other
    # recognised opaque atom, including real nonempty replacement lists.
    swallowed = {p.swallowed for p in plans}
    atoms = [a for a in atoms if not (a[0] == "preproc_arg" and a[1:] in swallowed)]
    return _Repair(tuple(plans), tuple(atoms), _headers(root))


def _matches(root, repair):
    """Keep candidate nodes in a scope ending before any fallback allocation."""
    if root.has_error:
        return False
    nodes = list(_walk(root))
    atoms = {(n.type, n.start_byte, n.end_byte) for n in nodes if n.type in _OPAQUE}
    if not set(repair.atoms) <= atoms or not set(repair.headers) <= set(_headers(root)):
        return False
    macros = {n.start_byte: n for n in nodes if n.type == "preproc_function_def"}
    for plan in repair.macros:
        node = macros.get(plan.start)
        if node is None or node.child_by_field_name("value") is not None:
            return False
        if (
            _tokens(node.child_by_field_name("name")) != plan.name
            or _tokens(node.child_by_field_name("parameters")) != plan.parameters
        ):
            return False
        if not plan.gap[0] <= node.end_byte <= plan.line_end + 1:
            return False
    return True


def parse_empty_macros(parse_view, data: bytes, repair):
    """Retry through existing compatibility stages, without recursive discovery.

    LF padding terminates the empty replacement immediately at the same byte
    positions. Extra parser rows are internal; every reported line comes from
    the original LF index. Source slices and report lines still use the
    original snapshot. An incomplete or changed candidate restores the original
    pipeline, retaining its diagnostics. Remove this module/hook when fixed
    grammars pass the regression, fidelity and negative controls unaided.
    """
    view = bytearray(data)
    plans, atoms, headers = {}, set(), set()
    while repair is not None:
        # Adjacent definitions can hide one another. Discover another batch only
        # after releasing the preceding native tree; no node handles are retained.
        # Each round must edit a new gap, so retries are bounded by source length.
        if any(plan.start in plans for plan in repair.macros):
            break
        atoms.update(repair.atoms)
        headers.update(repair.headers)
        for plan in repair.macros:
            plans[plan.start] = plan
            start, end = plan.gap
            view[start:end] = b"\n" * (end - start)
        tree = parse_view(bytes(view))
        repair = prepare_empty_macros(bytes(view), tree.root_node)
        if repair is None:
            combined = _Repair(tuple(plans.values()), tuple(atoms), tuple(headers))
            if _matches(tree.root_node, combined):
                return tree
        del tree
    # An unrelated error or changed header/literal invalidates the entire retry,
    # including earlier successful rounds. Restore the original diagnostics.
    return parse_view(data)
