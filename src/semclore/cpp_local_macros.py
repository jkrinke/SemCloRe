"""Resolve diagnosed local C++ loop macros and project their original tokens."""

import re
from collections import defaultdict
from dataclasses import dataclass, replace
from hashlib import sha256
from itertools import pairwise
from types import SimpleNamespace
from typing import Any

from semclore.source_coordinates import DeletedCoordinates

IDENTIFIER = rb"[A-Za-z_]\w*"
# This bounded vocabulary excludes strings, comments, name pasting and
# stringification. Whitespace separation preserves preprocessing-token boundaries.
TOKEN = re.compile(
    rb"(?:[A-Za-z_]\w*|(?:\d|\.\d)(?:[eEpP][+-]|[A-Za-z_0-9.\x27])*|"
    rb"<<=|>>=|->\*|\.\.\.|::|->|\.\*|\+\+|--|<<|>>|<=|>=|==|!=|"
    rb"&&|\|\||[+*/%&|^!\-=]=|[()\[\]{},.;:?~+*/%&|^!=<>\-])",
    re.ASCII,
)
HEADER = re.compile(rb"[ \t]*#[ \t]*define[ \t]+(" + IDENTIFIER + rb")\(([^\r\n()]*)\)[ \t]*")
OBJECT_HEADER = re.compile(rb"[ \t]*#[ \t]*define[ \t]+(" + IDENTIFIER + rb")[ \t]+")
# Keep dialect-dependent keyword macros outside the type-alias rule. Include
# alternative tokens and module/contextual spellings in this conservative gate.
CPP_KEYWORDS = frozenset(
    b"""alignas alignof and and_eq asm auto bitand bitor bool break case catch char
    char8_t char16_t char32_t class compl concept const const_cast consteval constexpr
    constinit continue contract_assert co_await co_return co_yield decltype default
    delete do double dynamic_cast else enum explicit export extern false final float
    for friend goto if import inline int long module mutable namespace new noexcept
    not not_eq nullptr operator or or_eq override private protected public register
    reinterpret_cast requires return short signed sizeof static static_assert
    static_cast struct switch template this thread_local throw true try typedef typeid
    typename union unsigned using virtual void volatile wchar_t while xor xor_eq""".split()
)
DIRECTIVE = re.compile(rb"(?m)^[ \t]*(#[ \t]*|%:[ \t]*)([A-Za-z_]\w*)\b([^\n]*)", re.ASCII)
WORD = re.compile(rb"[ \t]*(" + IDENTIFIER + rb")\b", re.ASCII)
OPEN = {b"if", b"ifdef", b"ifndef"}
ARM = {b"else", b"elif", b"elifdef", b"elifndef"}
LIMIT = 4096


class Ineligible(ValueError):
    pass


def require(condition, reason):
    if not condition:
        raise Ineligible(reason)


@dataclass(frozen=True)
class Token:
    text: bytes
    source_start: int
    source_end: int


def next_token(data, pos, hi):
    while pos < hi and data[pos] in b" \t\r":
        pos += 1
    if pos == hi:
        return None
    m = TOKEN.match(data, pos, hi)
    if m is None:
        raise Ineligible("unsupported-token")
    require(data[pos : pos + 2] not in (b"<:", b":>", b"<%", b"%>", b"%:"), "digraph-token")
    require(not m[0].startswith(b"__"), "implementation-reserved-token")
    # Two adjacent slash tokens can be a comment. Admitting them as operators
    # would replace source inside an opaque atom.
    require(data[pos : pos + 2] not in (b"//", b"/*"), "opaque-or-comment-token")
    return Token(m[0], m.start(), m.end())


def tokens(data, lo, hi):
    result = []
    while (token := next_token(data, lo, hi)) is not None:
        result.append(token)
        lo = token.source_end
    return result


def invocation(data, lo, name):
    require(data[lo : lo + len(name)] == name, "invocation-name-mismatch")
    line_end = data.find(b"\n", lo)
    physical_end = len(data) if line_end < 0 else line_end
    require(not data[lo:physical_end].rstrip(b"\r").endswith(b"\\"), "continued-line")
    end = min(physical_end, lo + LIMIT)
    opening = next_token(data, lo + len(name), end)
    require(opening is not None and opening.text == b"(", "no-single-line-call")
    pos = opening.source_end
    depth = 0
    arguments: list[list[Token]] = [[]]
    while (token := next_token(data, pos, end)) is not None:
        pos = token.source_end
        if token.text == b")" and depth == 0:
            return pos, arguments
        if token.text == b"," and depth == 0:
            arguments.append([])
            continue
        arguments[-1].append(token)
        if token.text == b"(":
            depth += 1
        elif token.text == b")":
            depth -= 1
    raise Ineligible("no-single-line-call")


def directive_inventory(data, opaque):
    """Keep original directive offsets. No conditional arm is selected."""
    stack: list[tuple[int, list[int]]] = []
    groups = []
    directives = []
    # In the preprocessing grammar a comment before # is whitespace.
    # Mask its bytes without changing line terminators or source offsets.
    masked = bytearray(data)
    for lo, hi, kind in opaque:
        if kind == "comment":
            masked[lo:hi] = bytes(c if c in (10, 13) else 32 for c in data[lo:hi])
    # Both inputs advance in source order. This keeps comment/literal
    # membership linear even in files containing many directives.
    ranges = iter(sorted(opaque))
    atom = next(ranges, None)
    # Inspect logical directive names, including names split across lines.
    # The definition being expanded still has to pass the single-line gate.
    splice = re.compile(rb"\\\r?\n")
    gaps = [SimpleNamespace(start=m.start(), end=m.end()) for m in splice.finditer(masked)]
    coordinates = DeletedCoordinates(data, gaps)
    logical = splice.sub(b"", masked)
    for m in DIRECTIVE.finditer(logical):
        start = coordinates.start(m.start(1))
        while atom is not None and atom[1] <= start:
            atom = next(ranges, None)
        if atom is not None and atom[0] <= start:
            continue
        kind = m[2]
        match = WORD.match(logical, m.start(3), m.end(3))
        symbol = match[1] if match else None
        directives.append((start, kind, symbol))
        if kind in OPEN:
            stack.append((start, []))
        elif kind in ARM:
            require(bool(stack), "unbalanced-directive")
            stack[-1][1].append(start)
        elif kind == b"endif":
            require(bool(stack), "unbalanced-directive")
            first, arms = stack.pop()
            groups.append((first, coordinates.end(m.end()), arms))
    require(not stack, "unbalanced-directive")
    return directives, groups


def opaque_spans(root):
    opaque = []
    pending = [root]
    while pending:
        node = pending.pop()
        if node.type in {"comment", "string_literal", "raw_string_literal", "char_literal"}:
            opaque.append((node.start_byte, node.end_byte, node.type))
        else:
            pending.extend(node.children)
    return opaque


def shape_inside(groups, lo, hi):
    return any(lo < end and begin < hi for begin, end, _ in groups)


def preceded_by_splice(data, pos):
    line = data.rfind(b"\n", 0, pos)
    return line >= 0 and data[:line].rstrip(b"\r").endswith(b"\\")


@dataclass(frozen=True)
class IndexedOperand:
    """Original receiver and index-list spans for a fused subscript."""

    receiver: tuple[int, int]
    indices: tuple[int, int]


@dataclass(frozen=True)
class AssignmentOperand:
    """Original target, operator and value of a fused assignment."""

    target: tuple[int, int]
    operator: tuple[int, int]
    value: tuple[int, int]


@dataclass(frozen=True)
class ShiftChain:
    """Original left operand and each operator/value span pair in source order."""

    target: tuple[int, int]
    links: tuple[tuple[tuple[int, int], tuple[int, int]], ...]


@dataclass(frozen=True)
class MacroPlan:
    """Detached original ranges plus header tokens used only by the parser."""

    start: int
    end: int
    expanded: bytes
    definition_start: int
    definition_end: int
    forwarded_definition: tuple[int, int] | None = None
    type_alias_definition: tuple[int, int] | None = None
    fused_operand: IndexedOperand | AssignmentOperand | ShiftChain | None = None
    expanded_tokens: tuple[Token, ...] = ()


def _require_local_binding(data, name, definition_span, body_start, call_start, directives, groups):
    """Confirm the native node represents the only visible logical binding."""
    d0, d1 = definition_span
    require(not shape_inside(groups, d0, d1), "conditional-definition")
    # The scanner sees logical directives (including digraphs). The supported
    # native definition still has to start at a physical '#' directive.
    marker = data.find(b"#", d0, body_start)
    declarations = [p for p, kind, symbol in directives if kind == b"define" and symbol == name]
    require(declarations == [marker], "definition-redeclared-or-unobserved")
    require(
        not any(
            d0 < p < call_start
            and (
                k in (b"include", b"include_next", b"import", b"pragma")
                or (k == b"undef" and symbol in (None, name))
            )
            for p, k, symbol in directives
        ),
        "intervening-directive",
    )


def _binding(data, definition, call_start, directives, groups):
    """Bind a definition before the original call under the local-only policy."""
    name = definition["name"].encode("ascii")
    d0, d1 = definition["definition_span"]
    b0, b1 = definition["body_span"]
    require(
        definition["top_level"] and d1 <= call_start, "definition-not-before-use-or-conditional"
    )
    require(0 <= d0 < b0 < b1 <= d1 <= len(data) and d1 - d0 <= LIMIT, "invalid-definition-span")
    require(not preceded_by_splice(data, d0), "continued-line")
    match = HEADER.fullmatch(data[d0:b0])
    if match is None or match[1] != name:
        raise Ineligible("unsupported-definition-header")
    params = [p.strip() for p in match[2].split(b",")] if match[2].strip() else []
    require(
        all(re.fullmatch(IDENTIFIER, p, re.ASCII) for p in params)
        and len(set(params)) == len(params),
        "unsupported-parameters",
    )
    _require_local_binding(data, name, (d0, d1), b0, call_start, directives, groups)
    return params


def _parameters(params, args):
    if not params and args == [[]]:
        args = []
    require(len(params) == len(args) and all(args), "argument-count-or-empty-argument")
    return dict(zip(params, args, strict=True))


def _substitute(body, replacements, local_names):
    """Expand one list of tokens without unbounded duplication or macro rescans."""
    emitted: list[Token] = []
    size = 1
    for part in body:
        if part.text in replacements:
            chosen = replacements[part.text]
        else:
            require(part.text not in local_names, "unresolved-macro-dependency")
            chosen = (part,)
        size += sum(len(token.text) + 1 for token in chosen)
        require(size <= LIMIT, "expansion-limit")
        emitted.extend(chosen)
    return emitted


def _forwarded_header(
    data, body, outer, replacements, definitions, call_start, directives, groups, local_names
):
    """Substitute the outer arguments before matching the inner formals.

    The callee is a literal local name. Its forwarded arguments can use outer
    formals and supported punctuation or numbers. A further macro rescan or
    an unbound identifier would require a broader configuration policy.
    """
    target = body[0]
    require(
        target.text not in replacements and target.text != outer["name"].encode("ascii"),
        "forwarded-name-captured-or-cyclic",
    )
    bindings = definitions.get(target.text, ())
    require(len(bindings) == 1, "forwarded-definition-not-unique")
    inner = bindings[0]
    params = _binding(data, inner, call_start, directives, groups)
    end, args = invocation(data, target.source_start, target.text)
    _, b1 = outer["body_span"]
    require(end <= b1 and not data[end:b1].strip(), "forwarded-call-has-extra-tokens")
    for arg in args:
        require(
            all(t.text in replacements or not re.fullmatch(IDENTIFIER, t.text) for t in arg),
            "forwarded-argument-has-unbound-name",
        )
    effective = [_substitute(arg, replacements, local_names) for arg in args]
    require(sum(len(t.text) + 1 for arg in effective for t in arg) <= LIMIT, "expansion-limit")
    a, b = inner["body_span"]
    return tokens(data, a, b), _parameters(params, effective), inner["definition_span"]


def _type_alias(data, name, bindings, call_start, directives, groups, formals, local_names):
    """Resolve a single type spelling at the original call, without a macro rescan."""
    require(
        name[:1] != b"_" and b"__" not in name and name not in CPP_KEYWORDS,
        "reserved-type-alias-name",
    )
    require(len(bindings) == 1, "type-alias-definition-not-unique")
    node = bindings[0]
    d0, d1 = bounds(node)
    value = node.child_by_field_name("value")
    require(
        value is not None and node.parent.type == "translation_unit" and d1 <= call_start,
        "type-alias-not-before-use-or-conditional",
    )
    b0, b1 = bounds(value)
    require(0 <= d0 < b0 < b1 <= d1 <= len(data) and d1 - d0 <= LIMIT, "invalid-type-alias-span")
    require(not preceded_by_splice(data, d0), "continued-line")
    header = OBJECT_HEADER.fullmatch(data[d0:b0])
    require(
        header is not None and header[1] == name and not data[b1:d1].strip(),
        "unsupported-type-alias-definition",
    )
    _require_local_binding(data, name, (d0, d1), b0, call_start, directives, groups)
    expansion = tokens(data, b0, b1)
    require(
        [part.text for part in expansion] in ([b"long", b"long"], [b"long", b"long", b"int"]),
        "unsupported-type-alias-spelling",
    )
    require(
        all(part.text not in local_names and part.text not in formals for part in expansion),
        "type-alias-rescan-or-formal-capture",
    )
    return expansion, (d0, d1)


def prepare(data, root, definition, use, diagnostic, definitions, objects):
    """Interpret a unique local definition for one diagnosed original call."""
    name = definition["name"].encode("ascii")
    d0, d1 = definition["definition_span"]
    b0, b1 = definition["body_span"]
    lo, name_end, observed_end, _ = use
    require(not preceded_by_splice(data, lo), "continued-line")
    opaque = opaque_spans(root)
    directives, groups = directive_inventory(data, opaque)
    params = _binding(data, definition, lo, directives, groups)
    require(not shape_inside(groups, lo, lo + 1), "conditional-invocation")
    local_names = {
        symbol for _, kind, symbol in directives if kind == b"define" and symbol is not None
    }
    end, args = invocation(data, lo, name)
    require(observed_end in (name_end, end), "call-boundary-mismatch")
    require(not any(lo < b and a < end for a, b, _ in opaque), "opaque-at-invocation")
    ds, de = diagnostic["start_byte"], diagnostic["end_byte"]
    require(
        lo <= ds <= de <= end or (ds <= lo < end <= de and de - ds <= 64),
        "diagnostic-not-bound-to-call",
    )
    require(
        all(t.text not in local_names for arg in args for t in arg),
        "local-macro-dependency-in-argument",
    )
    replacements = _parameters(params, args)
    body = tokens(data, b0, b1)
    require(bool(body), "empty-replacement")
    forwarded = None
    if body[0].text != b"for":
        body, replacements, forwarded = _forwarded_header(
            data, body, definition, replacements, definitions, lo, directives, groups, local_names
        )
    require(
        len(body) >= 7
        and body[0].text == b"for"
        and body[1].text == b"("
        and body[-1].text == b")",
        "not-a-direct-for-header",
    )
    alias = None
    free_local_names = local_names - replacements.keys()
    dependencies = {part.text for part in body if part.text in free_local_names}
    if dependencies:
        # Arguments and forwarders already have separate safety contracts.
        # Only one free alias may contribute tokens to a direct loop header.
        require(forwarded is None and len(dependencies) == 1, "unresolved-macro-dependency")
        (key,) = dependencies
        expansion, alias = _type_alias(
            data, key, objects.get(key, ()), lo, directives, groups, replacements, local_names
        )
        replacements[key] = expansion
    emitted = _substitute(body, replacements, local_names)
    # The scratch header contains only spellings. Retain token origins separately
    # so the renaming proof can distinguish arguments from definition tokens.
    expanded = b" " + b" ".join(token.text for token in emitted) + b" "
    return MacroPlan(lo, end, expanded, d0, d1, forwarded, alias, expanded_tokens=tuple(emitted))


BATCH_DIAGNOSTIC_LIMIT = 12
_PRAGMA_OPERATOR = re.compile(rb"\b(?:_Pragma|__pragma)\b", re.ASCII)
_LOGICAL_SPLICE = re.compile(rb"\\[ \t]*\r*\n")


def has_pragma_operator(data, end):
    """Screen logical source for operators that can mutate local bindings."""
    return _PRAGMA_OPERATOR.search(_LOGICAL_SPLICE.sub(b"", data[:end])) is not None


def _fused_errors(root, diagnostics, parent_type=None):
    """Index unique native errors named by the original diagnostics."""
    spans = {(d["start_byte"], d["end_byte"]) for d in diagnostics if d["node_type"] == "ERROR"}
    found: dict[tuple[int, int], list[Any]] = {}
    pending = [root] if spans else []
    while pending:
        node = pending.pop()
        if node.is_error and bounds(node) in spans:
            found.setdefault(bounds(node), []).append(node)
        pending.extend(child for child in node.children if child.has_error)
    return {
        span: nodes[0]
        for span, nodes in found.items()
        if len(nodes) == 1
        and nodes[0].parent is not None
        and nodes[0].parent.type in _FUSED_PREPARERS
        and (parent_type is None or nodes[0].parent.type == parent_type)
    }


def _bind_fused_call(data, root, call, diagnostic, operand):
    """Use the exact call's right boundary solely for the existing binding guard."""
    name = call.child_by_field_name("function")
    require(name is not None and name.type == "identifier", "not-a-direct-fused-call")
    pivot = dict(diagnostic, start_byte=call.end_byte, end_byte=call.end_byte)
    plan = prepare_local_for(data, root, [pivot])
    require(plan is not None and (plan.start, plan.end) == bounds(call), "unbound-fused-call")
    return replace(plan, fused_operand=operand)


def _prepare_indexed_call(data, root, node, diagnostic):
    """Rebind an isolated receiver error to the native call immediately before it."""
    parent = node.parent
    require(
        parent is not None
        and parent.type == "subscript_expression"
        and [n.type for n in parent.children]
        == ["call_expression", "ERROR", "subscript_argument_list"],
        "not-one-fused-subscript",
    )
    call, error, indices = parent.children
    require(
        error == node and len(error.children) == 1 and error.children[0].type == "identifier",
        "not-one-indexed-receiver",
    )
    receiver = error.children[0]
    require(
        parent.child_by_field_name("argument") == call
        and parent.child_by_field_name("indices") == indices,
        "not-a-direct-fused-call",
    )
    a, b = bounds(receiver)
    require(
        bounds(receiver) == bounds(error)
        and call.end_byte <= a < b <= indices.start_byte
        and not data[call.end_byte : a].strip(b" \t\r\n")
        and not data[b : indices.start_byte].strip(b" \t\r\n")
        and re.fullmatch(IDENTIFIER, data[a:b], re.ASCII),
        "unverified-fused-subscript-boundary",
    )
    return _bind_fused_call(data, root, call, diagnostic, IndexedOperand((a, b), bounds(indices)))


def _prepare_assignment_call(data, root, node, diagnostic):
    """Recognise only a complete assignment statement with one displaced target."""
    parent = node.parent
    require(
        parent is not None
        and parent.type == "assignment_expression"
        and parent.parent is not None
        and parent.parent.type == "expression_statement"
        and len(parent.children) == 4,
        "not-one-fused-assignment-statement",
    )
    call, error, operator, value = parent.children
    require(
        call.type == "call_expression"
        and error == node
        and len(error.children) == 1
        and error.children[0].type == "identifier"
        and parent.child_by_field_name("left") == call
        and parent.child_by_field_name("operator") == operator
        and parent.child_by_field_name("right") == value
        and not call.has_error
        and not value.has_error
        and not operator.is_missing,
        "unverified-native-assignment",
    )
    target = error.children[0]
    lo, hi = bounds(target)
    # Only the native error identifier can become the target. All bytes
    # between the call and operator must belong to it or be whitespace.
    require(
        bounds(error) == (lo, hi)
        and call.end_byte <= lo < hi <= operator.start_byte < operator.end_byte <= value.start_byte
        and not data[call.end_byte : lo].strip(b" \t\r\n")
        and not data[hi : operator.start_byte].strip(b" \t\r\n")
        and re.fullmatch(IDENTIFIER, data[lo:hi], re.ASCII),
        "unverified-fused-assignment-boundary",
    )
    operand = AssignmentOperand((lo, hi), bounds(operator), bounds(value))
    return _bind_fused_call(data, root, call, diagnostic, operand)


def _shift_link(node, left, error=None):
    """Read one native left-shift link, allowing only the diagnosed extra child."""
    operator = node.child_by_field_name("operator")
    value = node.child_by_field_name("right")
    require(
        operator is not None
        and operator.type == "<<"
        and not operator.is_missing
        and value is not None
        and not value.has_error,
        "incomplete-or-non-shift-binary-link",
    )
    children = [left, operator, value] if error is None else [left, error, operator, value]
    require(
        node.children == children and node.child_by_field_name("left") == left,
        "unverified-original-binary-fields",
    )
    return operator, value


def _prepare_shift_call(data, root, error, diagnostic):
    """Recognise a standalone left-shift chain whose left operand was displaced."""
    node = error.parent
    require(
        node is not None
        and node.type == "binary_expression"
        and len(error.children) == 1
        and error.children[0].type == "identifier",
        "not-one-displaced-shift-identifier",
    )
    call = node.child_by_field_name("left")
    require(
        call is not None and call.type == "call_expression" and not call.has_error,
        "not-one-complete-left-shift-call",
    )
    operator, value = _shift_link(node, call, error)
    lo, hi = bounds(error.children[0])
    require(
        bounds(error) == (lo, hi)
        and call.end_byte <= lo < hi <= operator.start_byte < operator.end_byte <= value.start_byte
        and not data[call.end_byte : lo].strip(b" \t\r\n")
        and not data[hi : operator.start_byte].strip(b" \t\r\n")
        and re.fullmatch(IDENTIFIER, data[lo:hi], re.ASCII),
        "unverified-call-to-shift-operand-boundary",
    )
    # Each enclosing shift must own this exact link as its left child.
    # Stop only at a complete standalone expression, outside any larger chain.
    links = [(bounds(operator), bounds(value))]
    while node.parent is not None and node.parent.type == "binary_expression":
        parent = node.parent
        operator, value = _shift_link(parent, node)
        links.append((bounds(operator), bounds(value)))
        node = parent
    require(
        node.parent is not None
        and node.parent.type == "expression_statement"
        and node.parent.named_children == [node],
        "not-one-standalone-shift-chain",
    )
    return _bind_fused_call(data, root, call, diagnostic, ShiftChain((lo, hi), tuple(links)))


_FUSED_PREPARERS = {
    "subscript_expression": _prepare_indexed_call,
    "assignment_expression": _prepare_assignment_call,
    "binary_expression": _prepare_shift_call,
}


def _prepare_local_fors(data, root, diagnostics, fused_errors=None):
    """Share native definition and invocation discovery across diagnostic sites."""
    windows = [(d["start_byte"], d["end_byte"]) for d in diagnostics]
    definitions: dict[bytes, list[dict]] = {}
    objects: dict[bytes, list[Any]] = {}
    uses: list[list] = [[] for _ in windows]
    for node in tree_walk(root):
        if node.type in {"preproc_function_def", "preproc_def"}:
            name = node.child_by_field_name("name")
            if name is None:
                continue
            key = data[name.start_byte : name.end_byte]
            if node.type == "preproc_def":
                objects.setdefault(key, []).append(node)
            else:
                body = node.child_by_field_name("value")
                if body is not None and key.isascii():
                    definitions.setdefault(key, []).append(
                        dict(
                            name=key.decode(),
                            top_level=node.parent.type == "translation_unit",
                            definition_span=bounds(node),
                            body_span=bounds(body),
                        )
                    )
        elif node.type in {"identifier", "type_identifier", "field_identifier"}:
            a, b = bounds(node)
            end = b
            if node.parent and node.parent.type == "call_expression":
                fun = node.parent.child_by_field_name("function")
                if fun and bounds(fun) == (a, b):
                    end = node.parent.end_byte
            for candidates, (lo, hi) in zip(uses, windows, strict=True):
                if a <= lo <= hi <= end or hi - lo <= 64 and lo <= a < b <= hi:
                    candidates.append((a, b, end, data[a:b]))

    def syntax(definition):
        start, end = definition["body_span"]
        return data[start:end].lstrip()

    direct = {
        name
        for name, items in definitions.items()
        if any(syntax(d).startswith(b"for") for d in items)
    }

    def forwards(definition):
        callee = re.match(rb"(" + IDENTIFIER + rb")[ \t]*\(", syntax(definition))
        return callee is not None and callee[1] in direct

    plans = []
    for diagnostic, candidates in zip(diagnostics, uses, strict=True):
        # A recovery-range diagnostic can cover more than one invocation.
        # Reject ambiguity before asking whether any specific binding is usable.
        bound = [
            use
            for use in candidates
            if use[-1] in direct or any(forwards(d) for d in definitions.get(use[-1], ()))
        ]
        plan = None
        if len(bound) == 1 and len(definitions[bound[0][-1]]) == 1:
            a, b, end, name = bound[0]
            try:
                plan = prepare(
                    data,
                    root,
                    definitions[name][0],
                    (a, b, end, name.decode()),
                    diagnostic,
                    definitions,
                    objects,
                )
            except Ineligible:
                pass
        if plan is None and fused_errors:
            node = fused_errors.get((diagnostic["start_byte"], diagnostic["end_byte"]))
            if diagnostic["node_type"] == "ERROR" and node is not None:
                try:
                    plan = _FUSED_PREPARERS[node.parent.type](data, root, node, diagnostic)
                except Ineligible:
                    pass
        plans.append(plan)
        # A batch needs an independently bound first failure. Any remaining
        # unbound diagnostics must disappear in the validated full-file view.
        if len(plans) == 1 and plan is None:
            break
    return plans


def prepare_local_for(data, root, diagnostics):
    """Bind a sole reported error to a unique call and preceding local definition."""
    if len(diagnostics) != 1 or b"#" not in data:
        return None
    (plan,) = _prepare_local_fors(data, root, diagnostics)
    return plan


def prepare_local_for_batch(
    data, root, diagnostics, *, fused_parent=None, mixed=False, require_all_diagnostics=False
):
    """Collect distinct loop invocations without guessing at unbound diagnostics."""
    if not 2 <= len(diagnostics) <= BATCH_DIAGNOSTIC_LIMIT or b"#" not in data:
        return ()
    ordered = sorted(
        diagnostics, key=lambda d: (d["start_byte"], d["end_byte"], d["node_type"], d["reason"])
    )
    retry_fused = mixed or fused_parent is not None
    errors = _fused_errors(root, ordered, fused_parent) if retry_fused else None
    if retry_fused and not errors:
        return ()
    candidates = _prepare_local_fors(data, root, ordered, errors)
    # Mixed shapes and renaming require independent evidence for each error.
    # Original-spelling recovery may still clear a later unbound error.
    if (mixed or require_all_diagnostics) and (
        len(candidates) != len(ordered) or any(plan is None for plan in candidates)
    ):
        return ()
    distinct: dict[tuple[int, int], MacroPlan] = {}
    for plan in candidates:
        if plan is None:
            continue
        key = (plan.start, plan.end)
        previous = distinct.get(key)
        if previous is not None and previous != plan:
            # Multiple diagnostics can name the same invocation. Its ordinary
            # binding and the rebound binding must agree before merging evidence.
            if (previous.fused_operand is not None and plan.fused_operand is not None) or replace(
                previous, fused_operand=None
            ) != replace(plan, fused_operand=None):
                return ()
        if previous is None or plan.fused_operand is not None:
            distinct[key] = plan
    plans = sorted(distinct.values(), key=lambda plan: (plan.start, plan.end))
    shapes = {type(plan.fused_operand) for plan in plans if plan.fused_operand is not None}
    if (retry_fused and not shapes) or (mixed and len(shapes) < 2):
        return ()
    if len(plans) < 2 or any(a.end > b.start for a, b in pairwise(plans)):
        return ()
    # An operator can restore or remove a binding without a directive line.
    # Include earlier replacement definitions while looking for this barrier.
    if has_pragma_operator(data, plans[-1].start):
        return ()
    return tuple(plans)


def bounds(n):
    return n.start_byte, n.end_byte


def tree_walk(root):
    pending = [root]
    while pending:
        n = pending.pop()
        yield n
        pending.extend(reversed(n.children))


@dataclass(frozen=True)
class OriginalToken:
    start_byte: int
    end_byte: int
    parent: object
    type: str = "macro_invocation_token"
    children = ()
    named_children = ()
    is_error = False
    is_missing = False
    has_error = False
    is_named = False


@dataclass(frozen=True)
class _Header:
    start: int
    end: int
    view_start: int
    view_end: int
    call: tuple[Token, ...]


class Node:
    """Expose original ranges while replacing parser-only header children."""

    def __init__(self, n, owner):
        self.native, self.owner = n, owner
        self.header = owner.loops.get(n)

    @property
    def start_byte(self):
        return self.header.start if self.header else self.owner.project(self.native.start_byte)

    @property
    def end_byte(self):
        return self.owner.project(self.native.end_byte)

    @property
    def text(self):
        return self.owner.original[self.start_byte : self.end_byte]

    @property
    def parent(self):
        return self.owner.wrap(self.native.parent)

    @property
    def prev_named_sibling(self):
        return self.owner.wrap(self.native.prev_named_sibling)

    @property
    def children(self):
        if self.header is None:
            return [self.owner.wrap(n) for n in self.native.children]
        return [OriginalToken(t.source_start, t.source_end, self) for t in self.header.call] + [
            self.owner.wrap(n) for n in self.native.children if n.start_byte >= self.header.view_end
        ]

    @property
    def named_children(self):
        return [n for n in self.children if n.is_named]

    def child_by_field_name(self, name):
        n = self.native.child_by_field_name(name)
        if self.header and n is not None and n.start_byte < self.header.view_end:
            return None
        return self.owner.wrap(n)

    def __getattr__(self, name):
        if name in ("type", "has_error", "is_error", "is_missing", "is_named"):
            return getattr(self.native, name)
        raise AttributeError(name)


class MappedTree:
    """Map nonoverlapping parser-only loop headers back to one source view."""

    def __init__(self, parser, original, edits):
        self.original = original
        self.headers: list[_Header] = []
        self.loops: dict[Any, _Header] = {}
        parts: list[bytes] = []
        cut = shift = 0
        for start, end, expanded in edits:
            require(cut <= start < end <= len(original), "overlapping-or-invalid-loop-spans")
            call = tuple(tokens(original, start, end))
            require(
                call and call[0].source_start == start and call[-1].source_end == end,
                "original-call-token-boundary",
            )
            view_start = start + shift
            view_end = view_start + len(expanded)
            self.headers.append(_Header(start, end, view_start, view_end, call))
            parts.extend((original[cut:start], expanded))
            cut, shift = end, view_end - end
        parts.append(original[cut:])
        view = b"".join(parts)
        self.tree = parser.parse(view)
        require(not self.tree.root_node.has_error, "method-slice-has-native-errors")
        starts: dict[int, list[Any]] = {header.view_start + 1: [] for header in self.headers}
        for n in tree_walk(self.tree.root_node):
            if n.type == "for_statement" and n.start_byte in starts:
                starts[n.start_byte].append(n)
        for header, (_, _, replacement) in zip(self.headers, edits, strict=True):
            found = starts[header.view_start + 1]
            require(len(found) == 1, "no-unique-loop-in-method-slice")
            (loop,) = found
            hi = header.view_end
            body = loop.child_by_field_name("body")
            require(body is not None and body.start_byte >= hi, "loop-body-crosses-expanded-header")
            require(
                all(n.start_byte >= hi or n.end_byte <= hi for n in loop.children),
                "loop-child-crosses-expanded-header",
            )
            stub = b"void qualify(){" + replacement + b";}"
            trial = parser.parser.parse(stub).root_node
            require(not trial.has_error and len(trial.named_children) == 1, "isolated header fails")
            statement = trial.named_children[0].child_by_field_name("body").named_children
            require(
                len(statement) == 1 and statement[0].type == "for_statement",
                "isolated header is not one for",
            )
            require(
                statement[0].child_by_field_name("body").text == b";",
                "isolated header includes body",
            )
            require(
                view[loop.start_byte : body.start_byte].strip() == replacement.strip(),
                "context changes header boundary",
            )
            self.loops[loop] = header

    def project(self, offset):
        # Bytes outside edited headers retain a constant shift until the next
        # header. Only its loop node may begin inside the synthetic expansion.
        shift = 0
        for header in self.headers:
            if offset <= header.view_start:
                break
            require(offset >= header.view_end, "unmapped-expanded-token")
            shift = header.end - header.view_end
        return offset + shift

    def wrap(self, n):
        return Node(n, self) if n is not None else None

    @property
    def root_node(self):
        return self.wrap(self.tree.root_node)


def _validate_coverage(raw, tree, calls=None):
    """Audit every non-whitespace byte independently against the input snapshot."""
    from semclore.extraction import _lexical_spans
    from semclore.rendering import _directives

    root = tree.root_node
    lexical = _lexical_spans(root, language="cpp", data=raw)
    dirs = _directives(raw, lexical)
    atomic = {(s.start, s.end) for s in lexical}
    accounted = []
    pending = [root]
    while pending:
        n = pending.pop()
        start, end = bounds(n)
        if any(a <= start < end <= b for a, b in dirs):
            continue
        if (start, end) in atomic or not n.children:
            require(0 <= start < end <= len(raw), "empty-or-invalid-token")
            accounted.append((start, end, "leaf"))
        else:
            pending.extend(reversed(n.children))
    accounted.extend((a, b, "directive") for a, b in dirs)
    ordered = sorted(accounted)
    cursor = 0
    for a, b, _ in ordered:
        require(cursor <= a and not raw[cursor:a].strip(), "token-coverage-gap-or-overlap")
        cursor = b
    require(not raw[cursor:].strip(), "token-coverage-tail-gap")
    if calls is None:
        calls = ((tree.lo, tree.end, tree.call),)
    for start, end, call in calls:
        recovered = tuple((a, b) for a, b, _ in ordered if start <= a < b <= end)
        require(
            recovered == tuple((t.source_start, t.source_end) for t in call), "macro-token-order"
        )
    return lexical


@dataclass(frozen=True)
class MacroRecovery:
    """One accepted method comparison and original provenance, with no parser tree."""

    method_bounds: tuple[int, int]
    comparison: str
    metadata: dict


def _invocation_metadata(data, plan):
    meta: dict[str, Any] = dict(
        policy="direct-local-for-v1",
        invocation_span=(plan.start, plan.end),
        definition_span=(plan.definition_start, plan.definition_end),
        definition_sha256=sha256(data[plan.definition_start : plan.definition_end]).hexdigest(),
        conditional_selection=None,
        external_macro_values=None,
    )
    if plan.forwarded_definition is not None:
        start, end = plan.forwarded_definition
        meta.update(
            policy="forwarded-local-for-v1",
            forwarded_definition_span=(start, end),
            forwarded_definition_sha256=sha256(data[start:end]).hexdigest(),
        )
    if plan.type_alias_definition is not None:
        start, end = plan.type_alias_definition
        meta.update(
            policy="type-alias-local-for-v1",
            type_alias_definition_span=(start, end),
            type_alias_definition_sha256=sha256(data[start:end]).hexdigest(),
        )
    operand = plan.fused_operand
    if isinstance(operand, IndexedOperand):
        meta["indexed_operand_spans"] = dict(receiver=operand.receiver, indices=operand.indices)
    elif isinstance(operand, AssignmentOperand):
        meta["assignment_operand_spans"] = dict(
            target=operand.target, operator=operand.operator, value=operand.value
        )
    elif isinstance(operand, ShiftChain):
        meta["shift_operand_spans"] = dict(
            target=operand.target,
            links=[dict(operator=operator, value=value) for operator, value in operand.links],
        )
    return meta


def _validate_assignment_body(view, body, operand, offset):
    """Require the entire statement to own the same assignment fields."""
    children = body.named_children
    require(
        len(children) == 1 and children[0].type == "assignment_expression",
        "loop-body-is-not-one-assignment",
    )
    assignment = children[0]
    for field, span in (
        ("left", operand.target),
        ("operator", operand.operator),
        ("right", operand.value),
    ):
        node = assignment.child_by_field_name(field)
        require(
            node is not None
            and (field != "left" or node.type == "identifier")
            and tuple(view.project(i) + offset for i in bounds(node)) == span,
            "assignment-field-span-or-owner-drift",
        )


def _validate_shift_body(view, body, operand, offset):
    """Prove the left operand and every link in the same recovered statement."""
    children = body.named_children
    require(len(children) == 1, "shift-body-is-not-one-expression")

    def project(node):
        return tuple(view.project(byte) + offset for byte in bounds(node))

    # The parsed tree yields links from outside in. Collect them in reverse to
    # compare with the original source order and detect added or missing links.
    node = children[0]
    observed = []
    while node.type == "binary_expression":
        left = node.child_by_field_name("left")
        require(left is not None, "recovered-shift-left-field-missing")
        operator, value = _shift_link(node, left)
        observed.append((project(operator), project(value)))
        node = left
    require(
        node.type == "identifier"
        and project(node) == operand.target
        and tuple(reversed(observed)) == operand.links,
        "recovered-shift-chain-ownership-drift",
    )


def _validate_fused_bodies(view, plans, offset=0):
    """Prove original operand ownership in each parser view."""
    # Header coordinates and projected node offsets are relative to the input
    # of this MappedTree. A method slice needs its original file start added
    # once to compare either coordinate with the file-relative plan.
    fused = {(p.start, p.end): p.fused_operand for p in plans if p.fused_operand is not None}
    if not fused:
        return
    for loop, header in view.loops.items():
        operand = fused.get((header.start + offset, header.end + offset))
        if operand is None:
            continue
        body = loop.child_by_field_name("body")
        start = operand.receiver[0] if isinstance(operand, IndexedOperand) else operand.target[0]
        require(
            body is not None
            and body.type == "expression_statement"
            and view.project(body.start_byte) + offset == start,
            "fused-body-start-drift",
        )
        if isinstance(operand, AssignmentOperand):
            _validate_assignment_body(view, body, operand, offset)
            continue
        if isinstance(operand, ShiftChain):
            _validate_shift_body(view, body, operand, offset)
            continue
        # The index expression need not use the induction variable. Prove
        # that this invocation keeps the indices written in its own source.
        matches = 0
        for node in tree_walk(body):
            if node.type != "subscript_expression" or node.start_byte != body.start_byte:
                continue
            receiver = node.child_by_field_name("argument")
            indices = node.child_by_field_name("indices")
            if receiver is not None and receiver.type == "identifier" and indices is not None:
                projected = tuple(
                    view.project(i) + offset for i in (*bounds(receiver), *bounds(indices))
                )
                matches += projected == (*operand.receiver, *operand.indices)
        require(matches == 1, "indexed-operand-span-or-owner-drift")


def _consistent_argument_spans(view, plan, offset):
    """Prove direct invocation arguments have the same simple roles in this view."""
    from semclore.extraction import LexicalSpan

    matches = [
        (loop, header)
        for loop, header in view.loops.items()
        if (header.start + offset, header.end + offset) == (plan.start, plan.end)
    ]
    require(len(matches) == 1, "consistent-loop-projection-not-unique")
    ((loop, header),) = matches
    _, args = invocation(view.original, header.start, header.call[0].text)
    arguments = []
    argument_offsets: set[int] = set()
    for arg in args:
        require(arg, "unsupported-consistent-loop-argument")
        spellings = [token.text for token in arg]
        first = spellings[0]
        identifier = re.fullmatch(IDENTIFIER, first, re.ASCII) and first not in CPP_KEYWORDS
        if len(arg) == 1:
            require(
                identifier or re.fullmatch(rb"[0-9]+", first),
                "unsupported-consistent-loop-argument",
            )
            kind = "identifier" if identifier else "number_literal"
        else:
            require(
                len(arg) == 3
                and identifier
                and spellings[1] in (b"+", b"-")
                and re.fullmatch(rb"[0-9]+", spellings[2]),
                "unsupported-consistent-loop-offset-argument",
            )
            kind = "binary_expression"
        # Expansion retains file-relative token origins even for a method slice.
        origins = tuple(token.source_start + offset for token in arg)
        arguments.append((arg[0], origins, kind))
        argument_offsets.update(origins)

    native = {
        (*bounds(node), node.type): node
        for node in tree_walk(loop)
        if node.end_byte < header.view_end
    }
    by_origin = defaultdict(list)
    emitted_bounds = []
    # Both the native nodes and emitted bounds address the parser-only view.
    # The expansion always inserts one separator, even for compact spelling.
    position = header.view_start + 1
    for index, token in enumerate(plan.expanded_tokens):
        end = position + len(token.text)
        by_origin[token.source_start].append(index)
        emitted_bounds.append((position, end))
        position = end + 1
        if token.source_start not in argument_offsets and re.fullmatch(
            IDENTIFIER, token.text, re.ASCII
        ):
            # A definition-owned identifier could capture a name from the method.
            require(token.text in CPP_KEYWORDS, "consistent-loop-definition-owned-identifier")

    spans = []
    for token, origins, kind in arguments:
        occurrences = by_origin[origins[0]]
        require(occurrences, "consistent-loop-unused-argument")
        for first in occurrences:
            after = first + len(origins)
            require(
                tuple(t.source_start for t in plan.expanded_tokens[first:after]) == origins,
                "consistent-loop-argument-origin-drift",
            )
            start, end = emitted_bounds[first][0], emitted_bounds[after - 1][1]
            node = native.get((start, end, kind))
            if node is None:
                raise Ineligible("consistent-loop-argument-role-drift")
            if kind == "binary_expression":
                # An unparenthesised formal can re-associate at substitution.
                # Require the whole copy and its exact left/operator/right fields.
                for index, field, role in (
                    (first, "left", "identifier"),
                    (first + 1, "operator", plan.expanded_tokens[first + 1].text.decode("ascii")),
                    (first + 2, "right", "number_literal"),
                ):
                    child = node.child_by_field_name(field)
                    require(
                        child is not None
                        and child.type == role
                        and bounds(child) == emitted_bounds[index],
                        "consistent-loop-offset-role-drift",
                    )
        if kind != "number_literal":
            spans.append(LexicalSpan(token.source_start, token.source_end, "identifier"))
    # Only the identifier is edited. The operator and number are still
    # rendered as original invocation tokens, and the reported span is whole.
    return tuple(spans)


def recover_local_fors(extractor, data, plans, methods):
    """Accept the whole batch only after qualifying each new original method."""
    from semclore.extraction import _MethodCollector
    from semclore.normalization import Normalization
    from semclore.rendering import _render_syntax_tree

    consistent = extractor.cpp_consistent_local_for
    try:
        if consistent:
            require(
                all(
                    plan.forwarded_definition is None
                    and plan.type_alias_definition is None
                    and (
                        plan.fused_operand is None
                        or isinstance(
                            plan.fused_operand, (IndexedOperand, AssignmentOperand, ShiftChain)
                        )
                    )
                    for plan in plans
                ),
                "consistent-renaming-requires-proved-direct-loop-body",
            )
        edits = tuple((p.start, p.end, p.expanded) for p in plans)
        full = MappedTree(extractor, data, edits)
        # Prove body-field ownership at original coordinates before deriving
        # identifier roles. The independent method slice repeats this proof.
        _validate_fused_bodies(full, plans)
        if consistent:
            for plan in plans:
                _consistent_argument_spans(full, plan, 0)
        recovered = list(_MethodCollector("cpp", data, ()).collect(full.root_node))
        for existing in methods:
            require(existing in recovered, "previous-method-range-changed")
            recovered.remove(existing)
        require(recovered and (len(plans) > 1 or len(recovered) == 1), "unexpected-method-count")
        owned = set()
        output = []
        for method in recovered:
            # The batch planner orders disjoint spans. Keep their order when
            # selecting this method's arguments and definition digests.
            local = [p for p in plans if method.body_start <= p.start < p.end <= method.body_end]
            require(local, "new-method-without-local-loop")
            owned.update(local)
            start, end = method.start, method.end
            fragment = data[start:end]
            sliced = MappedTree(
                extractor,
                fragment,
                tuple((p.start - start, p.end - start, p.expanded) for p in local),
            )
            _validate_fused_bodies(sliced, local, start)
            # Full-file recovery can depend on surrounding syntax. Independently
            # bind the exact original method and verify its body before rendering.
            slice_methods = [
                m
                for m in _MethodCollector("cpp", fragment, ()).collect(sliced.root_node)
                if (m.start, m.end) == (0, len(fragment))
            ]
            require(
                len(slice_methods) == 1
                and bounds_for_method(slice_methods[0])
                == (
                    0,
                    len(fragment),
                    method.body_start - start,
                    method.body_end - start,
                ),
                "independent-method-span-drift",
            )
            lexical = _validate_coverage(
                fragment, sliced, ((h.start, h.end, h.call) for h in sliced.headers)
            )
            comparison = _render_syntax_tree(
                fragment,
                "cpp",
                Normalization(strip_comments=True),
                sliced.root_node,
                0,
                lexical,
                "separate",
            )
            lines = comparison.splitlines()
            for header in sliced.headers:
                original_call = " ".join(t.text.decode() for t in header.call)
                require(
                    any(original_call in line for line in lines), "original-call-rendering-drift"
                )
            invocation_records = [_invocation_metadata(data, p) for p in local]
            meta = (
                invocation_records[0]
                if len(plans) == 1
                else dict(
                    policy="batch-local-for-v1",
                    invocations=invocation_records,
                    conditional_selection=None,
                    external_macro_values=None,
                )
            )
            if consistent:
                # Apply one source-ordered identifier map to the method and its
                # proven arguments. The macro name and definition are opaque.
                argument_spans = tuple(
                    span
                    for plan in local
                    for span in _consistent_argument_spans(sliced, plan, start)
                )
                comparison = _render_syntax_tree(
                    fragment,
                    "cpp",
                    Normalization(strip_comments=True, identifiers="consistent"),
                    sliced.root_node,
                    0,
                    (*lexical, *argument_spans),
                    "separate",
                )
                # Bind each local call in source order. Ordinary rendering cannot
                # emit these markers because it separates the bracket and name.
                binding_lines = "".join(
                    f"[cpp-local-for-definition-sha256={entry['definition_sha256']}]\n"
                    for entry in invocation_records
                )
                comparison = binding_lines + comparison
                meta["policy"] = (
                    "consistent-direct-local-for-v1"
                    if len(plans) == 1
                    else "consistent-batch-local-for-v1"
                )
            output.append(MacroRecovery((start, end), comparison, meta))
        require(len(owned) == len(plans), "loop-outside-recovered-method")
    except (ValueError, SyntaxError):
        return None
    return tuple(sorted((*methods, *recovered), key=lambda m: m.start)), tuple(output)


def bounds_for_method(region):
    return region.start, region.end, region.body_start, region.body_end
