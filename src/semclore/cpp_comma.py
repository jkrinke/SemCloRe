"""Removable, token-checked compatibility for selected C++ comma expressions.

The pinned grammar confuses assignments with fold-expression syntax inside
parentheses. Only otherwise clean files and independently valid expression
components are eligible. Original commas remain authoritative for all outputs.
"""

from bisect import bisect_right
from dataclasses import dataclass, replace


def _walk(root):
    pending = [root]
    while pending:
        node = pending.pop()
        yield node
        pending.extend(reversed(node.children))


def _bounds(node):
    return (node.start_byte, node.end_byte) if node is not None else None


def _signature(root, data, lexical, start, end, shift=0):
    """Detach the exact token boundaries and normalisation/classification roles.

    Read punctuation from the original snapshot, not parser-view operator names.
    Opaque lexical atoms must not cross a component boundary. No native nodes
    survive this function, allowing validation trees to be released promptly.
    """
    roles = {(s.start, s.end): s.kind for s in lexical(root)}
    result, pending = [], [root]
    while pending:
        node = pending.pop()
        lo, hi = node.start_byte, node.end_byte
        if hi <= start or lo >= end:
            continue
        role = roles.get((lo, hi))
        if role is not None or not node.children:
            if lo < start or hi > end:
                return None
            result.append((lo + shift, hi + shift, role if role else data[lo:hi]))
        else:
            pending.extend(reversed(node.children))
    return tuple(result)


@dataclass(frozen=True)
class _Plan:
    owner: tuple[int, int]
    expression: tuple[int, int]
    context: tuple
    commas: tuple[int, ...]
    fragments: tuple[tuple[int, int], ...]
    tokens: tuple
    owner_type: str
    field: str | None
    # Detached ancestor guards bind recovered conditional alternatives and void
    # conversions to their complete enclosing fields, punctuation and prefixes.
    surrounding: tuple = ()


def _expression_contexts(root, data):
    """Limit recovery to selected controls, returns, branches and operands.

    Parentheses delimit the repaired expression from surrounding precedence.
    Other contexts remain unsupported rather than guessing statement/type roles.
    A conditional branch may be nested in a return; overlapping plans are still
    rejected by the interval gate below, including unresolved nested comma bugs.
    """
    for node in _walk(root):
        if node.type == "for_statement":
            for field in ("initializer", "update"):
                yield node, node.child_by_field_name(field), field
        elif node.type == "do_statement":
            # Unlike a general operand, this condition is delimited by the
            # loop's mandatory parentheses. The owner/body/punctuation checks
            # below ensure a retry cannot reinterpret the surrounding control.
            yield node, node.child_by_field_name("condition"), "condition"
        elif node.type == "return_statement":
            named = [c for c in node.named_children if c.type != "comment"]
            if len(named) == 1:
                yield node, named[0], None
        elif node.type == "conditional_expression":
            for field in ("consequence", "alternative"):
                yield node, node.child_by_field_name(field), field
        elif node.type == "binary_expression":
            # Only a complete parenthesised operand can pass preparation below.
            # Keeping that boundary and the sibling/operator roles unchanged
            # isolates the repair from the surrounding operator's precedence.
            for field in ("left", "right"):
                yield node, node.child_by_field_name(field), field
        elif node.type == "pointer_expression":
            yield node, node.child_by_field_name("argument"), "argument"
        elif node.type == "call_expression":
            # The grammar spells functional void conversion as a primitive-type
            # call. Admit only its single, explicitly grouped operand: ordinary
            # calls and other type conversions need separate coverage evidence.
            # A direct return/expression statement supplies a complete, independently
            # checkable enclosing boundary; nested conversion contexts stay out.
            function = node.child_by_field_name("function")
            arguments = node.child_by_field_name("arguments")
            if (
                function is not None
                and function.type == "primitive_type"
                and not function.has_error
                and data[function.start_byte : function.end_byte] == b"void"
                and arguments is not None
                and arguments.type == "argument_list"
                and node.parent is not None
                and node.parent.type in {"return_statement", "expression_statement"}
            ):
                named = [c for c in arguments.named_children if c.type != "comment"]
                if len(named) == 1 and named[0].type == "parenthesized_expression":
                    yield arguments, named[0], None


def _context(owner, expression):
    """Detach surrounding punctuation and child roles as well as their bounds."""
    return tuple(
        (child.type, _bounds(child))
        for child in owner.children
        if _bounds(child) != _bounds(expression)
    )


def _recovered_statement_plans(data, root, lexical):
    """Visit only error-bearing branches; return detached validation plans."""
    pending = [root]
    while pending:
        owner = pending.pop()
        # Unaffected functions cannot supply this paired-error shape. Pruning
        # their subtrees avoids another whole-file walk on large partial files.
        pending.extend(reversed([child for child in owner.children if child.has_error]))
        if owner.type in {"return_statement", "expression_statement"} and owner.has_error:
            plan = _recovered_statement_plan(data, owner, lexical)
            if plan is not None:
                yield plan


def _recovered_statement_plan(data, owner, lexical):
    """Recover one balanced outer group from a paired-parenthesis error.

    Native atoms shield comments/literals. Only the outer separators are located
    here; independent component parsing remains the syntax authority. No missing
    original delimiters are supplied. Template angle brackets remain unsupported.
    """
    named = [n for n in owner.named_children if n.type != "comment"]
    if len(named) != 2 or named[0].type != "comma_expression" or not named[1].is_error:
        return None
    closing = named[1]
    if data[closing.start_byte : closing.end_byte] != b")":
        return None
    nodes = list(_walk(owner))
    missing = [n for n in nodes if n.is_missing]
    if (
        len(missing) != 1
        or missing[0].type != ")"
        or sum(n.is_error for n in nodes) != 1
        or any(n.type == "template_argument_list" for n in nodes)
    ):
        return None
    tokens = _signature(owner, data, lexical, owner.start_byte, owner.end_byte)
    if tokens is None:
        return None
    # Require full byte coverage, allowing only whitespace between native atoms.
    # The one zero-width close has no original spelling to include in the proof.
    atoms, cursor = [], owner.start_byte
    for lo, hi, kind in tokens:
        if lo == hi == missing[0].start_byte and kind == b"":
            continue
        if lo < cursor or lo == hi or data[cursor:lo].strip():
            return None
        atoms.append((lo, hi, kind))
        cursor = hi
    if data[cursor : owner.end_byte].strip():
        return None
    significant = [t for t in atoms if t[2] != "comment"]
    if owner.type == "return_statement":
        if not significant or significant[0][2] != b"return":
            return None
        significant = significant[1:]
    if not significant or significant[-1][2] != b";":
        return None
    expression = significant[:-1]
    if not expression:
        return None
    end = closing.end_byte
    surrounding = ()
    conditional = None
    if expression[0][2] != b"(":
        recovered = _conditional_alternative(data, owner, named[0], end, lexical)
        if recovered is None:
            return None
        conditional, opened, surrounding = recovered
        expression = [t for t in expression if t[0] >= opened]
    else:
        opened = expression[0][0]
    if expression[-1][:2] != (closing.start_byte, end):
        return None
    commas, stack = [], []
    pairs = {b")": b"(", b"]": b"[", b"}": b"{"}
    for index, (lo, _hi, kind) in enumerate(expression):
        if kind in {b"(", b"[", b"{"}:
            stack.append(kind)
        elif kind in pairs:
            if not stack or stack.pop() != pairs[kind]:
                return None
            if not stack and index != len(expression) - 1:
                return None
        elif kind == b"," and stack == [b"("]:
            commas.append(lo)
    if stack or not commas or missing[0].start_byte != commas[0]:
        return None
    # Recovery attaches multiple children within the same original group. All
    # must fit wholly inside it; outside owner fields/punctuation remain exact.
    context = []
    context_owner = conditional if conditional is not None else owner
    for child in context_owner.children:
        if opened <= child.start_byte and child.end_byte <= end:
            continue
        if child.start_byte < end and child.end_byte > opened:
            return None
        context.append((child.type, _bounds(child)))
    delimiters = (
        (opened, opened + 1, b"("),
        *((p, p + 1, b",") for p in commas),
        (end - 1, end, b")"),
    )
    return _Plan(
        (conditional.start_byte, end) if conditional is not None else _bounds(owner),
        (opened, end),
        tuple(context),
        tuple(commas),
        tuple(zip([opened + 1, *(p + 1 for p in commas)], [*commas, end - 1], strict=True)),
        delimiters,
        "conditional_expression" if conditional is not None else owner.type,
        "alternative" if conditional is not None else None,
        surrounding,
    )


def _conditional_alternative(data, statement, expression, end, lexical):
    """Bind a linear alternative chain without guessing truncated branch ends.

    The failed comma tree puts the conditional before its first outer comma.
    Only clean conditions/consequences and one final parenthesised alternative
    are eligible. Original punctuation supplies the complete end; the clean retry
    must restore every enclosing field, prefix token role and return boundary.
    """
    if statement.type != "return_statement":
        return None
    conditional = expression.child_by_field_name("left")
    chain = []
    while conditional is not None and conditional.type == "conditional_expression":
        alternative = conditional.child_by_field_name("alternative")
        if any(
            conditional.child_by_field_name(field) is None for field in ("condition", "consequence")
        ):
            return None
        if alternative is None or any(
            child.has_error for child in conditional.children if child != alternative
        ):
            return None
        chain.append((conditional, alternative))
        if alternative.type == "parenthesized_expression":
            break
        conditional = alternative
    else:
        return None
    opened = alternative.start_byte
    if data[opened : opened + 1] != b"(" or not alternative.has_error:
        return None
    guards: list[tuple] = []
    for node, branch in chain:
        prefix = _signature(node, data, lexical, node.start_byte, branch.start_byte)
        if prefix is None:
            return None
        guards.append(
            (
                node.type,
                (node.start_byte, end),
                "alternative",
                (branch.start_byte, end),
                _context(node, branch),
                prefix,
            )
        )
    # Both recovered native children belong to the original return expression.
    # Only its keyword, comments and semicolon may remain outside those bounds.
    start = chain[0][0].start_byte
    context = tuple(
        (c.type, _bounds(c))
        for c in statement.children
        if not (start <= c.start_byte and c.end_byte <= end)
    )
    prefix = _signature(statement, data, lexical, statement.start_byte, start)
    if prefix is None:
        return None
    guards.append((statement.type, _bounds(statement), None, (start, end), context, prefix))
    return chain[-1][0], opened, tuple(guards)


def prepare_cpp_comma(data: bytes, root, lexical) -> tuple[_Plan, ...]:
    """Find complete supported expressions accounting for every original error.

    This phase only detaches offsets/tokens. The caller can release the failed
    full tree before any fragment or replacement parse allocates another tree.
    Groups with missing original parentheses, unsupported recovery or unrelated
    source errors remain on the normal diagnostic path.
    """
    if not root.has_error:
        return ()
    plans, errors = [], []
    for node in _walk(root):
        children = node.children
        if (
            node.is_error
            or node.is_missing
            or (node.has_error and not any(child.has_error for child in children))
        ):
            errors.append((node.start_byte, node.end_byte))
    for node, group, field in _expression_contexts(root, data):
        if group is None or not group.has_error:
            continue
        expression = group
        while expression.type == "parenthesized_expression":
            named = [c for c in expression.named_children if c.type != "comment"]
            if (
                len(named) != 1
                or data[expression.start_byte : expression.start_byte + 1] != b"("
                or data[expression.end_byte - 1 : expression.end_byte] != b")"
            ):
                break
            expression = named[0]
        if expression is group or expression.is_error or expression.is_missing:
            continue
        commas, pending = [], [expression]
        while pending:
            current = pending.pop()
            # Recovery may attach the outer comma to an ERROR child rather than
            # a comma_expression. Its token offset is still usable, but commas
            # inside calls, templates, nested groups and literals are different
            # delimiters. Independent component validation remains mandatory.
            if current.type in {
                "argument_list",
                "template_argument_list",
                "initializer_list",
                "subscript_expression",
                "lambda_expression",
                "parenthesized_expression",
                "compound_statement",
                "string_literal",
                "raw_string_literal",
                "char_literal",
                "comment",
            }:
                continue
            if current.type == "," and data[current.start_byte : current.end_byte] == b",":
                commas.append(current.start_byte)
            else:
                pending.extend(current.children)
        commas.sort()
        if not commas:
            continue
        starts = [expression.start_byte, *(p + 1 for p in commas)]
        ends = [*commas, expression.end_byte]
        fragments = tuple(zip(starts, ends, strict=True))
        tokens = _signature(group, data, lexical, group.start_byte, group.end_byte)
        if tokens is None:
            continue
        outside = []
        for token in tokens:
            lo, hi, kind = token
            index = bisect_right(starts, lo) - 1
            if index >= 0 and hi <= ends[index]:
                continue
            # Everything between validated components must be an original
            # grouping delimiter or comment, never another uncertain token.
            if kind not in {b"(", b")", b",", "comment"}:
                break
            outside.append(token)
        else:
            surrounding: tuple = ()
            if node.type == "argument_list":
                # Argument delimiters alone cannot authorise a void conversion.
                # Bind the parent call, its primitive keyword and field roles as
                # well, so a clean retry cannot silently become an ordinary call.
                call = node.parent
                prefix = _signature(call, data, lexical, call.start_byte, node.start_byte)
                if prefix is None:
                    continue
                # Keep the original return/expression role too: validating the
                # conversion alone would miss a retry changing its statement.
                statement = call.parent
                statement_prefix = _signature(
                    statement, data, lexical, statement.start_byte, call.start_byte
                )
                if statement_prefix is None:
                    continue
                surrounding = (
                    (
                        call.type,
                        _bounds(call),
                        "arguments",
                        _bounds(node),
                        _context(call, node),
                        prefix,
                    ),
                    (
                        statement.type,
                        _bounds(statement),
                        None,
                        _bounds(call),
                        _context(statement, call),
                        statement_prefix,
                    ),
                )
            plans.append(
                _Plan(
                    _bounds(node),
                    _bounds(group),
                    _context(node, group),
                    tuple(commas),
                    fragments,
                    tuple(outside),
                    node.type,
                    field,
                    surrounding,
                )
            )
    plans.extend(_recovered_statement_plans(data, root, lexical))
    if not plans:
        return ()
    # Nested expression contexts can contain candidates, but group intervals
    # must be disjoint so no token receives two different validation contexts.
    ordered = sorted(plans, key=lambda p: p.expression)
    if any(a.expression[1] > b.expression[0] for a, b in zip(ordered, ordered[1:], strict=False)):
        return ()
    # Generated sources can have many loops and errors. Index disjoint ranges
    # rather than comparing every diagnostic with every candidate group.
    starts = [p.expression[0] for p in ordered]
    for lo, hi in errors:
        index = bisect_right(starts, lo) - 1
        if index < 0 or not (
            lo < ordered[index].expression[1] and hi <= ordered[index].expression[1]
        ):
            return ()
    return tuple(ordered)


def _assignable(node, data):
    """Conservatively exclude grammar-accepted but clearly non-variable targets.

    This is not C++ type checking. Overloaded expressions requiring symbol/type
    context remain unsupported rather than guessed to be assignable.
    """
    if node is None:
        return False
    if node.type in {
        "identifier",
        "qualified_identifier",
        "field_expression",
        "subscript_expression",
    }:
        return True
    if node.type == "pointer_expression":
        operator = node.child_by_field_name("operator")
        return operator is not None and data[operator.start_byte : operator.end_byte] == b"*"
    if node.type == "parenthesized_expression":
        children = [c for c in node.named_children if c.type != "comment"]
        return len(children) == 1 and _assignable(children[0], data)
    return False


def _validated_plans(parser, data, plans, lexical):
    """Validate all original components in one isolated native C++ batch.

    The authored wrapper supplies expression-statement context only. It is never
    an extraction source or emitted token. A single batch bounds parser startup
    work for files containing many loops. Native objects remain within this call.
    """
    batch = bytearray(b"void __SemCloReCommaValidation(){\n")
    fragments = []
    for index, plan in enumerate(plans):
        for lo, hi in plan.fragments:
            batch.extend(b"(")
            start = len(batch)
            batch.extend(data[lo:hi])
            fragments.append((index, lo, start, len(batch)))
            batch.extend(b");\n")
    batch.extend(b"}")
    raw = bytes(batch)
    tree = parser.parse(raw)
    if tree.root_node.has_error:
        return None
    functions = tree.root_node.named_children
    if len(functions) != 1 or functions[0].type != "function_definition":
        return None
    function = functions[0]
    body = function.child_by_field_name("body")
    statements = body.named_children if body is not None else []
    if len(statements) != len(fragments):
        return None
    tokens = [list(plan.tokens) for plan in plans]
    for statement, (index, original, start, end) in zip(statements, fragments, strict=True):
        if statement.type != "expression_statement" or _bounds(statement) != (start - 1, end + 2):
            return None
        for node in _walk(statement):
            if node is not statement and (
                node.type.endswith(("_statement", "_declaration"))
                or node.type
                in {
                    "lambda_expression",
                    "class_specifier",
                    "struct_specifier",
                    "function_definition",
                }
            ):
                return None
            if node.type == "assignment_expression" and not _assignable(
                node.child_by_field_name("left"), raw
            ):
                return None
        signature = _signature(statement, raw, lexical, start, end, original - start)
        if signature is None:
            return None
        tokens[index].extend(signature)
    return tuple(
        replace(plan, tokens=tuple(sorted(value)))
        for plan, value in zip(plans, tokens, strict=True)
    )


def parse_cpp_comma(parser, data: bytes, plans, lexical):
    """Use a parser-only separator placeholder after independent validation.

    A binary separator avoids the fold/comma ambiguity without deleting original
    parentheses or changing any token width. Consumers read the original comma
    bytes. Accept the replacement only if *all* original tokens, lexical roles,
    owner bounds and surrounding child roles match the independently parsed parts.
    Any failed gate reparses the original view and retains its diagnostics.
    """
    validated = _validated_plans(parser, data, plans, lexical)
    if validated is None:
        return parser.parse(data)
    view = bytearray(data)
    for plan in validated:
        for position in plan.commas:
            view[position] = ord("|")
    tree = parser.parse(bytes(view))
    if _candidate_matches(tree, data, validated, lexical):
        return tree
    # The checker has returned, releasing its loop/initializer node handles too.
    # Deleting only `tree` while those nodes remain live retains native memory.
    del tree
    return parser.parse(data)


def _candidate_matches(tree, data, validated, lexical):
    """Keep all native candidate nodes in a scope ending before fallback parse."""
    if tree.root_node.has_error:
        return False
    # Left-associative binary chains share their start offset with inner nodes.
    # Include the end offset so an inner owner cannot hide its enclosing owner.
    owners = {
        (n.type, n.start_byte, n.end_byte): n
        for n in _walk(tree.root_node)
        if n.type
        in {
            "for_statement",
            "do_statement",
            "return_statement",
            "expression_statement",
            "conditional_expression",
            "binary_expression",
            "pointer_expression",
            "argument_list",
            "call_expression",
        }
    }
    for plan in validated:
        for kind, bounds, field, expression, context, prefix in plan.surrounding:
            ancestor = owners.get((kind, *bounds))
            if ancestor is None:
                return False
            named = [c for c in ancestor.named_children if c.type != "comment"]
            branch = (
                (named[0] if len(named) == 1 else None)
                if field is None
                else ancestor.child_by_field_name(field)
            )
            if (
                branch is None
                or _bounds(branch) != expression
                or _context(ancestor, branch) != context
                or _signature(ancestor, data, lexical, bounds[0], expression[0]) != prefix
            ):
                return False
        node = owners.get((plan.owner_type, *plan.owner))
        if node is None:
            return False
        if plan.field is None:
            named = [c for c in node.named_children if c.type != "comment"]
            group = named[0] if len(named) == 1 else None
        else:
            group = node.child_by_field_name(plan.field)
        if group is None:
            return False
        if (
            _bounds(node) != plan.owner
            or _bounds(group) != plan.expression
            or _context(node, group) != plan.context
            or _signature(group, data, lexical, *plan.expression) != plan.tokens
        ):
            return False
    return True
