"""Explicit source dialect adapters; never execute or translate analysed code.

Python 2.7 uses the last Parso grammar release with Python 2 support. Source
caches are disabled. Python 3 follows the running interpreter's AST grammar.
"""

from __future__ import annotations

import ast
import hashlib
import re
import sys
from bisect import bisect_right
from functools import lru_cache
from importlib import metadata
from importlib.resources import files
from typing import Any, cast

from semclore.models import ConfigError

FALLBACK = "python3-then-python2"


def _python2_operators(tokens):
    """Restore Parso's missing Python 2 operator without rewriting the source.

    Its 2.7 grammar accepts <> but its tokenizer emits two OP tokens. Join only
    adjacent original positions with no intervening prefix; strings/comments
    are already opaque tokens/prefixes. Keep the first token's start and prefix
    so CST ranges, Unicode columns and recovered source slices do not move.
    """
    from parso.python.token import PythonTokenTypes

    pending = None
    for token in tokens:
        if pending is not None:
            if (
                pending.type == token.type == PythonTokenTypes.OP
                and pending.string == "<"
                and token.string == ">"
                and not token.prefix
                and token.start_pos == (pending.start_pos[0], pending.start_pos[1] + 1)
            ):
                yield pending._replace(string="<>")
                pending = None
                continue
            yield pending
        pending = token
    if pending is not None:
        yield pending


def _python2_grammar(version_info, text):
    """Give both Parso entry points the same local, version-pinned token repair.

    Parsing consumes _tokenize_lines, whereas canonical whitespace and indentation
    protection consume _tokenize. Correct both on a private grammar instance,
    including the print-function variant, without changing Parso's global cache
    or its tokenizer for other clients/dialects. Imports stay optional and lazy.
    """
    from parso.grammar import PythonGrammar

    # Parso's stubs omit these private hooks; the exact runtime version is pinned
    # before this factory is reached, so limit the dynamic typing to that boundary.
    class Python2Grammar(PythonGrammar):
        def _tokenize_lines(self, lines, **kwargs):
            return _python2_operators(cast(Any, super())._tokenize_lines(lines, **kwargs))

        def _tokenize(self, source):
            return _python2_operators(cast(Any, super())._tokenize(source))

    return Python2Grammar(version_info, text)


@lru_cache(maxsize=1)
def _python2():
    try:
        import parso

        version = metadata.version("parso")
        if version != "0.7.1":
            raise ConfigError("Python 2 requires parso==0.7.1; install semclore[parsing]")
        grammar = parso.load_grammar(version="2.7")
        text = files("parso").joinpath("python/grammar27.txt").read_text()
        return _python2_grammar(cast(Any, grammar).version_info, text)
    except (ImportError, metadata.PackageNotFoundError) as error:
        raise ConfigError("Python 2 requires parso==0.7.1; install semclore[parsing]") from error


@lru_cache(maxsize=1)
def _print_function_grammar():
    grammar = _python2()
    text = files("parso").joinpath("python/grammar27.txt").read_text()
    # This pinned grammar treats print as a keyword unconditionally. Python 2's
    # future import removes both the print statement and its keyword reservation.
    text = text.replace("print_stmt  | ", "")
    text = re.sub(r"(?m)^print_stmt:.*(?:\n[ \t]+.*)*\n", "", text)
    return _python2_grammar(grammar.version_info, text)


def dialect_metadata(dialect):
    if dialect == FALLBACK:
        # Pin both candidate grammars: changing either can change which sources
        # are admitted, even when the requested selection policy is unchanged.
        return {
            "policy": FALLBACK,
            "policy_version": 1,
            "fallback_trigger": "whole-source Python 3 SyntaxError only",
            "both_rejected_recovery": "python3 only",
            "profiles": [dialect_metadata("python3"), dialect_metadata("python2")],
        }
    if dialect == "python2":
        _python2()
        return {
            "dialect": "python2",
            "language_version": "2.7",
            "backend": "parso",
            "backend_version": metadata.version("parso"),
            "grammar_sha256": hashlib.sha256(
                files("parso").joinpath("python/grammar27.txt").read_bytes()
            ).hexdigest(),
            "adapter_version": 8,
        }
    if dialect == "python3":
        return {
            "dialect": "python3",
            "language_version": ".".join(map(str, sys.version_info[:2])),
            "backend": "python-ast",
            "implementation": sys.implementation.name,
            "backend_version": sys.version.split()[0],
            "adapter_version": 3,
        }
    raise ConfigError("Python dialect must be python2 or python3")


def syntax_rejection(source, dialect, error):
    """Locate a dialect rejection in original UTF-8/LF coordinates."""
    data = source.encode("utf-8")
    starts = [0, *(m.end() for m in re.finditer(r"\r\n|\r|\n", source))]
    # SyntaxError uses logical lines and character columns. Reports use UTF-8
    # byte offsets and original LF rows, so translate through the unedited source.
    line = min(max(error.lineno or 1, 1), len(starts))
    position = starts[line - 1] + max((error.offset or 1) - 1, 0)
    start = len(source[:position].encode("utf-8"))
    return {
        "severity": "error",
        "reason": f"{dialect}: {error.msg}",
        "node_type": "python_dialect",
        "start_byte": start,
        "end_byte": min(start + 1, len(data)),
        "start_line": data[:start].count(b"\n") + 1,
    }


def select_source_dialect(source, selection):
    """Record actual syntax attempts; other exceptions never trigger fallback.

    The caller publishes selection in a finally block, including backend/resource
    errors. Both rejections leave selection unsuccessful and use Python 3 alone
    for deterministic partial method recovery, never a union of dialect units.
    """
    for dialect in ("python3", "python2"):
        attempt: dict = {"dialect": dialect, "status": "running", "diagnostics": []}
        selection["attempts"].append(attempt)
        try:
            validate_source(source, dialect)
        except SyntaxError as error:
            # Only syntax rejection permits the next dialect. A clean syntax
            # result is final even if extraction later produces no methods.
            attempt.update(
                status="rejected", diagnostics=[syntax_rejection(source, dialect, error)]
            )
        except Exception as error:
            # Backend/resource failures are not evidence of a dialect mismatch.
            # Preserve the failed attempt for the caller's finally block, then
            # let the normal error boundary decide whether to abort or report it.
            attempt.update(status="error", error_type=type(error).__name__, reason=str(error))
            raise
        else:
            attempt["status"] = "accepted"
            selection.update(selected_dialect=dialect, analysis_dialect=dialect)
            return dialect
    # Leave selected_dialect unset: recovering some Python 3 methods must not
    # turn whole-source rejection into success or union two method populations.
    selection["analysis_dialect"] = "python3"
    return "python3"


def _parse2(source, *, recover=False):
    grammar = _python2()
    from parso.parser import ParserSyntaxError

    # Inspect only module-level future imports. Recovery here determines the
    # grammar, never validity; normal callers always perform a strict parse.
    probe = grammar.parse(source, error_recovery=True, cache=False, diff_cache=False)
    for statement in probe.children:
        children = getattr(statement, "children", ())
        for node in children:
            if node.type == "import_from" and [n.value for n in node.get_from_names()] == [
                "__future__"
            ]:
                if any(path[-1].value == "print_function" for path in node.get_paths()):
                    grammar = _print_function_grammar()
    try:
        return grammar.parse(source, error_recovery=recover, cache=False, diff_cache=False)
    except (ParserSyntaxError, IndentationError) as error:
        if isinstance(error, ParserSyntaxError):
            line, column = error.error_leaf.start_pos
        else:
            line, column = error.lineno or 1, (error.offset or 1) - 1
        raise SyntaxError(
            "Invalid Python 2.7 syntax", ("<source>", line, column + 1, "")
        ) from error


def _terminal_name(node):
    if node.type == "name":
        return node
    children = list(getattr(node, "children", ()))
    if node.type == "dotted_name":
        return children[-1]
    if node.type == "trailer" and children[0].value == ".":
        return children[-1]
    if node.type == "atom" and len(children) == 3 and children[0].value == "(":
        return _terminal_name(children[1])
    if node.type == "power":
        # A non-called attribute/name can itself be parenthesised as a callee.
        if len(children) == 1 or children[-1].type == "trailer":
            return _terminal_name(children[-1])
    return None


def _indent_view(context):
    """Give Parso Python 2 tab-stop indentation without editing literal contents.

    Parso 0.7.1 counts indentation characters rather than expanded tab columns.
    Only leading whitespace outside multiline strings changes in this syntax
    view. A per-line column delta maps every token/comment back to the snapshot.
    """
    from parso.python.token import PythonTokenTypes

    protected: set[int] = set()
    for token in _python2()._tokenize(context):
        if token.type == PythonTokenTypes.STRING:
            line = token.start_pos[0]
            protected.update(range(line + 1, line + token.string.count("\n") + 1))
    lines, deltas = [], []
    for line, text in enumerate(context.split("\n"), 1):
        prefix = re.match(r"[ \t\f]*", text)
        width = 0
        original = prefix.group() if prefix is not None else ""
        for char in original:
            width = width + 1 if char == " " else (width // 8 + 1) * 8 if char == "\t" else 0
        if line in protected:
            lines.append(text)
            deltas.append(0)
        else:
            lines.append(" " * width + text[len(original) :])
            deltas.append(width - len(original))
    return "\n".join(lines), deltas


def python2_indent_bytes(data, spans):
    """Match Python 2 tab stops in Tree-sitter without moving original bytes.

    Its scanner adds eight for every tab instead of advancing to a tab stop.
    Encode affected prefixes as tabs/spaces with leading form-feed padding;
    the scanner ignores that padding by resetting its indentation column to zero.
    CST string spans protect all literal interiors, including continuation lines.
    """
    if b"\t" not in data:
        return data
    strings = sorted((s for s in spans if s.kind == "STR"), key=lambda s: s.start)
    index = 0
    view = bytearray(data)
    for match in re.finditer(rb"(?:\A|(?<=[\r\n]))[ \t\f]+", data):
        start, end = match.span()
        while index < len(strings) and strings[index].end <= start:
            index += 1
        if index < len(strings) and strings[index].start <= start < strings[index].end:
            continue
        prefix = match.group()
        if b"\t" not in prefix:
            continue
        width = scanner_width = 0
        for char in prefix:
            if char == 32:
                width += 1
                scanner_width += 1
            elif char == 9:
                width = (width // 8 + 1) * 8
                scanner_width += 8
            else:
                width = scanner_width = 0
        if width == scanner_width:
            continue
        tabs, spaces = divmod(width, 8)
        replacement = b"\f" * (len(prefix) - tabs - spaces) + b"\t" * tabs + b" " * spaces
        if len(replacement) != len(prefix):
            raise ValueError("Python 2 indentation view cannot preserve byte positions")
        view[start:end] = replacement
    return bytes(view)


def python2_spans(source, parser_prefix="", *, allow_indented=False, recover=False):
    """Validate and detach byte spans, including call roles and prefix comments.

    Optional synthetic suite context is for already extracted indented slices.
    Full-file validation never enables it. Recovery spans are only a tentative
    syntax view; independently validated regions determine extractable methods.
    All returned offsets refer to source.
    """
    from semclore.extraction import LexicalSpan

    projection = source.replace("\r\n", "\n").replace("\r", "\n")
    context = parser_prefix + projection
    line_shift = 0
    if parser_prefix or (allow_indented and context[:1] in {" ", "\t"}):
        context = "if True:\n" + context
        line_shift = 1
    context, deltas = _indent_view(context)
    try:
        tree = _parse2(context, recover=True) if recover else _parse2(context)
    except SyntaxError as error:
        view_line = min(max(error.lineno or 1, 1), len(deltas))
        line = max(view_line - line_shift, 1)
        column = max((error.offset or 1) - 1 - deltas[view_line - 1], 0)
        if line == 1:
            column = max(column - len(parser_prefix), 0)
        raise SyntaxError(error.msg, ("<source>", line, column + 1, "")) from error
    chars = [0, *(m.end() for m in re.finditer(r"\r\n|\r|\n", source))]
    data = source.encode("utf-8")
    byte_starts = [0, *(m.end() for m in re.finditer(rb"\r\n|\r|\n", data))]
    context_starts = [0, *(m.end() for m in re.finditer("\n", context))]

    def position(point):
        line, column = point
        column -= deltas[line - 1]
        line -= line_shift
        if line == 1:
            column -= len(parser_prefix)
        if line < 1 or line > len(chars) or column < 0:
            return -1
        return byte_starts[line - 1] + len(
            source[chars[line - 1] : chars[line - 1] + column].encode()
        )

    calls = set()
    leaves = []
    pending = [tree]
    while pending:
        node = pending.pop()
        children = list(getattr(node, "children", ()))
        if node.type == "decorator" and len(children) > 3 and children[2].value == "(":
            name = _terminal_name(children[1])
            if name is not None:
                calls.add(name.start_pos)
        if node.type == "power":
            for index, child in enumerate(children):
                if index and child.type == "trailer" and child.children[0].value == "(":
                    name = _terminal_name(children[index - 1])
                    if name is not None:
                        calls.add(name.start_pos)
        # Keep source order and collect leaves in this same linear tree walk.
        # Parso's get_next_leaf searches siblings with list.index, making flat
        # numeric lists quadratic. All call roles are known before spans detach.
        if children:
            pending.extend(reversed(children))
        else:
            leaves.append(node)
    spans = []
    for leaf in leaves:
        kind = {"name": "identifier", "string": "STR", "number": "NUM"}.get(leaf.type)
        if leaf.type == "keyword" and leaf.value == "exec":
            kind = "exec_keyword"
        if leaf.value == "None":
            kind = "NONE"
        if leaf.start_pos in calls:
            kind = "call_identifier"
        start, end = position(leaf.start_pos), position(leaf.end_pos)
        if kind is not None and 0 <= start < end <= len(data):
            spans.append(LexicalSpan(start, end, kind))
        prefix_start = context_starts[leaf.start_pos[0] - 1] + leaf.start_pos[1] - len(leaf.prefix)
        for match in re.finditer(r"#[^\n]*", leaf.prefix):
            points = []
            for offset in (prefix_start + match.start(), prefix_start + match.end()):
                line = bisect_right(context_starts, offset)
                points.append(position((line, offset - context_starts[line - 1])))
            if 0 <= points[0] < points[1] <= len(data):
                spans.append(LexicalSpan(points[0], points[1], "comment"))
    return tuple(sorted(spans, key=lambda span: span.start))


def validate_source(source, dialect):
    """Return dialect lexical spans, or a located syntax failure for the full file."""
    if dialect == "python2":
        return python2_spans(source)
    if dialect == "python3":
        if not source.startswith("\ufeff"):
            ast.parse(source)
            return None
        # A Unicode AST input treats the decoded UTF-8 file signature as an
        # illegal token. The byte-input parser consumes exactly one signature
        # and checks encoding-cookie conflicts, just as native file compilation
        # does. This is only a validation view: extraction keeps original bytes.
        try:
            ast.parse(source.encode("utf-8"))
        except SyntaxError as error:
            # CPython reports columns after consuming the signature. Restore
            # original character columns before callers map them to UTF-8 bytes.
            # Zero/negative offsets are sentinels, not positions to shift.
            offset = error.offset
            end_offset = error.end_offset
            if error.lineno == 1 and offset is not None and offset > 0:
                offset += 1
            if error.end_lineno == 1 and end_offset is not None and end_offset > 0:
                end_offset += 1
            text = error.text
            if error.lineno == 1 and text is not None:
                text = "\ufeff" + text
            raise type(error)(
                error.msg,
                (error.filename, error.lineno, offset, text, error.end_lineno, end_offset),
            ) from error
        return None
    raise ConfigError("Python dialect must be python2 or python3")
