"""Canonical layout of Python tokens after literal protection and lexical edits.

Retained string atoms have already been replaced with collision-free names, so
their contents never enter whitespace processing. Token boundaries, logical
newlines and relative block depth define the output; physical continuations do not.
"""

from __future__ import annotations

import io
import re
import tokenize
from collections.abc import Iterator


def _tokens(source: str, dialect: str | None) -> Iterator[tuple[str, str]]:
    projection = source.replace("\r\n", "\n").replace("\r", "\n")
    if dialect == "python2":
        from semclore.python_dialects import _indent_view, _python2

        projection, _ = _indent_view(projection)
        pending = []
        for token in _python2()._tokenize(projection):
            kind = token.type.name
            if kind in {"INDENT", "DEDENT"}:
                pending.append((kind, token.string))
                continue
            # Parso attaches comments/continuations to the next token. Comments
            # precede that token's indent/dedent, as in the host tokenizer.
            for comment in re.finditer(r"#[^\n]*", token.prefix):
                yield "COMMENT", comment.group()
            yield from pending
            pending.clear()
            yield kind, token.string
        yield from pending
    else:
        for token in tokenize.generate_tokens(io.StringIO(projection).readline):
            if token.type == tokenize.OP and token.string not in tokenize.EXACT_TOKEN_TYPES:
                raise ValueError(f"Invalid Python token in canonical layout: {token.string!r}")
            yield tokenize.tok_name[token.type], token.string


def canonical_layout(source: str, dialect: str | None) -> str:
    """Render one space per token boundary and four spaces per relative block.

    Comments, when retained, keep their exact text/order and end their output line.
    Newlines inside a continued statement disappear unless a retained comment
    requires one. An extracted indented slice starts at relative block depth zero.
    """
    lines: list[str] = []
    current: list[str] = []
    depth = 0
    base = None
    indentation = 0

    def flush():
        if current:
            lines.append("    " * indentation + " ".join(current))
            current.clear()

    try:
        for kind, value in _tokens(source, dialect):
            if kind == "INDENT":
                depth += 1
            elif kind == "DEDENT":
                depth -= 1
                if depth < 0:
                    raise ValueError("Invalid Python indentation in canonical layout")
            elif kind == "NEWLINE":
                flush()
            elif kind not in {"NL", "ENDMARKER"}:
                if kind.startswith("ERROR"):
                    if value.isspace():
                        continue
                    raise ValueError(f"Invalid Python token in canonical layout: {value!r}")
                if base is None and kind != "COMMENT":
                    base = depth
                if base is not None and kind != "COMMENT" and depth < base:
                    raise ValueError("Python source dedents outside its initial canonical block")
                if not current:
                    indentation = max(depth - (base if base is not None else depth), 0)
                current.append(value)
                if kind == "COMMENT":
                    flush()
    except (tokenize.TokenError, SyntaxError) as error:
        raise ValueError(f"Cannot tokenize Python canonical layout: {error}") from error
    flush()
    return "\n".join(lines)
