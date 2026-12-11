"""Construct comparison text while retaining the original source snapshot.

Normalization choices are independent: layout, comments, identifiers, literals
and selective call preservation. Python uses tokenize/AST coordinates; other
languages consume full-source Tree-sitter lexical spans. Literal/comment interiors
are protected by those language-aware boundaries rather than regular expressions.
The same lexical edit plan is used by source normalization and syntax rendering.
"""

from __future__ import annotations

import ast
import hashlib
import io
import json
import keyword
import re
import sys
import textwrap
import tokenize
from collections.abc import Callable
from dataclasses import asdict, dataclass, replace

from semclore.extraction import METHOD_LANGUAGES, LexicalSpan
from semclore.models import ConfigError


@dataclass(frozen=True)
class Normalization:
    """Immutable representation settings, independent of source selection.

    Flags define comparison text only. Identifier numbering resets per unit and is
    lexical rather than binding-aware. version/fingerprint capture semantics relevant
    to caching; changing normalization rules requires considering cache compatibility.
    """

    layout: bool = False
    strip_comments: bool = False
    identifiers: str = "none"
    literals: bool = False
    preserve_calls: str = "none"
    python_soft_keywords: str = "legacy"
    python_dialect: str | None = None
    layout_literals: str = "preserve"
    python_whitespace: str = "source"
    rust_try_macro: bool = False
    java_underscore_identifiers: bool = False
    cpp_local_for_macros: bool = False
    cpp_stream_macros: bool = False

    @property
    def cpp_macro_recovery(self) -> bool:
        """Whether the syntax profile opts into a local C++ parser repair."""
        return self.cpp_local_for_macros or self.cpp_stream_macros

    @property
    def cpp_consistent_local_for(self) -> bool:
        """Select the narrower direct-loop proof when identifiers will be renamed."""
        return self.cpp_local_for_macros and self.identifiers == "consistent"

    @property
    def preserves_layout_literals(self) -> bool:
        """Whether layout must shield retained literals in this representation."""
        return self.layout and not self.literals and self.layout_literals == "preserve"

    @property
    def version(self) -> int:
        """Preserve existing cache identities while versioning selective call semantics."""
        if self.cpp_consistent_local_for:
            return 18
        if self.cpp_stream_macros:
            return 12
        if self.cpp_local_for_macros:
            return 11
        if self.java_underscore_identifiers:
            return 10  # Explicit Java name semantics have a separate cache identity.
        if self.rust_try_macro:
            return 9  # Explicit compatibility never reuses historical identities.
        if self.python_dialect == "python3-then-python2":
            # This versions selection across a corpus. Each selected source
            # still reports its concrete normalization version separately.
            return 8
        if self.python_whitespace == "canonical":
            return 7
        if self.preserves_layout_literals:
            return 6
        if self.python_dialect is not None:
            return 5
        if self.python_soft_keywords == "syntax" and self.identifiers != "none":
            return 4
        return 2 if self.preserve_calls == "none" else 3

    @property
    def needs_tokens(self) -> bool:
        """Whether this representation requires a language-aware lexical adapter."""
        return (
            self.strip_comments
            or self.identifiers != "none"
            or self.literals
            or self.preserves_layout_literals
            or self.python_whitespace == "canonical"
            or self.rust_try_macro
            or self.java_underscore_identifiers
        )

    def validate_language(self, language: str) -> None:
        """Reject unsupported lexical rewriting before consuming source files."""
        if type(self.cpp_local_for_macros) is not bool or (
            self.cpp_local_for_macros and language != "cpp"
        ):
            raise ConfigError("Local for-macro recovery requires C++ and a Boolean setting")
        if type(self.cpp_stream_macros) is not bool or (
            self.cpp_stream_macros and language != "cpp"
        ):
            raise ConfigError("Stream macro recovery requires C++ and a Boolean setting")
        if self.cpp_macro_recovery and (
            self.layout
            or not self.strip_comments
            or (
                self.identifiers != "none"
                and (not self.cpp_consistent_local_for or self.cpp_stream_macros)
            )
            or self.literals
            or self.preserve_calls != "none"
            or self.python_dialect is not None
        ):
            profile = "Stream macro" if self.cpp_stream_macros else "Local for-macro"
            raise ConfigError(f"{profile} recovery requires original tokens and --strip-comments")
        if type(self.java_underscore_identifiers) is not bool:
            raise ConfigError("Java underscore compatibility must be Boolean")
        if self.java_underscore_identifiers and language != "java":
            raise ConfigError("Java underscore compatibility supports Java only")
        if self.java_underscore_identifiers and (
            self.rust_try_macro
            or self.python_dialect is not None
            or self.python_whitespace != "source"
        ):
            raise ConfigError(
                "Java underscore compatibility cannot combine with Rust/Python source policies"
            )
        if type(self.rust_try_macro) is not bool:
            raise ConfigError("Rust try!-macro compatibility must be Boolean")
        if self.rust_try_macro and language != "rust":
            raise ConfigError("Rust try!-macro compatibility supports Rust only")
        if self.rust_try_macro and (
            self.python_dialect is not None or self.python_whitespace != "source"
        ):
            raise ConfigError(
                "Rust try!-macro compatibility cannot combine with Python source policies"
            )
        if self.python_whitespace not in ("source", "canonical"):
            raise ConfigError("Python whitespace must be source or canonical")
        if self.python_whitespace == "canonical":
            if language != "python":
                raise ConfigError("Canonical Python whitespace supports Python only")
            if not self.layout:
                raise ConfigError("Canonical Python whitespace requires --layout")
            if not self.literals and self.layout_literals != "preserve":
                raise ConfigError("Canonical Python whitespace requires literal preservation")
        if self.layout_literals not in ("normalize", "preserve"):
            raise ConfigError("Layout literals must be normalize or preserve")
        if self.preserves_layout_literals and language != "python":
            raise ConfigError(
                "Literal-preserving layout currently supports Python only; "
                "use --layout-literals normalize for other languages"
            )
        if self.python_dialect not in (None, "python2", "python3", "python3-then-python2"):
            raise ConfigError("Python dialect must be python2, python3, or python3-then-python2")
        if self.python_dialect == "python3-then-python2" and language != "python":
            raise ConfigError("Python fallback supports Python only")
        if self.preserve_calls not in ("none", "capitalized", "all"):
            raise ConfigError("Call preservation must be none, capitalized, or all")
        if self.python_soft_keywords not in ("legacy", "syntax"):
            raise ConfigError("Python soft keywords must be legacy or syntax")
        if self.needs_tokens and language not in METHOD_LANGUAGES:
            raise ConfigError(
                f"No lexical normalization adapter for {language}. "
                "Raw and literal-normalizing layout modes support every file language."
            )

    @property
    def fingerprint(self) -> str:
        """Identify effective normalization semantics for persistent representations.

        Include interpreter-dependent Python keyword/token behavior as well as explicit
        options. This identity is about transformation rules, not original source hashes;
        the provider additionally hashes each transformed input text.
        """
        identity = {"version": self.version, **asdict(self)}
        if not self.cpp_local_for_macros:
            identity.pop("cpp_local_for_macros")
        if not self.cpp_stream_macros:
            identity.pop("cpp_stream_macros")
        if not self.java_underscore_identifiers:
            identity.pop("java_underscore_identifiers")
        else:
            identity["java_underscore_adapter"] = "1"
        if not self.rust_try_macro:
            identity.pop("rust_try_macro")  # Preserve every inactive fingerprint.
        else:
            identity["rust_try_adapter"] = "1"
        if self.python_whitespace == "source":
            identity.pop("python_whitespace")
        if not self.preserves_layout_literals:
            identity.pop("layout_literals")
        if self.python_dialect is None:
            identity.pop("python_dialect")
        else:
            from semclore.python_dialects import dialect_metadata

            identity["python_adapter"] = dialect_metadata(self.python_dialect)
        if self.python_dialect == "python3-then-python2":
            # A concrete normalizer revision must invalidate policy caches too,
            # even if the selection rule and all requested flags stay the same.
            identity["selected_profiles"] = {
                dialect: replace(self, python_dialect=dialect).fingerprint
                for dialect in ("python3", "python2")
            }
        if (
            self.python_soft_keywords == "legacy"
            or self.identifiers == "none"
            or self.python_dialect == "python2"
        ):
            identity.pop("python_soft_keywords")
        if self.preserve_calls == "none":
            identity.pop("preserve_calls")
        if self.needs_tokens and self.python_dialect != "python2":
            identity["tokenizer"] = {
                "python": list(sys.version_info[:2]),
                "keywords": keyword.kwlist,
                "soft_keywords": keyword.softkwlist,
                "utf8_signature": 1,
            }
        payload = json.dumps(identity, sort_keys=True).encode()
        return hashlib.sha256(payload).hexdigest()


PROFILES = {
    "raw": Normalization(),
    "layout": Normalization(layout=True),
    "comments": Normalization(layout=True, strip_comments=True),
    "blind": Normalization(layout=True, strip_comments=True, identifiers="blind", literals=True),
    "consistent": Normalization(
        layout=True, strip_comments=True, identifiers="consistent", literals=True
    ),
}


def _keep_call(name: str, options: Normalization) -> bool:
    """Decide whether a recognized call name survives identifier normalization.

    The capitalized policy uses only ASCII A-Z initial characters. The caller must
    already have established a call-site role; spelling alone does not identify calls.
    """
    return options.preserve_calls == "all" or (
        options.preserve_calls == "capitalized" and bool(name) and "A" <= name[0] <= "Z"
    )


def _python_ast(
    projection: str, parser_prefix: str, failure: str
) -> tuple[ast.AST, Callable[[int, int], tuple[int, int]]]:
    """Parse Python text and map parser positions back to its unmodified projection."""
    line_shift = 0
    try:
        if parser_prefix:
            tree = ast.parse("if True:\n" + parser_prefix + projection)
            line_shift = 1
        else:
            try:
                tree = ast.parse(projection)
            except IndentationError:
                tree = ast.parse("if True:\n" + projection)
                line_shift = 1
    except SyntaxError as error:
        raise ValueError(f"{failure}: {error}") from error
    lines = projection.split("\n")

    def position(line: int, column: int) -> tuple[int, int]:
        line -= line_shift
        if parser_prefix and line == 1:
            column -= len(parser_prefix.encode("utf-8"))
        column = len(lines[line - 1].encode("utf-8")[:column].decode("utf-8"))
        return line, column

    return tree, position


def _python_calls(
    projection: str, tokens: list[tokenize.TokenInfo], parser_prefix: str = ""
) -> set[tuple[int, int]]:
    """Return tokenizer coordinates for simple/attribute Python callee names.

    A synthetic suite permits extracted indented method bodies without changing
    multiline strings. AST columns count UTF-8 bytes; tokenizer columns count
    characters. Map both back to the original LF projection.
    """
    tree, position = _python_ast(projection, parser_prefix, "Cannot identify Python call sites")
    token_ends = {t.end: t.start for t in tokens if t.type == tokenize.NAME}
    positions = set()
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call) or not isinstance(node.func, (ast.Name, ast.Attribute)):
            continue
        function = node.func
        line, end = function.end_lineno, function.end_col_offset
        if line is None or end is None:
            raise ValueError("Python call has no source position")
        end_position = position(line, end)
        start = token_ends.get(end_position)
        if start is not None:
            # Use actual token boundaries, not AST names (which normalize Unicode).
            positions.add(start)
    return positions


def _python_soft_keywords(
    projection: str, tokens: list[tokenize.TokenInfo], parser_prefix: str = ""
) -> set[tuple[int, int]]:
    """Locate grammatical soft keywords, leaving ordinary names eligible for renaming.

    AST locations identify match/type statements and wildcard patterns. Case nodes
    lack their own locations, so locate the case token preceding each pattern.
    As with call preservation, a synthetic suite supports extracted indented bodies.
    """
    tree, map_position = _python_ast(
        projection, parser_prefix, "Cannot identify Python soft keywords"
    )

    def position(node):
        return map_position(node.lineno, node.col_offset)

    from bisect import bisect_left, bisect_right

    names = [token for token in tokens if token.type == tokenize.NAME]
    name_starts = [token.start for token in names]
    case_starts = [token.start for token in names if token.string == "case"]
    positions = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Match) or type(node).__name__ == "TypeAlias":
            positions.add(position(node))
        elif isinstance(node, ast.match_case):
            index = bisect_left(case_starts, position(node.pattern))
            if index == 0:
                raise ValueError("Python case has no keyword position")
            positions.add(case_starts[index - 1])
        elif isinstance(node, ast.MatchAs) and node.pattern is None and node.name is None:
            positions.add(position(node))
        elif isinstance(node, ast.MatchStar) and node.name is None:
            # MatchStar starts at '*'; retain only the wildcard identifier.
            index = bisect_right(name_starts, position(node))
            positions.add(name_starts[index])
    return positions


def lexical_edits(
    source: str, spans: tuple[LexicalSpan, ...], options: Normalization
) -> list[tuple[int, int, bytes]]:
    """Plan replacements in original UTF-8 coordinates without applying them.

    lexical spans must describe the same encoded source. Process names in source order
    so consistent numbering is repeatable; preserved callees do not consume numbers.
    Protect literal interiors and return edits usable by both source and syntax modes.
    """
    data = source.encode("utf-8")
    names: dict[str, str] = {}
    edits = []
    previous_end = 0
    for span in sorted(spans, key=lambda item: (item.start, item.end)):
        if not previous_end <= span.start < span.end <= len(data):
            raise ValueError("Invalid or overlapping lexical spans")
        previous_end = span.end
        original = data[span.start : span.end].decode("utf-8")
        replacement = None
        if span.kind == "comment" and options.strip_comments:
            replacement = re.sub(r"[^\r\n]+", " ", original)
        elif span.kind in {"STR", "NUM", "BOOL", "NONE"} and options.literals:
            replacement = span.kind
        elif span.kind in {"identifier", "call_identifier"}:
            if span.kind == "call_identifier" and _keep_call(original, options):
                continue
            if options.identifiers == "blind":
                replacement = "ID"
            elif options.identifiers == "consistent":
                replacement = names.setdefault(original, f"ID{len(names) + 1}")
        if replacement is not None:
            edits.append((span.start, span.end, replacement.encode("utf-8")))
    return edits


class _LayoutLiterals:
    """Hide original literal atoms during layout, then restore their exact contents."""

    def __init__(self, source: str, *, all_strings: bool = False):
        self.prefix = "__SEMCLORE_LITERAL_" + hashlib.sha256(source.encode()).hexdigest() + "_"
        while self.prefix in source:
            self.prefix += "_"
        self.values: list[str] = []
        self.all_strings = all_strings

    def protect(self, literal: str, *, string: bool = False) -> str:
        # Only atoms crossing physical lines can be changed internally by
        # dedenting, trimming line ends or dropping blank lines. Avoid expanding
        # large single-line literal lists into unnecessary temporary markers.
        # Canonical token spacing also shields single-line strings so complete
        # interpolated strings and literal interiors stay opaque in every dialect.
        if not (self.all_strings and string) and "\r" not in literal and "\n" not in literal:
            return literal
        marker = f"{self.prefix}{len(self.values)}__"
        self.values.append(literal)
        # Keep a string token a string token: bare names would merge with
        # adjacent keywords in valid spellings such as return"x" or "x"if cond.
        return f"'{marker}'" if self.all_strings else marker

    def abstract(self, atom: str) -> str:
        """Shield an abstraction placeholder without merging adjacent tokens."""
        return self.protect(atom, string=True) if self.all_strings else atom

    def restore(self, text: str) -> str:
        if not self.values:
            return text
        # A replacement callback does not reinterpret backslashes or recursively
        # replace marker-looking text inside a restored literal.
        pattern = re.escape(self.prefix) + r"(\d+)__"
        if self.all_strings:
            pattern = "'" + pattern + "'"
        return re.sub(
            pattern,
            lambda match: self.values[int(match[1])],
            text,
        )


def lexical_text(
    source: str,
    spans: tuple[LexicalSpan, ...],
    options: Normalization,
    *,
    protected: _LayoutLiterals | None = None,
) -> str:
    """Apply language-aware lexical edits without shifting later source positions.

    Original byte offsets remain valid even when replacement lengths differ. The
    protected-layout path joins source slices once, including opaque literal markers;
    the legacy path keeps its original reverse-order edits. Decode only afterwards;
    character indices cannot replace UTF-8 offsets in non-ASCII source.
    """
    data = source.encode("utf-8")
    edits = lexical_edits(source, spans, options)
    if protected is not None:
        if options.literals and protected.all_strings:
            literal_positions = {
                (s.start, s.end) for s in spans if s.kind in {"STR", "NUM", "BOOL", "NONE"}
            }
            edits = [
                (start, end, protected.abstract(encoded.decode()).encode())
                if (start, end) in literal_positions
                else (start, end, encoded)
                for start, end, encoded in edits
            ]
        elif not options.literals:
            edits.extend(
                (
                    s.start,
                    s.end,
                    protected.protect(
                        data[s.start : s.end].decode(), string=s.kind == "STR"
                    ).encode(),
                )
                for s in spans
                if s.kind in {"STR", "NUM", "BOOL", "NONE"}
            )
        chunks: list[bytes] = []
        previous = 0
        for start, end, encoded in sorted(edits):
            chunks.extend((data[previous:start], encoded))
            previous = end
        chunks.append(data[previous:])
        return b"".join(chunks).decode("utf-8")
    for start, end, encoded in reversed(edits):
        data = data[:start] + encoded + data[end:]
    return data.decode("utf-8")


def normalize(
    source: str,
    language: str,
    options: Normalization,
    *,
    lexical_spans: tuple[LexicalSpan, ...] | None = None,
    parser_prefix: str = "",
) -> str:
    """Return comparison text for a decoded unit under explicit options.

    Use supplied original-source lexical spans when available, otherwise obtain the
    language's lexical representation. Python tokenizer positions use characters,
    whereas Tree-sitter positions use UTF-8 bytes; keep their conversions separate.
    Apply layout last so lexical coordinates are never taken from already edited text.
    The caller retains the original source; this function does not write files.
    """
    options.validate_language(language)
    if options.python_dialect == "python3-then-python2":
        raise ConfigError("Resolve whole-source Python fallback before normalization")
    if language == "python" and options.needs_tokens and options.python_dialect != "python2":
        # Consume one file signature in the comparison view, before constructing
        # tokenizer/literal offsets. Original source, hashes and extraction spans
        # remain with the caller. Raw comparisons and literal contents stay exact.
        source = source.removeprefix("\ufeff")
    protected = (
        _LayoutLiterals(source, all_strings=options.python_whitespace == "canonical")
        if options.preserves_layout_literals or options.python_whitespace == "canonical"
        else None
    )
    text = source
    if options.needs_tokens and language != "python":
        if lexical_spans is None:
            raise ConfigError("Lexical normalization requires full-source parser spans")
        text = lexical_text(source, lexical_spans, options, protected=protected)
    if language == "python" and options.python_dialect == "python2":
        if lexical_spans is None:
            from semclore.python_dialects import python2_spans

            lexical_spans = python2_spans(source, parser_prefix, allow_indented=True)
        if options.needs_tokens:
            text = lexical_text(source, lexical_spans, options, protected=protected)
    elif options.needs_tokens and language == "python":
        # Tokenize an LF projection. Map token character columns back to original lines,
        # preserving CRLF/CR outside edited token spans.
        starts = [0, *(match.end() for match in re.finditer(r"\r\n|\r|\n", source))]
        projection = source.replace("\r\n", "\n").replace("\r", "\n")
        try:
            tokens = list(tokenize.generate_tokens(io.StringIO(projection).readline))
        except (tokenize.TokenError, SyntaxError) as error:
            raise ValueError(f"Cannot tokenize Python source: {error}") from error
        replacements = []
        call_positions = (
            _python_calls(projection, tokens, parser_prefix)
            if options.preserve_calls != "none" and options.identifiers != "none"
            else set()
        )
        names: dict[str, str] = {}
        soft_positions = (
            _python_soft_keywords(projection, tokens, parser_prefix)
            if options.python_soft_keywords == "syntax"
            and options.identifiers != "none"
            and any(
                token.type == tokenize.NAME and keyword.issoftkeyword(token.string)
                for token in tokens
            )
            else set()
        )
        string_starts = {getattr(tokenize, name, -1) for name in ("FSTRING_START", "TSTRING_START")}
        string_ends = {getattr(tokenize, name, -1) for name in ("FSTRING_END", "TSTRING_END")}
        string_depth = 0
        string_start = None

        def position(point):
            """Map a tokenizer character position back into the original source string."""
            line, column = point
            return starts[line - 1] + column

        for token in tokens:
            if token.type in string_starts:
                if string_depth == 0:
                    string_start = token.start
                string_depth += 1
                continue
            if token.type in string_ends:
                string_depth -= 1
                if string_depth == 0 and options.literals:
                    value = protected.abstract("STR") if protected is not None else "STR"
                    replacements.append((position(string_start), position(token.end), value))
                elif string_depth == 0 and protected is not None:
                    start, end = position(string_start), position(token.end)
                    replacements.append(
                        (start, end, protected.protect(source[start:end], string=True))
                    )
                continue
            if string_depth:
                continue  # Preserve a complete interpolated string, including its expressions.
            replacement = None
            if token.type == tokenize.ERRORTOKEN and not token.string.isspace():
                raise ValueError(f"Invalid Python token {token.string!r} at line {token.start[0]}")
            if token.type == tokenize.COMMENT and options.strip_comments:
                replacement = ""
            elif options.literals and token.type in (tokenize.STRING, tokenize.NUMBER):
                replacement = "STR" if token.type == tokenize.STRING else "NUM"
                if protected is not None:
                    replacement = protected.abstract(replacement)
            elif protected is not None and token.type in (tokenize.STRING, tokenize.NUMBER):
                start, end = position(token.start), position(token.end)
                replacement = protected.protect(
                    source[start:end], string=token.type == tokenize.STRING
                )
            elif (
                options.literals
                and token.type == tokenize.NAME
                and token.string in {"True", "False", "None"}
            ):
                replacement = "NONE" if token.string == "None" else "BOOL"
                if protected is not None:
                    replacement = protected.abstract(replacement)
            elif (
                token.type == tokenize.NAME
                and not keyword.iskeyword(token.string)
                and not (
                    keyword.issoftkeyword(token.string)
                    if options.python_soft_keywords == "legacy"
                    else token.start in soft_positions
                )
            ):
                if token.start in call_positions and _keep_call(token.string, options):
                    continue
                if options.identifiers == "blind":
                    replacement = "ID"
                elif options.identifiers == "consistent":
                    replacement = names.setdefault(token.string, f"ID{len(names) + 1}")
            if replacement is not None:
                replacements.append((position(token.start), position(token.end), replacement))
        if protected is None:
            for start, end, replacement in reversed(replacements):
                text = text[:start] + replacement + text[end:]
        else:
            pieces: list[str] = []
            previous = 0
            for start, end, replacement in replacements:
                pieces.extend((source[previous:start], replacement))
                previous = end
            pieces.append(source[previous:])
            text = "".join(pieces)
    if options.python_whitespace == "canonical":
        from semclore.python_whitespace import canonical_layout

        text = canonical_layout(text, options.python_dialect)
    elif options.layout:
        text = text.replace("\r\n", "\n").replace("\r", "\n")
        lines = [line.rstrip(" \t") for line in text.split("\n")]
        text = textwrap.dedent("\n".join(line for line in lines if line.strip()))
    if protected is not None:
        text = protected.restore(text)
    return text
