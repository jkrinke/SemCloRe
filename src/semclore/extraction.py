"""Tree-sitter adapters that expose stable UTF-8 spans instead of parser nodes.

A parser analyzes an entire decoded source file. Separate traversals collect
syntax diagnostics, nonoverlapping lexical spans and named callable regions.
Language-specific tables and boundary rules select concrete implementations;
declarations without bodies and anonymous callbacks are excluded. Diagnostics
conservatively exclude intersecting methods; recovery is grammar-dependent.
No preprocessing, project build, symbol binding or source repair is attempted.
"""

from __future__ import annotations

import importlib
import re
from bisect import bisect_left, bisect_right
from dataclasses import dataclass
from importlib import metadata

from semclore.c_crlf_splices import parse_c_crlf_splices, prepare_c_crlf_splices
from semclore.cpp_conditional_label import (
    parse_cpp_conditional_label,
    prepare_cpp_conditional_label,
)
from semclore.cpp_friend import parse_cpp_friend, prepare_cpp_friend, sized_friend_keyword
from semclore.cpp_local_macros import (
    MacroPlan,
    MacroRecovery,
    prepare_local_for,
    prepare_local_for_batch,
    recover_local_fors,
)
from semclore.cpp_pointer_array import parse_cpp_pointer_array, prepare_cpp_pointer_array
from semclore.cpp_spliced_name import parse_cpp_spliced_name, prepare_cpp_spliced_name
from semclore.cpp_stream_macros import prepare_stream_macro, recover_stream_macro
from semclore.cpp_unbraced_if import parse_cpp_unbraced_if, prepare_cpp_unbraced_if
from semclore.csharp_conditional import parse_csharp_conditional, prepare_csharp_conditional
from semclore.csharp_pragma import needs_pragma_newline, parse_final_pragma
from semclore.empty_macro import parse_empty_macros, prepare_empty_macros
from semclore.include_whitespace import include_whitespace_view
from semclore.java_underscore import parse_java_underscore, prepare_java_underscore
from semclore.models import ConfigError
from semclore.rust_try import parse_rust_try, prepare_rust_try
from semclore.rust_whitespace import parse_rust_whitespace, prepare_rust_whitespace
from semclore.source_lines import LFLineIndex


def _terminal_call_name(node):
    """Find a simple or qualified callee's final name, excluding receiver/type arguments."""
    if node is None:
        return None
    if node.type in {"identifier", "field_identifier", "property_identifier"}:
        return node
    for field in ("field", "property", "attribute", "name"):
        child = node.child_by_field_name(field)
        if child is not None:
            return _terminal_call_name(child)
    if node.type in {"generic_name", "template_function"} and node.named_children:
        return _terminal_call_name(node.named_children[0])
    if node.type == "parenthesized_expression" and len(node.named_children) == 1:
        return _terminal_call_name(node.named_children[0])
    return None


# Grammar factories are imported only when a selected language needs a parser.
GRAMMARS = {
    "python": ("tree_sitter_python", "tree-sitter-python", "language"),
    "java": ("tree_sitter_java", "tree-sitter-java", "language"),
    "c": ("tree_sitter_c", "tree-sitter-c", "language"),
    "cpp": ("tree_sitter_cpp", "tree-sitter-cpp", "language"),
    "javascript": ("tree_sitter_javascript", "tree-sitter-javascript", "language"),
    "typescript": ("tree_sitter_typescript", "tree-sitter-typescript", "language_typescript"),
    "c_sharp": ("tree_sitter_c_sharp", "tree-sitter-c-sharp", "language"),
    "go": ("tree_sitter_go", "tree-sitter-go", "language"),
    "rust": ("tree_sitter_rust", "tree-sitter-rust", "language"),
}
METHOD_LANGUAGES = frozenset(GRAMMARS)
# Capture concrete callable definitions, not declarations or arbitrary code blocks.
KINDS = {
    "python": {"function_definition"},
    "java": {"method_declaration", "constructor_declaration", "compact_constructor_declaration"},
    "cpp": {"function_definition"},
    "c": {"function_definition"},
    "javascript": {
        "function_declaration",
        "generator_function_declaration",
        "function_expression",
        "generator_function",
        "method_definition",
    },
    "typescript": {
        "function_declaration",
        "generator_function_declaration",
        "function_expression",
        "generator_function",
        "method_definition",
    },
    "c_sharp": {
        "method_declaration",
        "constructor_declaration",
        "destructor_declaration",
        "operator_declaration",
        "conversion_operator_declaration",
        "local_function_statement",
        "accessor_declaration",
    },
    "go": {"function_declaration", "method_declaration"},
    "rust": {"function_item"},
}
SCOPES = {
    "class_definition",
    "class_declaration",
    "interface_declaration",
    "enum_declaration",
    "record_declaration",
    "class_specifier",
    "struct_specifier",
    "namespace_definition",
    "namespace_declaration",
    "struct_declaration",
    "impl_item",
    "trait_item",
    "mod_item",
    "property_declaration",
}
CLASS_SCOPES = SCOPES - {
    "namespace_definition",
    "namespace_declaration",
    "mod_item",
    "property_declaration",
}
BINDINGS = {"variable_declarator", "field_definition", "public_field_definition"}
CALLABLE_VALUES = {"arrow_function", "function_expression", "generator_function"}
ANONYMOUS_CONTAINERS = {"arrow_function", "lambda_expression", "func_literal", "closure_expression"}


@dataclass(frozen=True)
class LexicalSpan:
    """One nonoverlapping classified token range in original UTF-8 bytes.

    start is inclusive and end exclusive. kind distinguishes comment, identifier,
    call_identifier and typed literal atoms. Literal/comment nodes are opaque: their
    children must not also appear as independently rewritable spans.
    """

    start: int
    end: int
    kind: str


@dataclass(frozen=True)
class MethodRegion:
    """Original named callable and body boundaries detached from parser lifetime.

    Full and body intervals are half-open UTF-8 byte offsets into the same source.
    Display lines are one-based inclusive. nested and constructor drive engine policy;
    qualified_name is syntactic context, not a compiler-resolved symbol identity.
    """

    name: str
    qualified_name: str
    kind: str
    start: int
    end: int
    body_start: int
    body_end: int
    start_line: int
    end_line: int
    nested: bool
    constructor: bool


@dataclass(frozen=True)
class Analysis:
    """Complete extraction data for one decoded source snapshot.

    methods and lexical are immutable tuples. diagnostics describe actual syntax
    uncertainty even when unaffected methods remain usable. No parser nodes escape
    this result, allowing downstream comparison to remain parser-independent.
    """

    methods: tuple[MethodRegion, ...]
    lexical: tuple[LexicalSpan, ...]
    diagnostics: tuple[dict, ...]


@dataclass(frozen=True)
class _MacroAnalysis(Analysis):
    macro_recoveries: tuple[MacroRecovery, ...]

    @property
    def macro_recovery(self) -> MacroRecovery | None:
        """Keep the single-method accessor for callers of earlier policies."""
        return self.macro_recoveries[0] if len(self.macro_recoveries) == 1 else None


class TreeSitterExtractor:
    """Reuse one installed language grammar across sequential source snapshots.

    The instance owns a mutable parser; do not share it concurrently without external
    synchronization. TypeScript's TSX variant has a distinct parser identity. Grammar
    versions are recorded to make extraction differences diagnosable across installs.
    """

    def __init__(
        self,
        language: str,
        variant: str | None = None,
        *,
        python_dialect: str | None = None,
        rust_try_macro: bool = False,
        java_underscore_identifiers: bool = False,
        cpp_local_for_macros: bool = False,
        cpp_consistent_local_for: bool = False,
        cpp_stream_macros: bool = False,
    ):
        """Load one installed, versioned grammar; never download or compile a parser."""
        if type(rust_try_macro) is not bool or (rust_try_macro and language != "rust"):
            raise ConfigError("Rust try!-macro compatibility requires Rust and a Boolean setting")
        if type(java_underscore_identifiers) is not bool or (
            java_underscore_identifiers and language != "java"
        ):
            raise ConfigError("Java underscore compatibility requires Java and a Boolean setting")
        if type(cpp_local_for_macros) is not bool or (cpp_local_for_macros and language != "cpp"):
            raise ConfigError("Local for-macro recovery requires C++ and a Boolean setting")
        if type(cpp_stream_macros) is not bool or (cpp_stream_macros and language != "cpp"):
            raise ConfigError("Stream macro recovery requires C++ and a Boolean setting")
        if type(cpp_consistent_local_for) is not bool or (
            cpp_consistent_local_for and (not cpp_local_for_macros or cpp_stream_macros)
        ):
            raise ConfigError("Consistent macro renaming requires local for-macro recovery alone")
        self.cpp_consistent_local_for = cpp_consistent_local_for
        self.cpp_local_for_macros = cpp_local_for_macros
        self.cpp_stream_macros = cpp_stream_macros
        self.java_underscore_identifiers = java_underscore_identifiers
        self.rust_try_macro = rust_try_macro
        if language not in METHOD_LANGUAGES:
            raise ConfigError(f"No method/lexical adapter for {language}")
        try:
            from tree_sitter import Language, Parser

            module, distribution, function = GRAMMARS[language]
            grammar = importlib.import_module(module)
            if language == "typescript" and variant == "tsx":
                function = "language_tsx"
            self.parser = Parser(Language(getattr(grammar, function)()))
            self.metadata: dict = {
                "backend": "tree-sitter",
                "adapter_version": {
                    "cpp": "24",
                    "c": "7",
                    "python": "3",
                    "rust": "3",
                    "c_sharp": "4",
                }.get(language, "2"),
                "language": language,
                "runtime_version": metadata.version("tree-sitter"),
                "grammar_version": metadata.version(distribution),
                "variant": variant,
                "exact_method_spans": True,
                "body_spans": True,
                "lexical_spans": True,
                "error_policy": "exclude error-overlapping methods; recovery depends on grammar",
            }
        except (
            ImportError,
            OSError,
            ValueError,
            TypeError,
            metadata.PackageNotFoundError,
        ) as error:
            raise ConfigError(
                f"Cannot load Tree-sitter for {language}: {error}. Install semclore[parsing]."
            ) from error
        self.language = language
        if cpp_local_for_macros:
            # Identify the enabled extractor policy in the report. Individual
            # recoveries carry their own provenance and representation.
            self.metadata["cpp_local_for_macros"] = {
                "version": "8",
                "policy": "local-for-v8",
            }
        if cpp_consistent_local_for:
            self.metadata["cpp_local_for_macros"] = {
                "version": "6",
                "policy": "consistent-local-for-v6",
            }
        if cpp_stream_macros:
            self.metadata["cpp_stream_macros"] = {"version": "1", "policy": "stream-statement-v1"}
        if java_underscore_identifiers:
            self.metadata["java_underscore_identifiers"] = {"version": "1", "enabled": True}
        if rust_try_macro:
            self.metadata["rust_try_macro"] = {"version": "1", "enabled": True}
        self.python_dialect = python_dialect if language == "python" else None
        if self.python_dialect is not None:
            from semclore.python_dialects import FALLBACK, dialect_metadata

            if self.python_dialect == FALLBACK:
                raise ConfigError(
                    "Resolve whole-source Python fallback before constructing an extractor"
                )
            self.metadata["python_adapter"] = dialect_metadata(self.python_dialect)

    def parse(self, data: bytes, *, lexical_spans=None):
        """Parse a byte-aligned view, retaining original bytes for all source slices.

        Data is decoded source re-encoded as UTF-8; file decoding happens before
        this boundary. Configured input encodings never change parser coordinates.
        Python represents bare CR terminators as LF at the same byte positions,
        keeping CRLF intact. Indentation and statements then follow universal
        newlines without changing original source ranges or literal contents.
        C/C++ grammar recovery mishandles CR followed by CRLF in directives.
        Represent the first terminator with LF; both terminators and every byte
        offset remain present. Tree-sitter row coordinates belong to this view:
        report lines must always be counted from LF bytes in the original source.
        Literal/comment text is read from the original snapshot, never this view.
        """
        if self.python_dialect == "python2":
            from semclore.python_dialects import python2_indent_bytes, python2_spans

            spans = lexical_spans
            if spans is None:
                spans = python2_spans(data.decode("utf-8"))
            spans = tuple(spans)
            view = bytearray(data)
            for span in spans:
                if span.kind == "exec_keyword" and data[span.start : span.end] == b"exec":
                    # The pinned grammar restricts exec operands to names/strings.
                    # A CST-identified keyword becomes a byte-aligned unary view;
                    # lexical roles and classification retain the original token.
                    view[span.start : span.end] = b"not "
                elif span.kind in {"identifier", "call_identifier"} and data[
                    span.start : span.end
                ] in {
                    b"async",
                    b"await",
                    b"nonlocal",
                    b"True",
                    b"False",
                }:
                    # Python 3 reserves names that were legal Python 2 identifiers.
                    # Only the syntax view changes; byte offsets and source remain exact.
                    view[span.start] = ord("_")
            data = python2_indent_bytes(bytes(view), spans)
        if self.language == "python":
            # Tree-sitter otherwise treats bare CR as whitespace, losing statement
            # boundaries. Keep CRLF pairs intact, including escaped newlines.
            data = re.sub(rb"\r(?!\n)", b"\n", data)
        if self.language in {"c", "cpp"}:
            data = data.replace(b"\r\r\n", b"\n\r\n")
        tree = self._parse_view(data)
        if self.language in {"c", "cpp"}:
            repair = prepare_empty_macros(data, tree.root_node)
            if repair is not None:
                # Discovery detaches offsets only. The retry uses existing include
                # and string-splice validation, without re-entering this hook.
                del tree
                return parse_empty_macros(self._parse_view, data, repair)
        return tree

    def _parse_view(self, data: bytes):
        """Apply existing language adapters to an already aligned byte view."""
        tree = self.parser.parse(data)
        if self.language in {"c", "cpp"}:
            # One shared retry keeps extraction, rendering and classification on
            # the same byte-aligned view. Fixed upstream grammars bypass it.
            include_view = include_whitespace_view(data, tree.root_node)
            if include_view is not None:
                # Large sources must not retain the failed native tree while
                # allocating a replacement. No nodes escape the view builder.
                del tree
                data = include_view
                tree = self.parser.parse(data)
        if self.language in {"c", "cpp"}:
            splice_plans = prepare_c_crlf_splices(data, tree.root_node)
            if splice_plans:
                # Plans contain original byte bounds only, so neither fragment
                # validation nor the retry retains the failed full native tree.
                del tree
                return parse_c_crlf_splices(self.parser, data, splice_plans)
        if self.language == "cpp":
            repair = prepare_cpp_pointer_array(data, tree.root_node, _cpp_lexical_spans)
            if repair is not None:
                # Only detached offsets/signatures survive the failed native tree.
                # This stage requires a clean retry, preserving unrelated failures.
                del tree
                return parse_cpp_pointer_array(self.parser, data, repair, _cpp_lexical_spans)
        if self.language == "cpp":
            repair = prepare_cpp_friend(data, tree.root_node, _cpp_lexical_spans)
            if repair is not None:
                # The plan owns offsets/signatures only; release failed native
                # nodes before allocating the keyword-placeholder retry.
                del tree
                return parse_cpp_friend(self.parser, data, repair, _cpp_lexical_spans)
        if self.language == "cpp":
            repair = prepare_cpp_unbraced_if(data, tree.root_node)
            if repair is not None:
                del tree
                return parse_cpp_unbraced_if(self.parser, data, repair)
        if self.language == "cpp":
            repair = prepare_cpp_spliced_name(data, tree.root_node)
            if repair is not None:
                # The repair contains only original coordinates and structure.
                del tree
                return parse_cpp_spliced_name(self.parser, data, repair)
        if self.language == "cpp":
            repair = prepare_cpp_conditional_label(data, tree.root_node)
            if repair is not None:
                # The detached label/group proof survives the failed tree.
                del tree
                return parse_cpp_conditional_label(self.parser, data, repair)
        if self.language == "java" and self.java_underscore_identifiers:
            positions = prepare_java_underscore(data, tree.root_node, _lexical_spans)
            if positions:
                del tree  # Only original token positions survive native tree release.
                return parse_java_underscore(self.parser, data, positions)
        if self.language == "rust" and self.rust_try_macro:
            positions = prepare_rust_try(data, tree.root_node, _lexical_spans)
            if positions:
                del tree  # Only primitive name offsets survive the retry boundary.
                return parse_rust_try(self.parser, data, positions, _lexical_spans)
        if self.language == "rust":
            edits = prepare_rust_whitespace(data, tree.root_node, _lexical_spans)
            if edits:
                # Detached gap coordinates let us release the failed native tree
                # before retrying; the returned nodes map to original source bytes.
                del tree
                return parse_rust_whitespace(self.parser, data, edits)
        if self.language == "c_sharp":
            if needs_pragma_newline(tree.root_node, data):
                del tree
                tree = parse_final_pragma(self.parser, data)
                if not tree.root_node.has_error:
                    return tree
                # A second diagnostic can still qualify for the constructor adapter.
            plans = prepare_csharp_conditional(data, tree.root_node, _lexical_spans)
            if plans:
                del tree  # Plans retain only offsets; batch trees may now allocate.
                return parse_csharp_conditional(self.parser, data, plans)
        return tree

    def analyze(self, source: str) -> Analysis:
        """Parse once and return diagnostics, lexical spans and named method regions.

        The three traversals remain independent: lexical atoms are opaque while
        method discovery can descend through enclosing constructs. All returned
        coordinates use the same UTF-8 snapshot; no parser nodes escape Analysis.
        """
        data = source.encode("utf-8")
        dialect_spans = None
        dialect_errors: tuple[dict, ...] = ()
        if self.python_dialect is not None:
            from semclore.python_dialects import validate_source

            try:
                dialect_spans = validate_source(source, self.python_dialect)
            except SyntaxError as error:
                starts = [0, *(m.end() for m in re.finditer(r"\r\n|\r|\n", source))]
                line = min(max(error.lineno or 1, 1), len(starts))
                position = starts[line - 1] + max((error.offset or 1) - 1, 0)
                start = len(source[:position].encode("utf-8"))
                dialect_errors = (
                    {
                        "severity": "error",
                        "reason": f"{self.python_dialect}: {error.msg}",
                        "node_type": "python_dialect",
                        "start_byte": start,
                        "end_byte": min(start + 1, len(data)),
                        "start_line": data[:start].count(b"\n") + 1,
                    },
                )
                if self.python_dialect == "python2":
                    from semclore.python_dialects import python2_spans

                    try:
                        dialect_spans = python2_spans(source, recover=True)
                    except SyntaxError:
                        return Analysis((), (), dialect_errors)
        root = (
            self.parse(data, lexical_spans=dialect_spans).root_node
            if self.python_dialect == "python2"
            else self.parse(data).root_node
        )
        diagnostics = dialect_errors + _syntax_diagnostics(root, data, self.language)
        lexical = (
            dialect_spans
            if dialect_spans is not None
            else _lexical_spans(root, language=self.language, data=data)
        )
        methods = _MethodCollector(self.language, data, diagnostics).collect(root)
        if dialect_errors:
            methods, lexical, diagnostics = _recover_python_regions(
                root, data, self.python_dialect, methods, lexical, diagnostics
            )
        if diagnostics and (self.cpp_local_for_macros or self.cpp_stream_macros):
            loops: tuple[MacroPlan, ...] = ()
            if self.cpp_local_for_macros:
                if len(diagnostics) == 1:
                    loop = prepare_local_for(data, root, diagnostics)
                    loops = (loop,) if loop is not None else ()
                else:
                    loops = prepare_local_for_batch(
                        data,
                        root,
                        diagnostics,
                        require_all_diagnostics=self.cpp_consistent_local_for,
                    )
            stream = (
                prepare_stream_macro(data, root, diagnostics) if self.cpp_stream_macros else None
            )
            retry_fused = self.cpp_local_for_macros and len(diagnostics) > 1
            if not retry_fused:
                del root
            if loops:
                result = recover_local_fors(self, data, loops, methods)
                if result is not None:
                    recovered, provenance = result
                    return _MacroAnalysis(recovered, lexical, (), provenance)
            # Keep the single-shape paths first so their results retain
            # precedence over batches that combine distinct recovery proofs.
            if retry_fused:
                # Each renaming retry must prove every original diagnostic.
                # The mixed retry remains an original-spelling policy.
                for parent in (
                    "subscript_expression",
                    "assignment_expression",
                    "binary_expression",
                ):
                    fused = prepare_local_for_batch(
                        data,
                        root,
                        diagnostics,
                        fused_parent=parent,
                        require_all_diagnostics=self.cpp_consistent_local_for,
                    )
                    if fused:
                        result = recover_local_fors(self, data, fused, methods)
                        if result is not None:
                            recovered, provenance = result
                            return _MacroAnalysis(recovered, lexical, (), provenance)
                mixed = (
                    ()
                    if self.cpp_consistent_local_for
                    else prepare_local_for_batch(data, root, diagnostics, mixed=True)
                )
                del root
                if mixed:
                    result = recover_local_fors(self, data, mixed, methods)
                    if result is not None:
                        recovered, provenance = result
                        return _MacroAnalysis(recovered, lexical, (), provenance)
            if stream is not None:
                result = recover_stream_macro(self, data, stream, methods)
                if result is not None:
                    recovered, proof = result
                    return _MacroAnalysis(recovered, lexical, (), (proof,))
        return Analysis(methods, lexical, diagnostics)


def source_extractors(
    key,
    language,
    python_dialect,
    *,
    factory,
    rust_try_macro=False,
    java_underscore_identifiers=False,
    cpp_local_for_macros=False,
    cpp_consistent_local_for=False,
    cpp_stream_macros=False,
):
    """Construct concrete parsers; a fallback policy keeps both profiles separate."""
    from semclore.python_dialects import FALLBACK

    variant = "tsx" if key.endswith(":tsx") else None
    if language == "python" and python_dialect == FALLBACK:
        # Reuse separate concrete parsers across sources. Mutating a shared
        # parser's dialect would mix lexical roles and classification context.
        return {
            key: factory(language, python_dialect="python3"),
            key + ":python2": factory(language, python_dialect="python2"),
        }
    options = {"python_dialect": python_dialect} if language == "python" and python_dialect else {}
    if language == "cpp" and cpp_local_for_macros:
        options["cpp_local_for_macros"] = True
    if language == "cpp" and cpp_consistent_local_for:
        options["cpp_consistent_local_for"] = True
    if language == "cpp" and cpp_stream_macros:
        options["cpp_stream_macros"] = True
    if language == "rust" and rust_try_macro:
        options["rust_try_macro"] = True
    if language == "java" and java_underscore_identifiers:
        options["java_underscore_identifiers"] = True
    return {key: factory(language, variant, **options)}


def _recover_python_regions(root, data, dialect, methods, lexical, diagnostics):
    """Retain methods only inside independently valid top-level statements.

    Validate complete enclosing statements, never repair or dedent method slices.
    A valid leading future-import prelude retains module grammar context. Recovery
    lexical roles outside accepted regions are used only for the byte-aligned
    Tree-sitter view, never to admit units from unvalidated statements.
    """
    from semclore.python_dialects import validate_source

    prelude_end = 0
    for node in root.named_children:
        if node.type == "future_import_statement":
            # Include the entire final line, including any malformed trailing
            # tokens. A truncated recovered import is not a valid prelude.
            newline = re.search(rb"\r\n|\r|\n", data[node.end_byte :])
            prelude_end = node.end_byte + newline.end() if newline else len(data)
        elif node.type == "comment":
            continue
        elif (
            node.type == "expression_statement"
            and len(node.named_children) == 1
            and (node.named_children[0].type in {"string", "concatenated_string"})
        ):
            continue
        else:
            break
    for node in root.named_children:
        pending = [node] if node.type == "ERROR" else []
        uncertain = node.type == "future_import_statement" and node.start_byte >= prelude_end
        while pending and not uncertain:
            child = pending.pop()
            children = child.children
            uncertain = child.type == "future_import_statement" or any(
                left.type == "from" and right.type == "__future__"
                for left, right in zip(children, children[1:], strict=False)
            )
            pending.extend(children)
        if uncertain:
            return (
                (),
                lexical,
                diagnostics
                + (
                    {
                        "severity": "error",
                        "reason": (
                            f"{dialect}: cannot recover uncertain module future-import context"
                        ),
                        "node_type": "python_dialect_context",
                        "start_byte": node.start_byte,
                        "end_byte": node.end_byte,
                        "start_line": data.count(b"\n", 0, node.start_byte) + 1,
                        "location_precision": "enclosing-node",
                    },
                ),
            )
    prelude = data[:prelude_end] + b"\n" if prelude_end else b""
    try:
        validate_source(prelude.decode(), dialect)
    except SyntaxError:
        return (), lexical, diagnostics

    method_starts = sorted(m.start for m in methods)
    accepted = []
    accepted_spans = []
    rejected = []
    for node in root.named_children:
        index = bisect_left(method_starts, node.start_byte)
        if index == len(method_starts) or method_starts[index] >= node.end_byte:
            continue
        # Restore original leading indentation: accepting an indented top-level
        # definition after trimming its first line would invent a valid boundary.
        start = (
            max(data.rfind(b"\n", 0, node.start_byte), data.rfind(b"\r", 0, node.start_byte)) + 1
        )
        try:
            if node.has_error:
                raise SyntaxError("uncertain enclosing syntax")
            spans = validate_source(
                (prelude + data[start : node.end_byte] + b"\n").decode(), dialect
            )
        except SyntaxError as error:
            rejected.append(
                {
                    "severity": "error",
                    "reason": f"{dialect}: cannot recover enclosing statement: {error.msg}",
                    "node_type": "python_dialect_region",
                    "start_byte": node.start_byte,
                    "end_byte": node.end_byte,
                    "start_line": data.count(b"\n", 0, node.start_byte) + 1,
                    "location_precision": "enclosing-node",
                }
            )
            continue
        accepted.append((start, node.end_byte))
        for span in spans or ():
            if span.start >= len(prelude) and span.end <= len(prelude) + node.end_byte - start:
                shift = start - len(prelude)
                accepted_spans.append(LexicalSpan(span.start + shift, span.end + shift, span.kind))

    starts = [start for start, _ in accepted]

    def admitted(start, end):
        index = bisect_right(starts, start) - 1
        return index >= 0 and end <= accepted[index][1]

    if dialect == "python2":
        lexical = tuple(
            sorted(
                [s for s in lexical if not admitted(s.start, s.end)] + accepted_spans,
                key=lambda s: s.start,
            )
        )
    return (
        tuple(m for m in methods if admitted(m.start, m.end)),
        lexical,
        diagnostics + tuple(rejected),
    )


def _cpp_invalid_comma_target(comma):
    """Reject impossible targets exposed by the permissive fold-expression rule.

    Only inspect the assignment that starts the comma expression. A call,
    overloaded operator or user-defined literal can return a reference.
    """
    left = comma.child_by_field_name("left")
    if left is None or left.type != "assignment_expression":
        return None
    target = left.child_by_field_name("left")
    while target is not None and target.type == "parenthesized_expression":
        operands = [child for child in target.named_children if child.type != "comment"]
        if len(operands) != 1:
            return None
        target = operands[0]
    if target is not None and target.type in {
        "number_literal",
        "char_literal",
        "string_literal",
        "raw_string_literal",
        "concatenated_string",
        "true",
        "false",
        "null",
        "this",
    }:
        return target
    return None


def _syntax_diagnostics(root, data: bytes, language: str) -> tuple[dict, ...]:
    """Gather errors and missing syntax before selecting trustworthy method spans."""
    diagnostics = []
    nodes = [root]
    while nodes:
        node = nodes.pop()
        children = node.children
        if node.is_error or node.is_missing:
            diagnostics.append(
                {
                    "severity": "error",
                    "reason": "missing syntax" if node.is_missing else "parse error",
                    "node_type": node.type,
                    "start_byte": node.start_byte,
                    "end_byte": node.end_byte,
                    # Tree-sitter 0.26 Point.row returns a borrowed reference.
                    # Snapshot bytes avoid that getter and match method line spans.
                    "start_line": data.count(b"\n", 0, node.start_byte) + 1,
                }
            )
        elif node.has_error and not any(child.has_error for child in children):
            # Some grammar recovery tokens are hidden from the public child list.
            # The smallest exposed error-bearing node is the only trustworthy span.
            diagnostics.append(
                {
                    "severity": "error",
                    "reason": "parse error (unexposed recovery token)",
                    "node_type": node.type,
                    "start_byte": node.start_byte,
                    "end_byte": node.end_byte,
                    "start_line": data.count(b"\n", 0, node.start_byte) + 1,
                    "location_precision": "enclosing-node",
                }
            )
        elif language == "cpp" and node.type == "comma_expression":
            target = _cpp_invalid_comma_target(node)
            if target is not None:
                diagnostics.append(
                    {
                        "severity": "error",
                        "reason": "invalid assignment target",
                        "node_type": target.type,
                        "start_byte": target.start_byte,
                        "end_byte": target.end_byte,
                        "start_line": data.count(b"\n", 0, target.start_byte) + 1,
                    }
                )
        elif language == "python" and node.type == "function_definition":
            body = node.child_by_field_name("body")
            if body is not None and not any(
                child.type != "comment" for child in body.named_children
            ):
                # The Python grammar can accept an empty block without has_error.
                # A suite needs a statement; comments alone cannot supply one.
                diagnostics.append(
                    {
                        "severity": "error",
                        "reason": "missing Python function body",
                        "node_type": node.type,
                        "start_byte": node.start_byte,
                        "end_byte": node.end_byte,
                        "start_line": data.count(b"\n", 0, node.start_byte) + 1,
                        "location_precision": "enclosing-node",
                    }
                )
        nodes.extend(reversed(children))

    return tuple(diagnostics)


def _cpp_lexical_spans(root) -> tuple[LexicalSpan, ...]:
    """Keep C++ retry signatures on the same lexical policy as final analysis."""
    return _lexical_spans(root, language="cpp")


def _lexical_spans(root, *, language=None, data=None) -> tuple[LexicalSpan, ...]:
    """Classify token atoms and call names without traversing literal interiors."""
    # Treat strings/comments as opaque atoms so their apparent identifiers and
    # punctuation never receive independent edits. Call roles are syntactic.
    lexical = []
    call_names = set()
    nodes = [root]
    while nodes:
        node = nodes.pop()
        kind = node.type
        call_field = {
            "call_expression": "function",
            "call": "function",
            "method_invocation": "name",
            "invocation_expression": "function",
        }.get(kind)
        if call_field:
            name = _terminal_call_name(node.child_by_field_name(call_field))
            if name is not None:
                call_names.add((name.start_byte, name.end_byte))
        classification = None
        if kind in {"comment", "line_comment", "block_comment"}:
            classification = "comment"
        elif kind in {
            "string",
            "string_literal",
            "raw_string_literal",
            "template_string",
            "interpreted_string_literal",
            "verbatim_string_literal",
            "interpolated_string_expression",
            "raw_string_expression",
            "char_literal",
            "character_literal",
            "rune_literal",
            "regex",
        }:
            classification = "STR"
        elif kind in {
            "number_literal",
            "number",
            "integer",
            "integer_literal",
            "real_literal",
            "int_literal",
            "float",
            "float_literal",
            "imaginary_literal",
            "decimal_integer_literal",
            "hex_integer_literal",
            "octal_integer_literal",
            "binary_integer_literal",
            "decimal_floating_point_literal",
            "hex_floating_point_literal",
        }:
            classification = "NUM"
        elif kind in {"true", "false", "boolean_literal"}:
            classification = "BOOL"
        elif kind in {"null", "null_literal", "none", "nil"}:
            classification = "NONE"
        elif kind in {
            "identifier",
            "field_identifier",
            "type_identifier",
            "namespace_identifier",
            "property_identifier",
            "private_property_identifier",
        } and not (language == "cpp" and sized_friend_keyword(node, data=data)):
            classification = (
                "call_identifier"
                if (node.start_byte, node.end_byte) in call_names
                else "identifier"
            )
        if classification is not None:
            lexical.append(LexicalSpan(node.start_byte, node.end_byte, classification))
        else:
            nodes.extend(reversed(node.children))

    return tuple(lexical)


class _MethodCollector:
    """Apply language-specific boundary/name rules over one shared tree traversal.

    This collector is local to analyze(); its source and diagnostic references are
    released after collecting detached MethodRegion values.
    """

    def __init__(self, language: str, data: bytes, diagnostics: tuple[dict, ...]):
        self.language = language
        self.data = data
        self.diagnostics = diagnostics
        # Use original LF positions, not the parser's adapted rows. This index
        # is local to the source traversal and does not retain native nodes.
        self.lines: LFLineIndex | None = None

    def _text(self, node):
        """Decode exactly one original node slice using Tree-sitter byte offsets."""
        return self.data[node.start_byte : node.end_byte].decode("utf-8")

    def _affected(self, start, end):
        """Reject methods overlapping error or zero-width missing-syntax diagnostics."""
        return any(
            (item["start_byte"] < end and item["end_byte"] > start)
            or (item["start_byte"] == item["end_byte"] and start <= item["start_byte"] <= end)
            for item in self.diagnostics
        )

    def collect(self, root) -> tuple[MethodRegion, ...]:
        """Visit every node, deduplicating concrete implementations by full byte span."""
        methods = []
        captured = set()
        nodes = [root]
        while nodes:
            node = nodes.pop()
            nodes.extend(reversed(node.children))
            region = self._region(node)
            if region is None:
                continue
            key = (region.start, region.end)
            if key not in captured:
                captured.add(key)
                methods.append(region)
        return tuple(methods)

    def _boundary(self, node):
        """Select a concrete callable, retaining decorators, templates and attributes."""
        js = self.language in {"javascript", "typescript"}
        bound = node.child_by_field_name("value") if js and node.type in BINDINGS else None
        binding = bound is not None and bound.type in CALLABLE_VALUES
        if node.type not in KINDS[self.language] and not binding:
            return None
        # A named binding and its function expression are one implementation,
        # not two overlapping captures for the same body.
        if js and node.type in CALLABLE_VALUES and node.parent and node.parent.type in BINDINGS:
            return None
        callable_node = bound if binding and bound is not None else node
        body = callable_node.child_by_field_name("body")
        if body is None:
            return None
        full = node
        if (
            binding
            and full.parent
            and full.parent.type in {"lexical_declaration", "variable_declaration"}
        ):
            declarations = [child for child in full.parent.named_children if child.type in BINDINGS]
            if len(declarations) == 1:
                full = full.parent
        while full.parent and full.parent.type in {
            "decorated_definition",
            "template_declaration",
            "export_statement",
        }:
            full = full.parent
        start = full.start_byte
        if self.language == "rust":
            preceding = full.prev_named_sibling
            while preceding and preceding.type == "attribute_item":
                start = preceding.start_byte
                preceding = preceding.prev_named_sibling
        # A valid-looking body inside uncertain surrounding syntax is not a
        # trustworthy method boundary. Keep diagnostics instead of repairing it.
        if full.has_error or self._affected(start, full.end_byte):
            return None
        return body, full, start

    def _names(self, node):
        """Resolve declared names, C/C++ declarators and generated C# operator names."""
        name_node = node.child_by_field_name("name")
        if self.language in {"c", "cpp"}:
            name_node = node.child_by_field_name("declarator")
            while name_node is not None and name_node.child_by_field_name("declarator"):
                name_node = name_node.child_by_field_name("declarator")
        generated_name = None
        if self.language == "c_sharp" and name_node is None:
            operator = node.child_by_field_name("operator")
            target = node.child_by_field_name("type")
            if operator is not None:
                generated_name = "operator " + self._text(operator)
            elif node.type == "conversion_operator_declaration" and target is not None:
                generated_name = "operator " + self._text(target)
            elif node.type == "accessor_declaration":
                generated_name = next(
                    (
                        child.type
                        for child in node.children
                        if child.type in {"get", "set", "init", "add", "remove"}
                    ),
                    None,
                )
        if name_node is None and generated_name is None:
            return None
        # A verified splice joins one logical C++ name. Its physical source
        # span still supplies comparison tokens and all report coordinates.
        logical_name = getattr(name_node, "logical_name", None)
        full_name = generated_name or logical_name or self._text(name_node)
        simple = name_node
        while simple is not None and simple.child_by_field_name("name") is not None:
            simple = simple.child_by_field_name("name")
        name = generated_name or getattr(simple, "logical_name", None) or self._text(simple)
        if self.language == "c_sharp" and node.type == "destructor_declaration":
            name = full_name = "~" + name
        return name_node, full_name, name

    def _ancestry(self, node, full):
        """Collect syntactic scopes and nesting flags, including Go receiver names."""
        js = self.language in {"javascript", "typescript"}
        # Ancestry provides display names and inclusion flags, not resolved
        # language bindings. Do not reuse these names as cross-project IDs.
        scopes = []
        ancestor = full.parent
        nested = False
        direct_class = False
        seen_method = False
        while ancestor:
            if ancestor.type in KINDS[self.language] | ANONYMOUS_CONTAINERS:
                nested = True
                seen_method = True
                parent_name = ancestor.child_by_field_name("name")
                if parent_name is not None:
                    scopes.append(self._text(parent_name))
            elif ancestor.type in SCOPES:
                parent_name = ancestor.child_by_field_name("name")
                if parent_name is None and ancestor.type == "impl_item":
                    parent_name = ancestor.child_by_field_name("type")
                if parent_name is not None:
                    scopes.append(self._text(parent_name))
                if not seen_method and ancestor.type in CLASS_SCOPES:
                    direct_class = True
            elif js and ancestor.type in BINDINGS:
                value = ancestor.child_by_field_name("value")
                parent_name = ancestor.child_by_field_name("name")
                if value is not None and value.type in CALLABLE_VALUES and parent_name:
                    scopes.append(self._text(parent_name))
            ancestor = ancestor.parent
        if self.language == "go" and node.type == "method_declaration":
            receiver = node.child_by_field_name("receiver")
            pending = [receiver] if receiver else []
            while pending:
                receiver_node = pending.pop()
                if receiver_node.type == "type_identifier":
                    scopes.insert(0, self._text(receiver_node))
                    break
                pending.extend(reversed(receiver_node.named_children))
        return scopes, nested, direct_class

    def _is_constructor(self, node, name_node, name, scopes, direct_class):
        """Apply the existing language-specific constructor classification rules."""
        js = self.language in {"javascript", "typescript"}
        constructor = node.type in {
            "constructor_declaration",
            "compact_constructor_declaration",
        }
        if js:
            constructor = node.type == "method_definition" and name == "constructor"
        elif self.language == "python":
            constructor = direct_class and name in {"__init__", "__new__"}
        elif self.language == "cpp" and node.child_by_field_name("type") is None:
            scope_node = name_node.child_by_field_name("scope") if name_node else None
            scope_name = self._text(scope_node).split("::")[-1] if scope_node else None
            constructor = name == scope_name or (
                direct_class and bool(scopes) and name == scopes[0]
            )
        return constructor

    def _region(self, node) -> MethodRegion | None:
        """Assemble one detached region after its boundaries and identity are known."""
        boundary = self._boundary(node)
        if boundary is None:
            return None
        body, full, start = boundary
        names = self._names(node)
        if names is None:
            return None
        name_node, full_name, name = names
        scopes, nested, direct_class = self._ancestry(node, full)
        separator = "::" if self.language in {"cpp", "rust"} else "."
        qualified = separator.join([*reversed(scopes), full_name])
        constructor = self._is_constructor(node, name_node, name, scopes, direct_class)
        body_start, body_end = body.start_byte, body.end_byte
        if self.language == "python":
            statements = [child for child in body.named_children if child.type != "comment"]
            if not statements:
                return None
            body_start, body_end = statements[0].start_byte, statements[-1].end_byte
        if self.lines is None:
            # Sources without extractable methods need no position index.
            self.lines = LFLineIndex(self.data)
        return MethodRegion(
            name=name,
            qualified_name=qualified,
            kind="constructor"
            if constructor
            else "method"
            if node.type in {"method_declaration", "method_definition"} or direct_class
            else "function",
            start=start,
            end=full.end_byte,
            body_start=body_start,
            body_end=body_end,
            start_line=self.lines.line_at(start),
            end_line=self.lines.line_at(full.end_byte - 1),
            nested=nested,
            constructor=constructor,
        )
