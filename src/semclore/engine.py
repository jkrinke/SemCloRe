"""Coordinate deterministic discovery, source snapshots and exhaustive comparison.

The pipeline reads each selected occurrence once, extracts immutable source units,
prepares the primary comparator, and streams eligible pairs through its inclusive
threshold. Accepted pairs activate optional secondary preparation and decision
validation. Reports preserve
original locations separately from comparison text and distinguish incomplete
source scans from failed comparisons. This module owns resource lifetimes and
publication; plugins own representation preparation and numeric scoring.
"""

from __future__ import annotations

import fnmatch
import hashlib
import itertools
import json
import os
import platform
import re
import tempfile
import time
from bisect import bisect_left, bisect_right
from contextlib import closing, contextmanager
from dataclasses import asdict, dataclass, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit, urlunsplit

from semclore import __version__
from semclore.bundle import BundleWriter, RecordSpool
from semclore.calibration import validate_model_identity
from semclore.candidates import CandidateContext, PairPolicy, load_candidates
from semclore.classification import LABELS, CloneClassifier
from semclore.config import EXTENSIONS, DetectionConfig
from semclore.embeddings import EmbeddingSession
from semclore.extraction import (
    METHOD_LANGUAGES,
    LexicalSpan,
    TreeSitterExtractor,
    source_extractors,
)
from semclore.html_report import render_html
from semclore.indexing import build_index
from semclore.measures import accepts, load_measure, score, validate_threshold
from semclore.models import ConfigError, RecordSink, RunContext, RunError, Snippet, SourceUnit
from semclore.normalization import normalize
from semclore.parallel import BATCH_SIZE, score_batches, validate_workers
from semclore.parallel_extraction import (
    SourceSettings,
    extract_parallel,
    parser_key,
    validate_extraction_workers,
)
from semclore.rendering import LANGUAGES as RENDER_LANGUAGES
from semclore.rendering import VERSION as RENDER_VERSION
from semclore.rendering import filter_comparison_lines, render_syntax
from semclore.source_lines import LFLineIndex
from semclore.timing import PhaseTimer
from semclore.validation import DecisionValidator

IGNORED_DIRS = {"node_modules", "vendor", "build", "dist", "__pycache__"}


@contextmanager
def preparation(measure, corpus, context):
    """Own one successfully prepared comparator for a bounded execution block.

    Translate plugin preparation/cleanup exceptions to RunError and always close a
    prepared object after use. A plugin that raises inside prepare is responsible for
    releasing resources it acquired before returning; no prepared object exists yet.
    """
    try:
        prepared = measure.prepare(corpus, context)
    except Exception as error:
        raise RunError(f"Comparator {measure.metadata.id} preparation failed: {error}") from error
    try:
        yield prepared
    finally:
        try:
            prepared.close()
        except Exception as error:
            raise RunError(f"Comparator {measure.metadata.id} cleanup failed: {error}") from error


def digest(data: bytes) -> str:
    """Return a stable SHA-256 identity for a byte representation."""
    return hashlib.sha256(data).hexdigest()


def matches(path: str, patterns: tuple[str, ...]) -> bool:
    """Match relative globs, treating a leading double-star directory as optional."""
    return any(
        fnmatch.fnmatchcase(path, pattern)
        or (pattern.startswith("**/") and fnmatch.fnmatchcase(path, pattern[3:]))
        for pattern in patterns
    )


def discover(config: DetectionConfig, diagnostics: RecordSink | None = None):
    """Return a stable list of selected root-relative source occurrences.

    Each item contains root identity, display path, filesystem path and language.
    Prune hidden/dependency/output directories, avoid symlink traversal, apply excludes
    before includes and keep explicit single-file roots distinguishable from scans.
    Unsupported inferred languages can emit informational diagnostics; an explicit
    unsupported request is an error. Actual reads and size/decode checks happen later.
    """
    files = []
    for index, root in enumerate(config.roots):
        paths = []
        if root.is_file():
            paths.append(root)
        else:

            def walk_error(error):
                """Fail explicitly when the directory snapshot cannot be enumerated."""
                raise RunError(f"Cannot enumerate source tree: {error}")

            for folder, directories, names in os.walk(root, followlinks=False, onerror=walk_error):
                directories[:] = sorted(
                    name
                    for name in directories
                    if not name.startswith(".")
                    and name not in IGNORED_DIRS
                    and not (Path(folder) / name).is_symlink()
                    and (Path(folder) / name).resolve() != config.output
                )
                paths.extend(
                    Path(folder) / name for name in sorted(names) if not name.startswith(".")
                )
        for path in sorted(paths):
            if path.is_symlink() or not path.is_file():
                continue
            relative = path.name if root.is_file() else path.relative_to(root).as_posix()
            language = config.force_language or EXTENSIONS.get(path.suffix.lower(), "text")
            if config.languages and language not in config.languages:
                continue
            if matches(relative, config.exclude):
                continue
            if config.include:
                if not matches(relative, config.include):
                    continue
            elif language == "text" and not root.is_file():
                continue
            if config.unit == "method" and language not in METHOD_LANGUAGES:
                if root.is_file() or config.languages:
                    raise ConfigError(f"No method adapter for {language}: {relative}")
                if diagnostics is not None:
                    diagnostics.append(
                        {
                            "severity": "info",
                            "path": relative,
                            "reason": f"unsupported method language: {language}",
                        }
                    )
                continue
            config.normalization.validate_language(language)
            if config.rendering == "syntax" and language not in RENDER_LANGUAGES:
                if root.is_file() or config.languages:
                    raise ConfigError(f"No syntax renderer for {language}: {relative}")
                if diagnostics is not None:
                    diagnostics.append(
                        {
                            "severity": "info",
                            "path": relative,
                            "reason": f"unsupported syntax rendering language: {language}",
                        }
                    )
                continue
            files.append((f"root{index}", relative, path, language))
    return files


def _representation(config):
    """Describe effective comparison semantics for runs and selected source profiles."""
    fingerprint = config.normalization.fingerprint
    if config.rendering == "syntax":
        fingerprint = digest(
            json.dumps(
                [
                    fingerprint,
                    RENDER_VERSION,
                    config.brace_style,
                    config.line_filter,
                ]
            ).encode()
        )
    return {
        "version": config.normalization.version,
        # Omit inactive settings exactly as before: consumers can cache the full
        # mapping, so adding a no-op field would invalidate historical identities.
        **{
            key: value
            for key, value in asdict(config.normalization).items()
            if (key != "python_dialect" or value is not None)
            and (key != "python_whitespace" or value != "source")
            and (key != "rust_try_macro" or value)
            and (key != "java_underscore_identifiers" or value)
            and (key != "cpp_local_for_macros" or value)
            and (key != "cpp_stream_macros" or value)
            and (key != "layout_literals" or config.normalization.layout)
            and (
                key != "python_soft_keywords"
                or (
                    config.normalization.python_soft_keywords == "syntax"
                    and config.normalization.identifiers != "none"
                    and config.normalization.python_dialect != "python2"
                )
            )
        },
        "fingerprint": fingerprint,
        "scope": config.scope,
        # Preserve the complete source-mode cache identity, not just its
        # fingerprint. Providers may key their cache on this whole mapping.
        **(
            {
                "rendering": "syntax",
                "renderer_version": RENDER_VERSION,
                "brace_style": config.brace_style,
                "line_filter": config.line_filter,
            }
            if config.rendering == "syntax"
            else {}
        ),
    }


def resolved_config(config: DetectionConfig, *, redact_secrets: bool = True) -> dict:
    """Describe effective settings for reports or trusted runtime context.

    Public output redacts secret-shaped keys and credentials in provider URLs.
    redact_secrets=False is reserved for authorized plugin context. Preserve the
    source-mode representation mapping for compatible cache reuse; syntax identity
    also includes renderer version, brace style and line filtering. Do not derive
    cache identity from timestamps or output formatting.
    """

    def redact(value):
        """Recursively remove configured secrets and URL credentials from public provenance."""
        if isinstance(value, dict):
            return {
                key: (
                    "<redacted>"
                    if any(
                        word in key.lower()
                        for word in ("password", "secret", "token", "api_key", "authorization")
                    )
                    else redact(item)
                )
                for key, item in value.items()
            }
        if isinstance(value, list):
            return [redact(item) for item in value]
        if isinstance(value, str) and "://" in value:
            try:
                parts = urlsplit(value)
            except ValueError:
                return "<redacted URL>"
            if parts.username or parts.password or parts.query or parts.fragment:
                host = parts.netloc.rsplit("@", 1)[-1]
                return urlunsplit((parts.scheme, host, parts.path, "", ""))
        return value

    return {
        "offline": config.offline,
        "extraction_workers": config.extraction_workers,
        "workers": config.workers,
        "roots": [str(root) for root in config.roots],
        "unit": config.unit,
        "mode": config.mode,
        "primary": config.primary,
        "secondary": list(config.secondary),
        "threshold": config.threshold,
        "target": config.target,
        "threshold_provenance": config.threshold_provenance,
        "rendering": config.rendering,
        "candidates": {
            "strategy": config.pair_filter,
            "options": redact(config.filter_options) if redact_secrets else config.filter_options,
        },
        "representation": _representation(config),
        "extraction": {
            "min_lines": config.min_lines,
            "max_lines": config.max_lines,
            "include_nested": config.include_nested,
            "include_constructors": config.include_constructors,
            "parse_errors": config.parse_errors,
        },
        "include_overlapping": config.include_overlapping,
        "languages": config.languages,
        "force_language": config.force_language,
        "include": config.include,
        "exclude": config.exclude,
        "encoding": config.encoding,
        "max_file_bytes": config.max_file_bytes,
        "cross_language": config.cross_language,
        "include_source": config.include_source,
        "classify_clones": config.classify_clones,
        "validation": (
            redact({k: v for k, v in config.validation.items() if k != "prompt"})
            if redact_secrets
            else config.validation
        ),
        "formats": config.formats,
        "config_directory": str(config.config_directory.resolve()),
        "groups": config.groups,
        "measure_options": (
            redact(config.measure_options) if redact_secrets else config.measure_options
        ),
    }


def components(pairs: list[dict]) -> list[dict]:
    """Group connected accepted edges without asserting transitive similarity.

    Union-find produces deterministic member sets and IDs independent of edge order.
    Only vertices participating in accepted pairs appear. Group membership is a review
    aid: two members connected through another unit need not pass the primary cutoff.
    """
    parent: dict[str, str] = {}

    def find(item):
        """Find a union-find representative while compressing its existing parent path."""
        parent.setdefault(item, item)
        while parent[item] != item:
            parent[item] = parent[parent[item]]
            item = parent[item]
        return item

    for pair in pairs:
        a, b = find(pair["left"]), find(pair["right"])
        parent[max(a, b)] = min(a, b)
    groups: dict[str, list[str]] = {}
    for item in sorted(parent):
        groups.setdefault(find(item), []).append(item)
    return [
        {
            "id": digest(json.dumps(members).encode()),
            "members": members,
            "semantics": "connected-components",
        }
        for members in groups.values()
    ]


def make_units(
    config,
    root,
    relative,
    source,
    raw,
    identity,
    language,
    analysis,
    diagnostics,
    counts,
    *,
    extractor=None,
    selected_python=False,
):
    """Create SourceUnit records from one immutable decoded-file snapshot.

    analysis supplies original-file method/token spans; file mode uses the full slice.
    Method inclusion and nonblank size filters operate on original source, before
    normalization. Shift lexical spans into the selected full/body text, restoring
    indentation where layout normalization needs context. Keep original byte/line
    coordinates even when comparison text changes length. Record representation errors
    as diagnostics rather than manufacturing units with unusable comparison text.
    """
    data = source.encode("utf-8")
    # Share one concrete view across this source's units. Ordinary modes omit
    # this extra provenance to retain their existing serialized record shape.
    representation = (
        _representation(config)
        if selected_python
        or config.normalization.rust_try_macro
        or config.normalization.java_underscore_identifiers
        else None
    )
    regions = analysis.methods if config.unit == "method" else (None,)
    units = []
    raw_hash = None
    lines = None
    lexical_index = None
    recoveries = {proof.method_bounds: proof for proof in getattr(analysis, "macro_recoveries", ())}
    for region in regions:
        start, end = (region.start, region.end) if region else (0, len(data))
        original = data[start:end].decode("utf-8")
        if region:
            counts["methods_extracted"] += 1
            reason = None
            if not config.include_nested and region.nested:
                reason = "nested"
            elif not config.include_constructors and region.constructor:
                reason = "constructor"
            elif (
                not config.min_lines
                <= sum(bool(line.strip()) for line in original.splitlines())
                <= config.max_lines
            ):
                reason = "size"
            if reason:
                counts["methods_filtered"][reason] += 1
                continue
        compare_start, compare_end = (
            (region.body_start, region.body_end)
            if region and config.scope == "body"
            else (start, end)
        )
        text = data[compare_start:compare_end].decode("utf-8")
        # Tree nodes start at the first token, not the line's indentation. Restore
        # that prefix for layout normalization only, so class/nesting depth cancels.
        prefix = ""
        parser_prefix = ""
        if region:
            if lines is None:
                lines = LFLineIndex(data, universal_indentation=language == "python")
            line_start = lines.indentation_start(compare_start)
            indentation = data[line_start:compare_start].decode().split("\n")[-1]
            indentation = re.sub(r"[^ \t].*", "", indentation)
            if config.normalization.layout:
                prefix = indentation
            elif config.scope == "body":
                parser_prefix = indentation
        spans = None
        if analysis is not None and (
            language != "python" or config.normalization.python_dialect == "python2"
        ):
            if lexical_index is None:
                # Normalizers consume source-order edits. Sort supplied spans
                # once, then select each unit's window without scanning tokens
                # elsewhere in the file. Keep the original containment check
                # for spans crossing a boundary (including zero-width spans).
                ordered = tuple(sorted(analysis.lexical, key=lambda span: span.start))
                lexical_index = (
                    tuple(span.start for span in ordered),
                    ordered,
                    any(span.end < span.start for span in ordered),
                )
            starts, ordered, reversed_spans = lexical_index
            left = bisect_left(starts, compare_start)
            # Reversed supplied spans violate the adapter contract, but must
            # still reach normalization's existing error boundary rather than
            # disappearing behind the indexed upper bound.
            right = len(ordered) if reversed_spans else bisect_right(starts, compare_end)
            shift = len(prefix.encode("utf-8")) - compare_start
            spans = tuple(
                LexicalSpan(span.start + shift, span.end + shift, span.kind)
                for span in ordered[left:right]
                if compare_start <= span.start and span.end <= compare_end
            )
        macro = recoveries.get((start, end))
        try:
            if macro is not None:
                # The comparison was validated alongside extraction. The
                # expansion contributes structure and the original supplies tokens.
                text = macro.comparison
            elif config.rendering == "syntax":
                text = render_syntax(
                    prefix + text,
                    language,
                    config.normalization,
                    lexical_spans=spans,
                    extractor=extractor,
                    brace_style=config.brace_style,
                    # Friend definitions require their original class scope when
                    # reparsed for rendering. Existing standalone parses retain
                    # their fast path; the renderer verifies the exact slice.
                    source_context=(source, compare_start, compare_end)
                    if language == "cpp" and region and config.scope == "full" and "friend" in text
                    else None,
                )
                if config.line_filter == "closing-braces":
                    text = filter_comparison_lines(text)
            else:
                text = normalize(
                    prefix + text,
                    language,
                    config.normalization,
                    lexical_spans=spans,
                    parser_prefix=parser_prefix,
                )
        except (ValueError, SyntaxError) as error:
            diagnostics.append(
                {
                    "severity": "error",
                    "root": root,
                    "path": relative,
                    "start_byte": start,
                    "reason": str(error),
                }
            )
            continue
        if not text.strip():
            diagnostics.append(
                {
                    "severity": "info",
                    "root": root,
                    "path": relative,
                    "start_byte": start,
                    "reason": "empty comparison text",
                }
            )
            continue
        source_hash = digest(original.encode("utf-8"))
        unit_id = digest(
            json.dumps([root, relative, language, config.unit, start, end, source_hash]).encode()
        )
        # Physical-file hashing and UTF-8 reporting positions are separate
        # identities. Reuse each only within this immutable source snapshot;
        # filtered/empty sources need neither cache.
        if raw_hash is None:
            raw_hash = digest(raw)
        if lines is None:
            # A whole-file unit has only one endpoint pair. Scalar metadata
            # avoids allocating an index for newline-dense file-mode inputs.
            lf_count = data.count(b"\n")
            final_line = lf_count + (not data.endswith(b"\n"))
            endpoint_line = lf_count + 1
            start_column = 0
            end_column = end - (data.rfind(b"\n", 0, end) + 1)
        else:
            final_line = region.end_line if region else lines.line_at(max(0, end - 1))
            endpoint_line = lines.line_at(end)
            start_column = lines.column_at(start)
            end_column = lines.column_at(end)
        units.append(
            SourceUnit(
                unit_id,
                root,
                relative,
                language,
                original,
                text,
                source_hash,
                raw_hash,
                (identity.st_dev, identity.st_ino),
                config.unit,
                start,
                end,
                region.start_line if region else 1,
                # Report lines follow original LF bytes, including whole files.
                final_line,
                region.name if region else None,
                region.qualified_name if region else None,
                region.kind if region else "file",
                region.body_start if region else None,
                region.body_end if region else None,
                compare_start,
                compare_end,
                start_column=start_column,
                end_column=end_column,
                end_point_line=endpoint_line,
                physical_lines=len(original.splitlines()),
                nonblank_lines=sum(bool(line.strip()) for line in original.splitlines()),
                parse_status=("recovered-file" if analysis.diagnostics else "clean")
                if analysis is not None
                else "not-parsed",
                python_dialect=config.normalization.python_dialect if selected_python else None,
                representation=representation,
                rust_try_macro=config.normalization.rust_try_macro,
                java_underscore_identifiers=config.normalization.java_underscore_identifiers,
                cpp_macro_recovery=macro.metadata if macro else None,
            )
        )
    return units


@contextmanager
def prepared_comparator(measure, corpus, context, embeddings):
    """Share provider ownership while preserving the ordinary plugin lifecycle."""
    if measure.metadata.id in {"ollama-cosine", "openrouter-cosine"}:
        yield embeddings.acquire(measure.options, corpus, context, measure_id=measure.metadata.id)
    else:
        with preparation(measure, corpus, context) as prepared:
            yield prepared


def detect(config: DetectionConfig, *, extract_only: bool = False) -> dict:
    """Own phase clocks and shared embeddings, closing resources on every path.

    Inclusive wall/local CPU timings deliberately expose nested provider/index
    costs. Total covers detection and in-memory report assembly, not final file
    serialization/publication. Generator clocks stop before primary scoring.
    """
    bundle = "bundle" in config.formats
    if bundle:
        _validate_detection_config(config, extract_only=extract_only)
        if config.output is None:
            raise ConfigError("Bundle output requires a directory")
    writer = BundleWriter(config.output) if bundle and config.output is not None else None
    timer = PhaseTimer()
    embeddings = EmbeddingSession(timer)
    try:
        with timer.measure("total"):
            try:
                result = _detect(
                    config,
                    extract_only=extract_only,
                    timer=timer,
                    embeddings=embeddings,
                    writer=writer,
                )
            finally:
                embeddings.close()
        result["statistics"]["timings"] = timer.phases
        result["statistics"]["timing_scope"] = (
            "inclusive wall and local process CPU seconds; nested phases overlap; "
            "child-process CPU is separate in extraction_execution and execution; "
            "worker batch clocks exclude startup/IPC; "
            "remote inference CPU and final file serialization/publication excluded"
        )
        return writer.publish(result) if writer is not None else result
    except BaseException as error:
        if writer is not None:
            writer.fail(error)
        raise


@dataclass
class _DetectionSetup:
    """Validated run services; preparation and cleanup stay with each scoring stage."""

    comparators: dict[str, Any]
    primary: Any
    context: RunContext
    strategy: Any
    validator: DecisionValidator | None
    provider_options: dict


@dataclass
class _SourceCorpus:
    """Shared views of the same source snapshots, never copies of source occurrences."""

    units: list[SourceUnit]
    extractors: dict[str, TreeSitterExtractor]
    by_id: dict[str, SourceUnit]
    snippets: list[Snippet]


def _detect(config, *, extract_only, timer, embeddings, writer=None) -> dict:
    """Coordinate setup, source extraction, primary acceptance, annotations and reporting.

    Source failures may produce partial reports; comparator/provider failures abort.
    Each stage retains its resource and timing boundaries. Shared embeddings remain
    owned by detect(), which closes them on every path, including failed setup.
    """
    _validate_detection_config(config, extract_only=extract_only)
    started = time.perf_counter()
    setup = _configure_detection(config, extract_only=extract_only, timer=timer)
    if writer is not None:
        writer.diagnostics.extend(setup.context.diagnostics)
        setup.context.diagnostics = writer.diagnostics
    classifier = CloneClassifier() if config.classify_clones and not extract_only else None
    files, extractors, extraction_counts, units = _extract_sources(
        config,
        setup.context,
        classifier,
        timer,
    )
    extracted_at = time.perf_counter()
    sources = _SourceCorpus(
        units=units,
        extractors=extractors,
        by_id={unit.id: unit for unit in units},
        snippets=[Snippet(unit.id, unit.language, unit.text) for unit in units],
    )
    policy = PairPolicy(config)
    with timer.measure("eligibility"):
        eligibility = policy.counts(units)
    counts: dict[str, Any] = {
        "files_discovered": len(files),
        "units": len(units),
        "primary_comparisons": 0,
        "secondary_comparisons": {name: 0 for name in config.secondary},
        "secondary_preparation_units": {name: 0 for name in config.secondary},
        **extraction_counts,
        **eligibility,
    }
    pairs, candidate_count, candidate_statistics, query_wall, query_cpu = _compare_primary(
        config,
        setup,
        sources,
        policy,
        counts,
        timer,
        embeddings,
        extract_only=extract_only,
        pair_sink=writer.pairs if writer is not None else None,
    )
    candidate_statistics.update(
        generated_pairs=candidate_count,
        pruned_pairs=eligibility["eligible_pairs"] - candidate_count if not extract_only else 0,
    )
    counts["candidates"] = candidate_statistics
    _annotate_pairs(config, setup, sources, pairs, counts, classifier, timer, embeddings)
    return _assemble_detection_report(
        config,
        setup,
        sources,
        pairs,
        counts,
        timer,
        extract_only=extract_only,
        started=started,
        extracted_at=extracted_at,
        query_wall=query_wall,
        query_cpu=query_cpu,
        streamed=writer is not None,
    )


def _validate_detection_config(config: DetectionConfig, *, extract_only: bool) -> None:
    """Check operational constraints for CLI and programmatic configurations alike."""
    config.normalization.validate_language(
        "java"
        if config.normalization.java_underscore_identifiers
        else "rust"
        if config.normalization.rust_try_macro
        else "cpp"
        if config.normalization.cpp_macro_recovery
        else "python"
    )
    if config.normalization.cpp_macro_recovery:
        profile = "Stream macro" if config.normalization.cpp_stream_macros else "Local for-macro"
        selected_cpp = (
            config.force_language == "cpp"
            if config.force_language is not None
            else config.languages == ("cpp",)
        )
        if not selected_cpp:
            raise ConfigError(f"{profile} recovery requires C++-only source selection")
        if (
            config.unit != "method"
            or config.scope != "full"
            or config.rendering != "syntax"
            or config.brace_style != "separate"
            or config.line_filter != "none"
            or config.classify_clones
            or (not extract_only and config.primary != "exact")
        ):
            raise ConfigError(f"{profile} recovery requires full-method exact syntax comparison")
    if (
        config.normalization.java_underscore_identifiers
        and not extract_only
        and (config.threshold_provenance or {}).get("source") == "calibrated"
    ):
        raise ConfigError("Java underscore compatibility requires an explicit --threshold")
    if config.normalization.rust_try_macro and config.rendering != "source":
        raise ConfigError("Rust try!-macro compatibility requires source rendering")
    if (
        config.rendering != "source"
        and config.normalization.python_dialect == "python3-then-python2"
    ):
        raise ConfigError("Python fallback requires source rendering")
    if config.normalization.python_whitespace == "canonical":
        if config.rendering != "source":
            raise ConfigError("Canonical Python whitespace requires source rendering")
        if not extract_only and (config.threshold_provenance or {}).get("source") == "calibrated":
            raise ConfigError("Canonical Python whitespace requires an explicit --threshold")
    if config.normalization.preserves_layout_literals:
        if config.rendering != "source":
            raise ConfigError("Literal-preserving layout requires source rendering")
        if not extract_only and (config.threshold_provenance or {}).get("source") == "calibrated":
            raise ConfigError("Literal-preserving layout requires an explicit --threshold")
    if config.normalization.python_dialect is not None:
        from semclore.python_dialects import dialect_metadata

        dialect_metadata(config.normalization.python_dialect)
        if not extract_only and (config.threshold_provenance or {}).get("source") == "calibrated":
            raise ConfigError("Explicit Python dialects require an explicit --threshold")
    if (
        config.normalization.rust_try_macro
        and not extract_only
        and (config.threshold_provenance or {}).get("source") == "calibrated"
    ):
        raise ConfigError("Rust try!-macro compatibility requires an explicit --threshold")
    validate_extraction_workers(config.extraction_workers)
    validate_workers(config.workers, config.primary, extract_only=extract_only)
    if "bundle" in config.formats and config.formats != ("bundle",):
        raise ConfigError("Bundle format is exclusive; do not combine it with JSON/HTML")
    if "bundle" in config.formats and config.validation.get("enabled"):
        raise ConfigError("Bundle mode does not support decision-model validation; use JSON/HTML")

    if not config.include_source and config.validation.get("record_requests"):
        raise ConfigError("Request recording requires include_source; requests contain source text")
    if config.rendering == "syntax":
        if config.scope != "full":
            raise ConfigError("Syntax rendering currently requires full scope")
        if not extract_only and (config.threshold_provenance or {}).get("source") == "calibrated":
            raise ConfigError(
                "Syntax rendering requires an explicit threshold, not a source cutoff"
            )
    if (
        config.normalization.python_soft_keywords == "syntax"
        and config.normalization.identifiers != "none"
        and not extract_only
        and (config.threshold_provenance or {}).get("source") == "calibrated"
    ):
        raise ConfigError("Syntax-aware Python identifiers require an explicit --threshold")


def _configure_detection(config, *, extract_only, timer) -> _DetectionSetup:
    """Load and validate services without preparing comparators or contacting providers."""
    with timer.measure("configuration"):
        comparators = {
            name: load_measure(name, config.measure_options.get(name, {}))
            for name in (() if extract_only else (config.primary, *config.secondary))
        }
        primary = comparators.get(config.primary)
        if primary is not None:
            validate_threshold(primary.metadata, config.threshold)
        context = RunContext(resolved_config(config, redact_secrets=False))
        strategy = None
        validator = (
            DecisionValidator(
                config.validation,
                context,
                timer,
                primary_metadata=primary.metadata if primary else None,
            )
            if not extract_only and config.validation.get("enabled")
            else None
        )
        provider_options = config.measure_options.get("ollama-cosine", {})
        if not extract_only:
            if primary is None:
                raise RunError("Missing primary comparator")
            settings = dict(config.filter_options)
            if config.pair_filter == "embedding":
                from semclore.ollama import OllamaMeasure

                provider_options = {**provider_options, **settings.get("provider", {})}
                provider = OllamaMeasure()
                provider.validate_config(provider_options)
                settings["provider"] = provider_options
            strategy = load_candidates(
                config.pair_filter, settings, primary.metadata, config.threshold
            )
    return _DetectionSetup(
        comparators=comparators,
        primary=primary,
        context=context,
        strategy=strategy,
        validator=validator,
        provider_options=provider_options,
    )


def _extract_sources(config, context, classifier, timer):
    """Read bounded snapshots, build language parsers once, and retain diagnostics."""
    with timer.measure("discovery_extraction"):
        files = discover(config, context.diagnostics)
        if classifier is not None:
            unsupported = sorted({language for _, _, _, language in files} - METHOD_LANGUAGES)
            if unsupported:
                raise ConfigError(f"Clone classification needs lexical grammars: {unsupported}")

        # Prepare one parser per required language/variant, not one parser per method.
        # Raw whole-file text remains parser-free unless syntax rendering is requested.
        needed = {
            parser_key(language, path): language
            for _, _, path, language in files
            if config.unit == "method"
            or classifier is not None
            or config.rendering == "syntax"
            or (config.normalization.needs_tokens and language != "python")
            or (language == "python" and config.normalization.python_dialect is not None)
        }
        extractors = {}
        for key, language in sorted(needed.items()):
            extractors.update(
                source_extractors(
                    key,
                    language,
                    config.normalization.python_dialect,
                    factory=TreeSitterExtractor,
                    rust_try_macro=config.normalization.rust_try_macro,
                    java_underscore_identifiers=config.normalization.java_underscore_identifiers,
                    cpp_local_for_macros=config.normalization.cpp_local_for_macros,
                    cpp_consistent_local_for=config.normalization.cpp_consistent_local_for,
                    cpp_stream_macros=config.normalization.cpp_stream_macros,
                )
            )
        if config.extraction_workers == 1 or not files:
            units, diagnostics, extraction_counts = _extract_batch(
                config,
                files,
                extractors,
                timer,
                classifier,
                **(
                    {"diagnostic_sink": context.diagnostics}
                    if isinstance(context.diagnostics, RecordSpool)
                    else {}
                ),
            )
            if diagnostics is not context.diagnostics:
                context.diagnostics.extend(diagnostics)
            extraction_counts["extraction_execution"] = {
                "requested_workers": config.extraction_workers,
                "mode": "in-process",
                "workers_used": 1 if files else 0,
                "worker_cpu_seconds": 0.0,
            }
        else:
            units, extraction_counts = _merge_extraction_batches(config, files, context, classifier)
    return files, extractors, extraction_counts, units


def _extraction_counts():
    """Create independent counters shared by serial and worker extraction."""
    return {
        "methods_extracted": 0,
        "methods_filtered": {"nested": 0, "constructor": 0, "size": 0},
        "files_with_parse_errors": 0,
        "source_outcomes": dict.fromkeys(
            (
                "with_units",
                "no_methods",
                "filtered",
                "empty_comparison",
                "parse_error",
                "representation_error",
                "read_error",
                "size_excluded",
            ),
            0,
        ),
    }


def _merge_extraction_batches(config, files, context, classifier):
    """Merge bounded worker results in discovery order, including lexical annotations."""
    counts = _extraction_counts()
    execution: dict[str, Any] = {
        "requested_workers": config.extraction_workers,
        "mode": "process-pool",
        "workers_used": 0,
        "worker_cpu_seconds": 0.0,
        "classification_preparation_worker_cpu_seconds": 0.0,
        "batches": 0,
        "max_pending_batches": 0,
    }
    units, pids = [], set()
    settings = SourceSettings.from_config(config, classify=classifier is not None)
    for batch, pending in extract_parallel(settings, files, config.extraction_workers):
        units.extend(batch.units)
        context.diagnostics.extend(batch.diagnostics)
        for key in ("methods_extracted", "files_with_parse_errors"):
            counts[key] += batch.counts[key]
        for key, value in batch.counts["methods_filtered"].items():
            counts["methods_filtered"][key] += value
        for key, value in batch.counts["source_outcomes"].items():
            counts["source_outcomes"][key] += value
        if classifier is not None:
            classifier.sequences.update(batch.sequences)
        pids.add(batch.pid)
        execution["worker_cpu_seconds"] += batch.cpu_seconds
        execution["classification_preparation_worker_cpu_seconds"] += batch.classification_cpu
        execution["batches"] += 1
        execution["max_pending_batches"] = max(execution["max_pending_batches"], pending)
    execution["workers_used"] = len(pids)
    counts["extraction_execution"] = execution
    return units, counts


def _extract_batch(config, files, extractors, timer, classifier=None, *, diagnostic_sink=None):
    """Process ordered file snapshots identically in the parent or a worker."""
    diagnostics = diagnostic_sink if diagnostic_sink is not None else []
    extraction_counts = _extraction_counts()
    units = []
    for root, relative, path, language in files:
        outcome = "read_error"
        try:
            # Snapshot bytes and physical identity through the same open handle.
            # Bounding the read also handles files that grow during scanning.
            with path.open("rb") as stream:
                identity = os.fstat(stream.fileno())
                raw = stream.read(config.max_file_bytes + 1)
            if len(raw) > config.max_file_bytes:
                outcome = "size_excluded"
                diagnostics.append(
                    {
                        "severity": "info",
                        "root": root,
                        "path": relative,
                        "reason": "max_file_bytes exclusion",
                    }
                )
                continue
            source = raw.decode(config.encoding)
            if "\0" in source:
                raise ValueError("NUL byte in text source")
            key = parser_key(language, path)
            outcome = "parse_error"
            file_config = config
            extractor = extractors.get(key)
            selection = None
            # Select only after reading/decoding succeeds, and before extraction.
            # Later parser, normalization or filtering results never reopen it.
            if (
                language == "python"
                and config.normalization.python_dialect == "python3-then-python2"
            ):
                file_config, extractor, selection = _select_python_source(
                    config,
                    extractors,
                    key,
                    source,
                    raw,
                    root,
                    relative,
                    diagnostics,
                )
            analysis = extractor.analyze(source) if extractor is not None else None
            if (
                analysis is not None
                and selection is not None
                and selection["selected_dialect"] is None
            ):
                # Recovery has already used Python 3 alone. Attach Python 2's
                # rejection afterwards so it remains visible without influencing
                # which Python 3 regions were independently admitted.
                analysis = replace(
                    analysis,
                    diagnostics=analysis.diagnostics
                    + tuple(selection["attempts"][1]["diagnostics"]),
                )
            if analysis is not None and analysis.diagnostics:
                extraction_counts["files_with_parse_errors"] += 1
                diagnostics.extend(
                    {"root": root, "path": relative, **item} for item in analysis.diagnostics
                )
                if classifier is not None and config.unit == "file":
                    raise RunError(f"Cannot classify file with syntax errors: {relative}")
                if config.parse_errors == "strict":
                    raise RunError(f"Parse errors in {relative}; strict policy stops the run")
                if config.unit == "file":
                    continue  # Whole-file lexical rewriting cannot use uncertain syntax.
            file_diagnostics: list[dict] = []
            outcome = "representation_error"
            filtered_before = sum(extraction_counts["methods_filtered"].values())
            file_units = make_units(
                file_config,
                root,
                relative,
                source,
                raw,
                identity,
                language,
                analysis,
                file_diagnostics,
                extraction_counts,
                extractor=extractor,
                selected_python=selection is not None,
            )
            diagnostics.extend(file_diagnostics)
            units.extend(file_units)
            if analysis is not None and analysis.diagnostics:
                outcome = "parse_error"
            elif any(d["severity"] == "error" for d in file_diagnostics):
                outcome = "representation_error"
            elif file_units:
                outcome = "with_units"
            elif config.unit == "method" and analysis is not None and not analysis.methods:
                outcome = "no_methods"
            elif (
                analysis is not None
                and config.unit == "method"
                and sum(extraction_counts["methods_filtered"].values()) - filtered_before
                == len(analysis.methods)
            ):
                outcome = "filtered"
            else:
                outcome = "empty_comparison"
            if outcome in {"no_methods", "filtered"}:
                diagnostics.append(
                    {
                        "severity": "info",
                        "root": root,
                        "path": relative,
                        "outcome": outcome,
                        "reason": "no extractable named methods"
                        if outcome == "no_methods"
                        else "all methods excluded by inclusion or size settings",
                    }
                )
            if classifier is not None:
                with timer.measure("classification_preparation"):
                    classifier.prepare_file(source, language, extractor, analysis, file_units)
        except (OSError, UnicodeError, ValueError, SyntaxError) as error:
            if outcome not in {"read_error", "parse_error", "representation_error"}:
                outcome = "representation_error"
            diagnostics.append(
                {"severity": "error", "root": root, "path": relative, "reason": str(error)}
            )
        finally:
            extraction_counts["source_outcomes"][outcome] += 1
    return units, diagnostics, extraction_counts


def _select_python_source(config, extractors, key, source, raw, root, relative, diagnostics):
    """Publish per-source attempts even if a syntax backend raises a non-syntax error."""
    from semclore.python_dialects import FALLBACK, select_source_dialect

    selection = {
        "policy": FALLBACK,
        "policy_version": 1,
        "attempts": [],
        "selected_dialect": None,
        "analysis_dialect": None,
    }
    try:
        dialect = select_source_dialect(source, selection)
        # Keep the requested policy on the run configuration; only this source
        # gets the concrete dialect used by normalization and classification.
        selected = replace(
            config, normalization=replace(config.normalization, python_dialect=dialect)
        )
        selection["representation"] = _representation(selected)
        return selected, extractors[key + ":python2" if dialect == "python2" else key], selection
    finally:
        # A source may produce zero units or raise during selection. Publish its
        # attempts anyway, after mutation is complete: disk spools serialize at
        # append time, so an earlier append would persist unfinished attempts.
        diagnostics.append(
            {
                # Rejection of the first profile is not a failed source when the
                # second succeeds. Actual analysis errors retain error severity
                # in separate diagnostics and determine partial-run status.
                "severity": "info",
                "root": root,
                "path": relative,
                "reason": "whole-source Python dialect selection",
                "node_type": "python_dialect_selection",
                "start_byte": 0,
                "end_byte": len(source.encode("utf-8")),
                "start_line": 1,
                "source_hash": digest(source.encode("utf-8")),
                "original_bytes_hash": digest(raw),
                "python_dialect_selection": selection,
            }
        )


def _compare_primary(
    config, setup, sources, policy, counts, timer, embeddings, *, extract_only, pair_sink=None
):
    """Stream candidates through the primary threshold and close both prepared resources.

    Keep candidate generation separate from scoring clocks. Candidate/plugin failures
    retain the existing RunError boundary; accepted edges are the only output pairs.
    Query execution starts after index construction and continues through reporting.
    """
    primary, strategy, context = setup.primary, setup.strategy, setup.context
    provider_options = setup.provider_options
    units, extractors = sources.units, sources.extractors
    by_id, corpus = sources.by_id, sources.snippets
    pairs = pair_sink if pair_sink is not None else []
    candidate_count = 0
    candidate_statistics = {"strategy": config.pair_filter, "active": not extract_only}
    query_wall, query_cpu = time.perf_counter(), time.process_time()
    if strategy is not None:
        if primary is None:
            raise RunError("Missing primary comparator")
        candidate_context = CandidateContext(
            context,
            policy,
            timer,
            embeddings,
            primary.metadata,
            config.threshold,
            provider_options,
            {key: value.metadata for key, value in extractors.items()},
        )
        index = None
        try:
            target_units = (
                units if config.mode == "within" else [u for u in units if u.root == "root1"]
            )
            query_units = (
                None if config.mode == "within" else [u for u in units if u.root == "root0"]
            )
            with timer.measure("candidate_preparation"):
                index = build_index(target_units, strategy, candidate_context)
            query_wall, query_cpu = time.perf_counter(), time.process_time()
            candidate_statistics["query_units"] = (
                len(units) if query_units is None else len(query_units)
            )
            candidate_statistics["query_direction"] = (
                "self" if query_units is None else "root0-to-root1"
            )
            with timer.measure("primary_preparation"):
                primary_context = prepared_comparator(primary, corpus, context, embeddings)
                prepared = primary_context.__enter__()
            try:
                if (config.threshold_provenance or {}).get("source") == "calibrated" and corpus:
                    validate_model_identity(config.threshold_provenance, context.statistics)
                iterator = iter(
                    index.query(query_units, representation=context.config["representation"])
                )
                plugin_seen: set[tuple[str, str]] | None = (
                    set()
                    if config.pair_filter not in {"none", "size", "bounds", "identity", "embedding"}
                    else None
                )

                def batches():
                    """Validate candidate identities and eligibility before dispatch."""
                    nonlocal candidate_count
                    while True:
                        with timer.measure("candidate_generation"):
                            batch = list(itertools.islice(iterator, BATCH_SIZE))
                        if not batch:
                            return
                        candidate_count += len(batch)
                        for left, right in batch:
                            known_left, known_right = by_id.get(left.id), by_id.get(right.id)
                            if (
                                known_left is None
                                or known_right is None
                                or left is not known_left
                                or right is not known_right
                            ):
                                raise RunError(
                                    "Candidate plugin returned an unknown source snapshot"
                                )
                            if plugin_seen is not None:
                                edge = tuple(sorted((left.id, right.id)))
                                if edge in plugin_seen:
                                    raise RunError("Candidate plugin returned a duplicate pair")
                                plugin_seen.add(edge)
                            if not policy.allows(left, right):
                                raise RunError("Candidate plugin returned an ineligible pair")
                        yield batch

                counts["execution"] = {}
                with closing(
                    score_batches(
                        prepared,
                        primary.metadata,
                        units,
                        batches(),
                        config.workers,
                        counts["execution"],
                        timer,
                    )
                ) as scored:
                    for batch, values in scored:
                        counts["primary_comparisons"] += len(batch)
                        for (left, right), value in zip(batch, values, strict=True):
                            if accepts(primary.metadata, value, config.threshold):
                                a, b = sorted((left.id, right.id))
                                pairs.append(
                                    {
                                        "left": a,
                                        "right": b,
                                        "primary_score": value,
                                        "secondary_scores": {},
                                    }
                                )
            finally:
                primary_context.__exit__(None, None, None)
            candidate_statistics.update(index.statistics)
            if (
                config.pair_filter == "embedding"
                and strategy.backend == "exact"
                and primary.metadata.id == "ollama-cosine"
                and strategy.space is prepared
                and strategy.distance >= 1 - config.threshold
            ):
                candidate_statistics["preserves_primary_matches"] = True
        except (ConfigError, RunError):
            raise
        except Exception as error:
            raise RunError(f"Candidate strategy {config.pair_filter} failed: {error}") from error
        finally:
            if index is not None:
                index.close()
    return pairs, candidate_count, candidate_statistics, query_wall, query_cpu


def _annotate_pairs(config, setup, sources, pairs, counts, classifier, timer, embeddings):
    """Enrich final primary matches without changing which pairs were accepted."""
    comparators, context, validator = setup.comparators, setup.context, setup.validator
    corpus, by_id = sources.snippets, sources.by_id
    # Acceptance is now final. Secondary scores enrich these edges but cannot
    # create/remove them or impose another hidden threshold.
    participants = {pair[side] for pair in pairs for side in ("left", "right")}
    # Secondary preparation is deferred until there are accepted pairs. Corpus-dependent
    # measures retain the full eligible corpus; others can prepare just participating units.
    for name in config.secondary:
        if not pairs:
            break
        measure = comparators[name]
        selected = (
            corpus
            if measure.metadata.corpus_dependent
            else [snippet for snippet in corpus if snippet.id in participants]
        )
        counts["secondary_preparation_units"][name] = len(selected)
        with timer.measure("secondary_preparation"):
            secondary_context = prepared_comparator(measure, selected, context, embeddings)
            prepared = secondary_context.__enter__()
        try:
            with timer.measure("secondary_scoring"):
                for pair in pairs:
                    pair["secondary_scores"][name] = score(
                        prepared,
                        measure.metadata,
                        by_id[pair["left"]].text,
                        by_id[pair["right"]].text,
                    )
                    counts["secondary_comparisons"][name] += 1
        finally:
            secondary_context.__exit__(None, None, None)
    if classifier is not None:
        with timer.measure("classification_scoring"):
            for pair in pairs:
                pair.update(classifier.classify(pair["left"], pair["right"]))
        counts["clone_types"] = {label: classifier.counts[label] for label in LABELS}
        counts["classification"] = classifier.metadata()
    if validator is not None:
        counts["validation"] = validator.validate(pairs, by_id)


def _unit_records(units, include_source):
    """Yield unchanged unit metadata without duplicating the complete corpus."""
    for unit in sorted(units, key=lambda item: item.id):
        record = {
            "id": unit.id,
            "unit": unit.unit,
            "root": unit.root,
            "path": unit.path,
            "language": unit.language,
            "source_hash": unit.source_hash,
            "original_bytes_hash": unit.original_bytes_hash,
            "comparison_hash": digest(unit.text.encode("utf-8")),
            "start_byte": unit.start_byte,
            "end_byte": unit.end_byte,
            "start_line": unit.start_line,
            "end_line": unit.end_line,
            "name": unit.name,
            "qualified_name": unit.qualified_name,
            "kind": unit.kind,
            "body_start_byte": unit.body_start_byte,
            "body_end_byte": unit.body_end_byte,
            "comparison_start_byte": unit.comparison_start_byte,
            "comparison_end_byte": unit.comparison_end_byte,
            "start_column": unit.start_column,
            "end_column": unit.end_column,
            "end_point_line": unit.end_point_line,
            "physical_lines": unit.physical_lines,
            "nonblank_lines": unit.nonblank_lines,
            "parse_status": unit.parse_status,
        }
        if include_source:
            record.update(source=unit.source, comparison_text=unit.text)
        if unit.java_underscore_identifiers:
            record.update(java_underscore_identifiers=True, representation=unit.representation)
        if unit.cpp_macro_recovery is not None:
            record["cpp_macro_recovery"] = unit.cpp_macro_recovery
        if unit.rust_try_macro:
            record.update(rust_try_macro=True, representation=unit.representation)
        if unit.python_dialect is not None:
            record.update(python_dialect=unit.python_dialect, representation=unit.representation)
        yield record


def _assemble_detection_report(
    config,
    setup,
    sources,
    pairs,
    counts,
    timer,
    *,
    extract_only,
    started,
    extracted_at,
    query_wall,
    query_cpu,
    streamed=False,
) -> dict:
    """Publish deterministic records and provenance, retaining inclusive phase timing."""
    context, comparators = setup.context, setup.comparators
    units, extractors = sources.units, sources.extractors
    assembly_wall, assembly_cpu = time.perf_counter(), time.process_time()
    if not streamed:
        pairs.sort(key=lambda pair: (pair["left"], pair["right"]))
    records = _unit_records(units, config.include_source)
    if not streamed:
        records = list(records)
    counts["accepted_pairs"] = len(pairs)
    counts["comparator_activity"] = context.statistics
    counts["elapsed_seconds"] = {
        "discovery_extraction": extracted_at - started,
        "comparison_reporting": time.perf_counter() - extracted_at,
    }
    result = {
        "schema_version": 1,
        "run": {
            "operation": "extract" if extract_only else "detect",
            "tool_version": __version__,
            "python_version": platform.python_version(),
            "created_utc": datetime.now(UTC).isoformat(),
            "status": (
                "partial"
                if any(d["severity"] == "error" for d in context.diagnostics)
                else "complete"
            ),
            "config": resolved_config(config),
            "comparators": {
                name: asdict(measure.metadata) for name, measure in comparators.items()
            },
            "extractors": {
                language: extractor.metadata for language, extractor in extractors.items()
            },
        },
        "units": records,
        "pairs": pairs,
        "groups": components(pairs) if config.groups == "connected-components" else [],
        "diagnostics": context.diagnostics,
        "statistics": counts,
    }

    timer.phases["report_assembly"] = dict(
        wall_seconds=time.perf_counter() - assembly_wall,
        cpu_seconds=time.process_time() - assembly_cpu,
        calls=1,
    )
    if not extract_only:
        timer.phases["query_execution"] = dict(
            wall_seconds=time.perf_counter() - query_wall,
            cpu_seconds=time.process_time() - query_cpu,
            calls=1,
        )
    return result


def write_report(
    report: dict, directory: Path, *, overwrite: bool = False, formats: tuple[str, ...] = ("json",)
) -> Path:
    """Serialize requested formats and publish each file through atomic replacement.

    An existing directory requires overwrite=True. Build all payloads before creating
    or replacing files, stage temporary files in the destination filesystem, and
    remove remaining temporaries on failure. Each replacement is atomic, but JSON
    and HTML are not a single multi-file transaction. Return the primary output path.
    """
    # Validate all formats before touching an existing destination.
    if not formats or set(formats) - {"json", "html"}:
        raise ConfigError("Unknown report format")
    payloads = {}
    if "json" in formats:
        payloads["results.json"] = json.dumps(report, indent=2, allow_nan=False) + "\n"
    if "html" in formats:
        payloads["index.html"] = render_html(report)
    directory.mkdir(parents=True, exist_ok=overwrite)
    staged = []
    try:
        for name, payload in payloads.items():
            with tempfile.NamedTemporaryFile(
                mode="w", encoding="utf-8", dir=directory, prefix=".report-", delete=False
            ) as stream:
                temporary = Path(stream.name)
                staged.append((temporary, directory / name))
                stream.write(payload)
        for temporary, destination in staged:
            os.replace(temporary, destination)
        return directory / ("results.json" if "json" in formats else "index.html")
    finally:
        for temporary, _ in staged:
            temporary.unlink(missing_ok=True)
