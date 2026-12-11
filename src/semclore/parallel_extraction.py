"""Bounded, ordered source extraction with persistent process-local grammars.

Only source settings and file paths enter workers. Comparators, provider credentials
and the corpus remain in the parent; workers return detached immutable source units.
"""

from __future__ import annotations

import multiprocessing
import os
import sys
import time
from collections import deque
from concurrent.futures import Future, ProcessPoolExecutor
from dataclasses import dataclass, fields
from itertools import islice

from semclore.classification import CloneClassifier
from semclore.extraction import TreeSitterExtractor, source_extractors
from semclore.models import ConfigError, RunError
from semclore.normalization import Normalization
from semclore.timing import PhaseTimer

BATCH_FILES = 16
BATCH_BYTES = 1024 * 1024


def validate_extraction_workers(workers):
    """Reject invalid counts before discovery, including the Windows executor limit."""
    if type(workers) is not int or workers < 1:
        raise ConfigError("execution.extraction_workers must be a positive integer")
    if sys.platform == "win32" and workers > 61:
        raise ConfigError("execution.extraction_workers cannot exceed 61 on Windows")


def parser_key(language, path):
    """Keep the TSX grammar separate without changing reported language identity."""
    return (
        "typescript:tsx" if language == "typescript" and path.suffix.lower() == ".tsx" else language
    )


@dataclass(frozen=True)
class SourceSettings:
    """Allowlisted source settings; no provider configuration crosses this boundary."""

    unit: str
    encoding: str
    max_file_bytes: int
    min_lines: int
    max_lines: int
    include_nested: bool
    include_constructors: bool
    scope: str
    normalization: Normalization
    rendering: str
    brace_style: str
    line_filter: str
    parse_errors: str
    classify: bool

    @classmethod
    def from_config(cls, config, *, classify):
        """Copy only fields needed for extraction and optional lexical classification."""
        return cls(
            **{
                field.name: classify if field.name == "classify" else getattr(config, field.name)
                for field in fields(cls)
            }
        )


@dataclass
class BatchResult:
    """Detached batch data and explicit worker CPU accounting, excluding IPC/startup."""

    units: list
    diagnostics: list
    counts: dict
    sequences: dict
    cpu_seconds: float
    classification_cpu: float
    pid: int


_SETTINGS: SourceSettings | None = None
_EXTRACTORS: dict[str, TreeSitterExtractor] = {}


def _initialise(settings):
    """Initialise process-local state once, constructing grammars lazily per language."""
    global _SETTINGS, _EXTRACTORS
    _SETTINGS = settings
    _EXTRACTORS = {}


def _run_batch(files):
    """Reuse parsers between batches and never send syntax trees through IPC."""
    from semclore.engine import _extract_batch

    settings = _SETTINGS
    if settings is None:
        raise RunError("Extraction worker was not initialised")
    started = time.process_time()
    for _, _, path, language in files:
        key = parser_key(language, path)
        if key not in _EXTRACTORS and (
            settings.unit == "method"
            or settings.classify
            or settings.rendering == "syntax"
            or (settings.normalization.needs_tokens and language != "python")
            or (language == "python" and settings.normalization.python_dialect is not None)
        ):
            # Use the same parser factory as serial extraction, including both
            # fallback profiles; only detached results cross the worker boundary.
            _EXTRACTORS.update(
                source_extractors(
                    key,
                    language,
                    settings.normalization.python_dialect,
                    factory=TreeSitterExtractor,
                    rust_try_macro=settings.normalization.rust_try_macro,
                    java_underscore_identifiers=settings.normalization.java_underscore_identifiers,
                    cpp_local_for_macros=settings.normalization.cpp_local_for_macros,
                    cpp_consistent_local_for=settings.normalization.cpp_consistent_local_for,
                    cpp_stream_macros=settings.normalization.cpp_stream_macros,
                )
            )
    timer = PhaseTimer()
    classifier = CloneClassifier() if settings.classify else None
    units, diagnostics, counts = _extract_batch(settings, files, _EXTRACTORS, timer, classifier)
    return BatchResult(
        units,
        diagnostics,
        counts,
        classifier.sequences if classifier else {},
        time.process_time() - started,
        timer.phases["classification_preparation"]["cpu_seconds"],
        os.getpid(),
    )


def file_batches(files):
    """Bound tasks by file count and estimated input bytes; each read is separately capped.

    A single large file forms its own batch. A stat failure is left for the normal
    source-read diagnostic. Files can change size, so this is not a memory quota.
    """
    batch: list = []
    size = 0
    for item in files:
        try:
            estimate = item[2].stat().st_size
        except OSError:
            estimate = 0
        if batch and (len(batch) >= BATCH_FILES or size + estimate > BATCH_BYTES):
            yield batch
            batch, size = [], 0
        batch.append(item)
        size += estimate
    if batch:
        yield batch


def extract_parallel(settings, files, workers):
    """Yield discovery-ordered results with at most two pending batches per worker.

    Spawn avoids inheriting parent parser/provider state. Failures abort rather than
    silently falling back or reporting worker failures as missing source coverage.
    """
    batches = iter(file_batches(files))
    initial = list(islice(batches, workers))
    if not initial:
        return
    workers = len(initial)
    with ProcessPoolExecutor(
        max_workers=workers,
        mp_context=multiprocessing.get_context("spawn"),
        initializer=_initialise,
        initargs=(settings,),
    ) as pool:
        pending: deque[Future] = deque()
        try:
            for batch in initial:
                pending.append(pool.submit(_run_batch, batch))
            for batch in islice(batches, workers):
                pending.append(pool.submit(_run_batch, batch))
            while pending:
                high_water = len(pending)
                result = pending.popleft().result()
                yield result, high_water
                batch = next(batches, None)
                if batch is not None:
                    pending.append(pool.submit(_run_batch, batch))
        except Exception as error:
            raise RunError(f"Parallel extraction failed: {error}") from error
        finally:
            for future in pending:
                future.cancel()
