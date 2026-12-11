"""Bounded process scoring for built-in CPU comparators.

Preparation and candidate validation stay in the parent. Spawned workers receive
the complete fitted comparator once, including corpus-dependent TF-IDF weights.
Tasks contain text indices, never source files or provider/cache handles.
"""

from __future__ import annotations

import multiprocessing
import os
import time
from collections import deque
from concurrent.futures import Future, ProcessPoolExecutor
from multiprocessing.util import Finalize

from semclore.measures import BUILTINS, TextMeasure, TFIDFMeasure, load_measure, score
from semclore.models import ConfigError, RunError

CPU_MEASURES = frozenset(BUILTINS) - {"ollama-cosine", "openrouter-cosine"}
BATCH_SIZE = 256
_prepared = None
_metadata = None
_texts: tuple[str, ...] = ()


def validate_workers(workers, primary, *, extract_only=False):
    """Reject unsupported parallel requests before source or provider access."""
    if type(workers) is not int or workers < 1:
        raise ConfigError("execution.workers must be a positive integer")
    if workers > 1 and extract_only:
        raise ConfigError("--workers applies to detect primary scoring, not extraction")
    if workers > 1 and primary not in CPU_MEASURES:
        raise ConfigError("--workers > 1 requires a built-in CPU primary comparator")
    if os.name == "nt" and workers > 61:
        raise ConfigError("Windows supports at most 61 scoring workers")


def _snapshot(prepared):
    """Transfer data only; native RapidFuzz callables cannot be pickled reliably."""
    if type(prepared) is TFIDFMeasure:
        return {}, {"vectors": prepared.vectors}
    if type(prepared) is not TextMeasure:
        raise ConfigError("Parallel scoring requires an unmodified built-in CPU comparator")
    name = prepared.metadata.id
    options: dict[str, int | str] = {}
    if name == "char-ngram-dice":
        options["n"] = prepared.n
    elif name in {"levenshtein", "edit-distance", "nicad-lcs"}:
        options["backend"] = prepared.metadata.implementation
    return options, {"sets": prepared.sets, "lines": prepared.lines}


def _initialise(metadata, options, state, texts):
    """Install an independent, already fitted CPU comparator in a spawned worker."""
    global _prepared, _metadata, _texts
    prepared = load_measure(metadata.id, options)
    if prepared.metadata != metadata:
        raise RunError("Worker comparator implementation differs from the parent")
    prepared.__dict__.update(state)
    _prepared, _metadata, _texts = prepared, metadata, texts
    Finalize(None, prepared.close, exitpriority=10)


def _score_batch(indices):
    """Return validated native scores and worker CPU time, preserving pair order."""
    if _metadata is None:
        raise RunError("Scoring worker was not initialised")
    started = time.process_time()
    values = [score(_prepared, _metadata, _texts[a], _texts[b]) for a, b in indices]
    return values, time.process_time() - started, os.getpid()


def score_batches(prepared, metadata, units, batches, workers, statistics, timer):
    """Yield ordered batch scores with at most two outstanding batches per worker.

    The caller must close this generator before closing the parent's comparator.
    Errors cancel queued tasks and join workers; an already running batch finishes.
    Empty candidate streams create no processes. One worker retains in-process
    plugin semantics and avoids all process/serialization overhead.
    """
    statistics.update(
        workers_requested=workers,
        worker_processes_used=0,
        worker_scoring_cpu_seconds=0.0,
        batch_size=BATCH_SIZE,
        max_pending_batches=0,
    )
    if workers == 1:
        for batch in batches:
            with timer.measure("primary_scoring"):
                values = [score(prepared, metadata, a.text, b.text) for a, b in batch]
            yield batch, values
        return

    texts = tuple(dict.fromkeys(unit.text for unit in units))
    text_index = {text: index for index, text in enumerate(texts)}
    options, state = _snapshot(prepared)
    pool = None
    pending: deque[tuple[list, Future]] = deque()
    pids = set()
    exhausted = False
    try:
        while True:
            while not exhausted and len(pending) < 2 * workers:
                batch = next(batches, None)
                if batch is None:
                    exhausted = True
                    break
                with timer.measure("primary_scoring"):
                    if pool is None:
                        pool = ProcessPoolExecutor(
                            max_workers=workers,
                            mp_context=multiprocessing.get_context("spawn"),
                            initializer=_initialise,
                            initargs=(metadata, options, state, texts),
                        )
                    indices = [(text_index[a.text], text_index[b.text]) for a, b in batch]
                    pending.append((batch, pool.submit(_score_batch, indices)))
                    statistics["max_pending_batches"] = max(
                        statistics["max_pending_batches"], len(pending)
                    )
            if not pending:
                break
            batch, future = pending.popleft()
            with timer.measure("primary_scoring"):
                values, cpu, pid = future.result()
            pids.add(pid)
            statistics["worker_processes_used"] = len(pids)
            statistics["worker_scoring_cpu_seconds"] += cpu
            yield batch, values
    except (ConfigError, RunError):
        raise
    except Exception as error:
        raise RunError(f"Parallel primary scoring failed: {error}") from error
    finally:
        if pool is not None:
            pool.shutdown(wait=True, cancel_futures=True)
