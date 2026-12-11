"""Built-in numeric kernels and validation for external comparator plugins.

All kernels consume comparison strings. Preparation may cache representations or
fit a corpus-dependent model, while score returns a native distance/similarity.
The public wrapper rejects invalid numbers instead of interpreting failures as
non-clones. Optional native kernels preserve score definitions; metadata records
the implementation actually selected. Listing plugins does not import their code.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import replace
from importlib import metadata
from typing import Any

from semclore.models import ConfigError, MeasureMetadata, RunError

BUILTINS = (
    "exact",
    "levenshtein",
    "edit-distance",
    "line-lcs",
    "nicad-lcs",
    "token-jaccard",
    "char-ngram-dice",
    "tfidf-cosine",
    "ollama-cosine",
    "openrouter-cosine",
)


def lexical_tokens(text: str) -> list[str]:
    """Version-one comparison tokens: Unicode word runs and individual punctuation."""
    return re.findall(r"\w+|[^\w\s]", text)


def bounded_cosine(value: float) -> float:
    """Clamp only floating-point roundoff, never an invalid score or a threshold."""
    if not math.isfinite(value) or value < -1 - 1e-12 or value > 1 + 1e-12:
        raise RunError("Invalid cosine value")
    return max(-1.0, min(1.0, value))


def edit_distance(left: str, right: str) -> int:
    """Compute unit-cost Levenshtein distance over Unicode characters.

    A rolling row gives O(min(m,n)) auxiliary space and O(m*n) time. This is character
    rather than byte or token distance; use the same definition in optional backends.
    """
    if len(left) < len(right):
        left, right = right, left
    previous = list(range(len(right) + 1))
    for index, a in enumerate(left, 1):
        current = [index]
        for column, b in enumerate(right, 1):
            current.append(
                min(current[-1] + 1, previous[column] + 1, previous[column - 1] + (a != b))
            )
        previous = current
    return previous[-1]


def _lcs_length(a: Sequence[str], b: Sequence[str]) -> int:
    """Compute exact longest-common-subsequence length for two sequences.

    Use a rolling shorter row to bound auxiliary memory. Repeated elements retain
    order and multiplicity; replacing the sequence by a set would change the metric.
    No threshold-dependent early rejection is allowed to fabricate a numeric score.
    """
    if len(a) < len(b):
        a, b = b, a
    previous = [0] * (len(b) + 1)
    for item in a:
        current = [0]
        for column, other in enumerate(b, 1):
            current.append(
                previous[column - 1] + 1 if item == other else max(previous[column], current[-1])
            )
        previous = current
    return previous[-1]


def _line_lcs_distance(a: Sequence[str], b: Sequence[str]) -> int:
    """Count unmatched lines in the longer input, independently of a decision threshold."""
    return max(len(a), len(b)) - _lcs_length(a, b)


def line_lcs(left: str, right: str) -> float:
    """Return symmetric Dice normalization of the exact line longest common subsequence."""
    a, b = left.splitlines(), right.splitlines()
    return 2 * _lcs_length(a, b) / (len(a) + len(b)) if a or b else 1.0


class TextMeasure:
    """Prepare reusable representations for one selected built-in text kernel.

    A new instance belongs to one run. Sets and line sequences can be cached by text
    without merging occurrence identities in the engine. Native edit/LCS backends are
    optional implementations of the same definitions, not different comparators.
    """

    def __init__(self, name: str):
        """Select a textual kernel and initialize its per-run representation storage."""
        distance = name in {"edit-distance", "nicad-lcs"}
        self.metadata = MeasureMetadata(
            name,
            "distance" if distance else "similarity",
            0.0,
            None if name == "edit-distance" else 1.0,
        )
        self.n = 3
        self.edit: Callable[..., int] = edit_distance
        self.lcs_distance: Callable[[Sequence[str], Sequence[str]], int] = _line_lcs_distance
        self.metadata = replace(self.metadata, implementation="python", implementation_version=None)
        self.sets: dict[str, set] = {}
        self.lines: dict[str, tuple[str, ...]] = {}

    def validate_config(self, options):
        """Validate kernel options and resolve optional native edit or line-LCS backends."""
        allowed = (
            {"n"}
            if self.metadata.id == "char-ngram-dice"
            else {"backend"}
            if self.metadata.id in {"edit-distance", "levenshtein", "nicad-lcs"}
            else set()
        )
        if set(options) - allowed:
            raise ConfigError(f"Unknown options for {self.metadata.id}")
        self.n = options.get("n", 3)
        if type(self.n) is not int or self.n < 1:
            raise ConfigError("Character n-gram size must be a positive integer")
        backend = options.get("backend", "auto")
        if backend not in ("auto", "python", "rapidfuzz"):
            raise ConfigError("Comparator backend must be auto, python or rapidfuzz")
        self.edit = edit_distance
        self.lcs_distance = _line_lcs_distance
        self.metadata = replace(self.metadata, implementation="python", implementation_version=None)
        if (
            self.metadata.id in {"edit-distance", "levenshtein", "nicad-lcs"}
            and backend != "python"
        ):
            try:
                if self.metadata.id == "nicad-lcs":
                    from rapidfuzz.distance import LCSseq

                    self.lcs_distance = LCSseq.distance
                else:
                    from rapidfuzz.distance import Levenshtein

                    self.edit = Levenshtein.distance
                self.metadata = replace(
                    self.metadata,
                    implementation="rapidfuzz",
                    implementation_version=metadata.version("rapidfuzz"),
                )
            except ImportError as error:
                if backend == "rapidfuzz":
                    raise ConfigError("RapidFuzz is not installed") from error

    def prepare(self, corpus, context):
        """Prepare reusable sets/lines without changing the occurrence corpus or source text."""
        if self.metadata.id in {"token-jaccard", "char-ngram-dice"}:
            self.sets = {item.text: self.token_set(item.text) for item in corpus}
        if self.metadata.id == "nicad-lcs":
            self.lines = {
                text: tuple(text.splitlines())
                for text in dict.fromkeys(item.text for item in corpus)
            }
        return self

    def token_set(self, text: str) -> set:
        """Prepare a set once per distinct text rather than once per pair."""
        if self.metadata.id == "token-jaccard":
            return set(lexical_tokens(text))
        if not text:
            return set()
        return (
            {text}
            if len(text) < self.n
            else {text[index : index + self.n] for index in range(len(text) - self.n + 1)}
        )

    def close(self):
        """Release prepared representations without changing the scalar scoring contract."""
        self.sets.clear()
        self.lines.clear()

    def score(self, left: str, right: str) -> float:
        """Return the complete native kernel score for two prepared texts.

        The engine's public score wrapper performs domain/finite checks. Empty-input
        conventions belong to each kernel; no decision threshold is consulted here, so a
        rejected pair still has a meaningful score when evaluated through the plugin API.
        """
        name = self.metadata.id
        if name == "exact":
            return float(left == right)
        if name == "edit-distance":
            return float(self.edit(left, right))
        if name == "levenshtein":
            return (
                1.0
                if not left and not right
                else (1 - self.edit(left, right) / max(len(left), len(right)))
            )
        if name == "line-lcs":
            return line_lcs(left, right)
        if name == "nicad-lcs":
            a_lines, b_lines = (
                self.lines[text] if text in self.lines else tuple(text.splitlines())
                for text in (left, right)
            )
            # Requiring (m-L)/m <= t AND (n-L)/n <= t is equivalent to
            # (max(m,n)-L)/max(m,n) <= t. Integer subtraction avoids 1-L/max
            # roundoff at common inclusive thresholds such as 0.30.
            return (
                self.lcs_distance(a_lines, b_lines) / max(len(a_lines), len(b_lines))
                if a_lines or b_lines
                else 0.0
            )
        if name == "token-jaccard":
            a, b = (
                self.sets[text] if text in self.sets else self.token_set(text)
                for text in (left, right)
            )
            return len(a & b) / len(a | b) if a or b else 1.0
        if name == "char-ngram-dice":
            a, b = (
                self.sets[text] if text in self.sets else self.token_set(text)
                for text in (left, right)
            )
            return 2 * len(a & b) / (len(a) + len(b)) if a or b else 1.0
        raise RunError(f"Unimplemented comparator {name}")


class TFIDFMeasure:
    """Fit a lexical TF-IDF space to all eligible source occurrences.

    Each occurrence counts as a document, including duplicates. Prepared sparse unit
    vectors are keyed by text only after document frequencies have been fitted.
    Changing the eligible corpus can change scores even for an unchanged pair.
    """

    metadata = MeasureMetadata("tfidf-cosine", "similarity", 0, 1, corpus_dependent=True)

    def validate_config(self, options):
        """Keep token semantics shared with token-Jaccard; no implicit case folding."""
        if options:
            raise ConfigError("tfidf-cosine has no options")

    def prepare(self, corpus, context):
        """Fit occurrence-weighted document frequencies and normalized sparse vectors.

        Use raw token counts and idf=log((1+N)/(1+df))+1. There is no implicit case folding,
        stop-word removal or external training corpus. A zero vector remains explicit and
        causes a scoring error rather than an invented cosine value.
        """
        # Occurrences, not unique texts, define the IDF corpus size. Deduplicating
        # here would make duplicate source files change the metric unexpectedly.
        bags = [Counter(lexical_tokens(item.text)) for item in corpus]
        frequency = Counter(token for bag in bags for token in bag)
        self.vectors = {}
        for item, bag in zip(corpus, bags, strict=True):
            vector = {
                token: count * (math.log((1 + len(corpus)) / (1 + frequency[token])) + 1)
                for token, count in bag.items()
            }
            norm = math.sqrt(sum(value * value for value in vector.values()))
            self.vectors[item.text] = (
                {token: value / norm for token, value in vector.items()} if norm else {}
            )
        return self

    def score(self, left, right):
        """Cosine over normalized sparse vectors; zero vectors have no valid score."""
        a, b = self.vectors[left], self.vectors[right]
        if not a or not b:
            raise RunError("TF-IDF cosine is undefined for a zero vector")
        if len(a) > len(b):
            a, b = b, a
        return max(
            0.0, bounded_cosine(math.fsum(value * b.get(token, 0) for token, value in a.items()))
        )

    def close(self):
        """Release corpus-dependent representations after a run."""
        self.vectors.clear()


def available() -> list[str]:
    """List built-ins and entry-point IDs without loading third-party plugin code."""
    return sorted(
        set(BUILTINS) | {entry.name for entry in metadata.entry_points(group="semclore.measures")}
    )


def load_measure(name: str, options: dict):
    """Resolve a selected built-in or installed entry-point factory.

    Reject conflicting IDs, unsupported metadata/API versions and invalid options
    before source preparation. Unselected plugin factories are never imported. The
    returned instance is unprepared and must be owned by one execution lifecycle.
    """
    measure: Any
    # A conflicting entry point is ambiguous even when a built-in has the same ID.
    entries = [
        entry for entry in metadata.entry_points(group="semclore.measures") if entry.name == name
    ]
    if len(entries) > 1 or (name in BUILTINS and entries):
        raise ConfigError(f"Duplicate comparator ID: {name}")
    try:
        if name == "tfidf-cosine":
            measure = TFIDFMeasure()
        elif name == "ollama-cosine":
            from semclore.ollama import OllamaMeasure

            measure = OllamaMeasure()
        elif name == "openrouter-cosine":
            from semclore.openrouter_embeddings import OpenRouterEmbeddingMeasure

            measure = OpenRouterEmbeddingMeasure()
        elif name in BUILTINS:
            measure = TextMeasure(name)
        elif entries:
            measure = entries[0].load()()  # Entry points are zero-argument factories.
        else:
            raise ConfigError(f"Unknown comparator: {name}")
        info = measure.metadata
        if not isinstance(info, MeasureMetadata) or info.id != name or info.api_version != 1:
            raise ConfigError(f"Incompatible comparator metadata/API: {name}")
        if not info.symmetric or info.kind not in {"similarity", "distance"}:
            raise ConfigError(f"Comparator must be symmetric with a score direction: {name}")
        if not math.isfinite(info.lower) or (
            info.upper is not None and (not math.isfinite(info.upper) or info.upper < info.lower)
        ):
            raise ConfigError(f"Invalid comparator score domain: {name}")
        measure.validate_config(options)
        return measure
    except ConfigError:
        raise
    except Exception as error:
        raise ConfigError(f"Cannot load/validate selected comparator {name}: {error}") from error


def validate_threshold(info: MeasureMetadata, threshold: float) -> None:
    """Require a finite threshold within the primary comparator native score domain."""
    if (
        not math.isfinite(threshold)
        or threshold < info.lower
        or (info.upper is not None and threshold > info.upper)
    ):
        raise ConfigError(f"Threshold is outside the domain of {info.id}")


def score(prepared, info: MeasureMetadata, left: str, right: str) -> float:
    """Enforce finite native-domain numeric output from a prepared comparator.

    Reject booleans and textual numbers rather than accepting Python coercion by
    accident. Translate plugin failures to RunError with comparator context. A failed
    measurement must not silently become a negative clone decision or a missing
    secondary score.
    """
    try:
        value = prepared.score(left, right)
        if isinstance(value, (bool, str, bytes)):
            raise ValueError("score must be numeric")
        value = float(value)
        if (
            not math.isfinite(value)
            or value < info.lower
            or (info.upper is not None and value > info.upper)
        ):
            raise ValueError("score is nonfinite or outside the declared domain")
        return value
    except Exception as error:
        raise RunError(f"Comparator {info.id} failed: {error}") from error


def accepts(info: MeasureMetadata, value: float, threshold: float) -> bool:
    """Apply the inclusive threshold in the declared distance or similarity direction."""
    return value <= threshold if info.kind == "distance" else value >= threshold
