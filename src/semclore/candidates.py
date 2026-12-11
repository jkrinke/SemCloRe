"""Candidate generation independent of the final primary clone decision.

Strategies emit eligible source pairs directly. Size windows avoid a full pair
scan; embedding strategies reuse the existing Ollama preparation service. Exact
radius search is complete only for its embedding gate, while Chroma is explicitly
approximate and capped. Neither is a semantic equivalence test.
"""

from __future__ import annotations

import heapq
import itertools
import math
import uuid
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from importlib import metadata
from typing import Any

from semclore.measures import lexical_tokens
from semclore.models import ConfigError, MeasureMetadata, RunContext, RunError, Snippet


@dataclass(frozen=True)
class CandidateMetadata:
    """Versioned identity of a zero-argument candidate-strategy factory."""

    id: str
    version: str = "1"
    api_version: int = 1


class PairPolicy:
    """Apply root, language, alias and overlap rules consistently to every backend."""

    def __init__(self, config):
        """Snapshot the hard eligibility rules, independent of optional filtering."""
        self.mode = config.mode
        self.cross_language = config.cross_language
        self.overlapping = config.include_overlapping
        self.unit = config.unit

    def allows(self, a, b):
        """Return whether two occurrences are eligible, regardless of their score."""
        if a.id == b.id or (self.mode == "between" and a.root == b.root):
            return False
        if not self.cross_language and a.language != b.language:
            return False
        if a.physical_identity == b.physical_identity:
            if self.unit == "file" or (a.start_byte, a.end_byte) == (b.start_byte, b.end_byte):
                return False
            if not self.overlapping and a.start_byte < b.end_byte and b.start_byte < a.end_byte:
                return False
        return True

    def buckets(self, units):
        """Partition by language before retrieval; between mode retains two roots."""
        buckets = defaultdict(list)
        for unit in units:
            buckets["*" if self.cross_language else unit.language].append(unit)
        for key in sorted(buckets):
            group = buckets[key]
            if self.mode == "within":
                yield group, group
            else:
                yield (
                    [u for u in group if u.root == "root0"],
                    [u for u in group if u.root == "root1"],
                )

    def _count(self, units):
        """Count a root-compatible universe analytically, without enumerating pairs."""
        if self.mode == "within":
            return len(units) * (len(units) - 1) // 2
        counts = Counter(u.root for u in units)
        return counts["root0"] * counts["root1"]

    def _physical(self, units):
        """Count alias and overlap exclusions using grouped counts and an interval sweep."""
        groups = defaultdict(list)
        for u in units:
            groups[u.physical_identity].append(u)
        aliases = overlaps = 0
        for group in groups.values():
            if self.unit == "file":
                aliases += self._count(group)
                continue
            spans = defaultdict(list)
            for u in group:
                spans[u.start_byte, u.end_byte].append(u)
            same = sum(self._count(v) for v in spans.values())
            aliases += same
            if self.overlapping:
                continue
            active: list[tuple] = []
            roots: Counter = Counter()
            total = 0
            for index, u in enumerate(sorted(group, key=lambda x: (x.start_byte, x.id))):
                while active and active[0][0] <= u.start_byte:
                    _, _, root = heapq.heappop(active)
                    roots[root] -= 1
                total += len(active) if self.mode == "within" else len(active) - roots[u.root]
                heapq.heappush(active, (u.end_byte, index, u.root))
                roots[u.root] += 1
            overlaps += total - same
        return aliases, overlaps

    def counts(self, units):
        """Preserve exhaustive eligibility denominators even when candidates are skipped.

        The old precedence is physical self, overlap, then language. Count those
        categories exactly in O(N log N), including aliases across language labels.
        """
        possible = self._count(units)
        aliases, overlaps = self._physical(units)
        groups = defaultdict(list)
        for u in units:
            groups[u.language].append(u)
        same_language = sum(self._count(v) for v in groups.values())
        same_physical = sum(sum(self._physical(v)) for v in groups.values())
        language = (
            0
            if self.cross_language
            else possible - same_language - aliases - overlaps + same_physical
        )
        return dict(
            possible_pairs=possible,
            eligible_pairs=possible - aliases - overlaps - language,
            physical_self_exclusions=aliases,
            overlap_exclusions=overlaps,
            language_exclusions=language,
        )


@dataclass
class CandidateContext:
    """Run services offered to candidate plugins; no report publication is delegated."""

    run: RunContext
    policy: PairPolicy
    timer: Any
    embeddings: Any
    primary: MeasureMetadata
    threshold: float
    provider_options: dict
    extractors: dict = field(default_factory=dict)


def ordered(a, b):
    """Give unordered edges a canonical orientation without merging occurrences."""
    return (a, b) if a.id < b.id else (b, a)


class ExhaustiveCandidates:
    """Reference strategy: enumerate every hard-eligible pair exactly once."""

    metadata = CandidateMetadata("none")
    statistics: dict[str, Any]

    def validate_config(self, options, primary, threshold):
        """Refuse inactive settings rather than silently ignore filter arguments."""
        if options:
            raise ConfigError("Candidate options require a pair filter")
        self.options = {}

    def build(self, units, context):
        """Build a reusable target index; queries are supplied independently later."""
        self.units, self.context = tuple(units), context
        self.statistics = dict(
            guarantee="exhaustive",
            approximate=False,
            preserves_primary_matches=True,
            indexed_units=len(units),
        )
        self.targets = defaultdict(list)
        for unit in self.units:
            self.targets["*" if context.policy.cross_language else unit.language].append(unit)
        return self

    def groups(self, queries):
        """Partition query/target snapshots by language without rereading either tree."""
        if queries is None:
            for key in sorted(self.targets):
                yield self.targets[key], self.targets[key]
        else:
            groups = defaultdict(list)
            for unit in queries:
                groups["*" if self.context.policy.cross_language else unit.language].append(unit)
            for key in sorted(groups):
                yield groups[key], self.targets.get(key, [])

    def query(self, queries=None):
        """Stream all eligible query-to-target edges, or unordered self-query pairs."""
        for left, right in self.groups(queries):
            candidates = (
                itertools.combinations(left, 2) if left is right else itertools.product(left, right)
            )
            for a, b in candidates:
                if self.context.policy.allows(a, b):
                    yield ordered(a, b)

    def close(self):
        """Drop references without modifying source or persistent vector state."""
        self.units = ()
        if hasattr(self, "targets"):
            self.targets.clear()


class IdentityCandidates(ExhaustiveCandidates):
    """Index exact line sequences for zero-distance NiCad-LCS comparisons."""

    metadata = CandidateMetadata("identity")

    def validate_config(self, options, primary, threshold):
        """The equality guarantee applies only to this metric and threshold."""
        if options or primary.id != "nicad-lcs" or threshold != 0:
            raise ConfigError(
                "Identity candidates require nicad-lcs at threshold zero, without options"
            )

    def key(self, unit):
        """Use equality-checked tuples, so hash collisions cannot introduce omissions."""
        language = "*" if self.context.policy.cross_language else unit.language
        return language, tuple(unit.text.splitlines())

    def build(self, units, context):
        """Group immutable target representations without collapsing occurrences."""
        super().build(units, context)
        self.buckets = defaultdict(list)
        with context.timer.measure("candidate_index_build"):
            for unit in self.units:
                self.buckets[self.key(unit)].append(unit)
        self.statistics.update(guarantee="primary-preserving", identity_classes=len(self.buckets))
        return self

    def query(self, queries=None):
        """Emit every hard-eligible equal-line pair, then let the primary score it."""
        if queries is None:
            for group in self.buckets.values():
                for a, b in itertools.combinations(group, 2):
                    if self.context.policy.allows(a, b):
                        yield ordered(a, b)
        else:
            for a in queries:
                for b in self.buckets.get(self.key(a), ()):
                    if self.context.policy.allows(a, b):
                        yield ordered(a, b)

    def close(self):
        """Release all snapshot references when the index closes."""
        if hasattr(self, "buckets"):
            self.buckets.clear()
        super().close()


class SizeCandidates(ExhaustiveCandidates):
    """Generate pairs in monotone size windows, including exact metric-bound mode."""

    def __init__(self, bounds=False):
        """Distinguish user-selected size heuristics from proven primary bounds."""
        self.bounds = bounds
        self.metadata = CandidateMetadata("bounds" if bounds else "size")

    def validate_config(self, options, primary, threshold):
        """Validate before reading source; exact bounds support only known definitions."""
        allowed = set() if self.bounds else {"size_unit", "size_factor"}
        if set(options) - allowed:
            raise ConfigError("Unsupported size/bounds candidate options")
        self.primary, self.threshold = primary.id, threshold
        if self.bounds:
            if primary.id not in {"nicad-lcs", "line-lcs", "levenshtein", "edit-distance", "exact"}:
                raise ConfigError("No proven size bound for this primary comparator")
            self.unit = "lines" if primary.id in {"nicad-lcs", "line-lcs"} else "characters"
            self.factor = None
        else:
            self.unit = options.get("size_unit", "tokens")
            self.factor = options.get("size_factor")
            if self.unit not in {"characters", "lines", "tokens"}:
                raise ConfigError("Size unit must be characters, lines or tokens")
            if (
                isinstance(self.factor, bool)
                or not isinstance(self.factor, (int, float))
                or not math.isfinite(self.factor)
                or not 0 <= self.factor <= 1
            ):
                raise ConfigError("Size filter requires a finite size_factor in [0,1]")
        self.options = dict(options)

    def compatible(self, a, b):
        """Compare the inclusive bound directly, avoiding rounded integer cutoffs."""
        small, large = min(a, b), max(a, b)
        if not self.bounds:
            return not large or (large - small) / large <= self.factor
        if self.primary == "edit-distance":
            return large - small <= self.threshold
        if self.primary == "exact":
            return (1 if small == large else 0) >= self.threshold
        if self.primary == "nicad-lcs":
            return (0 if not large else (large - small) / large) <= self.threshold
        upper = (
            (1 if not large else 1 - (large - small) / large)
            if self.primary == "levenshtein"
            else (1 if not large else 2 * small / (small + large))
        )
        return upper >= self.threshold

    def size(self, unit):
        """Measure the exact selected representation, not original physical lines."""
        if self.unit == "characters":
            return len(unit.text)
        if self.unit == "lines":
            return len(unit.text.splitlines())
        return len(lexical_tokens(unit.text))

    def build(self, units, context):
        """Measure/sort the target once; no query snapshot is needed to build it."""
        super().build(units, context)
        self.statistics.update(
            guarantee="primary-preserving" if self.bounds else "heuristic-size",
            preserves_primary_matches=self.bounds,
            size_unit=self.unit,
            size_factor=self.factor,
        )
        with context.timer.measure("candidate_index_build"):
            self.sorted_targets = {
                key: sorted(((self.size(u), u) for u in group), key=lambda x: (x[0], x[1].id))
                for key, group in self.targets.items()
            }
        return self

    def query(self, queries=None):
        """Use monotone windows against the prepared target, including repeated queries."""
        with self.context.timer.measure("query_preparation"):
            groups = []
            for left, right in self.groups(queries):
                key = (
                    "*"
                    if self.context.policy.cross_language
                    else right[0].language
                    if right
                    else None
                )
                target = self.sorted_targets.get(key, [])
                source = (
                    target
                    if left is right
                    else sorted(((self.size(u), u) for u in left), key=lambda x: (x[0], x[1].id))
                )
                groups.append((source, None if left is right else target))
        for left, right in groups:
            low = high = 0
            if right is None:
                for index, (size, a) in enumerate(left):
                    while low < index and not self.compatible(left[low][0], size):
                        low += 1
                    for j in range(low, index):
                        b = left[j][1]
                        if self.context.policy.allows(a, b):
                            yield ordered(a, b)
            else:
                for size, a in left:
                    while (
                        low < len(right)
                        and right[low][0] < size
                        and not self.compatible(size, right[low][0])
                    ):
                        low += 1
                    high = max(high, low)
                    while high < len(right) and self.compatible(size, right[high][0]):
                        high += 1
                    for j in range(low, high):
                        b = right[j][1]
                        if self.context.policy.allows(a, b):
                            yield ordered(a, b)

    def close(self):
        """Release sorted target references when the owning index closes."""
        if hasattr(self, "sorted_targets"):
            self.sorted_targets.clear()
        super().close()


class EmbeddingCandidates(ExhaustiveCandidates):
    """Exact cosine-radius or approximate Chroma neighbor candidate retrieval."""

    metadata = CandidateMetadata("embedding")

    def validate_config(self, options, primary, threshold):
        """Keep retrieval distance separate from the primary decision cutoff."""
        if set(options) - {
            "provider",
            "embedding_backend",
            "embedding_distance",
            "neighbors",
            "search_ef",
            "block_size",
            "index_directory",
        }:
            raise ConfigError("Unsupported embedding candidate options")
        self.backend = options.get("embedding_backend", "exact")
        distance = options.get("embedding_distance")
        if self.backend not in {"exact", "chroma"}:
            raise ConfigError("Candidate embedding backend must be exact or chroma")
        if (
            isinstance(distance, bool)
            or not isinstance(distance, (int, float))
            or not math.isfinite(distance)
            or not 0 <= distance <= 2
        ):
            raise ConfigError("Embedding filter requires embedding_distance in [0,2]")
        self.distance = float(distance)
        self.block_size = options.get("block_size", 128)
        self.neighbors = options.get("neighbors", 50)
        self.search_ef = options.get("search_ef", 100)
        for name in ["block_size", "neighbors", "search_ef"]:
            if type(getattr(self, name)) is not int or getattr(self, name) < 1:
                raise ConfigError(f"Candidate {name} must be a positive integer")
        if self.backend == "exact" and set(options) & {"neighbors", "search_ef", "index_directory"}:
            raise ConfigError("Neighbor/index options require the chroma backend")
        if options.get("index_directory") is not None and not isinstance(
            options["index_directory"], str
        ):
            raise ConfigError("Candidate index_directory must be a path")
        try:
            import numpy as np

            self.np = np
            if self.backend == "chroma":
                import chromadb

                self.chroma = chromadb
        except ImportError as error:
            raise ConfigError(
                "Install semclore[performance] for exact embedding filters "
                "or semclore[indexing,performance] for Chroma"
            ) from error
        self.options = dict(options)

    def build(self, units, context):
        """Embed and index target snapshots independently of future query snapshots."""
        super().build(units, context)
        self.client: Any = None
        self.collection: Any = None
        self.statistics = dict(
            guarantee="embedding-radius" if self.backend == "exact" else "approximate-neighbors",
            approximate=self.backend == "chroma",
            preserves_primary_matches=False,
            embedding_backend=self.backend,
            embedding_distance=self.distance,
            neighbors=self.neighbors if self.backend == "chroma" else None,
            search_ef=self.search_ef if self.backend == "chroma" else None,
            representation="comparison-text",
            index_reused=False,
            query_calls=0,
        )
        provider = {**context.provider_options, **self.options.get("provider", {})}
        self.provider_options = provider
        if not provider.get("model"):
            raise ConfigError("Embedding pair filter requires an explicit provider model")
        private = RunContext(context.run.config)
        self.space = context.embeddings.acquire(
            provider, [Snippet(u.id, u.language, u.text) for u in units], private
        )
        self.statistics["provider"] = private.statistics.get("ollama-cosine", {})
        self.statistics["embedding_dimensions"] = (
            len(next(iter(self.space.vectors.values()))[0]) if self.space.vectors else None
        )
        if not units:
            return self
        with context.timer.measure("candidate_index_build"):
            self.by_id = {u.id: u for u in units}
            if self.backend == "chroma":
                from chromadb.config import Settings

                settings = Settings(anonymized_telemetry=False)
                directory = self.options.get("index_directory")
                self.client = (
                    self.chroma.PersistentClient(path=directory, settings=settings)
                    if directory
                    else self.chroma.EphemeralClient(settings=settings)
                )
                self.name = "semclore-candidates-" + uuid.uuid4().hex
                self.collection = self.client.create_collection(
                    self.name,
                    embedding_function=None,
                    configuration={
                        "hnsw": {"space": "cosine", "ef_search": self.search_ef, "num_threads": 1}
                    },
                )
                for start in range(0, len(units), self.block_size):
                    part = units[start : start + self.block_size]
                    self.collection.add(
                        ids=[u.id for u in part],
                        embeddings=[self._vector(u).tolist() for u in part],
                        metadatas=[dict(root=u.root, language=u.language) for u in part],
                    )
                self.statistics["index_version"] = metadata.version("chromadb")
            self.matrices = {}
            for key, group in self.targets.items():
                if self.backend == "exact":
                    self.matrices[key] = (
                        self.np.stack([self._vector(u) for u in group]),
                        self.np.array([self.space.vectors[u.text][1] for u in group]),
                    )
        return self

    def _vector(self, unit):
        """Expose validated numeric data without serializing source into the index."""
        return self.np.asarray(self.space.vectors[unit.text][0], dtype=self.np.float64)

    def query(self, queries=None):
        """Embed an independent query snapshot, then retrieve against the target index."""
        if not self.units:
            return
        if queries is not None:
            with self.context.timer.measure("query_preparation"):
                private = RunContext(self.context.run.config)
                self.space = self.context.embeddings.acquire(
                    self.provider_options,
                    [Snippet(u.id, u.language, u.text) for u in queries],
                    private,
                )
                self.statistics["query_provider"] = private.statistics.get("ollama-cosine", {})
        if self.backend == "chroma":
            yield from self._chroma_pairs(queries)
        else:
            yield from self._exact_pairs(queries)

    def _exact_pairs(self, queries):
        """Compute bounded blocks; clock only work, never a suspended generator."""
        np = self.np
        for left, right in self.groups(queries):
            if not left or not right:
                continue
            key = "*" if self.context.policy.cross_language else right[0].language
            target, norms = self.matrices[key]
            for start in range(0, len(left), self.block_size):
                part = left[start : start + self.block_size]
                with self.context.timer.measure("candidate_query"):
                    query = np.stack([self._vector(u) for u in part])
                    qnorm = np.array([self.space.vectors[u.text][1] for u in part])
                    distances = 1 - np.clip(
                        (query @ target.T) / (qnorm[:, None] * norms[None, :]), -1, 1
                    )
                    if not np.isfinite(distances).all():
                        raise RunError("Nonfinite candidate embedding distances")
                    # Widen numerical screening, then use the provider's scalar
                    # cosine at the boundary so BLAS blocking cannot change ties.
                    margin = np.finfo(float).eps * target.shape[1] * 8
                    rows, cols = np.nonzero(distances <= self.distance + margin)
                    found = []
                    for i, j in zip(rows.tolist(), cols.tolist(), strict=True):
                        if left is right and start + i >= j:
                            continue
                        a, b = part[i], right[j]
                        if self.context.policy.allows(a, b):
                            d = float(distances[i, j])
                            if abs(d - self.distance) <= margin:
                                d = 1 - self.space.score(a.text, b.text)
                            if d <= self.distance:
                                found.append(ordered(a, b))
                    self.statistics["query_calls"] += 1
                yield from found

    def _chroma_pairs(self, queries):
        """Union directed neighborhoods; overfetch when hard exclusions consume slots."""
        seen = set()
        for left, right in self.groups(queries):
            # External queries search only the indexed target. Self-query visits
            # every target as a query and unions its directed neighborhoods.
            for query_group, targets in [(left, right)]:
                if not targets:
                    continue
                for a in query_group:
                    with self.context.timer.measure("candidate_query"):
                        count = min(len(targets), self.neighbors + (left is right))
                        where = (
                            {"language": a.language}
                            if not self.context.policy.cross_language
                            else None
                        )
                        if self.context.policy.mode == "between":
                            root = "root1" if a.root == "root0" else "root0"
                            where = {"$and": [where, {"root": root}]} if where else {"root": root}
                        while True:
                            response = self.collection.query(
                                query_embeddings=[self._vector(a).tolist()],
                                n_results=count,
                                where=where,
                                include=["distances"],
                            )
                            self.statistics["query_calls"] += 1
                            candidates = [
                                self.by_id[key]
                                for key in response["ids"][0]
                                if self.context.policy.allows(a, self.by_id[key])
                            ]
                            if len(candidates) >= self.neighbors or count >= len(targets):
                                break
                            count = min(len(targets), max(count + 1, count * 2))
                        # Recheck float64 distance, not Chroma's float32 distance,
                        # before final gating. Retrieval itself remains approximate.
                        ranked = sorted(
                            ((1 - self.space.score(a.text, b.text), b.id, b) for b in candidates),
                            key=lambda r: (r[0], r[1]),
                        )[: self.neighbors]
                        found = []
                        for distance, _, b in ranked:
                            edge = ordered(a, b)
                            key = (edge[0].id, edge[1].id)
                            if distance <= self.distance and key not in seen:
                                seen.add(key)
                                found.append(edge)
                    yield from found

    def close(self):
        """Delete only this run's collection; the embedding session owns its vectors."""
        if self.collection is not None:
            self.client.delete_collection(self.name)
            self.collection = None
        if hasattr(self, "matrices"):
            self.matrices.clear()
        if hasattr(self, "by_id"):
            self.by_id.clear()
        super().close()


def load_candidates(name, options, primary, threshold):
    """Load a built-in or selected candidate entry point, never unrelated plugins."""
    entries = [e for e in metadata.entry_points(group="semclore.candidates") if e.name == name]
    builtins = {"none", "size", "bounds", "identity", "embedding"}
    if len(entries) > 1 or (entries and name in builtins):
        raise ConfigError(f"Duplicate candidate strategy ID: {name}")
    try:
        strategy: Any
        if name == "none":
            strategy = ExhaustiveCandidates()
        elif name == "identity":
            strategy = IdentityCandidates()
        elif name in {"size", "bounds"}:
            strategy = SizeCandidates(name == "bounds")
        elif name == "embedding":
            strategy = EmbeddingCandidates()
        elif entries:
            strategy = entries[0].load()()
        else:
            raise ConfigError(f"Unknown candidate strategy: {name}")
        if (
            not isinstance(strategy.metadata, CandidateMetadata)
            or strategy.metadata.id != name
            or strategy.metadata.api_version != 1
        ):
            raise ConfigError("Incompatible candidate metadata/API")
        strategy.validate_config(options, primary, threshold)
        return strategy
    except ConfigError:
        raise
    except Exception as error:
        raise ConfigError(f"Cannot load candidate strategy {name}: {error}") from error
