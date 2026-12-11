"""Explicit inclusive phase clocks for scalability measurements.

Wall clocks include I/O, provider latency and scheduling; CPU clocks include this
parent Python process and its threads, excluding extraction/scoring worker processes and
remote servers. Worker CPU is reported separately in the corresponding execution statistics.
Nested phases overlap and must not be summed. Generators must be timed while
advancing, never across yield.
"""

from contextlib import contextmanager
from time import perf_counter, process_time


class PhaseTimer:
    """Accumulate seconds and invocation counts without per-pair clock overhead."""

    def __init__(self):
        """Create an independent set of clocks for one run."""
        self.phases: dict[str, dict] = {
            name: dict(wall_seconds=0.0, cpu_seconds=0.0, calls=0)
            for name in (
                "configuration",
                "discovery_extraction",
                "eligibility",
                "candidate_preparation",
                "index_preparation",
                "query_preparation",
                "query_execution",
                "embedding_preparation",
                "candidate_index_build",
                "candidate_generation",
                "candidate_query",
                "primary_preparation",
                "primary_scoring",
                "secondary_preparation",
                "secondary_scoring",
                "validation_preparation",
                "validation_scoring",
                "classification_preparation",
                "classification_scoring",
                "report_assembly",
                "total",
            )
        }

    @contextmanager
    def measure(self, name):
        """Record a synchronous phase, including its time when it raises."""
        wall, cpu = perf_counter(), process_time()
        try:
            yield
        finally:
            item = self.phases.setdefault(name, dict(wall_seconds=0.0, cpu_seconds=0.0, calls=0))
            item["wall_seconds"] += perf_counter() - wall
            item["cpu_seconds"] += process_time() - cpu
            item["calls"] += 1
