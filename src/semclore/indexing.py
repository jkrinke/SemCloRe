"""Reusable in-process target indexes, queried independently of their source tree.

An index owns immutable target snapshots and a strategy's prepared structures.
Self-query implements within-project detection; explicit query snapshots implement
A-against-B searches. This is the persistence seam: a future format must validate
representation, grammar/adapter and model identities, not merely save an ANN graph.
No persistent cross-run API is claimed by this module yet.
"""

import copy
import hashlib
import json
import platform

from semclore import __version__
from semclore.models import ConfigError, RunError


class SourceIndex:
    """Own a built target index and permit sequential independent query batches."""

    def __init__(self, units, strategy, context):
        """Build once and release partial backend state if index construction fails."""
        self.units = tuple(units)
        self.strategy = strategy
        self.context = context
        self.closed = False
        self.query_count = 0
        self.manifest = {
            "schema_version": 1,
            "representation": copy.deepcopy(context.run.config.get("representation", {})),
            "tool_version": __version__,
            "python_version": platform.python_version(),
            "extractors": copy.deepcopy(context.extractors),
            "strategy": strategy.metadata.id,
            "strategy_version": strategy.metadata.version,
            "target_units": len(units),
            "target_fingerprint": hashlib.sha256(
                json.dumps(
                    sorted(
                        (
                            u.id,
                            u.source_hash,
                            u.language,
                            hashlib.sha256(u.text.encode()).hexdigest(),
                        )
                        for u in units
                    )
                ).encode()
            ).hexdigest(),
            "persistent": False,
        }
        try:
            self.prepared = strategy.build(self.units, context)
            provider = self.prepared.statistics.get("provider", {})
            self.manifest["embedding_model"] = {
                "name": provider.get("model"),
                "digest": provider.get("model_digest"),
                "dimensions": self.prepared.statistics.get("embedding_dimensions"),
            }
        except BaseException:
            strategy.close()
            self.closed = True
            raise

    @property
    def statistics(self):
        """Expose cumulative strategy activity plus immutable target-index identity."""
        return {**self.prepared.statistics, "index": self.manifest}

    def query(self, units=None, *, representation=None):
        """Generate candidates for new snapshots, or self-query when units is None.

        An external batch must declare the representation it was prepared with.
        Reject incompatible text semantics before provider/index access. The caller
        owns shared run services for the index lifetime and must consume each query
        before starting another; concurrent queries are not supported.
        """
        if self.closed:
            raise RunError("Cannot query a closed source index")
        if units is not None and representation != self.manifest["representation"]:
            raise ConfigError("Query representation differs from the indexed representation")
        self.query_count += 1
        self.prepared.statistics["index_reused"] = self.query_count > 1
        self.prepared.statistics["query_operations"] = self.query_count
        return self.prepared.query(units)

    def close(self):
        """Release only owned index resources; embedding ownership stays with the session."""
        if not self.closed:
            self.strategy.close()
            self.closed = True

    def __enter__(self):
        """Support explicit index lifetimes across multiple query operations."""
        return self

    def __exit__(self, *exception):
        """Close the index even when retrieval or final comparison fails."""
        self.close()


def build_index(units, strategy, context):
    """Build a target index from already extracted/prepared source snapshots."""
    with context.timer.measure("index_preparation"):
        return SourceIndex(units, strategy, context)
