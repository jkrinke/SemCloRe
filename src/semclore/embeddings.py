"""Run-scoped ownership and reuse of remote embedding providers.

Candidate retrieval and primary/secondary cosine use this common preparation
service. It delegates provider access, caching and vector validation to the selected
measure; no implicit Chroma embedding function is introduced.
"""

import hashlib
import json
from typing import Any

from semclore.models import RunError
from semclore.ollama import OllamaMeasure


class EmbeddingSession:
    """Own prepared spaces until every candidate/comparator consumer has finished."""

    def __init__(self, timer):
        """Associate one ownership scope with the run's phase clock."""
        self.timer = timer
        self.spaces: dict[str, tuple] = {}

    def acquire(self, options, corpus, context, *, measure_id="ollama-cosine"):
        """Reuse an identical space only when it covers every requested text.

        An expected digest is a constraint, not a vector-affecting option; enforce
        it even on reuse. Cache/auth/transport options remain in the in-memory key
        conservatively. Keys are never published and plaintext secrets are hashed.
        """
        measure: Any
        if measure_id == "ollama-cosine":
            measure = OllamaMeasure()
        elif measure_id == "openrouter-cosine":
            from semclore.openrouter_embeddings import OpenRouterEmbeddingMeasure

            measure = OpenRouterEmbeddingMeasure()
        else:
            raise RunError(f"Unsupported shared embedding measure: {measure_id}")
        measure.validate_config(options)
        identity = {k: v for k, v in measure.options.items() if k != "expected_model_digest"}
        identity["representation"] = context.config.get("representation")
        key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
        requested = {item.text for item in corpus}
        old = self.spaces.get(key)
        if old is not None and old[0].vectors:
            expected = options.get("expected_model_digest")
            if requested and expected and old[1].get("model_digest") != expected:
                raise RunError("Embedding model digest differs from the selected model pin")
        missing = (
            corpus if old is None else [item for item in corpus if item.text not in old[0].vectors]
        )
        if old is not None and not missing:
            context.statistics[measure_id] = {**old[1], "shared_preparation": True}
            return old[0]
        try:
            with self.timer.measure("embedding_preparation"):
                prepared = measure.prepare(missing, context)
            statistics = dict(context.statistics[measure_id])
            if old is not None:
                previous, prior = old
                if previous.vectors and prepared.vectors:
                    if prior.get("model_digest") != statistics.get("model_digest"):
                        raise RunError(
                            "Embedding model changed between index and query preparation"
                        )
                    a = next(iter(previous.vectors.values()))[0]
                    b = next(iter(prepared.vectors.values()))[0]
                    if len(a) != len(b):
                        raise RunError("Embedding dimensions changed between index and query")
                previous.vectors.update(prepared.vectors)
                prepared.close()
                prepared = previous
                statistics = {**statistics, "shared_preparation": True}
                for field in ("http_attempts", "retries", "cache_hits", "cache_misses", "batches"):
                    statistics[field] = prior.get(field, 0) + statistics.get(field, 0)
                statistics["unique_texts"] = len(prepared.vectors)
            self.spaces[key] = prepared, statistics
            context.statistics[measure_id] = statistics
            return prepared
        except BaseException:
            measure.close()
            raise

    def close(self):
        """Release each owned provider once; persistent vector rows remain reusable."""
        for prepared, _ in self.spaces.values():
            prepared.close()
        self.spaces.clear()
