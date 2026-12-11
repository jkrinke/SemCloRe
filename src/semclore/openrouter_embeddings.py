"""Prepare OpenRouter embeddings and score pairs locally with cosine similarity."""

from __future__ import annotations

import hashlib
import json
import math
import os
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from semclore.cache import VectorCache
from semclore.measures import bounded_cosine
from semclore.models import ConfigError, MeasureMetadata, RunError
from semclore.ollama import HTTPClient, validate_vector


class OpenRouterEmbeddingMeasure:
    """Fetch bounded embedding batches from OpenRouter; perform pair scoring locally."""

    metadata = MeasureMetadata("openrouter-cosine", "similarity", -1, 1)
    DEFAULT_URL = "https://openrouter.ai/api/v1"

    def validate_config(self, options):
        """Validate OpenRouter model, endpoint, authentication, and transport bounds."""
        allowed = {
            "base_url",
            "model",
            "dimensions",
            "batch_size",
            "timeout_seconds",
            "max_retries",
            "max_request_bytes",
            "max_response_bytes",
            "concurrency",
            "cache_directory",
            "cache_identity",
            "api_key",
            "api_key_env",
            "cosine_backend",
        }
        if set(options) - allowed:
            raise ConfigError("Unknown openrouter-cosine option")
        self.options: dict[str, Any] = {
            "base_url": self.DEFAULT_URL,
            "batch_size": 32,
            "timeout_seconds": 600,
            "max_retries": 2,
            "max_request_bytes": 1_000_000,
            "max_response_bytes": 32_000_000,
            "concurrency": 1,
            "cache_directory": ".semclore-cache",
            **options,
        }
        model = self.options.get("model")
        if not isinstance(model, str) or not model.strip():
            raise ConfigError("openrouter-cosine requires an explicit model ID")
        self.model = model
        url = self.options["base_url"]
        try:
            parsed = urlsplit(url)
            if (
                parsed.scheme != "https"
                or not parsed.hostname
                or parsed.username
                or parsed.password
                or parsed.query
                or parsed.fragment
                or parsed.port == 0
            ):
                raise ValueError("invalid OpenRouter URL")
        except (ValueError, TypeError) as error:
            raise ConfigError(
                "OpenRouter base_url must be an HTTPS endpoint without credentials/query"
            ) from error
        self.base_url = url.rstrip("/")
        if not self.base_url.endswith("/api/v1"):
            raise ConfigError("OpenRouter base_url must end in /api/v1")
        for key in ("batch_size", "max_request_bytes", "max_response_bytes", "concurrency"):
            if type(self.options[key]) is not int or self.options[key] < 1:
                raise ConfigError(f"OpenRouter {key} must be a positive integer")
        if self.options["concurrency"] > 32:
            raise ConfigError("OpenRouter concurrency cannot exceed 32")
        retries = self.options["max_retries"]
        if type(retries) is not int or not 0 <= retries <= 10:
            raise ConfigError("OpenRouter max_retries must be between 0 and 10")
        timeout = self.options["timeout_seconds"]
        if (
            isinstance(timeout, bool)
            or not isinstance(timeout, (int, float))
            or not math.isfinite(timeout)
            or timeout <= 0
        ):
            raise ConfigError("OpenRouter timeout_seconds must be positive and finite")
        dimensions = self.options.get("dimensions")
        if dimensions is not None and (type(dimensions) is not int or dimensions < 1):
            raise ConfigError("OpenRouter dimensions must be a positive integer")
        for key in ("cache_directory", "cache_identity", "api_key", "api_key_env"):
            value = self.options.get(key)
            if value is not None and not isinstance(value, str):
                raise ConfigError(f"OpenRouter {key} must be a string")
        if self.options.get("api_key") is not None and not self.options["api_key"].strip():
            raise ConfigError("OpenRouter api_key must be nonblank")
        identity = self.options.get("cache_identity")
        if identity is not None and not identity.strip():
            raise ConfigError("OpenRouter cache_identity must be nonblank")
        env_name = self.options.get("api_key_env")
        if env_name is not None and not env_name.strip():
            raise ConfigError("OpenRouter api_key_env must be nonblank")
        if env_name:
            env_key = os.environ.get(env_name)
            if env_key and env_key.strip():
                self.options["api_key"] = env_key
        backend = self.options.get("cosine_backend", "auto")
        if backend not in ("auto", "python", "numpy"):
            raise ConfigError("cosine_backend must be auto, python or numpy")
        self.numpy = None
        if backend != "python":
            try:
                import numpy

                self.numpy = numpy
            except ImportError as error:
                if backend == "numpy":
                    raise ConfigError("NumPy is not installed") from error

    def prepare(self, corpus, context):
        """Embed unique input texts, validate response vectors, and cache by explicit identity."""
        self.vectors = {}
        offline = bool(context.config.get("offline", False))
        cache_identity = self.options.get("cache_identity")
        statistics: dict[str, Any] = {
            "provider": "openrouter",
            "model": self.model,
            "model_digest": None,
            "model_digest_verified": False,
            "cache_identity_mode": "explicit cache_identity" if cache_identity else None,
            "offline": offline,
            "http_attempts": 0,
            "retries": 0,
            "cache_hits": 0,
            "cache_misses": 0,
            "unique_texts": len({item.text for item in corpus}),
            "batches": 0,
            "input_tokens": 0,
            "reported_cost": None,
            "persistent_cache": False,
        }
        context.statistics[self.metadata.id] = statistics
        if not corpus:
            return self
        if offline and not cache_identity:
            raise RunError(
                "Offline OpenRouter embedding reuse requires cache_identity; "
                "no network request was made"
            )
        cache = None
        if cache_identity and self.options.get("cache_directory"):
            directory = Path(self.options["cache_directory"])
            if not directory.is_absolute():
                directory = Path(context.config.get("config_directory", ".")) / directory
            cache = VectorCache(directory, readonly=offline)
            statistics["persistent_cache"] = True
        elif self.options.get("cache_directory"):
            context.diagnostics.append(
                {
                    "severity": "info",
                    "reason": (
                        "OpenRouter model identity is not immutable; persistent vector reuse "
                        "disabled without cache_identity"
                    ),
                }
            )

        transport_options = {
            key: self.options[key]
            for key in ("api_key", "timeout_seconds", "max_retries", "max_response_bytes")
            if key in self.options
        }
        client = (
            None
            if offline
            else HTTPClient(
                self.base_url,
                {
                    **transport_options,
                    "max_request_bytes": self.options["max_request_bytes"],
                },
                context,
                statistics,
                operation="OpenRouter embedding preparation",
                provider_name="OpenRouter",
            )
        )
        dimensions = self.options.get("dimensions")
        requested_dimensions = dimensions
        unique_texts = list(dict.fromkeys(item.text for item in corpus))
        vectors_pending = []
        cache_keys = {}
        staged = {}
        try:
            for text in unique_texts:
                key_data = {
                    "text": hashlib.sha256(text.encode()).hexdigest(),
                    "endpoint": self.base_url,
                    "model": self.model,
                    "cache_identity": cache_identity,
                    "dimensions": requested_dimensions,
                    "provider_version": self.metadata.version,
                }
                cache_key = hashlib.sha256(
                    json.dumps(key_data, sort_keys=True).encode()
                ).hexdigest()
                cache_keys[text] = cache_key
                value = cache.get(cache_key) if cache else None
                if value is not None:
                    vector, norm = validate_vector(value, dimensions, provider_name="OpenRouter")
                    dimensions = len(vector)
                    self.vectors[text] = (
                        self.numpy.asarray(vector) if self.numpy is not None else vector,
                        norm,
                    )
                    statistics["cache_hits"] += 1
                else:
                    vectors_pending.append(text)
                    statistics["cache_misses"] += 1
            if offline and vectors_pending:
                raise RunError(
                    f"Offline OpenRouter embedding cache is missing {len(vectors_pending)} "
                    "required vector(s); no network request was made"
                )
            if not offline and vectors_pending and not self.options.get("api_key"):
                raise ConfigError("Set api_key_env or api_key for OpenRouter embeddings")
            batches = []
            batch: list[str] = []
            for text in vectors_pending:
                trial = [*batch, text]
                if batch and (
                    len(trial) > self.options["batch_size"]
                    or len(json.dumps(self.payload(trial), ensure_ascii=False).encode())
                    > self.options["max_request_bytes"]
                ):
                    batches.append(batch)
                    batch = []
                if (
                    len(json.dumps(self.payload([text]), ensure_ascii=False).encode())
                    > self.options["max_request_bytes"]
                ):
                    raise RunError(
                        "One snippet exceeds OpenRouter max_request_bytes; "
                        "no truncation/chunking performed"
                    )
                batch.append(text)
            if batch:
                batches.append(batch)
            statistics["batches"] = len(batches)

            def embed(text_batch: list[str]) -> tuple[list[str], list[Any], Any]:
                if client is None:
                    raise RunError("Offline OpenRouter embedding preparation cannot send requests")
                response = client.request("/embeddings", self.payload(text_batch))
                if response.get("model") != self.model:
                    raise RunError("OpenRouter returned an inconsistent embedding model identity")
                rows = response.get("data")
                if not isinstance(rows, list) or len(rows) != len(text_batch):
                    raise RunError("OpenRouter embedding count does not match the requested batch")
                ordered = [None] * len(rows)
                seen = set()
                for row in rows:
                    if not isinstance(row, dict):
                        raise RunError("OpenRouter returned a malformed embedding record")
                    index, vector = row.get("index"), row.get("embedding")
                    if type(index) is not int or not 0 <= index < len(ordered) or index in seen:
                        raise RunError("OpenRouter returned invalid embedding indexes")
                    seen.add(index)
                    ordered[index] = vector
                if any(vector is None for vector in ordered):
                    raise RunError("OpenRouter omitted an embedding vector")
                usage = response.get("usage")
                return text_batch, ordered, usage

            results: Iterator[tuple[list[str], list[Any], Any]]
            if self.options["concurrency"] == 1:
                results = map(embed, batches)
                pool = None
            else:
                pool = ThreadPoolExecutor(max_workers=self.options["concurrency"])
                results = pool.map(embed, batches)
            try:
                for text_batch, vectors, usage in results:
                    if isinstance(usage, dict):
                        tokens = usage.get("prompt_tokens", 0)
                        if type(tokens) is int and tokens >= 0:
                            statistics["input_tokens"] += tokens
                        cost = usage.get("cost")
                        if (
                            not isinstance(cost, bool)
                            and isinstance(cost, (int, float))
                            and math.isfinite(cost)
                            and cost >= 0
                        ):
                            statistics["reported_cost"] = (
                                statistics["reported_cost"] or 0.0
                            ) + float(cost)
                    for text, value in zip(text_batch, vectors, strict=True):
                        vector, norm = validate_vector(
                            value, dimensions, provider_name="OpenRouter"
                        )
                        dimensions = len(vector)
                        self.vectors[text] = (
                            self.numpy.asarray(vector) if self.numpy is not None else vector,
                            norm,
                        )
                        if cache:
                            staged[cache_keys[text]] = vector
            finally:
                if pool:
                    pool.shutdown(wait=True, cancel_futures=True)
            if cache:
                for cache_key, vector in staged.items():
                    cache.put(cache_key, vector)
        except BaseException:
            self.vectors.clear()
            raise
        finally:
            if cache:
                cache.close()
        return self

    def payload(self, texts):
        """Build one bounded OpenRouter request with an explicit model and input batch."""
        body = {"model": self.model, "input": texts}
        if self.options.get("dimensions") is not None:
            body["dimensions"] = self.options["dimensions"]
        return body

    def score(self, left, right):
        """Compute native cosine over prepared vectors without provider access."""
        a, norm_a = self.vectors[left]
        b, norm_b = self.vectors[right]
        if len(a) != len(b):
            raise RunError("OpenRouter embedding dimensions differ")
        dot = (
            float(self.numpy.dot(a, b))
            if self.numpy is not None
            else math.fsum(x * y for x, y in zip(a, b, strict=True))
        )
        return bounded_cosine(dot / (norm_a * norm_b))

    def close(self):
        """Release run-local vectors; persistent cache rows remain reusable."""
        self.vectors.clear()
