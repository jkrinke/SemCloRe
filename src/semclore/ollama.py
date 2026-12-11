"""Prepare remote embeddings once and compute pairwise cosine locally.

Provider access is explicit and uses bounded HTTP requests to the configured URL.
Text deduplication reduces embedding requests without merging source occurrences.
Immutable model identity, options and representation qualify persistent cache
keys. Preparation validates every vector and closes cache/worker resources on
failure. Pair scoring performs no I/O; unavailable embeddings are execution errors,
never fabricated zero similarities. Source is neither chunked nor truncated.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import urllib.error
import urllib.request
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from importlib import metadata
from pathlib import Path
from threading import Lock
from typing import Any
from urllib.parse import urlsplit

from semclore.cache import VectorCache
from semclore.measures import bounded_cosine
from semclore.models import ConfigError, MeasureMetadata, RunContext, RunError


class NoRedirect(urllib.request.HTTPRedirectHandler):
    """A configured provider cannot silently forward source to another endpoint."""

    def redirect_request(self, request, file, code, message, headers, new_url):
        """Refuse implicit redirects that could forward source or authorization headers."""
        return None


class HTTPClient:
    """Small explicit HTTP transport; no model pulls, telemetry, or provider fallback."""

    def __init__(
        self,
        base_url,
        options,
        context,
        statistics,
        *,
        operation="Embedding preparation",
        provider_name="Ollama",
    ):
        """Create the bounded transport and synchronize shared request counters."""
        self.base_url, self.options, self.context = base_url, options, context
        self.statistics = statistics
        self.operation = operation
        self.provider_name = provider_name
        self.lock = Lock()
        self.opener = urllib.request.build_opener(NoRedirect())

    def request(self, path: str, body: dict | None = None) -> dict:
        """Perform one bounded JSON request with explicitly limited retries.

        body=None issues a discovery GET; otherwise serialize a POST. Bound response size
        before parsing JSON. Retry only transient transport/429/5xx failures and honor
        cancellation during backoff. Do not expose response bodies or configured secrets
        in diagnostics, since a provider can echo submitted source text.
        """
        data = None if body is None else json.dumps(body, ensure_ascii=False).encode("utf-8")
        headers = {"Content-Type": "application/json", "Accept": "application/json"}
        if self.options.get("api_key"):
            headers["Authorization"] = "Bearer " + self.options["api_key"]
        request = urllib.request.Request(self.base_url + path, data=data, headers=headers)
        for attempt in range(self.options["max_retries"] + 1):
            if self.context.cancelled.is_set():
                raise RunError(f"{self.operation} cancelled")
            with self.lock:
                self.statistics["http_attempts"] += 1
            try:
                # Scheme and credentials were validated before this opener is constructed.
                with self.opener.open(request, timeout=self.options["timeout_seconds"]) as response:  # nosec B310
                    payload = response.read(self.options["max_response_bytes"] + 1)
                if len(payload) > self.options["max_response_bytes"]:
                    raise RunError(f"{self.provider_name} response exceeds max_response_bytes")
                result = json.loads(payload)
                if not isinstance(result, dict):
                    raise RunError(f"{self.provider_name} returned a non-object response")
                return result
            except urllib.error.HTTPError as error:
                retry = error.code == 429 or 500 <= error.code < 600
                try:
                    retry_after = min(30.0, max(0.0, float(error.headers.get("Retry-After", "0"))))
                except (ValueError, AttributeError):
                    retry_after = 0.0
                message = (
                    f"{self.provider_name} HTTP {error.code}; "
                    "check endpoint, model, context window and options"
                )
                error.close()
            except (urllib.error.URLError, TimeoutError, ConnectionError, OSError):
                retry, retry_after = True, 0.0
                message = f"Cannot reach {self.provider_name} within the configured timeout"
            except (ValueError, UnicodeError) as error:
                raise RunError(f"{self.provider_name} returned invalid JSON") from error
            if not retry or attempt == self.options["max_retries"]:
                raise RunError(message)
            with self.lock:
                self.statistics["retries"] += 1
            if self.context.cancelled.wait(max(retry_after, min(5.0, 0.25 * 2**attempt))):
                raise RunError(f"{self.operation} cancelled")
        raise RunError("Exhausted embedding retries")


def validate_vector(
    value, dimensions: int | None = None, *, provider_name: str = "Ollama"
) -> tuple[list[float], float]:
    """Return a finite, nonzero vector and its norm after semantic validation.

    Require an exact dimension when known and reject booleans as numeric components.
    The same check protects network responses and checksum-valid cached payloads;
    a valid JSON/checksum alone cannot establish a usable embedding.
    """
    if (
        not isinstance(value, list)
        or not value
        or (dimensions is not None and len(value) != dimensions)
    ):
        raise RunError(f"{provider_name} vector has invalid or inconsistent dimensions")
    if any(isinstance(item, bool) or not isinstance(item, (int, float)) for item in value):
        raise RunError(f"{provider_name} vector contains nonfinite or nonnumeric values")
    try:
        vector = [float(item) for item in value]
        if not all(math.isfinite(item) for item in vector):
            raise ValueError("nonfinite component")
        norm = math.sqrt(math.fsum(item * item for item in vector))
    except (ValueError, OverflowError) as error:
        raise RunError(
            f"{provider_name} vector contains nonfinite or overflowing values"
        ) from error
    if not norm or not math.isfinite(norm):
        raise RunError(f"{provider_name} cosine is undefined for a zero or overflowing vector")
    return vector, norm


class OllamaMeasure:
    """Prepare each distinct snippet once; pair scoring never contacts the provider."""

    metadata = MeasureMetadata("ollama-cosine", "similarity", -1, 1)

    def validate_config(self, options):
        """Validate provider identity, network bounds and vector options before I/O.

        Select an explicitly installed model and an HTTP(S) endpoint without embedded
        credentials/query/fragment. Reject truncation and invalid dimensions, concurrency
        or JSON options. Resolve the optional local cosine backend without loading a
        remote model; validation itself neither scans source nor contacts the provider.
        """
        allowed = {
            "base_url",
            "model",
            "expected_model_digest",
            "batch_size",
            "timeout_seconds",
            "max_retries",
            "truncate",
            "dimensions",
            "keep_alive",
            "options",
            "cache_directory",
            "cache_identity",
            "api_key",
            "api_key_env",
            "max_request_bytes",
            "max_response_bytes",
            "concurrency",
            "cosine_backend",
        }
        if set(options) - allowed:
            raise ConfigError("Unknown ollama-cosine option")
        self.options = {
            "base_url": "http://localhost:11434",
            "batch_size": 32,
            "timeout_seconds": 600,
            "max_retries": 2,
            "truncate": False,
            "options": {"num_ctx": 16384},
            "max_request_bytes": 1_000_000,
            "max_response_bytes": 32_000_000,
            "concurrency": 1,
            "cache_directory": ".semclore-cache",
            **options,
        }
        model = self.options.get("model")
        if not isinstance(model, str) or not model.strip():
            raise ConfigError("ollama-cosine requires an explicitly installed model")
        self.model: str = model
        self.metadata = type(self).metadata
        url = self.options["base_url"]
        try:
            parsed = urlsplit(url)
            if (
                parsed.scheme not in {"http", "https"}
                or not parsed.hostname
                or parsed.username
                or parsed.password
                or parsed.query
                or parsed.fragment
            ):
                raise ValueError("invalid provider URL")
            port = parsed.port
            if port == 0:
                raise ValueError("invalid provider port")
        except (ValueError, TypeError) as error:
            raise ConfigError(
                "Ollama base_url must be an HTTP(S) endpoint without credentials/query"
            ) from error
        self.base_url = url.rstrip("/")
        if self.base_url.endswith("/api"):
            self.base_url = self.base_url[:-4]
        for key in ("batch_size", "max_request_bytes", "max_response_bytes", "concurrency"):
            if type(self.options[key]) is not int or self.options[key] < 1:
                raise ConfigError(f"Ollama {key} must be a positive integer")
        if self.options["concurrency"] > 32:
            raise ConfigError("Ollama concurrency cannot exceed 32")
        retries = self.options["max_retries"]
        if type(retries) is not int or not 0 <= retries <= 10:
            raise ConfigError("Ollama max_retries must be between 0 and 10")
        timeout = self.options["timeout_seconds"]
        if (
            isinstance(timeout, bool)
            or not isinstance(timeout, (int, float))
            or not math.isfinite(timeout)
            or timeout <= 0
        ):
            raise ConfigError("Ollama timeout_seconds must be positive and finite")
        if self.options["truncate"] is not False:
            raise ConfigError("Silent embedding truncation is disabled; truncate must be false")
        dimensions = self.options.get("dimensions")
        if dimensions is not None and (type(dimensions) is not int or dimensions < 1):
            raise ConfigError("Ollama dimensions must be a positive integer")
        if not isinstance(self.options.get("options", {}), dict):
            raise ConfigError("Ollama options must be a JSON object")
        for key in (
            "cache_directory",
            "cache_identity",
            "keep_alive",
            "api_key",
            "api_key_env",
            "expected_model_digest",
        ):
            if (
                key in self.options
                and self.options[key] is not None
                and not isinstance(self.options[key], str)
            ):
                raise ConfigError(f"Ollama {key} must be a string")
        for key in ("cache_identity", "expected_model_digest"):
            if (
                key in self.options
                and self.options[key] is not None
                and not self.options[key].strip()
            ):
                raise ConfigError(f"Ollama {key} must be nonblank")
        if self.options.get("api_key_env"):
            secret = os.environ.get(self.options["api_key_env"])
            if not secret:
                raise ConfigError("Configured Ollama API key environment variable is unset")
            self.options["api_key"] = secret
        try:
            json.dumps(self.options, allow_nan=False)
        except (TypeError, ValueError) as error:
            raise ConfigError("Ollama options must be finite JSON-compatible values") from error
        backend = self.options.get("cosine_backend", "auto")
        if backend not in ("auto", "python", "numpy"):
            raise ConfigError("cosine_backend must be auto, python or numpy")
        self.numpy = None
        if backend != "python":
            try:
                import numpy

                self.numpy = numpy
                self.metadata = replace(
                    self.metadata,
                    implementation="numpy",
                    implementation_version=metadata.version("numpy"),
                )
            except ImportError as error:
                if backend == "numpy":
                    raise ConfigError("NumPy is not installed") from error

    def prepare(self, corpus, context):
        """Create one validated vector for each distinct comparison string.

        Resolve a digest for cache qualification and enforce any expected model pin before
        embedding. Validate cached vectors, batch remaining texts by count and serialized
        request bytes, and retain request/result order under bounded concurrency. A single
        oversized or rejected snippet fails preparation: production does not silently
        truncate, chunk or drop it. Cache handles and workers close on every path.
        """
        self.vectors = {}
        statistics: dict[str, Any] = {
            "http_attempts": 0,
            "retries": 0,
            "cache_hits": 0,
            "cache_misses": 0,
            "unique_texts": len({item.text for item in corpus}),
            "batches": 0,
            "model": self.model,
            "model_digest": None,
            "model_digest_verified": False,
            "offline": bool(context.config.get("offline", False)),
            "persistent_cache": False,
        }
        context.statistics[self.metadata.id] = statistics
        if not corpus:
            return self
        offline = bool(context.config.get("offline", False))
        expected_digest = self.options.get("expected_model_digest")
        cache_identity = self.options.get("cache_identity")
        if offline and not (expected_digest or cache_identity):
            raise RunError(
                "Offline embedding reuse requires expected_model_digest or cache_identity; "
                "no network request was made"
            )
        client = None if offline else HTTPClient(self.base_url, self.options, context, statistics)
        model_names = {
            self.model,
            self.model if ":" in self.model.rsplit("/", 1)[-1] else self.model + ":latest",
        }

        def discover_digest():
            """Read the current catalogue identity without treating a name as a pin."""
            if client is None:
                raise RunError("Offline mode cannot discover a live model digest")
            tags = client.request("/api/tags").get("models", [])
            if isinstance(tags, list):
                return next(
                    (
                        item.get("digest")
                        for item in tags
                        if isinstance(item, dict)
                        and item.get("name", item.get("model")) in model_names
                        and isinstance(item.get("digest"), str)
                        and item["digest"]
                    ),
                    None,
                )
            return None

        if offline:
            statistics["model_digest"] = expected_digest
            statistics["cache_identity_mode"] = (
                "expected_model_digest" if expected_digest else "explicit cache_identity"
            )
        else:
            try:
                statistics["model_digest"] = discover_digest()
            except RunError:
                # Embed-only proxies may omit discovery. A mutable name is not a cache identity.
                pass
        if not offline and expected_digest and statistics["model_digest"] != expected_digest:
            raise RunError(
                "Embedding model digest differs from the calibrated/pinned model; "
                "use the calibrated model or an explicit --threshold without a digest pin"
            )
        # An explicit cache identity replaces mutable discovered identity unless a
        # digest is separately pinned. A pin always remains part of the cache key.
        identity = {
            "digest": (
                expected_digest
                if expected_digest
                else None
                if cache_identity
                else statistics["model_digest"]
            ),
            "explicit": cache_identity,
        }
        cache = None
        if any(identity.values()) and self.options.get("cache_directory"):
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
                        "Ollama immutable model identity unavailable; "
                        "persistent vector reuse disabled"
                    ),
                }
            )
        dimensions = self.options.get("dimensions")
        pending = []
        keys = {}
        staged = {}
        try:
            for text in dict.fromkeys(item.text for item in corpus):
                # Transport scheduling does not affect a vector; text, model,
                # endpoint, representation and vector options do. Hash plaintext
                # before persisting keys; reports are a separate source-bearing artifact.
                key_data = {
                    "text": hashlib.sha256(text.encode()).hexdigest(),
                    "endpoint": self.base_url,
                    "model": self.model,
                    "identity": identity,
                    "plugin_version": self.metadata.version,
                    "identity_check_version": 1,
                    "representation": context.config.get("representation"),
                    "options": {key: self.options.get(key) for key in ("dimensions", "options")},
                }
                key = hashlib.sha256(json.dumps(key_data, sort_keys=True).encode()).hexdigest()
                keys[text] = key
                value = cache.get(key) if cache else None
                if value is not None:
                    try:
                        vector, norm = validate_vector(value, dimensions)
                        dimensions = len(vector)
                        self.vectors[text] = (
                            self.numpy.asarray(vector) if self.numpy is not None else vector,
                            norm,
                        )
                        statistics["cache_hits"] += 1
                        continue
                    except RunError:
                        if cache is not None:
                            cache.delete(key)
                pending.append(text)
                statistics["cache_misses"] += 1
            if offline and pending:
                raise RunError(
                    f"Offline embedding cache is missing {len(pending)} required vector(s); "
                    "no network request was made"
                )
            # Enforce both limits on serialized UTF-8 requests. A single oversized
            # unit cannot be made safe by reducing the number of texts in a batch.
            batches = []
            batch: list[str] = []
            for text in pending:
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
                        "One snippet exceeds Ollama max_request_bytes; "
                        "no truncation/chunking performed"
                    )
                batch.append(text)
            if batch:
                batches.append(batch)
            statistics["batches"] = len(batches)

            def embed(batch):
                """Submit one prebounded batch, retaining its input order for vector association."""
                if client is None:
                    raise RunError("Offline embedding preparation cannot send requests")
                return batch, client.request("/api/embed", self.payload(batch))

            # Workers perform HTTP only. Consume results in input order and write
            # SQLite from this owning thread rather than sharing its connection.
            results: Iterator
            if self.options["concurrency"] == 1:
                results = map(embed, batches)
                pool = None
            else:
                pool = ThreadPoolExecutor(max_workers=self.options["concurrency"])
                results = pool.map(embed, batches)
            try:
                for batch, result in results:
                    if result.get("model") not in model_names:
                        raise RunError("Ollama returned an inconsistent model identity")
                    values = result.get("embeddings")
                    if not isinstance(values, list) or len(values) != len(batch):
                        raise RunError("Ollama embedding count does not match the requested batch")
                    for text, value in zip(batch, values, strict=True):
                        vector, norm = validate_vector(value, dimensions)
                        dimensions = len(vector)
                        self.vectors[text] = (
                            self.numpy.asarray(vector) if self.numpy is not None else vector,
                            norm,
                        )
                        if cache:
                            staged[keys[text]] = vector
            finally:
                if pool:
                    pool.shutdown(wait=True, cancel_futures=True)
            if not offline and statistics["model_digest"] is not None:
                # A successful initial discovery makes verification mandatory, even
                # for cache-only preparation. Failure must not downgrade to a proxy.
                if discover_digest() != statistics["model_digest"]:
                    raise RunError("Embedding model identity changed during preparation")
                statistics["model_digest_verified"] = True
            if cache:
                for key, vector in staged.items():
                    cache.put(key, vector)
        except BaseException:
            self.vectors.clear()
            raise
        finally:
            if cache:
                cache.close()
        return self

    def payload(self, texts):
        """Build the exact vector-affecting request, independent of batching retries.

        The model is always explicit and truncate is always false. Keep dimensions and
        provider options stable across retries and cache keys; batch size/concurrency
        control transport rather than the meaning of a vector.
        """
        return {
            "model": self.model,
            "input": texts,
            "truncate": False,
            **{
                key: self.options[key]
                for key in ("dimensions", "keep_alive", "options")
                if key in self.options
            },
        }

    def score(self, left, right):
        """Compute native cosine from prepared vectors with no provider access.

        Both texts must have been prepared successfully. Check matching dimensions, use
        the configured Python/NumPy dot product and clamp only floating-point roundoff.
        The result remains a similarity in [-1,1], not a converted distance or decision.
        """
        a, norm_a = self.vectors[left]
        b, norm_b = self.vectors[right]
        if len(a) != len(b):
            raise RunError("Embedding dimensions differ")
        dot = (
            float(self.numpy.dot(a, b))
            if self.numpy is not None
            else math.fsum(x * y for x, y in zip(a, b, strict=True))
        )
        value = dot / (norm_a * norm_b)
        return bounded_cosine(value)

    def close(self):
        """Release in-memory vectors after scoring; persistent cache stays reusable."""
        self.vectors.clear()


def list_models(base_url: str = "http://localhost:11434", timeout_seconds: float = 10) -> dict:
    """Query installed names and digests without loading, embedding or pulling a model."""
    transport_config = OllamaMeasure()
    # Discovery uses the same URL validation and transport bounds; the model value
    # is never sent to /api/tags and does not select or load a model on the server.
    transport_config.validate_config(
        {
            "model": "discovery-only",
            "base_url": base_url,
            "timeout_seconds": timeout_seconds,
            "max_retries": 0,
            "cosine_backend": "python",
        }
    )
    return HTTPClient(
        transport_config.base_url,
        transport_config.options,
        RunContext({}),
        {"http_attempts": 0, "retries": 0},
    ).request("/api/tags")
