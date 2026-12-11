"""Provider-contract, retry, persistence and real-server opt-in integration tests."""

import hashlib
import io
import json
import os
import urllib.error
from unittest.mock import Mock, patch

import pytest

from semclore.cache import VectorCache, manage_cache
from semclore.models import ConfigError, RunContext, RunError, Snippet
from semclore.ollama import HTTPClient, NoRedirect, OllamaMeasure, validate_vector


def measure(**options):
    """Use a deterministic, source-private default configuration in ordinary tests."""
    result = OllamaMeasure()
    result.validate_config(
        {"model": "demo", "cache_directory": "", "cosine_backend": "python", **options}
    )
    return result


def snippets(*texts):
    return [Snippet(str(index), "python", text) for index, text in enumerate(texts)]


class Provider:
    """Strict fake transport: requests are batched texts, never snippet pairs."""

    def __init__(self, digest="sha256:first"):
        self.calls = []
        self.digest = digest

    def request(self, path, body=None):
        self.calls.append((path, body))
        if path == "/api/tags":
            return {"models": [{"name": "demo:latest", "digest": self.digest}]}
        assert path == "/api/embed"
        assert body["truncate"] is False
        return {"model": "demo:latest", "embeddings": [[1, len(text)] for text in body["input"]]}


def test_dedup_batches_local_scoring_and_close():
    provider, context = Provider(), RunContext({})
    selected = measure(batch_size=2, concurrency=2)
    with patch("semclore.ollama.HTTPClient", return_value=provider):
        selected.prepare(snippets("one", "four", "one", "longest"), context)
    assert len(provider.calls) == 4
    assert [len(body["input"]) for path, body in provider.calls if path == "/api/embed"] == [2, 1]
    assert selected.score("one", "one") == pytest.approx(1)
    assert selected.score("one", "four") == pytest.approx(13 / (10 * 17) ** 0.5)
    assert context.statistics["ollama-cosine"]["unique_texts"] == 3
    selected.close()
    assert not selected.vectors


def test_embedding_secondary_full_detector_pipeline_and_lazy_gate(tmp_path):
    """Wire real config, registry, extraction, gating, provider and report provenance."""
    from semclore.cli import parser
    from semclore.config import load_config
    from semclore.engine import detect

    for name in ("a.py", "b.py"):
        (tmp_path / name).write_text("def increment(x): return x+1\n")
    arguments = [
        "detect",
        str(tmp_path),
        "--primary",
        "exact",
        "--threshold",
        "1",
        "--min-lines",
        "1",
        "--secondary",
        "ollama-cosine",
        "--secondary",
        "tfidf-cosine",
        "--ollama-model",
        "demo",
        "--embedding-cache",
        str(tmp_path / "cache"),
        "--ollama-model-digest",
        "sha256:first",
        "--output",
        "-",
    ]
    provider = Provider()
    with patch("semclore.ollama.HTTPClient", return_value=provider):
        report = detect(load_config(parser().parse_args(arguments)))
        assert report["pairs"][0]["secondary_scores"]["ollama-cosine"] == pytest.approx(1)
        assert report["pairs"][0]["secondary_scores"]["tfidf-cosine"] == pytest.approx(1)
        assert report["run"]["comparators"]["ollama-cosine"]["implementation"] in {
            "numpy",
            "python",
        }
        assert report["statistics"]["comparator_activity"]["ollama-cosine"]["unique_texts"] == 1
        assert len(provider.calls) == 3
        with patch("semclore.ollama.HTTPClient") as offline_client:
            offline = detect(load_config(parser().parse_args([*arguments, "--offline"])))
        offline_client.assert_not_called()
        assert offline["run"]["config"]["offline"] is True
        activity = offline["statistics"]["comparator_activity"]["ollama-cosine"]
        assert activity["offline"] and activity["cache_hits"] == 1
        assert offline["pairs"][0]["secondary_scores"]["ollama-cosine"] == pytest.approx(1)
        (tmp_path / "b.py").write_text("def distinct(y): return y-2\n")
        empty = detect(load_config(parser().parse_args(arguments)))
        assert not empty["pairs"]
        assert len(provider.calls) == 3


def test_cache_reuses_vectors_and_invalidates_model_identity(tmp_path):
    provider = Provider()
    options = {"cache_directory": str(tmp_path)}
    with patch("semclore.ollama.HTTPClient", return_value=provider):
        measure(**options).prepare(snippets("private method source", "second"), RunContext({}))
        context = RunContext({})
        measure(**options).prepare(snippets("second", "private method source"), context)
        assert context.statistics["ollama-cosine"]["cache_hits"] == 2
        assert len(provider.calls) == 5  # tags+embed+verification, then tags+verification
        provider.digest = "sha256:changed"
        measure(**options).prepare(snippets("second"), RunContext({}))
        assert len(provider.calls) == 8
    assert b"private method source" not in (tmp_path / "vectors.sqlite3").read_bytes()
    assert manage_cache(tmp_path)["entries"] == 3
    assert manage_cache(tmp_path, clear=True)["cleared"] == 3
    assert manage_cache(tmp_path)["entries"] == 0


def test_cache_refetches_vectors_with_pre_revision_key(tmp_path):
    text = "legacy cached source"
    key_data = {
        "text": hashlib.sha256(text.encode()).hexdigest(),
        "endpoint": "http://localhost:11434",
        "model": "demo",
        "identity": {"digest": "sha256:first", "explicit": None},
        "plugin_version": measure().metadata.version,
        "representation": None,
        "options": {"dimensions": None, "options": {"num_ctx": 16384}},
    }
    legacy_key = hashlib.sha256(json.dumps(key_data, sort_keys=True).encode()).hexdigest()
    cache = VectorCache(tmp_path)
    cache.put(legacy_key, [0, 1])
    cache.close()

    provider = Provider()
    selected = measure(cache_directory=str(tmp_path))
    context = RunContext({})
    with patch("semclore.ollama.HTTPClient", return_value=provider):
        selected.prepare(snippets(text), context)

    assert context.statistics["ollama-cosine"]["cache_hits"] == 0
    assert context.statistics["ollama-cosine"]["cache_misses"] == 1
    assert [path for path, _ in provider.calls] == ["/api/tags", "/api/embed", "/api/tags"]
    assert selected.vectors[text][0] == [1, len(text)]


def test_cache_corruption_is_discarded_and_refetched(tmp_path):
    provider = Provider()
    with patch("semclore.ollama.HTTPClient", return_value=provider):
        measure(cache_directory=str(tmp_path)).prepare(snippets("a"), RunContext({}))
        cache = VectorCache(tmp_path)
        with cache.connection:
            cache.connection.execute("UPDATE vectors SET checksum='broken'")
        cache.close()
        context = RunContext({})
        measure(cache_directory=str(tmp_path)).prepare(snippets("a"), context)
        assert context.statistics["ollama-cosine"]["cache_misses"] == 1
        cache = VectorCache(tmp_path)
        key = cache.connection.execute("SELECT key FROM vectors").fetchone()[0]
        cache.put(key, [0, 0])  # valid checksum, semantically invalid vector
        cache.close()
        measure(cache_directory=str(tmp_path)).prepare(snippets("a"), RunContext({}))
    assert len(provider.calls) == 9


@pytest.mark.parametrize("failure", ["changed", "missing", "offline", "bad-batch"])
@pytest.mark.parametrize("concurrency", [1, 2])
def test_failed_preparation_never_persists_new_vectors(tmp_path, failure, concurrency):
    provider = Provider()
    original = provider.request

    def request(path, body=None):
        if path == "/api/tags" and provider.calls:
            if failure == "offline":
                raise RunError("verification unavailable")
            if failure in ("changed", "missing"):
                provider.digest = "sha256:changed" if failure == "changed" else None
        result = original(path, body)
        if failure == "bad-batch" and path == "/api/embed" and body["input"] == ["second"]:
            result["embeddings"] = [[0, 0]]
        return result

    selected = measure(cache_directory=str(tmp_path), batch_size=1, concurrency=concurrency)
    with patch("semclore.ollama.HTTPClient.request", side_effect=request):
        with pytest.raises(RunError):
            selected.prepare(snippets("first", "second"), RunContext({}))
    assert not selected.vectors
    assert manage_cache(tmp_path)["entries"] == 0
    # Restoring the original tag must cause fresh requests, not reuse poisoned rows.
    provider.digest = "sha256:first"
    context = RunContext({})
    with patch("semclore.ollama.HTTPClient", return_value=provider):
        selected.prepare(snippets("first", "second"), context)
    assert context.statistics["ollama-cosine"]["cache_hits"] == 0
    assert manage_cache(tmp_path)["entries"] == 2


def test_cache_only_preparation_rechecks_identity(tmp_path):
    provider = Provider()
    with patch("semclore.ollama.HTTPClient", return_value=provider):
        measure(cache_directory=str(tmp_path)).prepare(snippets("first"), RunContext({}))
    selected = measure(cache_directory=str(tmp_path))
    with patch(
        "semclore.ollama.HTTPClient.request",
        side_effect=[
            {"models": [{"name": "demo:latest", "digest": "sha256:first"}]},
            {"models": []},
        ],
    ):
        with pytest.raises(RunError, match="identity changed"):
            selected.prepare(snippets("first"), RunContext({}))
    assert not selected.vectors


def test_offline_cache_only_uses_digest_pin_without_any_http(tmp_path):
    provider = Provider()
    with patch("semclore.ollama.HTTPClient", return_value=provider):
        measure(cache_directory=str(tmp_path)).prepare(snippets("cached source"), RunContext({}))
    provider.calls.clear()
    context = RunContext({"offline": True})
    selected = measure(cache_directory=str(tmp_path), expected_model_digest="sha256:first").prepare(
        snippets("cached source"), context
    )
    assert selected.score("cached source", "cached source") == pytest.approx(1)
    assert provider.calls == []
    assert context.statistics["ollama-cosine"]["cache_hits"] == 1
    assert context.statistics["ollama-cosine"]["cache_identity_mode"] == "expected_model_digest"


def test_offline_explicit_cache_identity_matches_online_population(tmp_path):
    provider = Provider()
    options = {"cache_directory": str(tmp_path), "cache_identity": "frozen-v1"}
    with patch("semclore.ollama.HTTPClient", return_value=provider):
        measure(**options).prepare(snippets("cached source"), RunContext({}))
    provider.calls.clear()
    context = RunContext({"offline": True})
    selected = measure(**options).prepare(snippets("cached source"), context)
    assert selected.score("cached source", "cached source") == pytest.approx(1)
    assert provider.calls == []
    assert context.statistics["ollama-cosine"]["cache_hits"] == 1
    assert context.statistics["ollama-cosine"]["model_digest_verified"] is False


def test_offline_cache_miss_fails_without_http_or_cache_mutation(tmp_path):
    context = RunContext({"offline": True})
    selected = measure(cache_directory=str(tmp_path), cache_identity="my-frozen-model-v1")
    with patch("semclore.ollama.HTTPClient") as client:
        with pytest.raises(RunError, match="Offline embedding cache is missing.*no network"):
            selected.prepare(snippets("not cached"), context)
    client.assert_not_called()
    assert not (tmp_path / "vectors.sqlite3").exists()


def test_offline_requires_stable_cache_identity_before_io(tmp_path):
    selected = measure(cache_directory=str(tmp_path))
    with patch("semclore.ollama.HTTPClient") as client:
        with pytest.raises(RunError, match="requires expected_model_digest or cache_identity"):
            selected.prepare(snippets("source"), RunContext({"offline": True}))
    client.assert_not_called()


def test_offline_readonly_cache_keeps_corrupt_rows_unchanged(tmp_path):
    provider = Provider()
    with patch("semclore.ollama.HTTPClient", return_value=provider):
        measure(cache_directory=str(tmp_path)).prepare(snippets("source"), RunContext({}))
    cache = VectorCache(tmp_path)
    with cache.connection:
        cache.connection.execute("UPDATE vectors SET checksum='bad'")
    cache.close()
    before = (tmp_path / "vectors.sqlite3").read_bytes()
    selected = measure(cache_directory=str(tmp_path), expected_model_digest="sha256:first")
    with patch("semclore.ollama.HTTPClient") as client:
        with pytest.raises(RunError, match="missing 1 required vector"):
            selected.prepare(snippets("source"), RunContext({"offline": True}))
    client.assert_not_called()
    assert (tmp_path / "vectors.sqlite3").read_bytes() == before


def test_cache_schema_invalid_payload_and_missing(tmp_path):
    assert manage_cache(tmp_path) == {"exists": False, "entries": 0, "cleared": 0}
    cache = VectorCache(tmp_path)
    cache.put("good", [1, 2])
    assert cache.get("good") == [1, 2]
    assert cache.get("missing") is None
    import hashlib

    for payload in ("{}", "broken"):
        with cache.connection:
            cache.connection.execute(
                "UPDATE vectors SET payload=?, checksum=?",
                (payload, hashlib.sha256(payload.encode()).hexdigest()),
            )
        assert cache.get("good") is None
        cache.put("good", [1])
    with cache.connection:
        cache.connection.execute("UPDATE metadata SET version=99")
    cache.close()
    with pytest.raises(RunError, match="schema"):
        VectorCache(tmp_path)
    with pytest.raises(RunError, match="schema"):
        manage_cache(tmp_path)
    (tmp_path / "vectors.sqlite3").write_bytes(b"not sqlite")
    with pytest.raises(RunError, match="Cannot use"):
        manage_cache(tmp_path)


def test_identity_unavailable_disables_reuse_but_explicit_identity_allows_it(tmp_path):
    provider = Provider(None)
    with patch("semclore.ollama.HTTPClient", return_value=provider):
        context = RunContext({"config_directory": str(tmp_path)})
        measure(cache_directory="relative").prepare(snippets("a"), context)
        assert not (tmp_path / "relative").exists()
        assert context.diagnostics
        measure(cache_directory="relative", cache_identity="immutable-v1").prepare(
            snippets("a"), context
        )
        assert (tmp_path / "relative/vectors.sqlite3").exists()


def test_tags_endpoint_failure_is_compatible_with_embed_only_proxy():
    provider = Provider()
    original = provider.request

    def request(path, body=None):
        if path == "/api/tags":
            raise RunError("tags unsupported")
        return original(path, body)

    with patch("semclore.ollama.HTTPClient.request", side_effect=request):
        selected = measure().prepare(snippets("a"), RunContext({}))
    assert selected.score("a", "a") == pytest.approx(1)


@pytest.mark.parametrize(
    "result",
    [
        {"model": "wrong", "embeddings": [[1, 2]]},
        {"model": "demo", "embeddings": []},
        {"model": "demo", "embeddings": None},
        {"model": "demo", "embeddings": [[0, 0]]},
        {"model": "demo", "embeddings": [[1, 2, 3]]},
    ],
)
def test_provider_contract_failures(result):
    selected = measure(dimensions=2)
    with patch("semclore.ollama.HTTPClient.request", side_effect=[{}, result]):
        with pytest.raises(RunError):
            selected.prepare(snippets("a"), RunContext({}))


def test_empty_corpus_no_network_and_oversize_input_no_truncation():
    with patch("semclore.ollama.HTTPClient") as client:
        measure().prepare([], RunContext({}))
        client.assert_not_called()
    with patch("semclore.ollama.HTTPClient.request", return_value={}):
        with pytest.raises(RunError, match="no truncation"):
            measure(max_request_bytes=1).prepare(snippets("a"), RunContext({}))


def test_request_byte_budget_splits_batches():
    selected = measure()
    size = len(json.dumps(selected.payload(["first"]), ensure_ascii=False).encode())
    selected = measure(max_request_bytes=size)
    provider = Provider()
    with patch("semclore.ollama.HTTPClient", return_value=provider):
        selected.prepare(snippets("first", "other"), RunContext({}))
    assert len(provider.calls) == 4


@pytest.mark.parametrize(
    "value", [None, [], [0], [True], ["1"], [float("nan")], [float("inf")], [10**1000], [1e308]]
)
def test_vectors_fail_explicitly(value):
    with pytest.raises(RunError):
        validate_vector(value)


@pytest.mark.parametrize(
    "options",
    [
        {},
        {"model": ""},
        {"model": 2},
        {"model": "d", "unknown": 1},
        {"base_url": "file:///tmp/model"},
        {"base_url": "http://user:pass@host"},
        {"base_url": "http://host:bad"},
        {"base_url": []},
        {"batch_size": False},
        {"batch_size": 0},
        {"concurrency": 33},
        {"max_retries": -1},
        {"timeout_seconds": 0},
        {"timeout_seconds": float("nan")},
        {"truncate": True},
        {"dimensions": 0},
        {"options": []},
        {"cache_directory": 3},
        {"api_key_env": "SEMCLORE_MISSING_TEST_SECRET"},
        {"cosine_backend": "wrong"},
        {"options": {"temperature": float("nan")}},
    ],
)
def test_option_validation(options):
    selected = OllamaMeasure()
    base = {} if not options or set(options) == {"model"} else {"model": "demo"}
    with pytest.raises(ConfigError):
        selected.validate_config({**base, **options})


def test_api_key_environment_url_and_numpy(monkeypatch):
    monkeypatch.setenv("SEMCLORE_TEST_SECRET", "private")
    selected = measure(api_key_env="SEMCLORE_TEST_SECRET", base_url="http://localhost:11434/api/")
    assert selected.options["api_key"] == "private"
    assert selected.base_url == "http://localhost:11434"
    provider = Provider()
    with patch("semclore.ollama.HTTPClient", return_value=provider):
        selected = measure(cosine_backend="numpy").prepare(snippets("a", "bb"), RunContext({}))
    assert selected.metadata.implementation == "numpy"
    assert selected.score("a", "bb") == pytest.approx(3 / 10**0.5)
    selected.vectors["bb"] = ([1, 2, 3], 1)
    with pytest.raises(RunError, match="dimensions"):
        selected.score("a", "bb")


def transport(**options):
    selected, context = measure(**options), RunContext({})
    statistics = {"http_attempts": 0, "retries": 0}
    return HTTPClient(selected.base_url, selected.options, context, statistics)


def test_http_request_payload_credentials_and_redirect_policy():
    client = transport(api_key="secret")
    client.opener = Mock()
    client.opener.open.return_value = io.BytesIO(b'{"embeddings": [[1]]}')
    assert client.request("/api/embed", {"input": ["é"]}) == {"embeddings": [[1]]}
    request = client.opener.open.call_args.args[0]
    assert request.get_method() == "POST"
    assert request.get_header("Authorization") == "Bearer secret"
    assert json.loads(request.data) == {"input": ["é"]}
    assert NoRedirect().redirect_request(None, None, 302, "", {}, "http://other") is None


@pytest.mark.parametrize(
    "failure",
    [
        urllib.error.URLError("blocked"),
        TimeoutError(),
        OSError("offline"),
        urllib.error.HTTPError(
            "http://localhost", 503, "unavailable", {"Retry-After": "invalid"}, None
        ),
        urllib.error.HTTPError("http://localhost", 429, "busy", {"Retry-After": "0"}, None),
    ],
)
def test_transport_retry_and_recovery(failure):
    client = transport(max_retries=1)
    client.context.cancelled.wait = Mock(return_value=False)
    client.opener = Mock()
    client.opener.open.side_effect = [failure, io.BytesIO(b"{}")]
    assert client.request("/api/embed", {}) == {}
    assert client.statistics == {"http_attempts": 2, "retries": 1}
    client.context.cancelled.wait.assert_called_once()


@pytest.mark.parametrize("payload", [b"[]", b"not json", b"\xff", b"{}" * 10])
def test_transport_invalid_responses(payload):
    client = transport(max_response_bytes=10)
    client.opener = Mock()
    client.opener.open.return_value = io.BytesIO(payload)
    with pytest.raises(RunError):
        client.request("/api/tags")


def test_transport_permanent_errors_exhaustion_and_cancellation():
    for failure in (urllib.error.HTTPError("x", 400, "bad", {}, None), OSError("offline")):
        client = transport(max_retries=0)
        client.opener = Mock()
        client.opener.open.side_effect = failure
        with pytest.raises(RunError):
            client.request("/api/tags")
    client.context.cancelled.set()
    with pytest.raises(RunError, match="cancelled"):
        client.request("/api/tags")
    client = transport()
    client.opener = Mock()
    client.opener.open.side_effect = OSError("offline")
    client.context.cancelled.wait = Mock(return_value=True)
    with pytest.raises(RunError, match="cancelled"):
        client.request("/api/tags")


@pytest.mark.live
@pytest.mark.skipif(
    not os.environ.get("SEMCLORE_TEST_OLLAMA_MODEL"), reason="explicit live model required"
)
def test_live_ollama():
    """Run externally when enabled; never pull models or assume a model alias."""
    selected = measure(
        model=os.environ["SEMCLORE_TEST_OLLAMA_MODEL"],
        base_url=os.environ.get("SEMCLORE_TEST_OLLAMA_URL", "http://localhost:11434"),
    )
    selected.prepare(
        snippets("def increment(x): return x + 1", "def decrement(x): return x - 1"), RunContext({})
    )
    assert selected.score(
        "def increment(x): return x + 1", "def increment(x): return x + 1"
    ) == pytest.approx(1)
    assert (
        -1
        <= selected.score("def increment(x): return x + 1", "def decrement(x): return x - 1")
        <= 1
    )
    selected.close()
