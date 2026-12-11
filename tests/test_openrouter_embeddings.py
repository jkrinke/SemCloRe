"""OpenRouter embedding adapter contract, cache identity and product integration."""

import json
from unittest.mock import patch

import pytest

from semclore.cli import parser
from semclore.config import load_config
from semclore.engine import detect
from semclore.measures import available
from semclore.models import ConfigError, RunContext, RunError, Snippet
from semclore.openrouter_embeddings import OpenRouterEmbeddingMeasure

MODEL = "qwen/qwen3-embedding-8b"


def measure(**options):
    selected = OpenRouterEmbeddingMeasure()
    selected.validate_config(
        {"model": MODEL, "api_key": "test-key", "cache_directory": "", **options}
    )
    return selected


def snippets(*texts):
    return [Snippet(str(index), "python", text) for index, text in enumerate(texts)]


class Provider:
    def __init__(self, *, bad=None):
        self.calls = []
        self.bad = bad

    def request(self, path, body=None):
        self.calls.append((path, body))
        assert path == "/embeddings"
        assert body["model"] == MODEL
        response = {
            "model": MODEL,
            "data": [
                {"index": index, "embedding": [1.0, float(index)]}
                for index, _ in enumerate(body["input"])
            ],
            "usage": {"prompt_tokens": 17, "total_tokens": 17, "cost": 0.0001},
        }
        if self.bad == "model":
            response["model"] = "different/model"
        elif self.bad == "duplicate-index":
            response["data"][1]["index"] = 0
        elif self.bad == "count":
            response["data"].pop()
        elif self.bad == "vector":
            response["data"][0]["embedding"] = [float("nan")]
        return response


def test_openrouter_batches_deduplicates_and_scores_locally():
    provider, context = Provider(), RunContext({})
    selected = measure(batch_size=2, dimensions=2)
    with patch(
        "semclore.openrouter_embeddings.HTTPClient", return_value=provider
    ) as client_factory:
        selected.prepare(snippets("alpha", "beta", "alpha"), context)
    client_args, client_kwargs = client_factory.call_args
    assert client_args[0] == "https://openrouter.ai/api/v1"
    assert client_args[1]["api_key"] == "test-key"
    assert client_kwargs["provider_name"] == "OpenRouter"
    assert provider.calls == [
        (
            "/embeddings",
            {"model": MODEL, "input": ["alpha", "beta"], "dimensions": 2},
        )
    ]
    assert selected.score("alpha", "beta") == pytest.approx(1 / 2**0.5)
    stats = context.statistics["openrouter-cosine"]
    assert stats["provider"] == "openrouter"
    assert stats["input_tokens"] == 17
    assert stats["reported_cost"] == pytest.approx(0.0001)
    assert stats["model_digest_verified"] is False
    selected.close()


@pytest.mark.parametrize("bad", ["model", "duplicate-index", "count", "vector"])
def test_openrouter_rejects_inconsistent_or_malformed_responses(bad):
    selected, context, provider = measure(), RunContext({}), Provider(bad=bad)
    with patch("semclore.openrouter_embeddings.HTTPClient", return_value=provider):
        with pytest.raises(RunError):
            selected.prepare(snippets("alpha", "beta"), context)
    assert selected.vectors == {}


def test_openrouter_requires_https_and_credentials_before_network():
    with pytest.raises(ConfigError, match="HTTPS"):
        measure(base_url="http://openrouter.ai/api/v1")
    selected = OpenRouterEmbeddingMeasure()
    selected.validate_config({"model": MODEL, "cache_directory": ""})
    with pytest.raises(ConfigError, match="api_key_env or api_key"):
        selected.prepare(snippets("alpha"), RunContext({}))


def test_openrouter_request_byte_limit_fails_without_transport():
    selected, context = measure(max_request_bytes=16), RunContext({})
    with patch("semclore.openrouter_embeddings.HTTPClient") as client_factory:
        with pytest.raises(RunError, match="max_request_bytes"):
            selected.prepare(snippets("a long source snippet"), context)
    client_factory.assert_called_once()
    client_factory.return_value.request.assert_not_called()


def test_openrouter_cache_identity_supports_cache_only_reuse(tmp_path):
    options = {
        "model": MODEL,
        "api_key": "test-key",
        "cache_directory": str(tmp_path / "vectors"),
        "cache_identity": "qwen-embedding-study-pinned-route",
    }
    first, online = OpenRouterEmbeddingMeasure(), RunContext({"config_directory": str(tmp_path)})
    first.validate_config(options)
    provider = Provider()
    with patch("semclore.openrouter_embeddings.HTTPClient", return_value=provider):
        first.prepare(snippets("alpha", "beta"), online)
    expected = first.score("alpha", "beta")
    first.close()

    offline, cache_context = (
        OpenRouterEmbeddingMeasure(),
        RunContext({"offline": True, "config_directory": str(tmp_path)}),
    )
    offline.validate_config({**options, "api_key": None})
    with patch(
        "semclore.openrouter_embeddings.HTTPClient",
        side_effect=AssertionError("offline mode must not construct a client"),
    ):
        offline.prepare(snippets("alpha", "beta"), cache_context)
    assert offline.score("alpha", "beta") == pytest.approx(expected)
    assert cache_context.statistics["openrouter-cosine"]["cache_hits"] == 2
    offline.close()


def test_openrouter_offline_requires_identity_and_complete_cache(tmp_path):
    selected = OpenRouterEmbeddingMeasure()
    selected.validate_config({"model": MODEL, "cache_directory": str(tmp_path)})
    with pytest.raises(RunError, match="requires cache_identity"):
        selected.prepare(snippets("alpha"), RunContext({"offline": True}))

    selected = OpenRouterEmbeddingMeasure()
    selected.validate_config(
        {
            "model": MODEL,
            "cache_identity": "explicit-route",
            "cache_directory": str(tmp_path / "empty"),
        }
    )
    with pytest.raises(RunError, match="cache is missing"):
        selected.prepare(snippets("alpha"), RunContext({"offline": True}))


def test_openrouter_is_a_registered_builtin_with_explicit_threshold(tmp_path, monkeypatch):
    assert "openrouter-cosine" in available()
    source = tmp_path / "source"
    source.mkdir()
    (source / "a.py").write_text("def a(): return 1\n")
    (source / "b.py").write_text("def b(): return 2\n")
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    config_file = tmp_path / "settings.toml"
    config_file.write_text(
        """
schema_version = 1
[input]
roots = ["source"]
[comparison]
unit = "file"
primary = "openrouter-cosine"
threshold = 0.5
[measures.openrouter-cosine]
model = "qwen/qwen3-embedding-8b"
api_key_env = "OPENROUTER_API_KEY"
""",
        encoding="utf-8",
    )
    config = load_config(
        parser().parse_args(["detect", "--config", str(config_file), "--output", "-"])
    )
    assert config.measure_options["openrouter-cosine"]["base_url"] == (
        "https://openrouter.ai/api/v1"
    )
    offline_config = load_config(
        parser().parse_args(["detect", "--config", str(config_file), "--offline", "--output", "-"])
    )
    assert "api_key_env" not in offline_config.measure_options["openrouter-cosine"]
    with pytest.raises(ConfigError, match="specify --threshold"):
        config_file.write_text(
            config_file.read_text().replace("threshold = 0.5\n", ""), encoding="utf-8"
        )
        load_config(parser().parse_args(["detect", "--config", str(config_file), "--output", "-"]))


def test_openrouter_primary_runs_through_detection_and_reports_provider(tmp_path, monkeypatch):
    source = tmp_path / "source"
    source.mkdir()
    (source / "a.py").write_text("def a(): return 1\n")
    (source / "b.py").write_text("def b(): return 2\n")
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    config_file = tmp_path / "settings.toml"
    config_file.write_text(
        """
[input]
roots = ["source"]
[extraction]
min_lines = 1
[comparison]
unit = "file"
primary = "openrouter-cosine"
threshold = 0.5
[measures.openrouter-cosine]
model = "qwen/qwen3-embedding-8b"
api_key_env = "OPENROUTER_API_KEY"
""",
        encoding="utf-8",
    )
    config = load_config(
        parser().parse_args(["detect", "--config", str(config_file), "--output", "-"])
    )
    provider = Provider()
    with patch("semclore.openrouter_embeddings.HTTPClient", return_value=provider):
        report = detect(config)
    assert len(report["pairs"]) == 1, report["statistics"]
    assert report["pairs"][0]["primary_score"] == pytest.approx(1 / 2**0.5)
    assert report["statistics"]["comparator_activity"]["openrouter-cosine"]["provider"] == (
        "openrouter"
    )
    assert all(path == "/embeddings" for path, _ in provider.calls)
    assert "test-key" not in json.dumps(report)


def test_openrouter_secondary_scores_accepted_pairs(tmp_path, monkeypatch):
    source = tmp_path / "source"
    source.mkdir()
    (source / "a.py").write_text("def a(): return 1\n")
    (source / "b.py").write_text("def b(): return 2\n")
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    config_file = tmp_path / "settings.toml"
    config_file.write_text(
        """
[input]
roots = ["source"]
[extraction]
min_lines = 1
[comparison]
unit = "file"
primary = "exact"
threshold = 0.0
secondary = ["openrouter-cosine"]
[measures.openrouter-cosine]
model = "qwen/qwen3-embedding-8b"
api_key_env = "OPENROUTER_API_KEY"
""",
        encoding="utf-8",
    )
    config = load_config(
        parser().parse_args(["detect", "--config", str(config_file), "--output", "-"])
    )
    provider = Provider()
    with patch("semclore.openrouter_embeddings.HTTPClient", return_value=provider):
        report = detect(config)
    assert len(report["pairs"]) == 1
    assert report["pairs"][0]["secondary_scores"]["openrouter-cosine"] == pytest.approx(1 / 2**0.5)
