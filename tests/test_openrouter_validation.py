"""JEV gateway identity, native primitives and fail-fast annotation contracts."""

import copy
import io
import json
import urllib.error
from dataclasses import replace
from unittest.mock import Mock, patch

import pytest

from semclore.cli import parser
from semclore.config import load_config
from semclore.decision_providers import DEFAULT_JEV, JEV_RELEASES, OpenRouterJev
from semclore.engine import detect, resolved_config
from semclore.html_report import render_html
from semclore.models import ConfigError, RunContext, RunError
from semclore.timing import PhaseTimer
from semclore.validation import DecisionValidator
from tests.test_typed_validation import Typed
from tests.test_validation import Decisions, config_for, reviewer, source

# Independent expected wire identities: do not derive fixtures from the product registry.
OTHER_MODELS = {
    "liquid/d1-ultra": ("liquid", "Liquid", "liquid/d1-ultra-20261015"),
    "liquid/d1.1": ("liquid", "Liquid", "liquid/d1.1-20261027"),
    "inception/mercury-decide": ("inception", "Inception", "inception/mercury-decide-20260930"),
    "perplexity/pplx-decider-v1.2": (
        "perplexity",
        "Perplexity",
        "perplexity/pplx-decider-v1.2-20261016",
    ),
    "perplexity/pplx-decider-flash-v1.2": (
        "perplexity",
        "Perplexity",
        "perplexity/pplx-decider-flash-v1.2-20261016",
    ),
}


class Gateway:
    """Only native Decisions requests are available; discovery/chat/pull are forbidden."""

    def __init__(self, kind="choice", choice="clone"):
        self.native = Decisions({"demo": choice}) if kind == "choice" else Typed(kind)
        self.calls = []
        self.overrides = {}

    def request(self, path, body=None):
        assert path == OpenRouterJev.path
        self.calls.append((path, copy.deepcopy(body)))
        model = body["model"]
        slug, name, identity = OTHER_MODELS.get(
            model, ("typesafe", "TypeSafe", JEV_RELEASES.get(model))
        )
        assert body["provider"] == {"only": [slug], "allow_fallbacks": False}
        assert "keep_alive" not in body
        result = self.native.request("/v1/systemone", {**body, "model": "demo"})
        result.update(model=identity, provider=name, id="request-1")
        result["usage"]["cost"] = 0.000021
        result.update(copy.deepcopy(self.overrides))
        return result


def gateway_reviewer(transport, **settings):
    """Build the product's real policy with explicit fake credentials and transport."""
    return reviewer(
        transport,
        {"provider": "openrouter", "models": [DEFAULT_JEV], "api_key": "test-secret", **settings},
    )


@pytest.mark.parametrize("kind", ["choice", "noul", "score"])
def test_gateway_primitives_deduplication_and_provenance(kind):
    provider = Gateway(kind)
    selected = gateway_reviewer(provider, question_type=kind, record_requests=True)
    pairs = [{"left": "0", "right": "1"}, {"left": "0", "right": "2"}]
    stats = selected.validate(pairs, {str(i): source(i) for i in range(3)})
    assert len(provider.calls) == 1
    assert stats["cost_usd"] == 0.000021
    assert stats["input_tokens"] in (30, 123)
    assert stats["protocol"] == "openrouter-decisions"
    assert stats["reused_judgments"] == 1
    judgment = pairs[0]["validation"]["judgments"][0]
    assert judgment["response_model"] == JEV_RELEASES[DEFAULT_JEV]
    assert judgment["upstream_provider"] == "TypeSafe"
    assert judgment["provider"] == "openrouter"
    assert judgment["provider_request_id"] == "request-1"
    assert "model_digest" not in judgment
    assert judgment["decision"] == "clone"
    assert judgment["native_answer"]["type"] == kind
    assert "test-secret" not in json.dumps(stats) + json.dumps(pairs)
    if kind == "noul":
        assert judgment["distribution_confidence"] is None
    if kind == "score":
        assert judgment["decision_basis"] == "normalized_expected_ordinal_score"


@pytest.mark.parametrize("model", JEV_RELEASES)
def test_explicit_release_identity(model):
    selected = gateway_reviewer(Gateway(), models=[model])
    pairs = [{"left": "0", "right": "1"}]
    selected.validate(pairs, {str(i): source(i) for i in range(2)})
    assert pairs[0]["validation"]["judgments"][0]["response_model"] == JEV_RELEASES[model]


def test_gateway_score_rounding_preserves_native_values():
    """Live JEV rounds score and probabilities separately, unlike local Ollama precision."""
    provider = Gateway("score")
    provider.native.override = {
        "type": "score",
        "score": 1.97,
        "confidence": 0.97,
        "legend": {
            "0": "No substantial match for the stated target.",
            "1": "Some evidence of a match for the stated target.",
            "2": "Substantial match for the stated target.",
        },
        "probabilities": {"0": 0, "1": 0.02, "2": 0.98},
    }
    pairs = [{"left": "0", "right": "1"}]
    gateway_reviewer(provider, question_type="score").validate(
        pairs, {str(i): source(i) for i in range(2)}
    )
    judgment = pairs[0]["validation"]["judgments"][0]
    assert judgment["native_answer"]["score"] == 1.97
    assert judgment["decision_value"] == 0.985
    provider.native.override["score"] = 1.8
    with pytest.raises(RunError, match="inconsistent expected score"):
        gateway_reviewer(provider, question_type="score").validate(
            [{"left": "0", "right": "1"}], {str(i): source(i) for i in range(2)}
        )


def test_gateway_distribution_rounding_does_not_accept_invalid_sums():
    provider = Gateway()
    provider.overrides = {
        "answers": {
            "clone": {
                "type": "choice",
                "choice": "uncertain",
                "confidence": 0,
                "probabilities": {"clone": 0.33, "not_clone": 0.33, "uncertain": 0.33},
            }
        }
    }
    pairs = [{"left": "0", "right": "1"}]
    gateway_reviewer(provider).validate(pairs, {str(i): source(i) for i in range(2)})
    assert pairs[0]["validation"]["decision"] == "uncertain"
    provider.overrides["answers"]["clone"]["probabilities"]["clone"] = 0.3
    with pytest.raises(RunError, match="inconsistent probabilities"):
        gateway_reviewer(provider).validate(
            [{"left": "0", "right": "1"}], {str(i): source(i) for i in range(2)}
        )


@pytest.mark.parametrize(
    "settings",
    [
        {"provider": "chat"},
        {"models": ["~typesafe/jev-latest"]},
        {"models": ["typesafe/jev-router"]},
        {"models": ["typesafe/jev-1.140"]},
        {"expected_context_tokens": 32768},
        {"expected_model_digests": {DEFAULT_JEV: "digest"}},
        {"keep_alive": None},
        {"api_key": None},
        {"base_url": "http://openrouter.ai"},
    ],
)
def test_unsupported_gateway_configuration_fails_before_io(settings):
    provider = Gateway()
    with pytest.raises(ConfigError):
        gateway_reviewer(provider, **settings)
    assert not provider.calls


@pytest.mark.parametrize(
    "override",
    [
        {"model": "typesafe/jev-1.14"},
        {"model": "typesafe/jev-1.14-OTHER"},
        {"provider": "Other"},
        {"provider": None},
        {"id": ""},
        {"id": 1},
        {"usage": {}},
        {"usage": None},
        {"usage": {"cost": True}},
        {"usage": {"cost": -1}},
        {"usage": {"cost": float("nan")}},
        {"usage": {"cost": 10**400}},
        {"answers": {"clone": {"type": "noul", "noul": 0.9}}},
        {
            "answers": {
                "clone": {
                    "type": "choice",
                    "choice": "clone",
                    "probabilities": {"clone": 0.2},
                    "confidence": 1,
                }
            }
        },
    ],
)
@pytest.mark.parametrize("model", [DEFAULT_JEV, *OTHER_MODELS])
def test_gateway_invalid_responses_are_errors_not_abstentions(override, model):
    provider = Gateway()
    provider.overrides = override
    pairs = [{"left": "0", "right": "1"}]
    with pytest.raises(RunError):
        gateway_reviewer(provider, models=[model]).validate(
            pairs, {str(i): source(i) for i in range(2)}
        )
    assert "validation" not in pairs[0]


def test_gateway_short_input_and_configured_body_limits_do_not_truncate():
    provider = Gateway()
    for settings, text in [({}, "é" * 16000), ({"max_request_bytes": 100}, "small")]:
        with pytest.raises(RunError, match="not truncated"):
            gateway_reviewer(provider, **settings).validate(
                [{"left": "0", "right": "1"}], {"0": source(0, text), "1": source(1)}
            )
    assert not provider.calls


def test_gateway_lazy_selection_and_model_consensus():
    provider = Gateway()
    selected = gateway_reviewer(provider, models=list(JEV_RELEASES))
    selected.validate([], {})
    assert not provider.calls
    pairs = [{"left": "0", "right": "1"}]
    selected.validate(pairs, {str(i): source(i) for i in range(2)})
    assert len(provider.calls) == 2
    assert pairs[0]["validation"]["decision"] == "clone"


def test_gateway_config_cli_precedence_and_secret_redaction(tmp_path, monkeypatch):
    monkeypatch.setenv("TEST_JEV_KEY", "test-secret")
    path = tmp_path / "config.toml"
    path.write_text('[input]\nroots=["."]\n[validation]\nprovider="ollama"\n')
    config = load_config(
        parser().parse_args(
            [
                "detect",
                "--config",
                str(path),
                "--validate-pairs",
                "--validation-provider",
                "openrouter",
                "--validation-url",
                "https://gateway.example/api",
                "--validation-api-key-env",
                "TEST_JEV_KEY",
            ]
        )
    )
    with patch("semclore.validation.HTTPClient") as client:
        selected = DecisionValidator(config.validation, RunContext({}), PhaseTimer())
        assert selected.models == (DEFAULT_JEV,)
        assert selected.statistics["base_url"] == "https://gateway.example/api"
        assert selected.options["api_key"] == "test-secret"
        assert not client.return_value.request.called
    assert "test-secret" not in json.dumps(resolved_config(config))


@pytest.mark.parametrize("model", [DEFAULT_JEV, *OTHER_MODELS])
def test_gateway_preserves_primary_and_independent_evidence(tmp_path, model):
    (tmp_path / "a.py").write_text("def f(x): return x+1\n")
    (tmp_path / "b.py").write_text("def g(x): return x-1\n")
    config = config_for(tmp_path, "--classify-clones", "--secondary", "token-jaccard")
    baseline = detect(replace(config, validation={"enabled": False}))
    config = replace(
        config,
        validation={
            "enabled": True,
            "provider": "openrouter",
            "api_key": "test-secret",
            "models": [model],
        },
    )
    with patch("semclore.validation.HTTPClient", return_value=Gateway(choice="not_clone")):
        report = detect(config)
    assert len(report["pairs"]) == 1
    pair = report["pairs"][0]
    assert pair["validation"]["decision"] == "not_clone"
    assert {k: v for k, v in pair.items() if k != "validation"} == baseline["pairs"][0]
    assert "validation-details" in render_html(report)
    assert "test-secret" not in json.dumps(report)


@pytest.mark.parametrize("status,retries", [(401, 0), (402, 0), (422, 0), (429, 1), (529, 1)])
def test_gateway_transport_errors_retry_only_transient_failures(status, retries):
    from semclore.models import RunContext
    from semclore.ollama import HTTPClient

    client = HTTPClient(
        "https://openrouter.ai",
        {"api_key": "secret", "max_retries": 1, "timeout_seconds": 1, "max_response_bytes": 1000},
        RunContext({}),
        {"http_attempts": 0, "retries": 0},
        provider_name="OpenRouter",
    )
    client.opener = Mock()
    client.context.cancelled.wait = Mock(return_value=False)
    client.opener.open.side_effect = [
        urllib.error.HTTPError(
            "https://openrouter.ai",
            status,
            "failure",
            {"Retry-After": "2"},
            io.BytesIO(b"secret and echoed source"),
        ),
        io.BytesIO(b"{}"),
    ]
    if retries:
        assert client.request(OpenRouterJev.path, {}) == {}
        client.context.cancelled.wait.assert_called_once_with(2)
    else:
        with pytest.raises(RunError, match=f"OpenRouter HTTP {status}") as error:
            client.request(OpenRouterJev.path, {})
        assert "secret" not in str(error.value)
        assert "echoed source" not in str(error.value)
    assert client.statistics["retries"] == retries
    request = client.opener.open.call_args.args[0]
    assert request.full_url == "https://openrouter.ai/api/alpha/decisions"
    assert request.get_header("Authorization") == "Bearer secret"


@pytest.mark.parametrize("model", OTHER_MODELS)
@pytest.mark.parametrize("kind", ["choice", "noul", "score"])
def test_additional_native_models_route_and_record_each_primitive(model, kind):
    provider = Gateway(kind)
    pairs = [{"left": "0", "right": "1"}]
    stats = gateway_reviewer(provider, models=[model], question_type=kind).validate(
        pairs, {str(i): source(i) for i in range(2)}
    )
    judgment = pairs[0]["validation"]["judgments"][0]
    assert judgment["model"] == model
    assert judgment["response_model"] == OTHER_MODELS[model][2]
    assert judgment["upstream_provider"] == OTHER_MODELS[model][1]
    assert judgment["native_answer"]["type"] == kind
    assert stats["cost_usd"] == 0.000021
    assert len(provider.calls) == 1
    assert "model_digest" not in judgment


@pytest.mark.parametrize("model", OTHER_MODELS)
@pytest.mark.parametrize("kind", ["choice", "score"])
def test_new_models_do_not_inherit_jev_rounding_tolerances(model, kind):
    provider = Gateway(kind)
    if kind == "choice":
        answer = {
            "type": kind,
            "choice": "clone",
            "confidence": 0,
            "probabilities": {"clone": 0.33, "not_clone": 0.33, "uncertain": 0.33},
        }
    else:
        answer = {
            "type": kind,
            "score": 1.97,
            "confidence": 0.97,
            "legend": {
                "0": "No substantial match for the stated target.",
                "1": "Some evidence of a match for the stated target.",
                "2": "Substantial match for the stated target.",
            },
            "probabilities": {"0": 0, "1": 0.02, "2": 0.98},
        }
    provider.overrides = {"answers": {"clone": answer}}
    expected_error = (
        "inconsistent expected score" if kind == "score" else "inconsistent probabilities"
    )
    with pytest.raises(RunError, match=expected_error):
        gateway_reviewer(provider, models=[model], question_type=kind).validate(
            [{"left": "0", "right": "1"}], {str(i): source(i) for i in range(2)}
        )


@pytest.mark.parametrize("model", OTHER_MODELS)
def test_mixed_model_size_limits_preflight_before_any_inference(model):
    provider = Gateway()
    models = [model, DEFAULT_JEV]

    with pytest.raises(RunError, match="32000 bytes"):
        gateway_reviewer(provider, models=models).validate(
            [{"left": "0", "right": "1"}],
            {"0": source(0, "x" * 35000), "1": source(1)},
        )

    assert not provider.calls


@pytest.mark.parametrize("model", OTHER_MODELS)
def test_model_specific_byte_limits_and_configured_lower_limit(model):
    provider = Gateway()
    gateway_reviewer(provider, models=[model]).validate(
        [{"left": "0", "right": "1"}], {"0": source(0, "x" * 35000), "1": source(1)}
    )
    assert len(provider.calls) == 1  # JEV's 32,000-byte ceiling does not apply.
    for settings, text in [({}, "é" * 33000), ({"max_request_bytes": 100}, "small")]:
        with pytest.raises(RunError, match="not truncated"):
            gateway_reviewer(provider, models=[model], **settings).validate(
                [{"left": "0", "right": "1"}], {"0": source(0, text), "1": source(1)}
            )
    assert len(provider.calls) == 1


def test_mixed_upstreams_keep_separate_identity_and_accounting():
    provider = Gateway()
    models = [DEFAULT_JEV, *OTHER_MODELS]
    pairs = [{"left": "0", "right": "1"}]
    stats = gateway_reviewer(provider, models=models).validate(
        pairs, {str(i): source(i) for i in range(2)}
    )
    judgments = pairs[0]["validation"]["judgments"]
    assert {item["model"] for item in judgments} == set(models)
    assert {item["upstream_provider"] for item in judgments} == {
        "TypeSafe",
        "Liquid",
        "Inception",
        "Perplexity",
    }
    assert stats["unique_requests"] == len(models)
    assert stats["cost_usd"] == pytest.approx(0.000021 * len(models))
    assert pairs[0]["validation"]["decision"] == "clone"


@pytest.mark.parametrize(
    "model",
    [
        "liquid/d1",
        "liquid/d1.1:latest",
        "inception/mercury",
        "perplexity/pplx-decider-latest",
        "perplexity/sonar",
    ],
)
def test_unadmitted_models_fail_before_io(model):
    provider = Gateway()
    with pytest.raises(ConfigError, match="supported model"):
        gateway_reviewer(provider, models=[model])
    assert not provider.calls


def test_liquid_ultra_rejects_another_liquid_model_response():
    provider = Gateway()
    provider.overrides = {"model": "liquid/d1.1-20261027", "provider": "Liquid"}
    pairs = [{"left": "0", "right": "1"}]
    with pytest.raises(RunError, match="unexpected model or upstream"):
        gateway_reviewer(provider, models=["liquid/d1-ultra"]).validate(
            pairs, {str(i): source(i) for i in range(2)}
        )
    assert "validation" not in pairs[0]


@pytest.mark.parametrize("model", ["~liquid/d1-ultra-latest", "liquid/d1-ultra-20261015"])
def test_liquid_ultra_requires_the_admitted_request_name(model):
    provider = Gateway()
    with pytest.raises(ConfigError, match="supported model"):
        gateway_reviewer(provider, models=[model])
    assert not provider.calls
