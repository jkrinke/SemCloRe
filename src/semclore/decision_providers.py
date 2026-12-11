"""Explicit hosted decision contracts; remote names never imply a weight digest."""

import json
import math
from dataclasses import dataclass

from semclore.models import ConfigError, RunError

JEV_RELEASES = {
    "typesafe/jev-1.13": "typesafe/jev-1.13-20260917",
    "typesafe/jev-1.14": "typesafe/jev-1.14-20261014",
}
DEFAULT_JEV = "typesafe/jev-1.14"


@dataclass(frozen=True)
class HostedDecisionContract:
    """Observed native endpoint identity and validation policy, not a weight pin."""

    response_model: str
    provider_slug: str
    provider_name: str
    request_bytes: int = 65_536
    rounded_probabilities: bool = False


OPENROUTER_MODELS = {
    **{
        model: HostedDecisionContract(response, "typesafe", "TypeSafe", 32_000, True)
        for model, response in JEV_RELEASES.items()
    },
    "liquid/d1-ultra": HostedDecisionContract("liquid/d1-ultra-20261015", "liquid", "Liquid"),
    "liquid/d1.1": HostedDecisionContract("liquid/d1.1-20261027", "liquid", "Liquid"),
    "inception/mercury-decide": HostedDecisionContract(
        "inception/mercury-decide-20260930", "inception", "Inception"
    ),
    "perplexity/pplx-decider-v1.2": HostedDecisionContract(
        "perplexity/pplx-decider-v1.2-20261016", "perplexity", "Perplexity"
    ),
    "perplexity/pplx-decider-flash-v1.2": HostedDecisionContract(
        "perplexity/pplx-decider-flash-v1.2-20261016", "perplexity", "Perplexity"
    ),
}


class OpenRouterDecisions:
    """Select explicit model contracts on OpenRouter's native Decisions API."""

    path = "/api/alpha/decisions"
    base_url = "https://openrouter.ai"

    @staticmethod
    def distribution_tolerance(count, model=DEFAULT_JEV):
        """Only JEV's observed two-decimal output needs accumulated rounding tolerance."""
        if OPENROUTER_MODELS[model].rounded_probabilities:
            return count * 0.005 + 1e-9
        return 0.0005

    @staticmethod
    def score_tolerance(count, model=DEFAULT_JEV):
        """Validate ordinal expectations with the selected model's precision policy."""
        if OPENROUTER_MODELS[model].rounded_probabilities:
            return (1 + sum(range(count))) * 0.005 + 1e-9
        return 0.0005 * count

    def __init__(self, settings, models):
        """Reject unsupported guarantees and models before source discovery or I/O."""
        if any(model not in OPENROUTER_MODELS for model in models):
            raise ConfigError(
                "OpenRouter requires an explicit supported model: " + ", ".join(OPENROUTER_MODELS)
            )
        if settings.get("expected_context_tokens") is not None:
            raise ConfigError("Cannot verify required context for a remote decision model")
        if settings.get("expected_model_digests"):
            raise ConfigError("OpenRouter cannot verify model weight digests")
        if "keep_alive" in settings:
            raise ConfigError("OpenRouter does not support keep_alive")
        self.models = tuple(models)

    def identities(self):
        """Declare exact permitted responses, rather than invent remote capability metadata."""
        return {
            model: {
                "provider": "openrouter",
                "upstream_provider": OPENROUTER_MODELS[model].provider_name,
                "expected_response_model": OPENROUTER_MODELS[model].response_model,
            }
            for model in self.models
        }

    def prepare_request(self, body):
        """Keep one explicit upstream, with no provider or model fallback or truncation."""
        contract = OPENROUTER_MODELS[body["model"]]
        body["provider"] = {"only": [contract.provider_slug], "allow_fallbacks": False}
        if len(json.dumps(body, ensure_ascii=False).encode()) > contract.request_bytes:
            raise RunError(
                f"OpenRouter request exceeds {contract.request_bytes} bytes for {body['model']}; "
                "source was not truncated"
            )

    def response_metadata(self, model, response):
        """Verify each response against the exact release and upstream; retain billing evidence."""
        contract = OPENROUTER_MODELS[model]
        if (
            response.get("model") != contract.response_model
            or response.get("provider") != contract.provider_name
        ):
            raise RunError("OpenRouter returned an unexpected model or upstream provider")
        request_id = response.get("id")
        if not isinstance(request_id, str) or not request_id.strip():
            raise RunError("OpenRouter omitted its request identity")
        usage = response.get("usage")
        cost = usage.get("cost") if isinstance(usage, dict) else None
        try:
            valid_cost = (
                not isinstance(cost, bool)
                and isinstance(cost, (int, float))
                and math.isfinite(cost)
                and cost >= 0
            )
        except OverflowError:
            valid_cost = False
        if not valid_cost:
            raise RunError("OpenRouter returned invalid usage cost")
        return {"provider_request_id": request_id, "cost_usd": cost}


# Preserve the original adapter import for existing callers.
OpenRouterJev = OpenRouterDecisions
