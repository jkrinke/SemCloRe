"""Native typed contracts, context enforcement and score-aware review routing."""

import copy
from unittest.mock import patch

import pytest

from semclore.cli import parser
from semclore.config import load_config
from semclore.measures import load_measure
from semclore.models import ConfigError, RunContext, RunError
from semclore.timing import PhaseTimer
from semclore.validation import DecisionValidator
from tests.test_validation import Decisions, reviewer, source


class Typed(Decisions):
    """Supply real observed noul/score shapes, including noul's absent confidence."""

    def __init__(self, kind="noul", value=0.9):
        super().__init__()
        self.kind, self.value = kind, value
        self.saved_context = self.loaded_context = 16384
        self.override = None

    def request(self, path, body=None):
        if path == "/api/show":
            self.calls.append((path, body))
            return {"capabilities": ["decision"], "parameters": f"num_ctx {self.saved_context}\n"}
        if path == "/api/ps":
            self.calls.append((path, body))
            return {
                "models": [
                    {
                        "name": "demo:latest",
                        "digest": self.digest,
                        "context_length": self.loaded_context,
                    }
                ]
            }
        if path != "/v1/systemone":
            return super().request(path, body)
        self.calls.append((path, body))
        assert body["questions"]["clone"]["type"] == self.kind
        assert "options" not in body
        if self.override is not None:
            answer = copy.deepcopy(self.override)
        elif self.kind == "noul":
            answer = {"type": "noul", "noul": self.value}
        else:
            criteria = body["questions"]["clone"]["criteria"]
            assert isinstance(criteria, list)
            answer = {
                "type": "score",
                "score": 2 * self.value,
                "probabilities": {"0": 1 - self.value, "1": 0, "2": self.value},
                "legend": {str(i): c for i, c in enumerate(criteria)},
                "confidence": 0.42,
            }
        return {
            "model": "demo",
            "answers": {"clone": answer},
            "usage": {"input_tokens": 30, "output_tokens": 0},
        }


@pytest.mark.parametrize("kind", ["noul", "score"])
@pytest.mark.parametrize(
    "value,decision",
    [(0.9, "clone"), (0.8, "clone"), (0.5, "uncertain"), (0.2, "not_clone"), (0.1, "not_clone")],
)
def test_scalar_thresholds_and_original_evidence(kind, value, decision):
    provider = Typed(kind, value)
    selected = reviewer(provider, {"question_type": kind, "record_requests": True})
    pairs = [{"left": "0", "right": "1"}]
    selected.validate(pairs, {"0": source(0), "1": source(1)})
    record = pairs[0]["validation"]["judgments"][0]
    assert record["decision"] == decision
    assert record["decision_value"] == pytest.approx(value)
    assert record["native_answer"]["type"] == kind
    assert record["request"]["state"]["left"]["source"] == source(0).source
    assert record["request_sha256"] and record["local_cpu_seconds"] >= 0
    if kind == "noul":
        assert record["distribution_confidence"] is None
    else:
        assert record["native_answer"]["score"] == 2 * value
        assert record["decision_basis"] == "normalized_expected_ordinal_score"


@pytest.mark.parametrize(
    "settings",
    [
        {"question_type": "chat"},
        {"record_requests": 1},
        {"expected_context_tokens": True},
        {"expected_context_tokens": 0},
        {"positive_threshold": 0.8},
        {"question_type": "noul", "min_probability": 0.5},
        {"question_type": "noul", "positive_threshold": 0.1, "negative_threshold": 0.8},
        {"question_type": "noul", "positive_threshold": float("nan")},
        {"question_type": "noul", "criteria": {"true": "yes"}},
        {"question_type": "score", "criteria": ["one"]},
        {"question_type": "score", "criteria": ["one", ""]},
        {"review_band": 0.5},
        {"review_band": 2},
    ],
)
def test_invalid_typed_contracts_fail_before_provider_io(settings):
    provider = Typed()
    with pytest.raises(ConfigError):
        reviewer(provider, settings)
    assert not provider.calls


@pytest.mark.parametrize("value", [True, None, float("nan"), float("inf"), -1, 1.1])
def test_invalid_native_noul(value):
    provider = Typed()
    provider.override = {"type": "noul", "noul": value}
    selected = reviewer(provider, {"question_type": "noul"})
    with pytest.raises(RunError):
        selected.validate([{"left": "0", "right": "1"}], {"0": source(0), "1": source(1)})


@pytest.mark.parametrize(
    "mutation",
    [
        {"type": "choice"},
        {"score": True},
        {"score": 9},
        {"score": 0.01},
        {"probabilities": {"0": 0.9, "1": 0.8, "2": 0.7}},
        {"probabilities": {}},
        {"legend": {}},
        {"confidence": None},
    ],
)
def test_malformed_ordinal_output_is_not_a_clone(mutation):
    provider = Typed("score")
    provider.override = {
        "type": "score",
        "score": 1.8,
        "probabilities": {"0": 0.1, "1": 0, "2": 0.9},
        "legend": {
            "0": "No substantial match for the stated target.",
            "1": "Some evidence of a match for the stated target.",
            "2": "Substantial match for the stated target.",
        },
        "confidence": 0.4,
        **mutation,
    }
    selected = reviewer(provider, {"question_type": "score"})
    with pytest.raises(RunError):
        selected.validate([{"left": "0", "right": "1"}], {"0": source(0), "1": source(1)})


def test_context_alias_preflight_and_loaded_context():
    for saved, loaded in [(4096, 16384), (16384, 4096), (16384, 16384)]:
        provider = Typed()
        provider.saved_context = saved
        provider.loaded_context = loaded
        selected = reviewer(provider, {"question_type": "noul", "expected_context_tokens": 16384})
        args = ([{"left": "0", "right": "1"}], {"0": source(0), "1": source(1)})
        if saved != 16384 or loaded != 16384:
            with pytest.raises(RunError, match="context"):
                selected.validate(*args)
        else:
            result = selected.validate(*args)
            assert result["loaded_models"][0]["context_length"] == 16384


@pytest.mark.parametrize(
    "name,threshold,scores",
    [
        ("token-jaccard", 0.6, [0.6, 0.7, 0.9]),
        ("nicad-lcs", 0.4, [0.4, 0.3, 0.1]),
        ("edit-distance", 4, [4, 3, 1]),
    ],
)
def test_routing_preserves_primary_pairs_and_direction(name, threshold, scores):
    provider = Typed()
    context = RunContext(
        {"target": "functional", "unit": "method", "representation": {}, "threshold": threshold}
    )
    with patch("semclore.validation.HTTPClient", return_value=provider):
        selected = DecisionValidator(
            {"models": ["demo"], "question_type": "noul", "review_band": 0.25},
            context,
            PhaseTimer(),
            primary_metadata=load_measure(name, {}).metadata,
        )
    pairs = [{"left": "0", "right": str(i + 1), "primary_score": s} for i, s in enumerate(scores)]
    result = selected.validate(pairs, {str(i): source(i, str(i)) for i in range(4)})
    assert len(pairs) == 3 and result["selected_pairs"] == 2 and result["skipped_pairs"] == 1
    assert pairs[-1]["validation"]["decision"] == "not_reviewed"
    assert pairs[0]["validation"]["primary_margin"] == 0
    assert pairs[1]["validation"]["primary_acceptance_fraction"] == pytest.approx(0.25)
    assert len([p for p, b in provider.calls if p == "/v1/systemone"]) == 2


def test_cli_typed_options_and_config_override(tmp_path):
    config = load_config(
        parser().parse_args(
            [
                "detect",
                str(tmp_path),
                "--file",
                "--primary",
                "exact",
                "--threshold",
                "1",
                "--validation-question-type",
                "score",
                "--validation-context",
                "16384",
                "--validation-positive-threshold",
                ".8",
                "--validation-negative-threshold",
                ".2",
                "--validation-review-band",
                ".25",
                "--validation-record-requests",
            ]
        )
    )
    assert config.validation["question_type"] == "score"
    assert config.validation["expected_context_tokens"] == 16384
    assert config.validation["record_requests"] is True
