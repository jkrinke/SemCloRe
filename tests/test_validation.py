"""Native decision-model contracts, no chat fallback and independent pair evidence."""

import copy
import json
import shutil
import subprocess
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import pytest

from semclore.cli import parser
from semclore.config import load_config
from semclore.engine import detect, resolved_config
from semclore.html_report import SCRIPT, render_html
from semclore.models import ConfigError, RunContext, RunError, SourceUnit
from semclore.timing import PhaseTimer
from semclore.validation import DEFAULT_PROMPT, DecisionValidator, probability


class Decisions:
    """Enforce true System One scoring; chat, generate and pull calls are forbidden."""

    def __init__(self, choices=None):
        self.calls = []
        self.choices = choices or {"demo": "clone", "other": "clone"}
        self.response = None
        self.digest = "digest-first"
        self.capabilities = ["decision"]
        self.on_score = None

    def request(self, path, body=None):
        self.calls.append((path, body))
        if path == "/api/tags":
            return {
                "models": [{"name": m + ":latest", "digest": self.digest} for m in self.choices]
            }
        if path == "/api/show":
            return {"capabilities": self.capabilities}
        assert path == "/v1/systemone"
        assert set(body["questions"]) == {"clone"}
        assert body["questions"]["clone"]["type"] == "choice"
        assert set(body["questions"]["clone"]["criteria"]) == {"clone", "not_clone", "uncertain"}
        assert not set(body) & {"messages", "stream", "format", "options", "think"}
        if self.on_score:
            self.on_score()
        if self.response is not None:
            return copy.deepcopy(self.response)
        choice = self.choices[body["model"]]
        return {
            "model": body["model"],
            "answers": {
                "clone": {
                    "type": "choice",
                    "choice": choice,
                    "probabilities": {
                        d: 0.8 if d == choice else 0.1 for d in ("clone", "not_clone", "uncertain")
                    },
                    "confidence": 0.42,
                }
            },
            "usage": {"input_tokens": 123, "output_tokens": 0},
        }


def source(key, text="def f(x): return x+1\n", language="python"):
    """Distinct immutable occurrences can still share exactly the same request text."""
    return SourceUnit(
        str(key),
        "root0",
        str(key) + ".py",
        language,
        text,
        "NORMALIZED",
        "source",
        "original",
        (1, key),
        end_byte=len(text.encode()),
    )


def reviewer(provider, settings=None):
    """Construct the real validator with a fake bounded transport and explicit services."""
    timer = PhaseTimer()
    context = RunContext(
        {"target": "structural", "unit": "method", "representation": {"test": "v1"}}
    )
    with patch("semclore.validation.HTTPClient", return_value=provider):
        selected = DecisionValidator(
            {"models": ["demo"], "max_retries": 0, **(settings or {})}, context, timer
        )
    return selected


def test_native_probabilities_deduplication_and_independent_evidence():
    provider = Decisions()
    selected = reviewer(provider)
    units = {str(i): source(i) for i in range(3)}
    pairs = [
        {"left": "0", "right": str(i), "primary_score": 0.7, "secondary_scores": {"exact": 1}}
        for i in [1, 2]
    ]
    before = copy.deepcopy(pairs)
    stats = selected.validate(pairs, units)
    assert stats["unique_requests"] == 1 and stats["reused_judgments"] == 1
    assert stats["input_tokens"] == 123 and stats["output_tokens"] == 0
    assert stats["decisions"] == {"clone": 2, "not_clone": 0, "uncertain": 0}
    assert stats["models"][0]["model_digest"] == "digest-first"
    for pair, original in zip(pairs, before, strict=True):
        assert {k: v for k, v in pair.items() if k != "validation"} == original
        assert pair["validation"]["decision"] == "clone"
        assert pair["validation"]["judgments"][0]["probabilities"]["clone"] == 0.8
    assert not pairs[0]["validation"]["judgments"][0]["reused"]
    assert pairs[1]["validation"]["judgments"][0]["reused"]
    body = next(b for p, b in provider.calls if p == "/v1/systemone")
    assert body["state"]["left"]["source"] == units["0"].source
    assert "NORMALIZED" not in json.dumps(body)
    assert DEFAULT_PROMPT in body["questions"]["clone"]["instructions"]
    assert selected.timer.phases["validation_preparation"]["calls"] == 2
    assert selected.timer.phases["validation_scoring"]["calls"] == 1


@pytest.mark.parametrize(
    "choices,expected",
    [
        ({"demo": "clone", "other": "clone"}, "clone"),
        ({"demo": "not_clone", "other": "not_clone"}, "not_clone"),
        ({"demo": "uncertain", "other": "clone"}, "uncertain"),
        ({"demo": "clone", "other": "not_clone"}, "uncertain"),
    ],
)
def test_multi_model_consensus(choices, expected):
    selected = reviewer(Decisions(choices), {"models": list(choices), "concurrency": 2})
    pairs = [{"left": "0", "right": "1"}]
    selected.validate(pairs, {"0": source(0), "1": source(1)})
    assert pairs[0]["validation"]["decision"] == expected
    assert len(pairs[0]["validation"]["judgments"]) == 2


def test_minimum_probability_and_configurable_rubric(tmp_path):
    prompt = tmp_path / "rubric.txt"
    prompt.write_text("Only judge the requested common functionality. {literal braces}")
    selected = reviewer(
        Decisions(),
        {
            "prompt_file": str(prompt),
            "source": "comparison",
            "min_probability": 0.9,
            "keep_alive": "5m",
        },
    )
    pairs = [{"left": "0", "right": "1"}]
    selected.validate(pairs, {"0": source(0), "1": source(1)})
    result = pairs[0]["validation"]["judgments"][0]
    assert result["decision"] == "uncertain" and result["model_choice"] == "clone"
    body = next(b for p, b in selected.client.calls if p == "/v1/systemone")
    assert prompt.read_text() in body["questions"]["clone"]["instructions"]
    assert body["state"]["left"]["source"] == "NORMALIZED"
    assert body["state"]["representation"] == {"test": "v1"}
    assert body["keep_alive"] == "5m"
    assert len(selected.statistics["prompt_sha256"]) == 64
    assert selected.statistics["prompt_sha256"] != reviewer(Decisions()).prompt_hash


@pytest.mark.parametrize(
    "bad",
    [
        {"unknown": 1},
        {"models": []},
        {"models": "demo"},
        {"models": [1]},
        {"models": ["demo", "demo:latest"]},
        {"source": []},
        {"source": "body"},
        {"min_probability": True},
        {"min_probability": float("nan")},
        {"min_probability": 1.1},
        {"max_pairs": 0},
        {"max_pairs": True},
        {"expected_model_digests": []},
        {"expected_model_digests": {"unknown": "digest"}},
        {"expected_model_digests": {"demo": 4}},
        {"prompt": "", "prompt_file": "somewhere"},
        {"prompt": ""},
        {"prompt": 5},
        {"prompt": "a" * 65537},
        {"prompt_file": "/no/such/file"},
        {"criteria": []},
        {"criteria": {"clone": "x"}},
        {"criteria": {"clone": "x", "not_clone": "", "uncertain": "z"}},
        {"base_url": "file:///tmp/model"},
        {"concurrency": 0},
        {"timeout_seconds": -1},
    ],
)
def test_invalid_configuration_before_source_or_provider(bad):
    provider = Decisions()
    with pytest.raises(ConfigError):
        reviewer(provider, bad)
    assert provider.calls == []


def test_empty_and_budget_no_provider_calls():
    provider = Decisions()
    selected = reviewer(provider, {"max_pairs": 1})
    assert selected.validate([], {})["validated_pairs"] == 0
    with pytest.raises(RunError, match="max_pairs"):
        selected.validate([{"left": "0", "right": "1"}] * 2, {"0": source(0), "1": source(1)})
    assert provider.calls == []


def test_model_capability_identity_and_pin_failures():
    for field, value, match in [
        ("capabilities", ["completion"], "decision capability"),
        ("digest", "different", "digest"),
    ]:
        provider = Decisions()
        setattr(provider, field, value)
        selected = reviewer(provider, {"expected_model_digests": {"demo": "digest-first"}})
        with pytest.raises(RunError, match=match):
            selected.validate([{"left": "0", "right": "1"}], {"0": source(0), "1": source(1)})
        assert not any(p == "/v1/systemone" for p, b in provider.calls)
    provider = Decisions()
    selected = reviewer(provider)
    provider.on_score = lambda: setattr(provider, "digest", "changed")
    pairs = [{"left": "0", "right": "1"}]
    with pytest.raises(RunError, match="changed during"):
        selected.validate(pairs, {"0": source(0), "1": source(1)})
    assert "validation" not in pairs[0]


@pytest.mark.parametrize(
    "path,value",
    [
        (["model"], "unexpected"),
        (["answers"], []),
        (["answers", "clone"], None),
        (["answers", "clone", "type"], "chat"),
        (["answers", "clone", "choice"], "maybe"),
        (["answers", "clone", "probabilities"], {"clone": 1}),
        (["answers", "clone", "probabilities", "clone"], True),
        (["answers", "clone", "probabilities", "clone"], float("nan")),
        (["answers", "clone", "probabilities", "clone"], 0.4),
        (["answers", "clone", "probabilities"], {"clone": 0.1, "not_clone": 0.8, "uncertain": 0.1}),
        (["answers", "clone", "confidence"], -0.1),
        (["usage"], None),
        (["usage", "input_tokens"], True),
        (["usage", "output_tokens"], -1),
    ],
)
def test_invalid_native_responses_fail_without_invented_validation(path, value):
    provider = Decisions()
    good = provider.request(
        "/v1/systemone",
        {
            "model": "demo",
            "questions": {
                "clone": {
                    "type": "choice",
                    "criteria": {"clone": "a", "not_clone": "b", "uncertain": "c"},
                }
            },
        },
    )
    target = good
    for key in path[:-1]:
        target = target[key]
    target[path[-1]] = value
    provider.response = good
    selected = reviewer(provider)
    pairs = [{"left": "0", "right": "1"}]
    with pytest.raises(RunError):
        selected.validate(pairs, {"0": source(0), "1": source(1)})
    assert "validation" not in pairs[0]


@pytest.mark.parametrize("value", [None, True, "0.5", -1, 2, float("inf"), 10**400])
def test_invalid_probability_values(value):
    with pytest.raises(RunError, match="probability"):
        probability(value)


def test_request_size_and_error_no_source_leak():
    selected = reviewer(Decisions(), {"max_request_bytes": 100})
    with pytest.raises(RunError, match="not truncated"):
        selected.validate([{"left": "0", "right": "1"}], {"0": source(0), "1": source(1)})
    assert not any(p == "/v1/systemone" for p, b in selected.client.calls)


def test_prompt_utf8_and_missing_catalog(tmp_path):
    path = tmp_path / "bad"
    path.write_bytes(b"\xff")
    with pytest.raises(ConfigError, match="UTF-8"):
        reviewer(Decisions(), {"prompt_file": str(path)})
    provider = Decisions({"other": "clone"})
    with pytest.raises(RunError, match="not installed"):
        reviewer(provider).validate([{"left": "0", "right": "1"}], {"0": source(0), "1": source(1)})


def config_for(root, *extra):
    """Use a real detector run with primary acceptance and optional annotation stages."""
    return load_config(
        parser().parse_args(
            [
                "detect",
                str(root),
                "--min-lines",
                "1",
                "--primary",
                "exact",
                "--threshold",
                "0",
                "--validate-pairs",
                "--decision-model",
                "demo",
                *extra,
            ]
        )
    )


def test_pipeline_html_and_no_acceptance_change(tmp_path):
    (tmp_path / "a.py").write_text("def f(x): return x+1\n")
    (tmp_path / "b.py").write_text("def other(x): return x-1\n")
    config = config_for(
        tmp_path, "--classify-clones", "--secondary", "token-jaccard", "--no-include-source"
    )
    baseline = detect(replace(config, validation={"enabled": False}))
    provider = Decisions({"demo": "not_clone"})
    with patch("semclore.validation.HTTPClient", return_value=provider):
        report = detect(config)
    assert len(report["pairs"]) == 1
    pair = report["pairs"][0]
    assert pair["validation"]["decision"] == "not_clone"
    assert {k: v for k, v in pair.items() if k != "validation"} == baseline["pairs"][0]
    assert all("source" not in u for u in report["units"])
    assert "validation-details" in render_html(report)
    assert report["statistics"]["validation"]["validated_pairs"] == 1
    if shutil.which("node"):
        result = subprocess.run(
            ["node", str(Path(__file__).with_name("html_review.cjs"))],
            input=json.dumps({"data": report, "script": SCRIPT}),
            text=True,
            capture_output=True,
        )
        assert result.returncode == 0, result.stderr


def test_cli_toml_prompt_paths_disabled_and_extract(tmp_path, monkeypatch):
    folder = tmp_path / "configuration"
    folder.mkdir()
    (folder / "prompt.txt").write_text("custom rubric")
    file = folder / "settings.toml"
    file.write_text(
        'schema_version=1\n[input]\nroots=[".."]\n[validation]\nenabled=true\nmodels=["demo"]\nprompt_file="prompt.txt"\n'
    )
    args = parser().parse_args(["detect", "--config", str(file)])
    cfg = load_config(args)
    assert cfg.validation["prompt_file"] == str(folder / "prompt.txt")
    monkeypatch.chdir(tmp_path)
    cfg = load_config(
        parser().parse_args(
            [
                "detect",
                "--config",
                str(file),
                "--validation-prompt",
                "replacement.txt",
                "--decision-model",
                "other",
                "--validation-ollama-url",
                "http://127.0.0.1:4567",
                "--validation-timeout",
                "3",
                "--validation-source",
                "comparison",
                "--validation-min-probability",
                "0.7",
                "--validation-concurrency",
                "2",
                "--validation-max-pairs",
                "10",
                "--no-validate-pairs",
            ]
        )
    )
    assert cfg.validation == {
        "enabled": False,
        "models": ["other"],
        "prompt_file": str(tmp_path / "replacement.txt"),
        "base_url": "http://127.0.0.1:4567",
        "timeout_seconds": 3,
        "source": "comparison",
        "min_probability": 0.7,
        "concurrency": 2,
        "max_pairs": 10,
    }
    # Extraction must not read even the unavailable rubric or contact providers.
    with patch("semclore.validation.HTTPClient", side_effect=AssertionError("network forbidden")):
        assert (
            "validation"
            not in detect(
                replace(cfg, validation={"enabled": True, "prompt_file": "missing"}),
                extract_only=True,
            )["statistics"]
        )
    file.write_text('[input]\nroots=[".."]\n[validation]\nenabled="yes"\n')
    with pytest.raises(ConfigError, match="boolean"):
        load_config(args)
    file.write_text('[input]\nroots=[".."]\n[validation]\nprompt_file=3\n')
    with pytest.raises(ConfigError, match="path"):
        load_config(args)


def test_config_secrets_and_prompt_not_published(tmp_path):
    cfg = config_for(tmp_path)
    cfg = replace(
        cfg, validation={**cfg.validation, "api_key": "secret", "prompt": "private rubric"}
    )
    public = resolved_config(cfg)
    assert public["validation"]["api_key"] == "<redacted>"
    assert "private rubric" not in json.dumps(public)
    assert resolved_config(cfg, redact_secrets=False)["validation"]["api_key"] == "secret"


def test_ordered_criteria_fingerprint_and_invalid_catalog():
    """Alternative ordering is part of prompt identity, not an unordered dictionary."""
    from semclore.validation import DEFAULT_CRITERIA

    original = reviewer(Decisions())
    reversed_order = reviewer(
        Decisions(), {"criteria": dict(reversed(list(DEFAULT_CRITERIA.items())))}
    )
    assert original.prompt_hash != reversed_order.prompt_hash
    with patch.object(original.client, "request", return_value={"models": {}}):
        with pytest.raises(RunError, match="invalid decision model catalog"):
            original.validate([{"left": "0", "right": "1"}], {"0": source(0), "1": source(1)})


def test_native_http_and_transport_counters():
    """Exercise actual request serialization/routes and usage without external services."""
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    from threading import Thread

    provider = Decisions()

    class Handler(BaseHTTPRequestHandler):
        """Return the same native protocol as the fake, through real HTTP bytes."""

        def log_message(self, *args):
            """Keep provider responses and submitted source out of test output."""

        def do_GET(self):
            """Model identity is discovered with GET."""
            self.reply(provider.request(self.path))

        def do_POST(self):
            """Both metadata and decision scoring use bounded JSON POSTs."""
            payload = self.rfile.read(int(self.headers["Content-Length"]))
            self.reply(provider.request(self.path, json.loads(payload)))

        def reply(self, payload):
            """Send a complete nonstreaming native response."""
            data = json.dumps(payload).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        context = RunContext({"target": "functional", "unit": "method", "representation": {}})
        validator = DecisionValidator(
            {
                "models": ["demo"],
                "base_url": f"http://127.0.0.1:{server.server_port}",
                "timeout_seconds": 3,
            },
            context,
            PhaseTimer(),
        )
        pairs = [{"left": "0", "right": "1"}]
        stats = validator.validate(pairs, {"0": source(0), "1": source(1)})
        assert pairs[0]["validation"]["decision"] == "clone"
        assert stats["http_attempts"] == 4 and stats["retries"] == 0
        assert stats["input_tokens"] == 123
        request = next(b for p, b in provider.calls if p == "/v1/systemone")
        assert request["state"]["target"] == "functional"
    finally:
        server.shutdown()
        thread.join()
        server.server_close()


def test_validation_cancellation_has_correct_operation_name():
    """Cancelled validation must neither contact a server nor mention embeddings."""
    context = RunContext({"target": "structural", "unit": "method", "representation": {}})
    context.cancelled.set()
    validator = DecisionValidator({"models": ["demo"]}, context, PhaseTimer())
    with pytest.raises(RunError, match="Pair validation cancelled"):
        validator.validate([{"left": "0", "right": "1"}], {"0": source(0), "1": source(1)})


def test_offline_rejects_hosted_and_nonlocal_decision_providers():
    context = RunContext({"offline": True, "target": "structural"})
    with pytest.raises(ConfigError, match="does not allow hosted OpenRouter"):
        DecisionValidator(
            {"provider": "openrouter", "models": ["typesafe/jev-1.14"], "api_key": "test"},
            context,
            PhaseTimer(),
        )
    with pytest.raises(ConfigError, match="requires a loopback"):
        DecisionValidator(
            {"models": ["demo"], "base_url": "https://example.org"},
            context,
            PhaseTimer(),
        )
    local = DecisionValidator(
        {"models": ["demo"], "base_url": "http://127.0.0.1:11434"},
        context,
        PhaseTimer(),
    )
    assert local.options["base_url"] == "http://127.0.0.1:11434"


def test_ollama_decision_default_url_is_standard_local_endpoint():
    context = RunContext({"target": "structural"})
    validator = DecisionValidator({"models": ["demo"]}, context, PhaseTimer())
    assert validator.options["base_url"] == "http://localhost:11434"


def test_offline_cli_and_toml_configuration(tmp_path):
    root = tmp_path / "source"
    root.mkdir()
    cli_config = load_config(
        parser().parse_args(
            [
                "detect",
                str(root),
                "--file",
                "--primary",
                "exact",
                "--threshold",
                "1",
                "--offline",
                "--output",
                "-",
            ]
        )
    )
    assert cli_config.offline is True
    settings = tmp_path / "offline.toml"
    settings.write_text(
        "schema_version = 1\n[execution]\noffline = true\n"
        '[input]\nroots = ["source"]\n[comparison]\nunit = "file"\n'
        'primary = "exact"\nthreshold = 1.0\n',
        encoding="utf-8",
    )
    toml_config = load_config(parser().parse_args(["detect", "--config", str(settings)]))
    assert toml_config.offline is True
