"""Default resolution, explicit precedence, model identity and packaged provenance."""

import json
from dataclasses import replace

import pytest

from semclore import calibration
from semclore.cli import main, parser
from semclore.config import load_config
from semclore.engine import detect
from semclore.models import ConfigError, RunError
from semclore.normalization import PROFILES, Normalization


@pytest.fixture
def catalog(tmp_path, monkeypatch):
    """Use transparent synthetic cutoffs so tests do not mirror fitted constants."""
    path = tmp_path / "catalog.json"
    entries = [
        dict(
            target=t,
            measure=m,
            profile=p,
            preserve_calls=c,
            threshold=v,
            model=model,
            model_digest="digest" if model else None,
        )
        for t, v in [("structural", 0.3), ("functional", 0.7)]
        for m, p, c, model in [
            ("line-lcs", "raw", "none", None),
            ("nicad-lcs", "blind", "all", None),
            ("ollama-cosine", "comments", "none", "test:latest"),
        ]
    ]
    path.write_text(
        json.dumps(
            dict(
                schema_version=1,
                status="complete",
                study="fixture",
                plan_sha256="plan",
                entries=entries,
            )
        )
    )
    monkeypatch.setattr(calibration, "CATALOG", path)
    return path


def test_target_resolution_and_precedence(tmp_path, catalog, capsys):
    args = ["detect", str(tmp_path), "--output", "-"]
    first = load_config(parser().parse_args(args))
    second = load_config(parser().parse_args([*args, "--target", "functional"]))
    assert first.threshold == 0.3 and second.threshold == 0.7
    assert first.threshold_provenance["source"] == "calibrated"
    explicit = load_config(
        parser().parse_args([*args, "--target", "functional", "--threshold", ".42"])
    )
    assert explicit.threshold == 0.42 and explicit.threshold_provenance["source"] == "explicit"
    assert explicit.target == "functional"
    report = detect(first)
    assert report["run"]["config"]["threshold_provenance"]["study"] == "fixture"
    assert main(args) == 0
    captured = capsys.readouterr()
    assert "Calibrated structural threshold" in captured.err
    assert json.loads(captured.out)["run"]["config"]["threshold"] == 0.3


def test_config_file_and_cli_override(tmp_path, catalog):
    path = tmp_path / "run.toml"
    path.write_text(
        '[input]\nroots=["."]\n[comparison]\ntarget="functional"\n[report]\ndirectory="-"\n'
    )
    base = ["detect", "--config", str(path)]
    assert load_config(parser().parse_args(base)).threshold == 0.7
    assert load_config(parser().parse_args([*base, "--target", "structural"])).threshold == 0.3
    path.write_text(
        path.read_text().replace('target="functional"', 'target="functional"\nthreshold=0.55')
    )
    assert load_config(parser().parse_args(base)).threshold == 0.55
    assert load_config(parser().parse_args([*base, "--threshold", ".9"])).threshold == 0.9


def test_effective_normalization_and_noop_policy(catalog):
    options = replace(PROFILES["blind"], preserve_calls="all")
    assert calibration.calibrated_default("structural", "nicad-lcs", options, "full", {})[0] == 0.3
    raw = replace(PROFILES["raw"], preserve_calls="capitalized")
    assert calibration.calibrated_default("functional", "line-lcs", raw, "full", {})[0] == 0.7


@pytest.mark.parametrize(
    "scope,normalization,measure,options",
    [
        ("body", PROFILES["raw"], "line-lcs", {}),
        ("full", Normalization(layout=True), "line-lcs", {}),
        ("full", PROFILES["raw"], "plugin", {}),
        ("full", PROFILES["raw"], "char-ngram-dice", {"n": 4}),
        ("full", PROFILES["raw"], "line-lcs", {"unrecognized": 1}),
        ("full", replace(PROFILES["comments"], layout_literals="normalize"), "ollama-cosine", {}),
        (
            "full",
            replace(PROFILES["comments"], layout_literals="normalize"),
            "ollama-cosine",
            {"model": "test", "dimensions": 8},
        ),
        (
            "full",
            replace(PROFILES["comments"], layout_literals="normalize"),
            "ollama-cosine",
            {"model": "test", "options": {"num_ctx": 128}},
        ),
    ],
)
def test_uncalibrated_settings_require_threshold(catalog, scope, normalization, measure, options):
    with pytest.raises(ConfigError):
        calibration.calibrated_default("structural", measure, normalization, scope, options)


def test_model_resolution_and_digest(catalog, tmp_path):
    value, provenance = calibration.calibrated_default(
        "functional",
        "ollama-cosine",
        replace(PROFILES["comments"], layout_literals="normalize"),
        "full",
        {"model": "test"},
    )
    assert value == 0.7 and provenance["model_digest"] == "digest"
    calibration.validate_model_identity(provenance, {"ollama-cosine": {"model_digest": "digest"}})
    with pytest.raises(RunError):
        calibration.validate_model_identity(
            provenance, {"ollama-cosine": {"model_digest": "other"}}
        )
    calibration.validate_model_identity({"source": "explicit"}, {})
    config = load_config(
        parser().parse_args(
            [
                "detect",
                str(tmp_path),
                "--primary",
                "ollama-cosine",
                "--profile",
                "comments",
                "--layout-literals",
                "normalize",
                "--target",
                "functional",
                "--ollama-model",
                "test",
            ]
        )
    )
    assert config.measure_options["ollama-cosine"]["options"] == {"num_ctx": 16384}
    assert config.measure_options["ollama-cosine"]["base_url"] == "http://localhost:11434"
    explicit = load_config(
        parser().parse_args(
            [
                "detect",
                str(tmp_path),
                "--primary",
                "ollama-cosine",
                "--profile",
                "comments",
                "--layout-literals",
                "normalize",
                "--target",
                "functional",
                "--ollama-model",
                "test",
                "--threshold",
                "0.7",
            ]
        )
    )
    automatic_options = dict(config.measure_options["ollama-cosine"])
    automatic_options.pop("expected_model_digest")
    assert automatic_options == explicit.measure_options["ollama-cosine"]
    with pytest.raises(ConfigError, match="pin differs"):
        calibration.calibrated_default(
            "functional",
            "ollama-cosine",
            replace(PROFILES["comments"], layout_literals="normalize"),
            "full",
            {"model": "test", "expected_model_digest": "other"},
        )


def test_missing_or_corrupt_catalog_and_explicit_escape(catalog, tmp_path):
    for text in ["invalid", "{}", "[]", None]:
        if text is None:
            catalog.unlink()
        else:
            catalog.write_text(text)
        with pytest.raises(ConfigError):
            calibration.calibrated_default("structural", "line-lcs", PROFILES["raw"], "full", {})
        assert (
            load_config(
                parser().parse_args(["detect", str(tmp_path), "--threshold", ".8"])
            ).threshold
            == 0.8
        )


def test_invalid_target(tmp_path):
    path = tmp_path / "invalid.toml"
    path.write_text('[input]\nroots=["."]\n[comparison]\ntarget="equivalence"\nthreshold=0.5\n')
    with pytest.raises(ConfigError, match="structural or functional"):
        load_config(parser().parse_args(["detect", "--config", str(path)]))


def test_full_pipeline_checks_model_before_embedding(tmp_path, catalog, monkeypatch):
    """An automatic cutoff cannot silently follow a retagged model or call inference."""
    from semclore.ollama import HTTPClient

    for name in ("a.py", "b.py"):
        (tmp_path / name).write_text("def increment(x): return x+1\n")
    calls = []
    actual_digest = ["digest"]

    def request(self, path, body=None):
        calls.append(path)
        if path == "/api/tags":
            return {"models": [{"name": "test:latest", "digest": actual_digest[0]}]}
        return {"model": "test:latest", "embeddings": [[1, len(text)] for text in body["input"]]}

    monkeypatch.setattr(HTTPClient, "request", request)
    config = load_config(
        parser().parse_args(
            [
                "detect",
                str(tmp_path),
                "--file",
                "--primary",
                "ollama-cosine",
                "--profile",
                "comments",
                "--layout-literals",
                "normalize",
                "--ollama-model",
                "test",
                "--embedding-cache",
                str(tmp_path / "cache"),
                "--output",
                "-",
            ]
        )
    )
    first = detect(config)
    assert len(first["pairs"]) == 1
    assert first["run"]["config"]["threshold_provenance"]["model_digest"] == "digest"
    calls.clear()
    actual_digest[0] = "retagged"
    with pytest.raises(RunError, match="digest differs"):
        detect(config)
    assert calls == ["/api/tags"]


def test_packaged_catalog_complete_and_resolvable():
    """Every release entry must be usable through the same public default resolver."""
    data = json.loads(calibration.CATALOG.read_text())
    assert data["status"] == "complete"
    assert len(data["entries"]) == 160
    identities = set()
    for e in data["entries"]:
        identity = (e["target"], e["measure"], e["profile"], e["preserve_calls"], e.get("model"))
        assert identity not in identities
        identities.add(identity)
        options = {"model": e["model"]} if e["model"] else {}
        normalization = Normalization(**e["normalization"])
        cutoff, provenance = calibration.calibrated_default(
            e["target"], e["measure"], normalization, "full", options
        )
        assert cutoff == e["threshold"]
        assert 0 <= cutoff <= 1
        assert provenance["plan_sha256"] == data["plan_sha256"]
