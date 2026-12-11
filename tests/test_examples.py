"""Keep documented configurations runnable without contacting a model provider."""

from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import pytest

from semclore.cli import parser
from semclore.config import load_config
from semclore.engine import detect
from semclore.measures import load_measure
from semclore.models import RunContext
from semclore.timing import PhaseTimer
from semclore.validation import DecisionValidator

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / "examples"


@pytest.mark.parametrize("path", sorted(EXAMPLES.glob("*.toml")), ids=lambda path: path.stem)
def test_example_configuration_resolves_outside_checkout(path, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    if path.stem.startswith("validation-openrouter"):
        monkeypatch.setenv("OPENROUTER_API_KEY", "synthetic-test-key")
    arguments = ["detect", "--config", str(path), "--output", "-", "--format", "json"]
    if path.stem == "python-soft-keywords":
        arguments.append(str(EXAMPLES / "file-demo"))
    with patch("semclore.ollama.HTTPClient.request", side_effect=AssertionError("Unexpected I/O")):
        config = load_config(parser().parse_args(arguments))
        assert all(root.exists() for root in config.roots)
        if config.validation.get("enabled"):
            reviewer = DecisionValidator(
                config.validation,
                RunContext({}),
                PhaseTimer(),
                primary_metadata=load_measure(config.primary, {}).metadata,
            )
            if path.stem in {"validation-16k", "validation-typed", "validation-score"}:
                assert reviewer.expected_context == 16384
            elif path.stem == "validation-cloud":
                assert reviewer.expected_context is None
            report = detect(replace(config, validation={"enabled": False}))
            assert len(report["units"]) == 3
            assert report["pairs"]
            if path.stem in {"validation-cloud", "validation-score"}:
                assert len(report["pairs"]) == 1


def test_between_example_compares_only_the_two_roots():
    config = load_config(
        parser().parse_args(
            [
                "detect",
                "--config",
                str(EXAMPLES / "between.toml"),
                "--output",
                "-",
            ]
        )
    )
    report = detect(config)
    assert config.mode == "between"
    assert len(report["units"]) == 2
    assert len(report["pairs"]) == 1
    assert report["pairs"][0]["primary_score"] == 1


def test_manual_command_reference_covers_detect_options():
    cli = parser()
    commands = next(action for action in cli._actions if action.dest == "command")
    reference = (
        (ROOT / "docs/manual.md").read_text(encoding="utf-8").split("## Command reference", 1)[1]
    )
    for action in commands.choices["detect"]._actions:
        for option in action.option_strings:
            assert f"`{option}`" in reference, option
