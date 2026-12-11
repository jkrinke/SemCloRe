"""Tests for the opt-in managed Ollama system-test harness."""

import tomllib

import pytest

from scripts import system_test
from semclore.cli import parser
from semclore.config import load_config


def test_validate_ollama_version_accepts_release_and_rejects_url_input():
    assert system_test.validate_version("v0.40.9") == "0.40.9"
    assert system_test.DEFAULT_OLLAMA_VERSION == "0.40.13"
    assert system_test.DEFAULT_DECISION_MODEL == "laya:322m-multilingual-bf16"
    for invalid in ("", "latest", "0.40.9?version=other", "0..9", "../0.40"):
        with pytest.raises(system_test.SystemTestError, match="numeric"):
            system_test.validate_version(invalid)


@pytest.mark.parametrize(
    "machine,asset",
    [
        ("x86_64", "ollama-linux-amd64.tar.zst"),
        ("amd64", "ollama-linux-amd64.tar.zst"),
        ("aarch64", "ollama-linux-arm64.tar.zst"),
        ("arm64", "ollama-linux-arm64.tar.zst"),
    ],
)
def test_linux_archive_name_supports_only_known_linux_architectures(machine, asset, monkeypatch):
    monkeypatch.setattr(system_test.sys, "platform", "linux")
    assert system_test.linux_asset(machine) == asset


def test_managed_runner_rejects_nonlinux_platforms(monkeypatch):
    monkeypatch.setattr(system_test.sys, "platform", "darwin")
    with pytest.raises(system_test.SystemTestError, match="Linux only"):
        system_test.linux_asset("x86_64")


def test_model_digest_requires_exactly_one_model():
    catalog = [
        {"name": "laya:322m-multilingual-bf16", "digest": "sha256:abc"},
        {"name": "d1:3b", "digest": "sha256:def"},
    ]
    assert system_test.model_digest(catalog, "laya:322m-multilingual-bf16") == "sha256:abc"
    with pytest.raises(system_test.SystemTestError, match="unambiguous"):
        system_test.model_digest(catalog, "d1:latest")
    with pytest.raises(system_test.SystemTestError, match="unambiguous"):
        system_test.model_digest(
            [{"name": "laya:322m-multilingual-bf16", "digest": None}],
            "laya:322m-multilingual-bf16",
        )


def test_generated_configs_pin_embedding_and_decision_model_digests(tmp_path):
    arguments = {
        "root": tmp_path / "source",
        "output": tmp_path / "report",
        "primary": "ollama-cosine",
        "threshold": -1.0,
        "base_url": "http://127.0.0.1:12345",
        "embedding_model": "all-minilm:22m",
        "embedding_digest": "sha256:embedding",
        "validation_model": "laya:322m-multilingual-bf16",
        "validation_digest": "sha256:decision",
        "decision": True,
    }
    config = tomllib.loads(system_test._config(**arguments))
    assert config["comparison"]["target"] == "functional"
    assert config["measures"]["ollama-cosine"]["expected_model_digest"] == ("sha256:embedding")
    assert config["validation"]["expected_model_digests"] == {
        "laya:322m-multilingual-bf16": "sha256:decision"
    }


def test_generated_text_config_does_not_include_unselected_measures(tmp_path):
    config = tomllib.loads(
        system_test._config(
            root=tmp_path / "source",
            output=tmp_path / "report",
            primary="token-jaccard",
            threshold=1,
            base_url="http://127.0.0.1:12345",
            embedding_model="all-minilm:22m",
            embedding_digest="sha256:embedding",
            validation_model="laya:322m-multilingual-bf16",
            validation_digest="sha256:decision",
        )
    )
    assert "measures" not in config
    assert "validation" not in config


@pytest.mark.parametrize(
    "name,primary,threshold,decision",
    [
        ("textual", "token-jaccard", 1.0, False),
        ("embedding", "ollama-cosine", -1.0, False),
        ("decision", "token-jaccard", 1.0, True),
    ],
)
def test_generated_system_configs_pass_product_validation(
    tmp_path, name, primary, threshold, decision
):
    root = tmp_path / "source"
    root.mkdir()
    (root / "fixture.py").write_text("def f(): return 1\n", encoding="utf-8")
    config_path = tmp_path / f"{name}.toml"
    config_path.write_text(
        system_test._config(
            root=root,
            output=tmp_path / f"{name}-report",
            primary=primary,
            threshold=threshold,
            base_url="http://127.0.0.1:12345",
            embedding_model="all-minilm:22m",
            embedding_digest="sha256:embedding",
            validation_model="laya:322m-multilingual-bf16",
            validation_digest="sha256:decision",
            decision=decision,
        ),
        encoding="utf-8",
    )
    args = parser().parse_args(["detect", "--config", str(config_path)])
    settings = load_config(args)
    assert settings.primary == primary
    assert settings.threshold == threshold
