"""Syntax-aware Python names are opt-in and cannot inherit historical cutoffs."""

import ast
from dataclasses import replace

import pytest

from semclore.cli import parser
from semclore.config import load_config
from semclore.engine import detect
from semclore.models import ConfigError
from semclore.normalization import Normalization, normalize


@pytest.mark.parametrize("name", ["match", "case", "type", "_"])
@pytest.mark.parametrize("identifiers", ["blind", "consistent"])
def test_ordinary_soft_keyword_names_normalize(name, identifiers):
    options = Normalization(identifiers=identifiers, python_soft_keywords="syntax")
    source = f"def f({name}): return {name}\n"
    renamed = "def f(value): return value\n"
    assert normalize(source, "python", options) == normalize(renamed, "python", options)
    legacy = replace(options, python_soft_keywords="legacy")
    # 'type' is only a soft keyword from Python 3.12 onward.
    if name != "type" or hasattr(ast, "TypeAlias"):
        assert normalize(source, "python", legacy) != normalize(renamed, "python", legacy)
    assert options.version == 4
    assert options.fingerprint != legacy.fingerprint


@pytest.mark.parametrize("newline", ["\n", "\r\n", "\r"])
@pytest.mark.parametrize("indent", ["", "    "])
def test_match_case_wildcards_and_unicode_coordinates(newline, indent):
    source = (
        "match café:\n"
        "    case [case, *_] if case:\n"
        "        match = case\n"
        "    case (\n"
        "        _\n"
        "    ):\n"
        "        _ = café\n"
    )
    source = newline.join(indent + line for line in source.split("\n"))
    options = Normalization(identifiers="blind", python_soft_keywords="syntax")
    result = normalize(source, "python", options)
    assert "match ID:" in result
    assert "case [ID, *_] if ID:" in result
    assert "ID = ID" in result
    assert f"case ({newline}{indent}        _{newline}" in result


@pytest.mark.skipif(not hasattr(ast, "TypeAlias"), reason="type statements require Python 3.12+")
def test_type_statement_and_name_on_same_unicode_line():
    source = "type café = list[type]; type = café\n"
    result = normalize(
        source, "python", Normalization(identifiers="blind", python_soft_keywords="syntax")
    )
    assert result == "type ID = ID[ID]; ID = ID\n"


def test_literals_comments_and_call_preservation():
    source = 'def f(case):\n    # match case\n    return case("type _ match")\n'
    options = Normalization(
        identifiers="blind", preserve_calls="all", python_soft_keywords="syntax"
    )
    result = normalize(source, "python", options)
    assert 'return case("type _ match")' in result
    assert "def ID(ID)" in result
    assert "# match case" in result
    with pytest.raises(ValueError, match="soft keywords"):
        normalize("match x:\n    case\n", "python", replace(options, preserve_calls="none"))


@pytest.mark.parametrize("unit", ["file", "method"])
def test_cli_toml_threshold_and_end_to_end_matches(tmp_path, unit):
    (tmp_path / "a.py").write_text("def f(match): return match\n")
    (tmp_path / "b.py").write_text("def g(value): return value\n")
    path = tmp_path / "config.toml"
    path.write_text('[representation]\nprofile="blind"\npython_soft_keywords="syntax"\n')
    arguments = [
        "detect",
        str(tmp_path),
        "--config",
        str(path),
        "--" + unit,
        "--language",
        "python",
        "--min-lines",
        "1",
        "--primary",
        "exact",
        "--output",
        "-",
    ]
    with pytest.raises(ConfigError, match="explicit --threshold"):
        load_config(parser().parse_args(arguments))
    config = load_config(parser().parse_args([*arguments, "--threshold", "1"]))
    report = detect(config)
    assert len(report["pairs"]) == 1
    assert report["run"]["config"]["representation"]["version"] == 4
    assert report["run"]["config"]["representation"]["python_soft_keywords"] == "syntax"
    with pytest.raises(ConfigError, match="explicit --threshold"):
        detect(replace(config, threshold_provenance={"source": "calibrated"}))
    legacy = load_config(
        parser().parse_args(
            [
                *arguments,
                "--threshold",
                "1",
                "--python-soft-keywords",
                "legacy",
            ]
        )
    )
    assert not detect(legacy)["pairs"]


def test_body_scope_soft_keywords_parse_without_output_layout(tmp_path):
    (tmp_path / "a.py").write_text("def f():\n    value = match\n    return value\n")
    (tmp_path / "b.py").write_text("def g():\n    item = token\n    return item\n")
    config = load_config(
        parser().parse_args(
            [
                "detect",
                str(tmp_path),
                "--method",
                "--scope",
                "body",
                "--language",
                "python",
                "--normalize-identifiers",
                "blind",
                "--python-soft-keywords",
                "syntax",
                "--primary",
                "exact",
                "--threshold",
                "1",
                "--min-lines",
                "1",
                "--output",
                "-",
            ]
        )
    )

    report = detect(config)

    assert len(report["units"]) == 2
    assert all(unit["comparison_text"] for unit in report["units"])
    assert len(report["pairs"]) == 1
    assert not [d for d in report["diagnostics"] if d["severity"] == "error"]


def test_invalid_mode_and_noop_identity(tmp_path):
    path = tmp_path / "config.toml"
    path.write_text('[representation]\npython_soft_keywords="unknown"\n')
    with pytest.raises(ConfigError, match="soft keywords"):
        load_config(parser().parse_args(["detect", str(tmp_path), "--config", str(path)]))
    legacy = Normalization()
    assert replace(legacy, python_soft_keywords="syntax").fingerprint == legacy.fingerprint
