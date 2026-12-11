"""Independent execution controls, phase hand-off and combined constructor coverage."""

import multiprocessing
from dataclasses import replace
from unittest.mock import patch

import pytest

from semclore.cli import parser
from semclore.config import load_config
from semclore.engine import detect, resolved_config
from semclore.models import ConfigError, RunError
from semclore.parallel import score_batches


def configuration(root, *options):
    """Keep thresholds and transformations explicit and independent of fitted defaults."""
    return load_config(
        parser().parse_args(
            [
                "detect",
                str(root),
                "--primary",
                "nicad-lcs",
                "--threshold",
                "0",
                "--render",
                "syntax",
                "--profile",
                "comments",
                "--layout-literals",
                "normalize",
                "--min-lines",
                "1",
                "--classify-clones",
                "--secondary",
                "exact",
                "--output",
                "-",
                *options,
            ]
        )
    )


@pytest.mark.parametrize("extraction_workers,workers", [(2, 1), (1, 2), (2, 2)])
@pytest.mark.parametrize("near_miss", [False, True])
def test_constructor_pipeline_preserves_results_and_joins_each_pool(
    tmp_path, extraction_workers, workers, near_miss
):
    """All scheduling combinations preserve actual Java constructors and near-miss scores."""
    for index in range(35):
        (tmp_path / f"{index}.java").write_text(
            'record A(int n) { A() { this(1); } A { System.out.println("é"); } '
            f"int f(int x) {{ int a = x + {index % 3}; int b = a * 2; return b; }} }}",
            encoding="utf-8",
        )
    config = configuration(
        tmp_path,
        "--threshold",
        "0.3" if near_miss else "0",
        "--pair-filter",
        "bounds" if near_miss else "identity",
    )
    baseline = detect(config)
    combined = replace(config, extraction_workers=extraction_workers, workers=workers)

    def checked_handoff(*args, **kwargs):
        assert not multiprocessing.active_children(), "Extraction workers still active at scoring"
        yield from score_batches(*args, **kwargs)

    with patch("semclore.engine.score_batches", checked_handoff):
        report = detect(combined)
    for key in ("units", "pairs", "groups", "diagnostics"):
        assert report[key] == baseline[key], key
    for key in ("primary_comparisons", "eligible_pairs", "secondary_comparisons", "candidates"):
        assert report["statistics"][key] == baseline["statistics"][key]
    assert report["pairs"]
    assert not report["diagnostics"]
    assert all("__SemCloReContext__" not in unit["source"] for unit in report["units"])
    assert any(unit["kind"] == "constructor" for unit in report["units"])
    if near_miss:
        assert any(pair["primary_score"] > 0 for pair in report["pairs"])
    assert resolved_config(config)["representation"] == resolved_config(combined)["representation"]
    assert report["statistics"]["extraction_execution"]["requested_workers"] == extraction_workers
    assert report["statistics"]["execution"]["workers_requested"] == workers
    assert not multiprocessing.active_children()


def test_extraction_failure_never_starts_scoring_pool(tmp_path):
    """Strict parsing aborts the combined pipeline and joins extraction workers first."""
    (tmp_path / "bad.java").write_text("class Broken { void bad( {}", encoding="utf-8")
    config = configuration(
        tmp_path, "--parse-errors", "strict", "--extraction-workers", "2", "--workers", "2"
    )
    with patch("semclore.engine.score_batches") as scoring:
        with pytest.raises(RunError, match="strict policy"):
            detect(config)
    scoring.assert_not_called()
    assert not multiprocessing.active_children()


def test_independent_toml_cli_precedence_and_extract_contract(tmp_path):
    """Each count has its own override; extract never starts a scoring pool."""
    toml = tmp_path / "settings.toml"
    toml.write_text("[execution]\nworkers = 3\nextraction_workers = 4\n", encoding="utf-8")
    base = configuration(tmp_path, "--config", str(toml))
    assert (base.workers, base.extraction_workers) == (3, 4)
    first = configuration(tmp_path, "--config", str(toml), "--workers", "1")
    second = configuration(tmp_path, "--config", str(toml), "--extraction-workers", "2")
    assert (first.workers, first.extraction_workers) == (1, 4)
    assert (second.workers, second.extraction_workers) == (3, 2)
    with pytest.raises(ConfigError, match="not extraction"):
        load_config(parser().parse_args(["extract", str(tmp_path), "--config", str(toml)]))
    (tmp_path / "a.java").write_text("class A { A() { this(1); } A(int x) {} }", encoding="utf-8")
    config = configuration(tmp_path, "--extraction-workers", "2")
    with patch("semclore.engine.score_batches") as scoring:
        report = detect(config, extract_only=True)
    scoring.assert_not_called()
    assert len(report["units"]) == 2
    assert not multiprocessing.active_children()
