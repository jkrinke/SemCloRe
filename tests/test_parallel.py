"""Serial/process equivalence, complete pair coverage and bounded worker failures."""

import multiprocessing
from dataclasses import replace
from unittest.mock import patch

import pytest

from semclore.cli import main, parser
from semclore.config import load_config
from semclore.engine import detect
from semclore.indexing import SourceIndex
from semclore.measures import TFIDFMeasure
from semclore.models import ConfigError, RunError
from semclore.parallel import CPU_MEASURES, validate_workers


def configuration(root, *options):
    roots = root if isinstance(root, tuple) else (root,)
    unit = [] if "--method" in options else ["--file"]
    return load_config(
        parser().parse_args(
            ["detect", *map(str, roots), *unit, "--primary", "exact", "--threshold", "1", *options]
        )
    )


@pytest.mark.parametrize("measure", sorted(CPU_MEASURES))
@pytest.mark.parametrize("extraction_workers", [1, 2])
def test_process_scores_preserve_complete_serial_results(tmp_path, measure, extraction_workers):
    # More than one 256-pair batch, duplicate occurrences and non-ASCII sources.
    for i in range(26):
        (tmp_path / f"unit{i}.py").write_text(f"α = {i % 5}\nprint(α)\n", encoding="utf-8")
    cutoff = "0.4" if measure != "edit-distance" else "2"
    config = configuration(
        tmp_path,
        "--primary",
        measure,
        "--threshold",
        cutoff,
        "--secondary",
        "token-jaccard" if measure == "exact" else "exact",
    )
    serial = detect(config)
    parallel = detect(replace(config, workers=2, extraction_workers=extraction_workers))
    for key in ("units", "pairs", "groups", "diagnostics"):
        assert parallel[key] == serial[key]
    for key in ("primary_comparisons", "secondary_comparisons", "eligible_pairs", "candidates"):
        assert parallel["statistics"][key] == serial["statistics"][key]
    assert parallel["statistics"]["primary_comparisons"] == 325
    execution = parallel["statistics"]["execution"]
    assert 1 <= execution["worker_processes_used"] <= 2
    assert execution["max_pending_batches"] == 2
    # Short batches can finish within one tick of the platform CPU clock.
    assert execution["worker_scoring_cpu_seconds"] >= 0
    assert parallel["run"]["config"]["workers"] == 2
    assert not multiprocessing.active_children()


@pytest.mark.parametrize("strategy", ["none", "size", "bounds"])
def test_between_methods_preserve_candidates_spans_and_types(tmp_path, strategy):
    left, right = tmp_path / "left", tmp_path / "right"
    left.mkdir()
    right.mkdir()
    source = "def f(x):\n    y = x + 1\n    return y\n"
    (left / "a.py").write_text(source)
    (right / "b.py").write_text(source)
    (right / "c.py").write_text(source.replace("+ 1", "+ 2"))
    config = configuration(
        (left, right),
        "--method",
        "--min-lines",
        "1",
        "--classify-clones",
        "--primary",
        "nicad-lcs",
        "--threshold",
        "0.4",
        "--pair-filter",
        strategy,
        *(["--filter-size-factor", "0.5"] if strategy == "size" else []),
    )
    serial = detect(config)
    parallel = detect(replace(config, workers=2))
    assert parallel["pairs"] == serial["pairs"]
    assert parallel["units"] == serial["units"]
    assert parallel["statistics"]["candidates"] == serial["statistics"]["candidates"]


def test_zero_candidates_does_not_start_workers(tmp_path):
    (tmp_path / "a.py").write_text("x = 1\n")
    with patch("semclore.parallel.ProcessPoolExecutor", side_effect=AssertionError):
        report = detect(replace(configuration(tmp_path), workers=2))
    assert report["pairs"] == []
    assert report["statistics"]["execution"]["worker_processes_used"] == 0


def test_worker_failure_aborts_publication_and_closes_processes(tmp_path):
    sources, output = tmp_path / "sources", tmp_path / "out"
    sources.mkdir()
    (sources / "b.py").write_text("b = 2\n")
    (sources / "a.py").write_text("a = 1\n")
    config = configuration(sources, "--primary", "tfidf-cosine", "--workers", "2")
    original = TFIDFMeasure.prepare

    def invalid_vector(self, corpus, context):
        prepared = original(self, corpus, context)
        prepared.vectors[corpus[0].text] = {}
        return prepared

    with patch.object(TFIDFMeasure, "prepare", invalid_vector):
        with pytest.raises(RunError, match="zero vector"):
            detect(config)
        assert (
            main(
                [
                    "detect",
                    str(sources),
                    "--file",
                    "--primary",
                    "tfidf-cosine",
                    "--threshold",
                    "0.5",
                    "--workers",
                    "2",
                    "--output",
                    str(output),
                ]
            )
            != 0
        )
    assert not output.exists()
    assert not multiprocessing.active_children()


@pytest.mark.parametrize("workers", [0, -1, True, 1.5, "2"])
def test_invalid_worker_counts_are_not_coerced(tmp_path, workers):
    with pytest.raises(ConfigError, match="positive integer"):
        detect(replace(configuration(tmp_path), workers=workers))


@pytest.mark.parametrize("primary", ["ollama-cosine", "openrouter-cosine", "custom-plugin"])
def test_unsupported_primary_rejected_before_source_or_provider_access(tmp_path, primary):
    config = replace(configuration(tmp_path), primary=primary, workers=2)
    with patch("semclore.engine.discover", side_effect=AssertionError):
        with pytest.raises(ConfigError, match="CPU primary"):
            detect(config)


def test_cli_and_toml_precedence_and_serial_default(tmp_path):
    assert configuration(tmp_path).workers == 1
    toml = tmp_path / "settings.toml"
    toml.write_text("[execution]\nworkers = 3\n")
    assert configuration(tmp_path, "--config", str(toml)).workers == 3
    assert configuration(tmp_path, "--config", str(toml), "--workers", "2").workers == 2
    toml.write_text("[execution]\nworkers = true\n")
    with pytest.raises(ConfigError, match="positive integer"):
        configuration(tmp_path, "--config", str(toml))
    with pytest.raises(ConfigError, match="not extraction"):
        load_config(parser().parse_args(["extract", str(tmp_path), "--workers", "2"]))
    with patch("semclore.parallel.os.name", "nt"):
        with pytest.raises(ConfigError, match="61"):
            validate_workers(62, "exact")


def test_queue_is_bounded_and_late_candidate_failure_joins_workers(tmp_path):
    for i in range(60):
        (tmp_path / f"unit{i}.py").write_text(f"x = {i}\n")
    config = replace(configuration(tmp_path), workers=2)
    report = detect(config)
    assert report["statistics"]["primary_comparisons"] == 1770
    assert report["statistics"]["execution"]["max_pending_batches"] == 4
    original = SourceIndex.query

    def failing_query(self, *args, **kwargs):
        for i, pair in enumerate(original(self, *args, **kwargs)):
            if i == 1024:  # Failure after dispatch has filled the bounded queue.
                raise RunError("candidate failed after dispatch")
            yield pair

    with patch.object(SourceIndex, "query", failing_query):
        with pytest.raises(RunError, match="candidate failed after dispatch"):
            detect(config)
    assert not multiprocessing.active_children()


def test_process_startup_failure_is_explicit(tmp_path):
    for name in ("a.py", "b.py"):
        (tmp_path / name).write_text("x = 1\n")
    with patch("semclore.parallel.ProcessPoolExecutor", side_effect=OSError("process limit")):
        with pytest.raises(RunError, match="Parallel primary scoring failed: process limit"):
            detect(replace(configuration(tmp_path), workers=2))


@pytest.mark.parametrize("elapsed", [0.0, 0.25])
def test_worker_cpu_clock_preserves_zero_and_positive_deltas(monkeypatch, elapsed):
    """Keep real clock deltas, including zero-resolution ticks, without inventing CPU time."""
    from semclore import parallel
    from semclore.measures import load_measure

    measure = load_measure("exact", {})
    monkeypatch.setattr(parallel, "_prepared", measure)
    monkeypatch.setattr(parallel, "_metadata", measure.metadata)
    monkeypatch.setattr(parallel, "_texts", ("same", "other"))
    with patch.object(parallel.time, "process_time", side_effect=[4.0, 4.0 + elapsed]):
        values, cpu, pid = parallel._score_batch([(0, 0), (0, 1)])
    assert values == [1.0, 0.0]
    assert cpu == elapsed
    assert pid > 0
