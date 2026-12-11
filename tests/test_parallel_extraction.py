"""Serial/real-spawn equivalence and bounded scheduling contracts for extraction."""

import os
from dataclasses import fields, replace
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from semclore import parallel_extraction as parallel
from semclore.cli import parser
from semclore.config import EXTENSIONS, load_config
from semclore.engine import detect, resolved_config
from semclore.models import ConfigError, RunError
from tests.method_fixtures import load_fixtures


def config(root, *options):
    """Explicit local detector settings without providers or calibrated thresholds."""
    return load_config(
        parser().parse_args(
            [
                "detect",
                str(root),
                "--output",
                "-",
                "--primary",
                "nicad-lcs",
                "--threshold",
                "0",
                "--min-lines",
                "1",
                *options,
            ]
        )
    )


def equivalent(left, right):
    """Compare observable extraction/detection semantics, not execution clocks."""
    for key in ("units", "pairs", "groups", "diagnostics"):
        assert left.get(key) == right.get(key), key
    for key in (
        "files_discovered",
        "units",
        "methods_extracted",
        "methods_filtered",
        "files_with_parse_errors",
        "source_outcomes",
        "eligible_pairs",
        "primary_comparisons",
        "secondary_comparisons",
        "secondary_preparation_units",
    ):
        assert left["statistics"].get(key) == right["statistics"].get(key), key


def test_source_outcomes_distinguish_coverage_from_errors(tmp_path):
    (tmp_path / "valid.py").write_text("def valid():\n    x = 1\n    return x\n")
    (tmp_path / "script.py").write_text("print(1)\n")
    (tmp_path / "small.py").write_text("def small(): return 1\n")
    (tmp_path / "broken.py").write_text("def broken(:\n    pass\n")
    (tmp_path / "decode.py").write_bytes(b"\xff")
    (tmp_path / "large.py").write_text("#" * 1000)
    cfg = config(tmp_path, "--min-lines", "3", "--max-file-bytes", "500")
    serial = detect(cfg)
    parallel = detect(replace(cfg, extraction_workers=2))
    equivalent(serial, parallel)
    assert serial["statistics"]["source_outcomes"] == {
        "with_units": 1,
        "no_methods": 1,
        "filtered": 1,
        "parse_error": 1,
        "read_error": 1,
        "size_excluded": 1,
        "representation_error": 0,
        "empty_comparison": 0,
    }
    assert sum(serial["statistics"]["source_outcomes"].values()) == 6
    assert serial["run"]["status"] == "partial"


def test_source_outcomes_include_representation_failures_and_empty_file_text(tmp_path):
    (tmp_path / "valid.py").write_text("def valid():\n    pass\n")
    with patch("semclore.engine.normalize", side_effect=ValueError("representation failed")):
        result = detect(config(tmp_path))
    assert result["statistics"]["source_outcomes"]["representation_error"] == 1
    assert result["run"]["status"] == "partial"
    (tmp_path / "valid.py").write_text("")
    for workers in (1, 2):
        result = detect(config(tmp_path, "--file", "--extraction-workers", str(workers)))
        assert result["statistics"]["source_outcomes"]["empty_comparison"] == 1
        assert result["statistics"]["source_outcomes"]["no_methods"] == 0
        assert result["run"]["status"] == "complete"


@pytest.mark.parametrize(
    "options",
    [
        [],
        ["--scope", "body", "--profile", "blind"],
        ["--no-include-nested", "--no-include-constructors", "--min-lines", "3"],
        ["--classify-clones"],
    ],
)
def test_mixed_language_spawn_matches_serial(tmp_path, options):
    """All supported grammars retain IDs, byte spans, diagnostics and accepted pairs."""
    extensions = {language: suffix for suffix, language in EXTENSIONS.items()}
    for copy in range(2):
        for fixture in load_fixtures():
            suffix = ".tsx" if "tsx" in fixture["id"] else extensions[fixture["language"]]
            (tmp_path / f"{copy}-{fixture['id']}{suffix}").write_text(
                fixture["source"], encoding="utf-8"
            )
    (tmp_path / "broken.py").write_text("def bad(:\n  return 1\n")
    (tmp_path / "nul.py").write_bytes(b"def f(): return 1\0")
    (tmp_path / "decode.py").write_bytes(b"\xff")
    (tmp_path / "large.py").write_bytes(b"#" * 5001)
    cfg = config(tmp_path, "--max-file-bytes", "5000", *options)
    serial = detect(cfg)
    result = detect(replace(cfg, extraction_workers=2))
    equivalent(serial, result)
    # CPU clocks can quantise short batches to zero, especially on Windows.
    assert result["statistics"]["extraction_execution"]["worker_cpu_seconds"] >= 0
    assert result["statistics"]["extraction_execution"]["max_pending_batches"] <= 4
    assert result["statistics"]["extraction_execution"]["batches"] >= 2
    assert (
        resolved_config(cfg)["representation"]
        == resolved_config(replace(cfg, extraction_workers=2))["representation"]
    )


@pytest.mark.parametrize("extract_only", [False, True])
@pytest.mark.parametrize("unit", ["--method", "--file"])
def test_syntax_constructors_identity_and_aliases(tmp_path, extract_only, unit):
    """Constructor fix, UTF-8, serial equality indexing and physical aliases compose."""
    for index in range(33):
        (tmp_path / f"{index}.java").write_text(
            'class A { A() { this("é"); } A(String s) { System.out.println(s); } }',
            encoding="utf-8",
        )
    os.link(tmp_path / "0.java", tmp_path / "alias.java")
    cfg = config(
        tmp_path,
        unit,
        "--render",
        "syntax",
        "--profile",
        "comments",
        "--layout-literals",
        "normalize",
        "--pair-filter",
        "identity",
        "--classify-clones",
    )
    serial = detect(cfg, extract_only=extract_only)
    result = detect(replace(cfg, extraction_workers=2), extract_only=extract_only)
    equivalent(serial, result)
    assert result["units"]
    assert not result["diagnostics"]
    if not extract_only:
        assert result["pairs"]
        exhaustive = detect(replace(cfg, pair_filter="none"))
        assert exhaustive["pairs"] == result["pairs"]


def test_between_roots_and_parser_free_files(tmp_path):
    """Raw files need no grammar; between-root aliases cannot become self clones."""
    left, right = tmp_path / "left", tmp_path / "right"
    left.mkdir()
    right.mkdir()
    (left / "a.py").write_text("arbitrary non-code")
    (right / "b.py").write_text("arbitrary non-code")
    os.link(left / "a.py", right / "alias.py")
    cfg = replace(
        config(left, "--file", "--profile", "raw", "--pair-filter", "identity"),
        roots=(left, right),
        mode="between",
    )
    equivalent(detect(cfg), detect(replace(cfg, extraction_workers=4)))


@pytest.mark.parametrize(
    "options,message",
    [
        (["--parse-errors", "strict"], "strict policy"),
        (["--file", "--classify-clones"], "Cannot classify file"),
    ],
)
def test_fatal_parse_errors_abort_spawn(tmp_path, options, message):
    """A failed worker cannot be converted to a partial successful report."""
    (tmp_path / "bad.py").write_text("def bad(: return 1")
    with pytest.raises(RunError, match=message):
        detect(config(tmp_path, "--extraction-workers", "2", *options))


@pytest.mark.parametrize("value", [0, -1, True, 1.5, "2"])
def test_invalid_programmatic_workers_fail_before_discovery(tmp_path, value):
    """API callers receive the same early validation as TOML/CLI callers."""
    with patch("semclore.engine.discover") as discover:
        with pytest.raises(ConfigError, match="positive integer"):
            detect(replace(config(tmp_path), extraction_workers=value))
    discover.assert_not_called()


def test_toml_precedence_and_windows_limit(tmp_path, monkeypatch):
    """Worker scheduling is explicit, defaults to serial and honours CLI precedence."""
    path = tmp_path / "settings.toml"
    path.write_text("[execution]\nextraction_workers = 4\n")
    assert config(tmp_path).extraction_workers == 1
    assert config(tmp_path, "--config", str(path)).extraction_workers == 4
    assert (
        config(tmp_path, "--config", str(path), "--extraction-workers", "2").extraction_workers == 2
    )
    path.write_text("[execution]\nextraction_workers = true\n")
    with pytest.raises(ConfigError):
        config(tmp_path, "--config", str(path))
    monkeypatch.setattr(parallel.sys, "platform", "win32")
    with pytest.raises(ConfigError, match="61"):
        parallel.validate_extraction_workers(62)
    parallel.validate_extraction_workers(61)


def test_empty_input_needs_no_pool(tmp_path):
    """An empty source inventory remains empty without starting any processes."""
    with patch.object(parallel, "ProcessPoolExecutor") as pool:
        result = detect(config(tmp_path, "--extraction-workers", "8"))
    pool.assert_not_called()
    assert result["statistics"]["extraction_execution"]["workers_used"] == 0


def test_batch_limits_and_missing_file(tmp_path):
    """Count/estimated-byte limits are independent and stat failures reach read diagnostics."""
    small = tmp_path / "small.py"
    small.write_text("def f(): return 1")
    large = tmp_path / "large.py"
    large.write_bytes(b"#" * (parallel.BATCH_BYTES + 1))
    missing = tmp_path / "missing.py"
    files = [("root0", str(i), small, "python") for i in range(35)]
    files += [("root0", "large", large, "python"), ("root0", "missing", missing, "python")]
    batches = list(parallel.file_batches(files))
    assert [len(batch) for batch in batches] == [16, 16, 3, 1, 1]
    assert list(parallel.file_batches([])) == []
    settings = parallel.SourceSettings.from_config(config(tmp_path), classify=False)
    parallel._initialise(settings)
    result = parallel._run_batch([files[-1]])
    assert not result.units
    assert result.diagnostics[0]["severity"] == "error"


def test_worker_reuses_parser_and_has_no_provider_settings(tmp_path):
    """Only extraction fields cross IPC; lazy parser instances survive multiple batches."""
    path = tmp_path / "a.py"
    path.write_text("def f(): return 1")
    cfg = replace(config(tmp_path), measure_options={"secret": {"api_key": "private"}})
    settings = parallel.SourceSettings.from_config(cfg, classify=False)
    assert "private" not in repr(settings)
    assert "measure_options" not in {field.name for field in fields(settings)}
    parallel._initialise(settings)
    files = [("root0", "a.py", path, "python")]
    with patch.object(
        parallel, "TreeSitterExtractor", wraps=parallel.TreeSitterExtractor
    ) as factory:
        first, second = parallel._run_batch(files), parallel._run_batch(files)
    assert factory.call_count == 1
    assert first.units == second.units


def test_scheduler_bound_order_and_cancellation(monkeypatch):
    """A fake executor checks queue bounds and failure cleanup without timing assumptions."""
    futures = []

    class Future:
        def __init__(self, value):
            self.value, self.done, self.cancelled = value, False, False

        def result(self):
            self.done = True
            if self.value == 3:
                raise RuntimeError("worker died")
            return self.value

        def cancel(self):
            self.cancelled = True

    class Pool:
        def __init__(self, **kwargs):
            assert kwargs["max_workers"] == 2
            assert kwargs["mp_context"].get_start_method() == "spawn"

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def submit(self, function, value):
            assert sum(not f.done for f in futures) < 4
            future = Future(value)
            futures.append(future)
            return future

    monkeypatch.setattr(parallel, "ProcessPoolExecutor", Pool)
    monkeypatch.setattr(parallel, "file_batches", lambda files: iter(range(20)))
    stream = parallel.extract_parallel(SimpleNamespace(), [], 2)
    assert [next(stream)[0] for _ in range(3)] == [0, 1, 2]
    with pytest.raises(RunError, match="worker died"):
        next(stream)
    assert all(f.cancelled for f in futures if not f.done)


@pytest.mark.parametrize("elapsed", [0.0, 0.25])
def test_extraction_cpu_clock_preserves_measured_delta(tmp_path, monkeypatch, elapsed):
    """Extraction reports the clock delta even when a batch fits within one tick."""
    source = tmp_path / "a.py"
    source.write_text("def f(): return 1", encoding="utf-8")
    settings = parallel.SourceSettings.from_config(config(tmp_path), classify=False)
    monkeypatch.setattr(parallel, "_SETTINGS", settings)
    monkeypatch.setattr(parallel, "_EXTRACTORS", {})
    with patch.object(parallel.time, "process_time", side_effect=[4.0, 4.0 + elapsed]):
        result = parallel._run_batch([("root0", "a.py", source, "python")])
    assert result.units
    assert not result.diagnostics
    assert result.cpu_seconds == elapsed
