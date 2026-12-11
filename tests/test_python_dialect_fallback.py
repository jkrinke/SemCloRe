"""Whole-source Python fallback retains one profile and auditable attempts."""

import hashlib
import json
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import pytest

from semclore import python_dialects
from semclore.bundle import BundleReader, BundleWriter
from semclore.cli import main, parser
from semclore.config import load_config
from semclore.engine import detect, resolved_config
from semclore.extraction import Analysis, TreeSitterExtractor
from semclore.models import ConfigError
from semclore.normalization import Normalization, normalize

POLICY = "python3-then-python2"


def configuration(root, *options, command="extract"):
    return load_config(
        parser().parse_args(
            [
                command,
                str(root),
                "--python-dialect",
                POLICY,
                "--min-lines",
                "1",
                "--output",
                "-",
                *options,
            ]
        )
    )


def selections(report):
    return [
        d["python_dialect_selection"]
        for d in report["diagnostics"]
        if d.get("node_type") == "python_dialect_selection"
    ]


def test_python2_only_source_is_admitted_after_python3_syntax_rejection(tmp_path, capsys):
    (tmp_path / "legacy.py").write_text("def f():\n    print 1\n")
    args = ["extract", str(tmp_path), "--min-lines", "1", "--output", "-"]
    assert main([*args, "--python-dialect", "python3"]) == 3
    rejected = json.loads(capsys.readouterr().out)
    assert not rejected["units"]
    assert main([*args, "--python-dialect", "python3-then-python2"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert len(report["units"]) == 1
    assert report["units"][0]["python_dialect"] == "python2"
    selection = selections(report)[0]
    assert selection["selected_dialect"] == selection["analysis_dialect"] == "python2"
    assert [(a["dialect"], a["status"]) for a in selection["attempts"]] == [
        ("python3", "rejected"),
        ("python2", "accepted"),
    ]
    assert report["run"]["status"] == "complete"
    assert report["statistics"]["files_with_parse_errors"] == 0


@pytest.mark.parametrize("source", ["x=1\n", "# no methods\n", 'x=f"hello"\n', ""])
def test_clean_python3_without_methods_never_attempts_python2(tmp_path, monkeypatch, source):
    (tmp_path / "clean.py").write_text(source)
    original = python_dialects.validate_source
    calls = []

    def validate(source, dialect):
        calls.append(dialect)
        assert dialect == "python3"
        return original(source, dialect)

    monkeypatch.setattr(python_dialects, "validate_source", validate)
    report = detect(configuration(tmp_path), extract_only=True)
    assert not report["units"] and report["run"]["status"] == "complete"
    assert calls and set(calls) == {"python3"}
    selection = selections(report)[0]
    assert selection["selected_dialect"] == "python3" and len(selection["attempts"]) == 1
    assert report["statistics"]["source_outcomes"]["no_methods"] == 1


def test_filtered_methods_never_trigger_fallback(tmp_path, monkeypatch):
    (tmp_path / "short.py").write_text("def f():\n    return 1\n")
    original = python_dialects.validate_source

    def validate(source, dialect):
        assert dialect == "python3"
        return original(source, dialect)

    monkeypatch.setattr(python_dialects, "validate_source", validate)
    report = detect(configuration(tmp_path, "--min-lines", "10"), extract_only=True)
    assert not report["units"] and report["statistics"]["source_outcomes"]["filtered"] == 1
    assert selections(report)[0]["selected_dialect"] == "python3"


def test_policy_identity_tracks_concrete_normalization_revisions(monkeypatch):
    options = Normalization(python_dialect=POLICY)
    before = options.fingerprint
    version = Normalization.version.fget
    monkeypatch.setattr(
        Normalization,
        "version",
        property(lambda self: version(self) + (self.python_dialect != POLICY)),
    )
    assert options.version == 8 and options.fingerprint != before


def test_both_rejections_keep_both_reasons_and_recover_python3_only(tmp_path):
    source = "def common():\n    return 1\ndef legacy():\n    print 1\nbad = (\n"
    (tmp_path / "broken.py").write_text(source)
    config = configuration(tmp_path)
    report = detect(config, extract_only=True)
    selection = selections(report)[0]
    assert selection["selected_dialect"] is None and selection["analysis_dialect"] == "python3"
    assert [a["status"] for a in selection["attempts"]] == ["rejected", "rejected"]
    assert all(a["diagnostics"][0]["severity"] == "error" for a in selection["attempts"])
    assert {u["name"] for u in report["units"]} == {"common"}
    assert report["run"]["status"] == "partial"
    assert report["statistics"]["source_outcomes"]["parse_error"] == 1
    assert all(u["parse_status"] == "recovered-file" for u in report["units"])
    assert any(
        d["severity"] == "error" and d["reason"].startswith("python2:")
        for d in report["diagnostics"]
    )
    native3 = detect(
        replace(config, normalization=replace(config.normalization, python_dialect="python3")),
        extract_only=True,
    )
    native2 = detect(
        replace(config, normalization=replace(config.normalization, python_dialect="python2")),
        extract_only=True,
    )
    assert [u["id"] for u in report["units"]] == [u["id"] for u in native3["units"]]
    assert {u["name"] for u in native2["units"]} == {"common", "legacy"}
    files = detect(replace(config, unit="file"), extract_only=True)
    assert not files["units"] and files["run"]["status"] == "partial"


@pytest.mark.parametrize(
    "failure",
    [OSError("backend"), ValueError("backend"), MemoryError("bounded"), RuntimeError("backend")],
)
@pytest.mark.parametrize("failed_dialect", ["python3", "python2"])
def test_only_syntax_errors_trigger_fallback(monkeypatch, failure, failed_dialect):
    calls = []

    def validate(source, dialect):
        calls.append(dialect)
        if dialect == failed_dialect:
            raise failure
        raise SyntaxError("rejected")

    monkeypatch.setattr(python_dialects, "validate_source", validate)
    selection = {"attempts": [], "selected_dialect": None, "analysis_dialect": None}
    with pytest.raises(type(failure), match=str(failure)):
        python_dialects.select_source_dialect("x=1", selection)
    assert calls == (["python3"] if failed_dialect == "python3" else ["python3", "python2"])
    assert selection["attempts"][-1]["status"] == "error"
    assert selection["attempts"][-1]["error_type"] == type(failure).__name__
    assert selection["selected_dialect"] is selection["analysis_dialect"] is None


@pytest.mark.parametrize("stage", ["extraction", "normalization", "diagnostics"])
def test_later_failures_do_not_retry_python2(tmp_path, monkeypatch, stage):
    (tmp_path / "modern.py").write_text("def f():\n    return 1\n")
    calls = []
    original = python_dialects.validate_source

    def validate(source, dialect):
        calls.append(dialect)
        return original(source, dialect)

    monkeypatch.setattr(python_dialects, "validate_source", validate)
    if stage == "normalization":
        monkeypatch.setattr(
            "semclore.engine.normalize",
            lambda *a, **k: (_ for _ in ()).throw(ValueError("representation failure")),
        )
    elif stage == "extraction":
        monkeypatch.setattr(
            TreeSitterExtractor,
            "analyze",
            lambda *a, **k: (_ for _ in ()).throw(OSError("extraction failure")),
        )
    else:
        monkeypatch.setattr(
            TreeSitterExtractor,
            "analyze",
            lambda *a, **k: Analysis(
                (), (), ({"severity": "error", "reason": "grammar failure", "node_type": "ERROR"},)
            ),
        )
    report = detect(configuration(tmp_path), extract_only=True)
    assert calls and set(calls) == {"python3"}
    assert not report["units"] and report["run"]["status"] == "partial"
    assert selections(report)[0]["selected_dialect"] == "python3"


@pytest.mark.parametrize(
    "content,extra,outcome",
    [
        (b"\xff", [], "read_error"),
        (b"x=1", ["--max-file-bytes", "2"], "size_excluded"),
        (b"x=\0", [], "read_error"),
    ],
)
def test_read_decode_and_size_failures_do_not_attempt_dialects(tmp_path, content, extra, outcome):
    (tmp_path / "input.py").write_bytes(content)
    with patch(
        "semclore.python_dialects.select_source_dialect",
        side_effect=AssertionError("must not select"),
    ):
        report = detect(configuration(tmp_path, *extra), extract_only=True)
    assert not selections(report)
    assert report["statistics"]["source_outcomes"][outcome] == 1


def test_backend_error_attempt_is_retained_in_diagnostics(tmp_path, monkeypatch):
    (tmp_path / "bad.py").write_text("def f():\n    print 1\n")
    original = python_dialects.validate_source

    def validate(source, dialect):
        if dialect == "python2":
            raise OSError("parser backend unavailable")
        return original(source, dialect)

    monkeypatch.setattr(python_dialects, "validate_source", validate)
    report = detect(configuration(tmp_path), extract_only=True)
    assert [a["status"] for a in selections(report)[0]["attempts"]] == ["rejected", "error"]
    assert report["run"]["status"] == "partial" and not report["units"]


def test_policy_configuration_and_effective_identity(tmp_path):
    with pytest.raises(ConfigError, match="explicit --threshold"):
        configuration(tmp_path, command="detect")
    toml = tmp_path / "run.toml"
    toml.write_text('[representation]\npython_dialect="python3-then-python2"\n')
    config = load_config(
        parser().parse_args(["extract", str(tmp_path), "--config", str(toml), "--output", "-"])
    )
    assert resolved_config(config)["representation"]["version"] == 8
    assert (
        config.normalization.fingerprint
        != replace(config.normalization, python_dialect="python3").fingerprint
    )
    with pytest.raises(ConfigError, match="Python only"):
        configuration(tmp_path, "--language", "java")
    with pytest.raises(ConfigError, match="before normalization"):
        normalize("x=1", "python", config.normalization)
    with pytest.raises(ConfigError, match="before constructing"):
        TreeSitterExtractor("python", python_dialect=POLICY)
    with pytest.raises(ConfigError, match="source rendering"):
        configuration(tmp_path, "--render", "syntax")
    with pytest.raises(ConfigError, match="source rendering"):
        detect(replace(config, rendering="syntax"), extract_only=True)
    overridden = load_config(
        parser().parse_args(
            [
                "extract",
                str(tmp_path),
                "--config",
                str(toml),
                "--python-dialect",
                "python3",
            ]
        )
    )
    assert overridden.normalization.python_dialect == "python3"


def test_read_error_does_not_attempt_selection(tmp_path, monkeypatch):
    source = tmp_path / "unreadable.py"
    source.write_text("x=1\n")
    original = Path.open

    def open_file(path, *a, **k):
        if path == source:
            raise OSError("read failure")
        return original(path, *a, **k)

    monkeypatch.setattr(Path, "open", open_file)
    with patch(
        "semclore.python_dialects.select_source_dialect",
        side_effect=AssertionError("must not select"),
    ):
        report = detect(configuration(tmp_path), extract_only=True)
    assert not selections(report) and report["statistics"]["source_outcomes"]["read_error"] == 1


@pytest.mark.parametrize("resource_error", [False, True])
def test_aborted_bundle_retains_attempts_and_incomplete_marker(
    tmp_path, monkeypatch, resource_error
):
    source = tmp_path / "input"
    source.mkdir()
    (source / "bad.py").write_text("def good():\n    return 1\nbad=(\n")
    writers = []

    def writer(*a, **k):
        result = BundleWriter(*a, **k)
        writers.append(result)
        return result

    monkeypatch.setattr("semclore.engine.BundleWriter", writer)
    if resource_error:

        def unavailable(*a, **k):
            raise MemoryError("bounded")

        monkeypatch.setattr(python_dialects, "validate_source", unavailable)
    config = configuration(
        source, "--format", "bundle", "--output", str(tmp_path / "out"), "--parse-errors", "strict"
    )
    if resource_error:
        with pytest.raises(MemoryError, match="bounded"):
            detect(config, extract_only=True)
    else:
        from semclore.models import RunError

        with pytest.raises(RunError, match="strict"):
            detect(config, extract_only=True)
    stage = writers[0].directory
    assert (stage / "INCOMPLETE.json").exists() and not (stage / "manifest.json").exists()
    attempts = selections({"diagnostics": list(writers[0].diagnostics)})[0]["attempts"]
    assert [a["status"] for a in attempts] == (
        ["error"] if resource_error else ["rejected", "rejected"]
    )


def test_strict_policy_accepts_successful_python2_fallback(tmp_path):
    (tmp_path / "good.py").write_text("def f():\n    print 1\n")
    report = detect(configuration(tmp_path, "--parse-errors", "strict"), extract_only=True)
    assert report["run"]["status"] == "complete" and len(report["units"]) == 1


def test_canonical_views_are_concrete_and_omission_of_source_is_preserved(tmp_path):
    (tmp_path / "legacy.py").write_text("def async(True):\n    return True\n")
    (tmp_path / "modern.py").write_text("def modern(value):\n    return value\n")
    config = configuration(
        tmp_path,
        "--profile",
        "consistent",
        "--python-whitespace",
        "canonical",
        "--primary",
        "exact",
        "--threshold",
        "1",
        "--no-include-source",
        command="detect",
    )
    report = detect(config)
    assert report["run"]["config"]["representation"]["version"] == 8
    assert {u["python_dialect"] for u in report["units"]} == {"python2", "python3"}
    assert all(u["representation"]["version"] == 7 for u in report["units"])
    assert all("source" not in u and "comparison_text" not in u for u in report["units"])
    assert len(report["pairs"]) == 1


@pytest.mark.parametrize("profile", ["raw", "comments", "consistent"])
@pytest.mark.parametrize("unit,scope", [("method", "full"), ("method", "body"), ("file", "full")])
def test_serial_parallel_bundle_preserves_occurrences_selected_views_and_spans(
    tmp_path, profile, unit, scope
):
    source = tmp_path / "input"
    source.mkdir()
    texts = {
        "a.py": "# café\nclass C:\n    def async(True):\n        return True\n",
        "b.py": "# café\nclass C:\n    def async(True):\n        return True\n",
        "c.py": 'class C:\n    def modern(self):\n        return f"café"\n',
        "empty.py": "x=1\n",
    }
    for path, text in texts.items():
        (source / path).write_bytes(text.encode())
    reports = []
    for workers, fmt in [(1, "json"), (2, "bundle")]:
        out = tmp_path / fmt
        args = [
            "detect",
            str(source),
            "--python-dialect",
            POLICY,
            "--" + unit,
            "--scope",
            scope,
            "--profile",
            profile,
            "--primary",
            "exact",
            "--threshold",
            "1",
            "--min-lines",
            "1",
            "--extraction-workers",
            str(workers),
            "--workers",
            str(workers),
            "--format",
            fmt,
            "--output",
            str(out),
            "--include-source",
            "--secondary",
            "nicad-lcs",
        ]
        if unit == "method":
            args += ["--classify-clones"]
        assert main(args) == 0
        if fmt == "json":
            report = json.loads((out / "results.json").read_text())
        else:
            reader = BundleReader(out)
            report = {
                **reader.summary,
                **{k: list(reader.records(k)) for k in ("units", "pairs", "diagnostics")},
            }
        assert len(selections(report)) == 4
        assert len(report["units"]) == (3 if unit == "method" else 4)
        assert len(report["pairs"]) == 1
        for record in report["units"]:
            raw = (source / record["path"]).read_bytes()
            original = raw[record["start_byte"] : record["end_byte"]]
            assert record["source"] == original.decode()
            assert record["source_hash"] == hashlib.sha256(original).hexdigest()
            expected = "python2" if record["path"] in {"a.py", "b.py"} else "python3"
            assert record["python_dialect"] == expected
            view = record["representation"]
            assert view["python_dialect"] == expected
            assert (
                view["fingerprint"]
                == Normalization(
                    **{
                        k: v
                        for k, v in view.items()
                        if k not in {"version", "fingerprint", "scope"}
                    }
                ).fingerprint
            )
        reports.append(report)
    for key in ("units", "pairs", "diagnostics"):
        assert reports[0][key] == reports[1][key]
    assert reports[0]["run"]["status"] == reports[1]["run"]["status"] == "complete"
