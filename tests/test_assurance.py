"""Properties, hostile report data, strict configuration and command workflows."""

import importlib
import json
import runpy
import shutil
import subprocess
import tomllib
from dataclasses import replace
from html.parser import HTMLParser
from pathlib import Path
from unittest.mock import Mock, patch

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from semclore.cache import VectorCache
from semclore.cli import main, parser
from semclore.config import load_config
from semclore.engine import detect, preparation, write_report
from semclore.extraction import LexicalSpan, TreeSitterExtractor
from semclore.html_report import SCRIPT, render_html
from semclore.measures import (
    TextMeasure,
    bounded_cosine,
    edit_distance,
    line_lcs,
    load_measure,
)
from semclore.models import ConfigError, MeasureMetadata, RunContext, RunError, Snippet
from semclore.normalization import Normalization, lexical_text, normalize


def configuration(root, *extra):
    """Make every test independent of the working directory and existing reports."""
    return load_config(
        parser().parse_args(
            [
                "detect",
                str(root),
                "--file",
                "--primary",
                "exact",
                "--threshold",
                "1",
                "--output",
                "-",
                *extra,
            ]
        )
    )


@pytest.mark.parametrize("encoding", ["base64_codec", "hex_codec", "rot_13", "unknown"])
def test_nontext_encoding_is_a_configuration_error(tmp_path, capsys, encoding):
    with pytest.raises(ConfigError, match="source encoding"):
        configuration(tmp_path, "--encoding", encoding)
    with pytest.raises(SystemExit) as error:
        main(["detect", str(tmp_path), "--encoding", encoding])
    assert error.value.code == 2
    assert "Traceback" not in capsys.readouterr().err


@pytest.mark.parametrize("encoding", ["utf-8", "utf-16", "utf-32", "cp1252"])
def test_text_encoding_remains_supported(tmp_path, encoding):
    (tmp_path / "source.py").write_bytes("café = 1\n".encode(encoding))
    report = detect(configuration(tmp_path, "--encoding", encoding))
    assert report["units"]


def test_idna_text_encoding_accepts_ascii_source(tmp_path):
    (tmp_path / "source.py").write_text("name = 'ascii'\n", encoding="ascii")
    report = detect(configuration(tmp_path, "--encoding", "idna"))
    assert report["units"]


def test_source_omission_rejects_request_recording_before_provider_use(tmp_path):
    with patch("semclore.ollama.HTTPClient") as client:
        with pytest.raises(ConfigError, match="requests contain source"):
            configuration(tmp_path, "--no-include-source", "--validation-record-requests")
        path = tmp_path / "conflict.toml"
        path.write_text("[report]\ninclude_source=false\n[validation]\nrecord_requests=true\n")
        with pytest.raises(ConfigError, match="requests contain source"):
            configuration(tmp_path, "--config", str(path))
        # CLI overrides resolve before the conflict check.
        config = configuration(tmp_path, "--config", str(path), "--include-source")
        assert config.include_source
        # Protect programmatic configurations as well as CLI/TOML callers.
        with pytest.raises(ConfigError, match="requests contain source"):
            detect(replace(config, include_source=False))
        client.assert_not_called()


@given(st.text(max_size=25), st.text(max_size=25))
@settings(max_examples=60)
def test_edit_distance_metric_and_native_equivalence(left, right):
    distance = edit_distance(left, right)
    assert distance == edit_distance(right, left)
    assert abs(len(left) - len(right)) <= distance <= max(len(left), len(right))
    native = load_measure("edit-distance", {"backend": "rapidfuzz"})
    assert native.score(left, right) == distance
    assert edit_distance(left, left) == 0


@given(st.lists(st.text(alphabet="abc \t", max_size=20), max_size=10))
def test_layout_is_idempotent(lines):
    options = Normalization(layout=True, layout_literals="normalize")
    once = normalize("\r\n".join(lines), "text", options)
    assert normalize(once, "text", options) == once


@given(st.text(alphabet="ab \n", max_size=30), st.text(alphabet="ab \n", max_size=30))
def test_line_lcs_bounds_symmetry_and_identity(left, right):
    assert line_lcs(left, right) == line_lcs(right, left)
    assert 0 <= line_lcs(left, right) <= 1
    assert line_lcs(left, left) == 1


def test_tfidf_fits_full_occurrence_corpus_and_zero_vectors_fail():
    texts = ["a a b", "a c", "a c"]
    corpus = [Snippet(str(i), "text", text) for i, text in enumerate(texts)]
    selected = load_measure("tfidf-cosine", {})
    selected.prepare(corpus, RunContext({}))
    assert selected.metadata.corpus_dependent
    assert selected.score(texts[0], texts[1]) == pytest.approx(selected.score(texts[1], texts[0]))
    assert 0 < selected.score(texts[0], texts[1]) < 1
    assert selected.score(texts[0], texts[0]) == pytest.approx(1)
    selected.prepare([Snippet("z", "text", " ")], RunContext({}))
    with pytest.raises(RunError, match="zero vector"):
        selected.score(" ", " ")
    selected.close()
    assert selected.vectors == {}
    with pytest.raises(ConfigError):
        load_measure("tfidf-cosine", {"unknown": True})
    assert load_measure("ollama-cosine", {"model": "demo"}).metadata.id == "ollama-cosine"


def test_kernel_validation_and_backend_reset():
    for value in (float("nan"), float("inf"), -1.1, 1.1):
        with pytest.raises(RunError):
            bounded_cosine(value)
    assert bounded_cosine(1 + 1e-15) == 1
    assert line_lcs("", "") == 1
    selected = TextMeasure("edit-distance")
    selected.validate_config({"backend": "rapidfuzz"})
    assert selected.metadata.implementation == "rapidfuzz"
    selected.validate_config({"backend": "python"})
    assert selected.metadata.implementation == "python"
    for name, options in (
        ("levenshtein", {"backend": "bad"}),
        ("exact", {"unknown": 1}),
        ("char-ngram-dice", {"n": 0}),
    ):
        with pytest.raises(ConfigError):
            load_measure(name, options)
    with pytest.raises(RunError):
        TextMeasure("invalid").score("a", "b")


@pytest.mark.parametrize(
    "contents",
    [
        "unknown = true",
        "schema_version = 2",
        "[input]\nunknown = true",
        "input = 3",
        "[input]\nroots = 3",
        '[input]\nlanguages = ["unknown"]',
        '[input]\nencoding = "unknown"',
        "[input]\nmax_file_bytes = 0",
        '[comparison]\nunit = "unknown"',
        '[comparison]\nmode = "unknown"',
        "[comparison]\nprimary = 3",
        '[comparison]\nprimary = "exact"\nmeasure = "line-lcs"',
        '[comparison]\nsecondary = ["exact", "exact"]',
        '[comparison]\nsecondary = ["exact"]',
        "[comparison]\nthreshold = nan",
        "[comparison]\nthreshold = " + "9" * 500,
        '[comparison]\ncross_language = "yes"',
        '[representation]\nprofile = "unknown"',
        '[representation]\nidentifiers = "unknown"',
        '[representation]\nscope = "body"',
        "[extraction]\nmin_lines = 0",
        '[extraction]\nparse_errors = "unknown"',
        "[report]\ndirectory = 3",
        '[report]\nformats = ["pdf"]',
        '[report]\ngroups = "cliques"',
        "[measures]\nexact = 3",
        "[measures.other]\noption = 1",
        "[measures.exact]\noption = nan",
        "not valid toml =",
    ],
)
def test_strict_toml_failures(tmp_path, contents):
    path = tmp_path / "bad.toml"
    path.write_text(contents)
    with pytest.raises(ConfigError):
        args = parser().parse_args(["detect", str(tmp_path), "--config", str(path)])
        args.unit = None if "unit =" in contents else "file"
        args.primary = None if "primary =" in contents else "exact"
        args.threshold = None if "threshold =" in contents else 1
        args.output = None if "directory =" in contents else "-"
        if "roots =" in contents:
            args.roots = []
        load_config(args)


def test_config_roots_paths_and_explicit_options(tmp_path):
    for arguments in (
        ["detect"],
        ["detect", str(tmp_path), "--threshold", "1", "--mode", "between"],
    ):
        with pytest.raises(ConfigError):
            load_config(parser().parse_args(arguments))
    with pytest.raises(ConfigError):
        configuration(tmp_path, "--config", str(tmp_path / "missing"))
    with pytest.raises(ConfigError):
        configuration(tmp_path, "--ollama-model", "demo")
    selected = configuration(
        tmp_path,
        "--secondary",
        "ollama-cosine",
        "--ollama-model",
        "demo",
        "--ollama-url",
        "http://localhost:11434",
        "--embedding-cache",
        str(tmp_path),
    )
    assert selected.measure_options["ollama-cosine"]["model"] == "demo"
    link = tmp_path / "link"
    link.symlink_to(tmp_path, target_is_directory=True)
    with pytest.raises(ConfigError, match="Symlink"):
        configuration(link)
    with pytest.raises(ConfigError):
        configuration(tmp_path, "--output", str(tmp_path))
    with pytest.raises(ConfigError):
        configuration(tmp_path / "absent")


class ScriptCollector(HTMLParser):
    """Extract script text through the browser's HTML tokenization boundary."""

    def __init__(self):
        super().__init__()
        self.scripts, self.current = [], None

    def handle_starttag(self, tag, attrs):
        if tag == "script":
            self.current = dict(attrs).get("id", "code")
            self.scripts.append([self.current, ""])

    def handle_data(self, data):
        if self.current:
            self.scripts[-1][1] += data

    def handle_endtag(self, tag):
        if tag == "script":
            self.current = None


def test_html_inert_hostile_source_and_atomic_reports(tmp_path):
    hostile = '</script><script>alert("bad")</script>&\u2028'
    (tmp_path / "a.py").write_bytes(hostile.encode("utf-8"))
    (tmp_path / "b.py").write_bytes(hostile.encode("utf-8"))
    report = detect(configuration(tmp_path))
    rendered = render_html(report)
    collector = ScriptCollector()
    collector.feed(rendered)
    assert len(collector.scripts) == 2
    payload = json.loads(next(text for name, text in collector.scripts if name == "report-data"))
    assert payload["units"][0]["source"] == hostile
    assert "innerHTML" not in rendered
    destination = tmp_path / "report"
    write_report(report, destination, formats=("json", "html"))
    assert (destination / "index.html").read_text(encoding="utf-8") == rendered
    previous = (destination / "results.json").read_bytes()
    with patch("semclore.engine.render_html", side_effect=ValueError("render failure")):
        with pytest.raises(ValueError):
            write_report(report, destination, overwrite=True, formats=("json", "html"))
    assert (destination / "results.json").read_bytes() == previous
    assert not list(destination.glob(".report-*"))
    with pytest.raises(ConfigError):
        write_report(report, destination, formats=("pdf",))
    assert write_report(report, tmp_path / "only-html", formats=("html",)).name == "index.html"


def test_cli_workflows_exit_status_and_module_entry(tmp_path, capsys):
    (tmp_path / "a.py").write_text("def f():\n    return 1\n")
    (tmp_path / "b.py").write_text("def f():\n    return 1\n")
    assert main([]) == 0
    assert main(["languages"]) == 0
    assert main(["measures"]) == 0
    assert main(["cache", "inspect", "--directory", str(tmp_path)]) == 0
    cache = VectorCache(tmp_path)
    cache.put("k", [1])
    cache.close()
    assert main(["cache", "clear", "--directory", str(tmp_path)]) == 0
    capsys.readouterr()
    assert main(["extract", str(tmp_path), "--min-lines", "1", "--output", "-"]) == 0
    extracted = json.loads(capsys.readouterr().out)
    assert extracted["run"]["operation"] == "extract"
    assert len(extracted["units"]) == 2 and not extracted["pairs"]
    assert not extracted["run"]["comparators"]
    assert (
        main(
            [
                "detect",
                str(tmp_path),
                "--threshold",
                "1",
                "--primary",
                "exact",
                "--min-lines",
                "1",
                "--output",
                str(tmp_path / "output"),
                "--fail-on-clones",
            ]
        )
        == 4
    )
    assert (tmp_path / "output/index.html").exists()
    (tmp_path / "bad.py").write_text("def broken(:\n    pass\n")
    assert (
        main(["detect", str(tmp_path), "--threshold", "1", "--min-lines", "1", "--output", "-"])
        == 3
    )
    with patch("semclore.cli.detect", side_effect=RunError("failure")):
        assert main(["detect", str(tmp_path), "--threshold", "1", "--output", "-"]) == 1
    with patch("semclore.cli.detect", side_effect=KeyboardInterrupt):
        assert main(["detect", str(tmp_path), "--threshold", "1", "--output", "-"]) == 130
    with patch("sys.argv", ["semclore", "measures"]), pytest.raises(SystemExit) as status:
        runpy.run_module("semclore", run_name="__main__")
    assert status.value.code == 0


def test_resource_lifecycle_and_unavailable_adapter():
    selected = Mock()
    selected.metadata = MeasureMetadata("broken", "similarity", 0, 1)
    selected.prepare.side_effect = ValueError("prepare")
    with (
        pytest.raises(RunError, match="preparation failed"),
        preparation(selected, [], RunContext({})),
    ):
        pass
    selected.prepare.side_effect = None
    selected.prepare.return_value.close.side_effect = OSError("cleanup")
    with pytest.raises(RunError, match="cleanup failed"), preparation(selected, [], RunContext({})):
        pass
    with pytest.raises(ConfigError):
        TreeSitterExtractor("unknown")
    with patch("semclore.extraction.importlib.import_module", side_effect=ImportError("missing")):
        with pytest.raises(ConfigError, match="Install"):
            TreeSitterExtractor("python")


def test_lexical_span_boundaries_and_missing_grammar_context():
    with pytest.raises(ValueError):
        lexical_text("abc", (LexicalSpan(0, 4, "identifier"),), Normalization())
    with pytest.raises(ConfigError):
        normalize("int a;", "c", Normalization(strip_comments=True))
    assert (
        lexical_text(
            "a b",
            (LexicalSpan(0, 1, "identifier"), LexicalSpan(2, 3, "identifier")),
            Normalization(identifiers="consistent"),
        )
        == "ID1 ID2"
    )
    with pytest.raises(ValueError):
        normalize('"unterminated', "python", Normalization(strip_comments=True))


def test_uninstalled_version_fallback():
    from importlib.metadata import PackageNotFoundError

    import semclore

    with patch("importlib.metadata.version", side_effect=PackageNotFoundError):
        importlib.reload(semclore)
        expected = tomllib.loads((Path(__file__).parents[1] / "pyproject.toml").read_text())
        assert semclore.__version__ == expected["project"]["version"]


def test_forced_cpp_headers_columns_and_model_discovery(tmp_path, capsys):
    source = "// 😀\nclass C { int f() { return 1; } };\n"
    (tmp_path / "source.h").write_bytes(source.encode("utf-8"))
    config = replace(
        configuration(tmp_path, "--force-language", "cpp", "--min-lines", "1"), unit="method"
    )
    report = detect(config)
    unit = report["units"][0]
    assert unit["language"] == "cpp"
    assert unit["start_column"] == 10
    assert unit["parse_status"] == "clean"
    assert source.encode()[unit["start_byte"] : unit["end_byte"]].decode() == unit["source"]
    for forced in ("unknown", "text"):
        with pytest.raises(ConfigError):
            args = parser().parse_args(["detect", str(tmp_path), "--threshold", "1"])
            args.force_language = forced
            load_config(args)
    with patch(
        "semclore.ollama.HTTPClient.request", return_value={"models": [{"name": "embedding-model"}]}
    ):
        assert parser().parse_args(["models"]).ollama_url == "http://localhost:11434"
        assert main(["models", "--ollama-url", "http://localhost:11434"]) == 0
    assert json.loads(capsys.readouterr().out)["models"][0]["name"] == "embedding-model"


@pytest.mark.skipif(shutil.which("node") is None, reason="Node needed for HTML script assurance")
def test_html_script_executes_and_filters(tmp_path):
    for name in ("a", "b"):
        (tmp_path / f"{name}.py").write_text("same")
    report = detect(configuration(tmp_path))
    runner = Path(__file__).with_name("html_review.cjs")
    for selected in (
        report,
        detect(configuration(tmp_path), extract_only=True),
        detect(replace(configuration(tmp_path), include_source=False)),
    ):
        result = subprocess.run(
            [shutil.which("node"), str(runner)],
            input=json.dumps({"data": selected, "script": SCRIPT}),
            text=True,
            capture_output=True,
            timeout=15,
            check=True,
        )
        assert "checks passed" in result.stdout
