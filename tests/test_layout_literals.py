"""Literal contents must survive the default layout transformation."""

import hashlib
import json
import tokenize
from dataclasses import replace
from unittest.mock import patch

import pytest

from semclore.bundle import BundleReader
from semclore.calibration import calibrated_default
from semclore.cli import main, parser
from semclore.config import load_config
from semclore.engine import detect, resolved_config
from semclore.extraction import LexicalSpan, TreeSitterExtractor
from semclore.models import ConfigError
from semclore.normalization import Normalization, normalize
from semclore.rendering import render_syntax


def test_literal_blank_line_difference_survives_layout():
    left = 'def f():\n    return """a\n\nb"""\n'
    right = left.replace("a\n\nb", "a\nb")
    options = Normalization(layout=True, strip_comments=True)
    assert normalize(left, "python", options) != normalize(right, "python", options)


def test_default_layout_policy_and_explicit_normalization(tmp_path):
    args = ["detect", str(tmp_path), "--profile", "comments", "--threshold", "1"]
    default = load_config(parser().parse_args(args))
    assert default.normalization.layout_literals == "preserve"
    assert default.normalization.version == 6
    explicit = load_config(parser().parse_args([*args, "--layout-literals", "normalize"]))
    assert explicit.normalization.layout_literals == "normalize"
    assert explicit.normalization.version == 2
    assert resolved_config(explicit)["representation"]["layout_literals"] == "normalize"


def test_default_raw_does_not_require_a_lexical_adapter():
    options = Normalization()
    assert not options.needs_tokens
    assert options.version == 2
    assert normalize("unparsed\r\n  text\n", "text", options) == "unparsed\r\n  text\n"


@pytest.mark.parametrize("language", ["python", "c", "cpp", "java", "text"])
@pytest.mark.parametrize("policy", ["preserve", "normalize"])
def test_inactive_policy_retains_historical_identity(language, policy):
    raw = Normalization(layout_literals=policy)
    assert normalize("unparsed\r\n  text\n", language, raw) == "unparsed\r\n  text\n"
    assert raw.fingerprint == Normalization(layout_literals="normalize").fingerprint
    abstracted = Normalization(layout=True, literals=True, layout_literals=policy)
    historical = replace(abstracted, layout_literals="normalize")
    assert not abstracted.preserves_layout_literals
    assert abstracted.version == historical.version == 2
    assert abstracted.fingerprint == historical.fingerprint
    abstracted.validate_language("python" if language == "text" else language)


def test_cli_default_preservation_does_not_borrow_historical_threshold(tmp_path):
    args = ["detect", str(tmp_path), "--profile", "comments", "--primary", "line-lcs"]
    with pytest.raises(ConfigError, match="explicit --threshold"):
        load_config(parser().parse_args(args))
    historical = load_config(parser().parse_args([*args, "--layout-literals", "normalize"]))
    assert historical.threshold_provenance["source"] == "calibrated"
    assert historical.normalization.version == 2


@pytest.mark.parametrize("dialect", [None, "python2", "python3"])
@pytest.mark.parametrize("newline", ["\n", "\r\n", "\r", "\r\r\n"])
def test_python_literal_bytes_survive_outer_layout_and_lexical_edits(dialect, newline):
    literal = 'u"""café' + newline + " \t" + newline + "    # opaque  \t" + newline + '\\1\\g<0>"""'
    source = (
        "    def f(value):"
        + newline
        + "        # café remove me"
        + newline
        + "        return "
        + literal
        + newline
        + newline
    )
    options = Normalization(
        layout=True,
        strip_comments=True,
        identifiers="consistent",
        python_dialect=dialect,
        layout_literals="preserve",
    )
    result = normalize(source, "python", options)
    assert result == "def ID1(ID2):\n    return " + literal
    assert "remove me" not in result
    assert literal in result


@pytest.mark.parametrize("dialect", [None, "python2", "python3"])
def test_escaped_string_continuations_and_multiple_atoms(dialect):
    literal = '"first\\\r\n \tsecond"'
    source = "    x=" + literal + '; y="""a\n\nb"""; z=12\r\n'
    options = Normalization(layout=True, python_dialect=dialect, layout_literals="preserve")
    assert normalize(source, "python", options) == "x=" + literal + '; y="""a\n\nb"""; z=12'
    # Explicit literal abstraction still applies before layout.
    abstracted = normalize(source, "python", replace(options, literals=True))
    assert abstracted == "x=STR; y=STR; z=NUM"


@pytest.mark.parametrize("dialect", [None, "python3"])
def test_complete_nested_interpolated_string_is_opaque(dialect):
    literal = 'f"""first\r\n \t\r\n{f\'{value}\'}\r\n  last"""'
    source = "def f(value):\n    return " + literal + "\n"
    options = Normalization(
        layout=True,
        strip_comments=True,
        identifiers="blind",
        python_dialect=dialect,
        layout_literals="preserve",
    )
    assert normalize(source, "python", options) == "def ID(ID):\n    return " + literal


@pytest.mark.skipif(
    not hasattr(tokenize, "TSTRING_START"), reason="template strings require Python 3.14+"
)
def test_template_string_is_preserved_as_one_atom():
    literal = 't"""first\n \t\n{value}\n  last"""'
    options = Normalization(layout=True, strip_comments=True, layout_literals="preserve")
    assert normalize("x=" + literal + "\n", "python", options) == "x=" + literal


@pytest.mark.parametrize(
    "language", ["c", "cpp", "java", "javascript", "typescript", "go", "rust", "c_sharp", "text"]
)
def test_unqualified_lexical_languages_are_rejected(language):
    options = Normalization(layout=True, layout_literals="preserve")
    # C macro bodies are opaque to the existing adapter; never claim their
    # embedded literal bytes are protected while dedenting their contents.
    source = '    #define TEXT "first\\\n    second"\n    int f(){return 1;}\n'
    with pytest.raises(ConfigError, match="Python only"):
        normalize(source, language, options, lexical_spans=())


def test_marker_collision_is_avoided_and_restoration_is_not_recursive():
    digest = "0" * 64
    marker = "__SEMCLORE_LITERAL_" + digest + "_0__"
    literal = '"""' + marker + '\n \t\n\\1\\g<0>"""'
    options = Normalization(layout=True, strip_comments=True, layout_literals="preserve")
    with patch("semclore.normalization.hashlib.sha256") as hashed:
        hashed.return_value.hexdigest.return_value = digest
        assert normalize("x=" + literal + "\n", "python", options) == "x=" + literal


def test_explicit_normalizing_layout_output_and_fingerprints_are_unchanged():
    left = 'def f():\n    return """a\n\nb"""\n'
    legacy = Normalization(layout=True, strip_comments=True, layout_literals="normalize")
    assert normalize(left, "python", legacy) == normalize(
        left.replace("a\n\nb", "a\nb"), "python", legacy
    )
    assert (
        Normalization().fingerprint
        == "592cfb5323d6dfd1ec2feb3a40449c4157dda491981c2d5d0da737fbdc238494"
    )
    assert (
        Normalization(layout=True, layout_literals="normalize").fingerprint
        == "d99390c3b72b37c538c1563d03d2814a878479cf99ca967026304094f78f9166"
    )
    assert (
        Normalization(preserve_calls="all").fingerprint
        == "ad78020de3aeb0455ec799591b5f685cccb187aa3839c003597c63ca9ca31183"
    )
    safe = replace(legacy, layout_literals="preserve")
    assert safe.version == 6 and safe.fingerprint != legacy.fingerprint
    assert safe.needs_tokens


@pytest.mark.parametrize("value", ['"unknown"', '"legacy"', "true", "42", "[]", "{}"])
def test_invalid_toml_layout_policy_is_a_configuration_error(tmp_path, value):
    config = tmp_path / "bad.toml"
    config.write_text("[representation]\nlayout=true\nlayout_literals=" + value + "\n")
    with pytest.raises(ConfigError, match="Layout literals"):
        load_config(
            parser().parse_args(
                ["detect", str(tmp_path), "--config", str(config), "--threshold", "1"]
            )
        )


def test_cli_toml_threshold_source_scope_and_language_validation(tmp_path):
    config = tmp_path / "safe.toml"
    config.write_text('[representation]\nprofile="comments"\nlayout_literals="preserve"\n')
    args = ["detect", str(tmp_path), "--config", str(config), "--primary", "exact", "--output", "-"]
    with pytest.raises(ConfigError, match="explicit --threshold"):
        load_config(parser().parse_args(args))
    safe = load_config(parser().parse_args([*args, "--threshold", "1"]))
    assert safe.normalization.layout_literals == "preserve"
    assert resolved_config(safe)["representation"]["layout_literals"] == "preserve"
    assert resolved_config(safe)["representation"]["version"] == 6
    legacy = load_config(
        parser().parse_args([*args, "--threshold", "1", "--layout-literals", "normalize"])
    )
    assert resolved_config(legacy)["representation"]["layout_literals"] == "normalize"
    with pytest.raises(ConfigError, match="explicit --threshold"):
        calibrated_default("structural", "exact", safe.normalization, "full", {})
    with pytest.raises(ConfigError, match="explicit --threshold"):
        detect(replace(safe, threshold_provenance={"source": "calibrated"}))
    assert normalize("x=1", "python", Normalization()) == "x=1"
    with pytest.raises(ConfigError, match="Python only"):
        normalize("text", "text", safe.normalization)
    with pytest.raises(ConfigError, match="source rendering"):
        load_config(parser().parse_args([*args, "--threshold", "1", "--render", "syntax"]))
    with pytest.raises(ConfigError, match="source rendering"):
        detect(replace(safe, rendering="syntax"))
    with pytest.raises(ConfigError, match="source rendering"):
        render_syntax("int f(){return 1;}", "c", safe.normalization)


@pytest.mark.parametrize("dialect", [None, "python2", "python3"])
@pytest.mark.parametrize(
    ("unit", "scope"), [("method", "full"), ("method", "body"), ("file", "full")]
)
def test_serial_json_parallel_bundle_and_original_source_spans(tmp_path, dialect, unit, scope):
    root = tmp_path / "input"
    root.mkdir()
    left = 'class C:\n    def f(self):\n        return """café\r\n \t\r\n  b"""\n'
    texts = {"a.py": left, "b.py": left, "c.py": left.replace("\r\n \t\r\n", "\r\n\r\n")}
    for name, text in texts.items():
        (root / name).write_bytes(text.encode())
    reports = []
    for workers, fmt in [(1, "json"), (2, "bundle")]:
        out = tmp_path / fmt
        args = [
            "detect",
            str(root),
            "--" + unit,
            "--scope",
            scope,
            "--profile",
            "comments",
            "--primary",
            "exact",
            "--threshold",
            "1",
            "--secondary",
            "nicad-lcs",
            "--classify-clones",
            "--min-lines",
            "1",
            "--extraction-workers",
            str(workers),
            "--format",
            fmt,
            "--include-source",
            "--groups",
            "none",
            "--output",
            str(out),
        ]
        if dialect:
            args += ["--python-dialect", dialect]
        assert main(args) == 0
        if fmt == "json":
            r = json.loads((out / "results.json").read_text())
            units, pairs = r["units"], r["pairs"]
        else:
            reader = BundleReader(out)
            units, pairs = list(reader.records("units")), list(reader.records("pairs"))
        assert len(units) == 3 and len(pairs) == 1
        assert pairs[0]["primary_score"] == 1 and pairs[0]["secondary_scores"]["nicad-lcs"] == 0
        assert pairs[0]["clone_type"] == "T1"
        for u in units:
            raw = (root / u["path"]).read_bytes()
            original = raw[u["start_byte"] : u["end_byte"]]
            assert u["source"] == original.decode()
            assert hashlib.sha256(original).hexdigest() == u["source_hash"]
            assert hashlib.sha256(raw).hexdigest() == u["original_bytes_hash"]
            assert (
                " \t\r\n" in u["comparison_text"]
                if u["path"] != "c.py"
                else " \t\r\n" not in u["comparison_text"]
            )
        reports.append((units, pairs))
    assert reports[0] == reports[1]


@pytest.mark.parametrize("dialect", [None, "python2", "python3"])
def test_unterminated_literal_is_an_error_not_layout_recovery(dialect):
    options = Normalization(
        layout=True, strip_comments=True, python_dialect=dialect, layout_literals="preserve"
    )
    error_type = SyntaxError if dialect == "python2" else ValueError
    with pytest.raises(error_type):
        normalize('x="""unterminated\n', "python", options)


def test_bundle_omits_text_by_default_and_records_selected_layout_policy(tmp_path):
    source = tmp_path / "input"
    source.mkdir()
    (source / "a.py").write_text('def f():\n    return """a\n\nb"""\n')
    (source / "b.py").write_text('def f():\n    return """a\nb"""\n')
    out = tmp_path / "report"
    assert (
        main(
            [
                "detect",
                str(source),
                "--profile",
                "comments",
                "--layout-literals",
                "preserve",
                "--primary",
                "exact",
                "--threshold",
                "1",
                "--min-lines",
                "1",
                "--format",
                "bundle",
                "--output",
                str(out),
            ]
        )
        == 0
    )
    reader = BundleReader(out)
    representation = reader.summary["run"]["config"]["representation"]
    assert representation["version"] == 6 and representation["layout_literals"] == "preserve"
    units = list(reader.records("units"))
    assert len(units) == 2 and not list(reader.records("pairs"))
    assert all("source" not in u and "comparison_text" not in u for u in units)
    assert not list(reader.records("diagnostics"))


def test_python2_future_context_survives_literal_layout_in_a_method_slice():
    literal = 'u"""café\n \t\n  last"""'
    source = (
        "from __future__ import print_function\nclass C:\n    def f(print):\n        return print("
        + literal
        + ")\n"
    )
    raw = source.encode()
    analysis = TreeSitterExtractor("python", python_dialect="python2").analyze(source)
    assert not analysis.diagnostics
    region = analysis.methods[0]
    shift = 4 - region.start
    spans = tuple(
        LexicalSpan(s.start + shift, s.end + shift, s.kind)
        for s in analysis.lexical
        if region.start <= s.start and s.end <= region.end
    )
    method = "    " + raw[region.start : region.end].decode()
    options = Normalization(
        layout=True,
        strip_comments=True,
        identifiers="consistent",
        python_dialect="python2",
        layout_literals="preserve",
    )
    assert (
        normalize(method, "python", options, lexical_spans=spans)
        == "def ID1(ID2):\n    return ID2(" + literal + ")"
    )
