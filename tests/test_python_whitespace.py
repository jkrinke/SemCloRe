"""Canonical Python whitespace preserves significant structure and literal atoms."""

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


def options(dialect=None, **overrides):
    return Normalization(
        layout=True, python_dialect=dialect, python_whitespace="canonical", **overrides
    )


@pytest.mark.parametrize("dialect", [None, "python2", "python3"])
def test_internal_spacing_and_comment_padding_are_canonical(dialect):
    left = "def f(x):\n    return x+1 # remove\n"
    right = "def f ( x ) :\n  return x + 1\n"
    options = Normalization(
        layout=True,
        strip_comments=True,
        python_dialect=dialect,
        python_whitespace="canonical",
    )
    assert normalize(left, "python", options) == normalize(right, "python", options)
    assert normalize(left, "python", options) == "def f ( x ) :\n    return x + 1"


@pytest.mark.parametrize("dialect", [None, "python2", "python3"])
@pytest.mark.parametrize("abstract", [False, True])
@pytest.mark.parametrize("expression", ['"a"', '"a""b"', '"a"if x else"b"', "1if x else 2"])
def test_adjacent_literal_and_keyword_boundaries_survive_edits(dialect, abstract, expression):
    import io

    # Valid Python permits omitted spaces at string/keyword boundaries. Compare
    # with a spaced spelling built independently from the original token stream.
    tokens = tokenize.generate_tokens(io.StringIO(expression).readline)
    spaced = " ".join(
        t.string for t in tokens if t.type not in {tokenize.NEWLINE, tokenize.ENDMARKER}
    )
    compact = "def f(x):\n    return" + (" " if expression[0].isdigit() else "") + expression + "\n"
    expanded = "def f ( x ) :\n  return " + spaced + "\n"
    selected = options(dialect, literals=abstract)
    assert normalize(compact, "python", selected) == normalize(expanded, "python", selected)


@pytest.mark.parametrize("dialect", [None, "python2", "python3"])
@pytest.mark.parametrize("newline", ["\n", "\r\n", "\r", "\r\r\n"])
def test_literals_are_exact_and_whitespace_is_idempotent(dialect, newline):
    literal = 'u"""café' + newline + " \t" + newline + '    # opaque  """'
    source = "    def f():\n        return " + literal + " + 'x  y'\n"
    selected = options(dialect, strip_comments=True)
    expected = "def f ( ) :\n    return " + literal + " + 'x  y'"
    assert normalize(source, "python", selected) == expected
    assert normalize(expected, "python", selected) == expected
    assert normalize(source.replace(" \t", ""), "python", selected) != expected


@pytest.mark.parametrize("dialect", [None, "python2", "python3"])
def test_continuation_wrapping_tabs_and_comment_removal(dialect):
    variants = [
        "def f(x):\n    # before\n    return (x + 1) # after\n",
        "def f (x):\n\treturn (\n\t x # inside\n          + 1\n        )\n",
        "def f(x):\n  return (x + \\\n        1)\n",
    ]
    selected = options(dialect, strip_comments=True)
    assert {normalize(s, "python", selected) for s in variants} == {
        "def f ( x ) :\n    return ( x + 1 )"
    }


@pytest.mark.parametrize("dialect", [None, "python2", "python3"])
@pytest.mark.parametrize(
    ("left", "right"),
    [
        ("def f(x):\n if x:\n  y=1\n return y\n", "def f(x):\n if x:\n  y=1\n  return y\n"),
        ("x=a+b\n", "x=b+a\n"),
        ("x=a+b\n", "x=a+ +b\n"),
        ("x='a b'\n", "x='ab'\n"),
        ("x='a' 'b'\n", "x='ab'\n"),
        ("x=1\ny=2\n", "x=1;y=2\n"),
    ],
)
def test_significant_structure_token_order_and_literals_remain_distinct(dialect, left, right):
    assert normalize(left, "python", options(dialect)) != normalize(
        right, "python", options(dialect)
    )


def test_retained_comments_agree_across_dialects_and_keep_text_and_order():
    source = (
        "# café\ndef f():\n    # first\n    x=(1, # inline\n       2)\n    # last\n    return x\n"
    )
    results = [normalize(source, "python", options(d)) for d in (None, "python2", "python3")]
    assert results[0] == results[1] == results[2]
    assert "# café" in results[0] and "# inline" in results[0]
    assert results[0].index("# first") < results[0].index("# inline") < results[0].index("# last")
    assert normalize(source.replace("# first", "# other"), "python", options()) != results[0]


@pytest.mark.parametrize("dialect", [None, "python2", "python3"])
@pytest.mark.parametrize("source,expected", [("", ""), ("# only\n", "# only"), ("x=1", "x = 1")])
def test_empty_comment_only_and_missing_final_newline(dialect, source, expected):
    assert normalize(source, "python", options(dialect)) == expected


def test_python2_only_literals():
    source = '    print(ur"""a\n \t\n b""",0755L,`x`)\n'
    assert normalize(source, "python", options("python2")) == (
        'print ( ur"""a\n \t\n b""" , 0755L , ` x ` )'
    )


def test_python2_future_context_uses_detached_original_spans():
    source = (
        "from __future__ import print_function\nclass C:\n    def f(print):\n"
        '        return print("a  b")\n'
    )
    analysis = TreeSitterExtractor("python", python_dialect="python2").analyze(source)
    assert not analysis.diagnostics
    region = analysis.methods[0]
    spans = tuple(
        LexicalSpan(s.start + 4 - region.start, s.end + 4 - region.start, s.kind)
        for s in analysis.lexical
        if region.start <= s.start and s.end <= region.end
    )
    method = "    " + source.encode()[region.start : region.end].decode()
    assert (
        normalize(
            method,
            "python",
            options("python2", identifiers="consistent"),
            lexical_spans=spans,
        )
        == 'def ID1 ( ID2 ) :\n    return ID2 ( "a  b" )'
    )


@pytest.mark.parametrize("dialect", [None, "python2", "python3"])
def test_tabs_formfeeds_and_relative_indentation(dialect):
    sources = [
        "def f(x):\n\tif x:\n\t\treturn 1\n\treturn 2\n",
        "    def f(x):\n      if x:\n        return 1\n      return 2\n",
        "def f(x):\n\f  if x:\n\f    return 1\n\f  return 2\n",
    ]
    expected = "def f ( x ) :\n    if x :\n        return 1\n    return 2"
    assert {normalize(s, "python", options(dialect)) for s in sources} == {expected}


@pytest.mark.skipif(not hasattr(tokenize, "TSTRING_START"), reason="requires Python 3.14+")
def test_template_string_is_a_complete_opaque_atom():
    atom = 't"""hello\r\n \t\r\n{value + 1}"""'
    assert normalize("x=" + atom, "python", options("python3")) == "x = " + atom


@pytest.mark.parametrize("dialect", [None, "python3"])
def test_complete_fstrings_are_opaque_including_interpolation(dialect):
    atom = 'f"""hello\r\n \t\r\n{value + 1}"""'
    assert normalize("x=" + atom, "python", options(dialect, identifiers="blind")) == "ID = " + atom
    single = 'f"{value+1}:  x"'
    assert normalize("x=" + single, "python", options(dialect)) == "x = " + single


@pytest.mark.parametrize("dialect", [None, "python2", "python3"])
def test_explicit_abstraction_and_call_preservation_still_apply(dialect):
    selected = options(
        dialect,
        identifiers="consistent",
        literals=True,
        preserve_calls="capitalized",
        layout_literals="normalize",
    )
    result = normalize('x=Upper("a  b",42)\n', "python", selected)
    assert result == "ID1 = Upper ( STR , NUM )"
    assert selected.version == 7


@pytest.mark.parametrize("bad", ["unknown", True, 42, [], {}])
def test_invalid_policy_is_a_configuration_error(bad):
    with pytest.raises(ConfigError, match="Python whitespace"):
        replace(options(), python_whitespace=bad).validate_language("python")


def test_cli_toml_validation_identity_and_calibration_guards(tmp_path):
    toml = tmp_path / "run.toml"
    toml.write_text('[representation]\nprofile="comments"\npython_whitespace="canonical"\n')
    args = ["detect", str(tmp_path), "--config", str(toml), "--primary", "exact"]
    with pytest.raises(ConfigError, match="explicit --threshold"):
        load_config(parser().parse_args(args))
    config = load_config(parser().parse_args([*args, "--threshold", "1"]))
    representation = resolved_config(config)["representation"]
    assert representation["python_whitespace"] == "canonical" and representation["version"] == 7
    prior = replace(config.normalization, python_whitespace="source")
    assert prior.version == 6 and prior.fingerprint != config.normalization.fingerprint
    override = load_config(
        parser().parse_args([*args, "--threshold", "1", "--python-whitespace", "source"])
    )
    assert "python_whitespace" not in resolved_config(override)["representation"]
    with pytest.raises(ConfigError, match="explicit --threshold"):
        calibrated_default("structural", "line-lcs", options(literals=True), "full", {})
    with pytest.raises(ConfigError, match="explicit --threshold"):
        detect(replace(config, threshold_provenance={"source": "calibrated"}))
    with pytest.raises(ConfigError, match="source rendering"):
        load_config(parser().parse_args([*args, "--threshold", "1", "--render", "syntax"]))
    with pytest.raises(ConfigError, match="source rendering"):
        detect(replace(config, rendering="syntax"))
    with pytest.raises(ConfigError, match="source rendering"):
        render_syntax("int x;", "c", options(literals=True))
    with pytest.raises(ConfigError, match="requires --layout"):
        normalize("x=1", "python", replace(options(), layout=False))
    with pytest.raises(ConfigError, match="literal preservation"):
        normalize("x=1", "python", replace(options(), layout_literals="normalize"))
    with pytest.raises(ConfigError, match="Python only"):
        normalize("int x;", "c", options(literals=True))
    toml.write_text("[representation]\npython_whitespace=[]\n")
    with pytest.raises(ConfigError, match="Python whitespace"):
        load_config(parser().parse_args([*args, "--threshold", "1"]))


@pytest.mark.parametrize("dialect", [None, "python2", "python3"])
@pytest.mark.parametrize("unit,scope", [("method", "full"), ("method", "body"), ("file", "full")])
def test_json_parallel_bundle_identity_spans_diagnostics_and_counts(tmp_path, dialect, unit, scope):
    source = tmp_path / "input"
    source.mkdir()
    literal = 'u"""café\r\n \t\r\n b"""'
    texts = [
        "class C:\n    def f(self,x):\n        return x+" + literal + "\n",
        "class C :\n  def f ( self , x ) :\n    # remove\n    return x + " + literal + "\n",
        "class C:\n    def f(self,x):\n        return x+" + literal.replace(" \t", "") + "\n",
    ]
    for index, text in enumerate(texts):
        (source / f"{index}.py").write_bytes(text.encode())
    reports = []
    for workers, fmt in [(1, "json"), (2, "bundle")]:
        out = tmp_path / fmt
        args = [
            "detect",
            str(source),
            "--" + unit,
            "--scope",
            scope,
            "--profile",
            "comments",
            "--python-whitespace",
            "canonical",
            "--primary",
            "exact",
            "--threshold",
            "1",
            "--min-lines",
            "1",
            "--secondary",
            "nicad-lcs",
            "--classify-clones",
            "--include-source",
            "--extraction-workers",
            str(workers),
            "--workers",
            str(workers),
            "--format",
            fmt,
            "--output",
            str(out),
        ]
        if dialect:
            args += ["--python-dialect", dialect]
        assert main(args) == 0
        if fmt == "json":
            report = json.loads((out / "results.json").read_text())
        else:
            reader = BundleReader(out)
            report = {
                **reader.summary,
                **{k: list(reader.records(k)) for k in ("units", "pairs", "diagnostics")},
            }
        assert len(report["units"]) == 3 and len(report["pairs"]) == 1
        assert report["diagnostics"] == []
        for record in report["units"]:
            raw = (source / record["path"]).read_bytes()
            original = raw[record["start_byte"] : record["end_byte"]]
            assert original.decode() == record["source"]
            assert hashlib.sha256(original).hexdigest() == record["source_hash"]
            assert record["start_line"] == raw[: record["start_byte"]].count(b"\n") + 1
            assert record["end_line"] == raw[: record["end_byte"] - 1].count(b"\n") + 1
            assert "__SEMCLORE_LITERAL_" not in record["comparison_text"]
        reports.append(report)
    for kind in ("units", "pairs", "diagnostics"):
        assert reports[0][kind] == reports[1][kind]
    assert reports[0]["run"]["status"] == reports[1]["run"]["status"] == "complete"


def test_canonical_token_errors_remain_errors_and_resource_errors_propagate():
    from semclore.python_whitespace import canonical_layout

    with pytest.raises(ValueError, match="Cannot tokenize"):
        canonical_layout("x=(", None)
    with pytest.raises(ValueError, match="Invalid Python token"):
        canonical_layout("x=$", None)
    with pytest.raises(ValueError, match="dedents outside"):
        canonical_layout("    x=1\ny=2\n", None)
    with patch("semclore.python_whitespace._tokens", return_value=iter([("DEDENT", "")])):
        with pytest.raises(ValueError, match="Invalid Python indentation"):
            canonical_layout("", None)
    with patch("semclore.python_whitespace._tokens", return_value=iter([("ERRORTOKEN", "$")])):
        with pytest.raises(ValueError, match="Invalid Python token"):
            canonical_layout("", None)
    with patch("semclore.python_whitespace._tokens", side_effect=MemoryError("bounded")):
        with pytest.raises(MemoryError, match="bounded"):
            canonical_layout("x=1", None)
