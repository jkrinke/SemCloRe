"""CLI rendering, threshold safety, provenance and source-location invariants."""

import json
from dataclasses import asdict, replace
from unittest.mock import patch

import pytest

from semclore.cli import main, parser
from semclore.config import load_config
from semclore.engine import detect, resolved_config
from semclore.models import ConfigError


def config(root, *options, command="detect"):
    """Build explicit configurations independent of catalog fitting and providers."""
    return load_config(
        parser().parse_args(
            [
                command,
                str(root),
                "--output",
                "-",
                "--primary",
                "nicad-lcs",
                "--min-lines",
                "1",
                *options,
            ]
        )
    )


@pytest.mark.parametrize("extension", ["c", "cpp", "java"])
@pytest.mark.parametrize("unit", ["--method", "--file"])
@pytest.mark.parametrize("style", ["separate", "attached-control"])
@pytest.mark.parametrize("line_filter", ["none", "closing-braces"])
def test_rendered_workflow_keeps_original_locations_and_secondary_scores(
    tmp_path, extension, unit, style, line_filter
):
    """Formatting variants compare identically while original UTF-8 bytes remain intact."""
    sources = [
        "int f(int x){if(x){return x+1;}return x;}\n",
        "int f ( int x ) {\n  if ( x ) {\n    return x + 1 ;\n  }\n  return x ;\n}\n",
    ]
    for index, source in enumerate(sources):
        (tmp_path / f"{index}.{extension}").write_bytes(source.encode("utf-8"))
    selected = config(
        tmp_path,
        unit,
        "--render",
        "syntax",
        "--brace-style",
        style,
        "--line-filter",
        line_filter,
        "--threshold",
        "0",
        "--profile",
        "blind",
        "--secondary",
        "exact",
    )
    result = detect(selected)
    assert result["statistics"]["units"] == 2
    assert len(result["pairs"]) == 1
    assert result["pairs"][0]["primary_score"] == 0
    representation = result["run"]["config"]["representation"]
    assert representation["rendering"] == "syntax"
    assert representation["renderer_version"] == "syntax-lines-v3"
    assert representation["brace_style"] == style
    assert representation["line_filter"] == line_filter
    for node in result["units"]:
        original = sources[int(node["path"].split(".")[0])]
        assert (
            node["source"] == original.rstrip("\n")
            if unit == "--method"
            else node["source"] == original
        )
        assert node["start_byte"] == 0
        assert node["end_byte"] == len(node["source"].encode())
        text = node["comparison_text"]
        assert ("if ( ID ) {" in text) == (style == "attached-control")
        assert ("}" not in text.splitlines()) == (line_filter == "closing-braces")


def test_syntax_threshold_guard_precedes_catalog_and_provider_access(tmp_path):
    """Never silently borrow source cutoffs or prepare an embedding provider."""
    with patch("semclore.config.calibrated_default", side_effect=AssertionError("catalog")):
        with pytest.raises(ConfigError, match="explicit --threshold"):
            config(tmp_path, "--render", "syntax", "--primary", "ollama-cosine")
    extraction = config(tmp_path, "--render", "syntax", command="extract")
    assert extraction.threshold == 0
    inherited = replace(
        config(tmp_path, "--threshold", ".3"),
        rendering="syntax",
        threshold_provenance={"source": "calibrated"},
    )
    with pytest.raises(ConfigError, match="explicit threshold"):
        detect(inherited)
    with pytest.raises(ConfigError, match="full scope"):
        detect(replace(inherited, scope="body"))


@pytest.mark.parametrize(
    "arguments,message",
    [
        (["--brace-style", "attached-control"], "require --render syntax"),
        (["--line-filter", "closing-braces"], "require --render syntax"),
        (["--render", "syntax", "--scope", "body"], "full scope"),
        (["--render", "syntax", "--language", "python"], "only C, C\\+\\+ and Java"),
        (["--render", "syntax", "--force-language", "python"], "only C, C\\+\\+ and Java"),
    ],
)
def test_incompatible_rendering_options_are_rejected(tmp_path, arguments, message):
    """Fail early on unsupported combinations instead of changing their interpretation."""
    with pytest.raises(ConfigError, match=message):
        config(tmp_path, "--threshold", ".3", *arguments)


def test_toml_precedence_fingerprints_and_default_cache_compatibility(tmp_path):
    """Persist every syntax choice while leaving source-mode cache keys byte-compatible."""
    path = tmp_path / "run.toml"
    path.write_text("""[input]
roots=["."]
[representation]
rendering="syntax"
brace_style="attached-control"
line_filter="closing-braces"
[comparison]
threshold=0.42
[report]
directory="-"
""")
    first = load_config(parser().parse_args(["detect", "--config", str(path)]))
    second = load_config(
        parser().parse_args(
            [
                "detect",
                "--config",
                str(path),
                "--render",
                "source",
                "--brace-style",
                "separate",
                "--line-filter",
                "none",
            ]
        )
    )
    assert first.threshold == second.threshold == 0.42
    a, b = (resolved_config(item)["representation"] for item in [first, second])
    assert a["fingerprint"] != b["fingerprint"]
    historical = asdict(second.normalization)
    historical.pop("layout_literals")
    historical.pop("python_whitespace")
    historical.pop("rust_try_macro")  # The inactive new option was absent historically.
    historical.pop("java_underscore_identifiers")
    historical.pop("cpp_local_for_macros")
    historical.pop("cpp_stream_macros")
    historical.pop("python_soft_keywords")
    historical.pop("python_dialect")
    assert b == {
        "version": second.normalization.version,
        **historical,
        "fingerprint": second.normalization.fingerprint,
        "scope": "full",
    }


@pytest.mark.parametrize(
    "field,value",
    [
        ("rendering", '"unknown"'),
        ("brace_style", '"unknown"'),
        ("line_filter", '"unknown"'),
    ],
)
def test_invalid_toml_rendering_values(tmp_path, field, value):
    """TOML values receive the same validation as CLI enum choices."""
    path = tmp_path / "run.toml"
    path.write_text(f'[input]\nroots=["."]\n[representation]\n{field}={value}\n')
    with pytest.raises(ConfigError):
        load_config(parser().parse_args(["detect", "--config", str(path)]))


def test_mixed_language_discovery_and_raw_file_parsing(tmp_path):
    """Syntax rendering needs a parser even for raw file mode; unsupported files are explicit."""
    (tmp_path / "ok.c").write_text("int f(){return 1;}\n")
    (tmp_path / "bad.c").write_text("int f( {\n")
    (tmp_path / "skip.py").write_text("def f(): return 1\n")
    selected = config(tmp_path, "--file", "--render", "syntax", "--threshold", ".3")
    result = detect(selected)
    assert result["statistics"]["units"] == 1
    assert result["run"]["status"] == "partial"
    assert any("unsupported syntax rendering" in d["reason"] for d in result["diagnostics"])
    with pytest.raises(ConfigError, match="No syntax renderer"):
        detect(config(tmp_path / "skip.py", "--file", "--render", "syntax", "--threshold", ".3"))


def test_cli_json_output_discloses_rendering(tmp_path, capsys):
    """The installed command's report is sufficient to identify its representation."""
    (tmp_path / "a.c").write_text("int f(){return 1;}\n")
    assert (
        main(["extract", str(tmp_path), "--render", "syntax", "--min-lines", "1", "--output", "-"])
        == 0
    )
    report = json.loads(capsys.readouterr().out)
    assert report["run"]["config"]["rendering"] == "syntax"


@pytest.mark.parametrize("compact", [False, True])
def test_java_constructor_detection_preserves_original_locations(tmp_path, compact):
    """Formatting-equivalent constructors survive extraction and produce a clone pair."""
    declaration = "record Café(int n)" if compact else "class Café"
    signature = "public Café" if compact else "public Café(int n)"
    constructors = [
        signature + ' { if(n < 0) throw new IllegalArgumentException("😀"); }',
        signature + '\n{\n    if (n < 0)\n        throw new IllegalArgumentException("😀");\n}',
    ]
    sources = ["// café\n" + declaration + " {\n" + text + "\n}\n" for text in constructors]
    for index, source in enumerate(sources):
        (tmp_path / f"{index}.java").write_bytes(source.encode())
    result = detect(
        config(
            tmp_path,
            "--render",
            "syntax",
            "--threshold",
            "0",
            "--profile",
            "comments",
            "--layout-literals",
            "normalize",
        )
    )
    assert result["run"]["status"] == "complete"
    assert result["diagnostics"] == []
    assert len(result["units"]) == 2 and len(result["pairs"]) == 1
    assert result["pairs"][0]["primary_score"] == 0
    for unit in result["units"]:
        index = int(unit["path"].split(".")[0])
        source, constructor = sources[index], constructors[index]
        assert unit["kind"] == "constructor"
        assert unit["source"] == constructor
        assert source.encode()[unit["start_byte"] : unit["end_byte"]].decode() == constructor
        assert unit["start_byte"] == len(source[: source.index(signature)].encode())
        assert unit["start_line"] == 3
        assert unit["end_line"] == 3 + constructor.count("\n")
        assert "__SemCloReContext__" not in unit["comparison_text"]
        assert "record" not in unit["comparison_text"]
