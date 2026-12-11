"""Call-site normalization policies, language boundaries, provenance and workflows."""

import hashlib
import json
import keyword
import sys
from dataclasses import asdict, replace

import pytest

from semclore.cli import parser
from semclore.config import load_config
from semclore.engine import detect
from semclore.extraction import TreeSitterExtractor
from semclore.models import ConfigError
from semclore.normalization import PROFILES, Normalization, normalize

SOURCES = {
    "c": (
        "void Definition(int CamelLocal) { UpperCall(CamelLocal); obj.Uppe"
        "rCall(CamelLocal); lowerCall(CamelLocal); }"
    ),
    "cpp": (
        "void Definition(int CamelLocal) { obj.UpperCall(CamelLocal); ns::"
        "UpperCall<int>(CamelLocal); lowerCall(CamelLocal); }"
    ),
    "java": (
        "class C { void Definition(int CamelLocal) { UpperCall(CamelLocal)"
        "; obj.UpperCall(CamelLocal); lowerCall(CamelLocal); } }"
    ),
    "c_sharp": (
        "class C { void Definition(int CamelLocal) { UpperCall(CamelLocal)"
        "; obj.GenericCall<int>(CamelLocal); lowerCall(CamelLocal); } }"
    ),
    "javascript": (
        "function Definition(CamelLocal) { UpperCall(CamelLocal); obj.Uppe"
        "rCall(CamelLocal); lowerCall(CamelLocal); }"
    ),
    "typescript": (
        "function Definition(CamelLocal: number) { UpperCall(CamelLocal); "
        "obj.UpperCall(CamelLocal); lowerCall(CamelLocal); }"
    ),
    "go": (
        "package p\nfunc Definition(CamelLocal int) { UpperCall(CamelLocal)"
        "; obj.UpperCall(CamelLocal); lowerCall(CamelLocal) }"
    ),
    "python": (
        "def Definition(CamelLocal):\n    UpperCall(CamelLocal)\n    obj.Upp"
        "erCall(CamelLocal)\n    lowerCall(CamelLocal)\n"
    ),
}


@pytest.mark.parametrize("language", SOURCES)
@pytest.mark.parametrize("identifiers", ["blind", "consistent"])
def test_policies_preserve_only_selected_call_names(language, identifiers):
    """Definitions, argument names and receivers remain subject to identifier rewriting."""
    source = SOURCES[language]
    analysis = TreeSitterExtractor(language).analyze(source)
    for policy in ("none", "capitalized", "all"):
        result = normalize(
            source,
            language,
            Normalization(identifiers=identifiers, preserve_calls=policy),
            lexical_spans=analysis.lexical,
        )
        assert ("UpperCall" in result) == (policy != "none")
        assert ("lowerCall" in result) == (policy == "all")
        if "GenericCall" in source:
            assert ("GenericCall" in result) == (policy != "none")
        assert "Definition" not in result and "CamelLocal" not in result
        assert "obj" not in result


def test_python_unicode_columns_comments_and_indented_body():
    """Map AST UTF-8 columns to tokenizer characters without preserving declaration names."""
    text = "    café = 1\r\n    café.UpperCall(变量)\r\n    Éclair(变量) # UpperCall(variable)\r\n"
    result = normalize(
        text,
        "python",
        Normalization(identifiers="blind", strip_comments=True, preserve_calls="capitalized"),
    )
    assert "ID.UpperCall(ID)" in result and "Éclair" not in result
    assert "#" not in result and "变量" not in result
    all_names = normalize(text, "python", Normalization(identifiers="blind", preserve_calls="all"))
    assert "Éclair(ID)" in all_names


def test_python_physical_lines_and_unicode_identifier_normalization():
    """Non-newline Unicode separators and NFKC names cannot shift call coordinates."""
    source = 'text = "a\u2028b"\nﬀ(café)\nobj.UpperCall(café)\n'
    result = normalize(source, "python", Normalization(identifiers="blind", preserve_calls="all"))
    assert '"a\u2028b"' in result and "ﬀ(ID)" in result and "ID.UpperCall(ID)" in result


def test_indented_python_body_with_nonindented_multiline_string_content():
    """Wrapping a suite must not dedent or otherwise reinterpret string contents."""
    source = '    text = """one\nno indent\n"""\n    UpperCall(text)\n'
    result = normalize(source, "python", Normalization(identifiers="blind", preserve_calls="all"))
    assert '"""one\nno indent\n"""' in result and "UpperCall(ID)" in result


def test_c_comments_before_parenthesis_literals_and_argument_names():
    """AST call roles survive comments while strings and non-call identifiers stay protected."""
    text = (
        "void UpperDefinition(int UpperCall) { UpperCall /* note */ (UpperCall); "
        'lower("UpperCall(x)"); }'
    )
    analysis = TreeSitterExtractor("c").analyze(text)
    result = normalize(
        text,
        "c",
        Normalization(identifiers="blind", preserve_calls="capitalized"),
        lexical_spans=analysis.lexical,
    )
    assert "void ID(int ID)" in result
    assert "UpperCall /* note */ (ID)" in result
    assert '"UpperCall(x)"' in result


@pytest.mark.parametrize("profile", PROFILES)
def test_call_default_fingerprints_retain_current_tokenizer_semantics(profile):
    """No-op call preservation adds no revision beyond the tokenizer policy."""
    options = replace(PROFILES[profile], layout_literals="normalize")
    previous = asdict(options)
    previous.pop("preserve_calls")
    previous.pop("python_soft_keywords")
    previous.pop("python_dialect")
    previous.pop("layout_literals")
    previous.pop("python_whitespace")
    previous.pop("rust_try_macro")  # The inactive new option was absent historically.
    previous.pop("java_underscore_identifiers")
    previous.pop("cpp_local_for_macros")
    previous.pop("cpp_stream_macros")
    identity = dict(version=2, **previous)
    if options.needs_tokens:
        identity["tokenizer"] = dict(
            python=list(sys.version_info[:2]),
            keywords=keyword.kwlist,
            soft_keywords=keyword.softkwlist,
            utf8_signature=1,
        )
    expected = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    assert options.fingerprint == expected
    active = Normalization(**{**asdict(options), "preserve_calls": "all"})
    assert active.version == 3 and active.fingerprint != expected


@pytest.mark.parametrize("unit", ["file", "method"])
def test_cli_toml_precedence_and_report_provenance(tmp_path, unit):
    """Report the chosen policy and apply it to both whole-file and method workflows."""
    (tmp_path / "a.c").write_text("void f(int x) { UpperCall(x); }")
    (tmp_path / "b.c").write_text("void g(int y) { OtherCall(y); }")
    config_path = tmp_path / "config.toml"
    config_path.write_text('[representation]\nprofile="blind"\npreserve_calls="all"\n')
    arguments = [
        "detect",
        str(tmp_path),
        "--" + unit,
        "--min-lines",
        "1",
        "--primary",
        "exact",
        "--threshold",
        "1",
        "--config",
        str(config_path),
        "--output",
        "-",
    ]
    config = load_config(parser().parse_args(arguments))
    assert config.normalization.preserve_calls == "all"
    report = detect(config)
    assert not report["pairs"]
    assert report["run"]["config"]["representation"]["preserve_calls"] == "all"
    assert report["run"]["config"]["representation"]["version"] == 3
    overridden = load_config(parser().parse_args([*arguments, "--preserve-calls", "none"]))
    assert len(detect(overridden)["pairs"]) == 1


def test_invalid_policy_and_invalid_python_do_not_fall_back_to_guessing(tmp_path):
    """Fail explicit invalid policies or unavailable call-site syntax rather than ignore them."""
    config = tmp_path / "bad.toml"
    config.write_text('[representation]\npreserve_calls="sometimes"\n')
    with pytest.raises(ConfigError):
        load_config(
            parser().parse_args(
                ["detect", str(tmp_path), "--threshold", "1", "--config", str(config)]
            )
        )
    with pytest.raises(ConfigError):
        normalize("x", "python", Normalization(preserve_calls="wrong"))
    with pytest.raises(ValueError, match="Python call sites"):
        normalize("x =\n", "python", Normalization(identifiers="blind", preserve_calls="all"))
