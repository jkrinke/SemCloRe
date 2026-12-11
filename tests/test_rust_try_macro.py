"""Explicit try!-macro compatibility preserves original Rust source identities."""

import hashlib
import json
from dataclasses import asdict
from types import SimpleNamespace

import pytest

from semclore.classification import CloneClassifier
from semclore.cli import main, parser
from semclore.config import load_config
from semclore.engine import detect
from semclore.extraction import TreeSitterExtractor, _syntax_diagnostics
from semclore.models import ConfigError
from semclore.normalization import Normalization

SOURCE = "fn f()->Result<i32,()>{let x=try!(Ok(1));Ok(x)}\n"


def test_try_macro_requires_explicit_compatibility():
    assert TreeSitterExtractor("rust").analyze(SOURCE).diagnostics
    result = TreeSitterExtractor("rust", rust_try_macro=True).analyze(SOURCE)
    assert not result.diagnostics
    assert [m.name for m in result.methods] == ["f"]


@pytest.mark.parametrize("newline", ["\n", "\r\n", "\r\r\n"])
@pytest.mark.parametrize(
    "invocation", ["try!(Ok(1))", "try !{Ok(1)}", "try\n!(Ok(1))", "std::try!(Ok(1))"]
)
def test_macro_original_bytes_lines_roles_and_classifier_tokens(newline, invocation):
    source = (
        '// café\nfn f()->Result<i32,()>{let s="try!(literal)";let x=' + invocation + ";Ok(x)}\n"
    ).replace("\n", newline)
    raw = source.encode()
    extractor = TreeSitterExtractor("rust", rust_try_macro=True)
    analysis = extractor.analyze(source)
    assert not analysis.diagnostics
    (method,) = analysis.methods
    assert raw[method.start : method.end].startswith(b"fn f()") and raw[
        method.start : method.end
    ].endswith(b"Ok(x)}")
    assert method.start_line == raw[: method.start].count(b"\n") + 1
    assert method.end_line == raw[: method.end - 1].count(b"\n") + 1
    assert [raw[s.start : s.end] for s in analysis.lexical if s.kind == "STR"] == [
        b'"try!(literal)"'
    ]
    classifier = CloneClassifier()
    unit = SimpleNamespace(id="original", start_byte=method.start, end_byte=method.end)
    classifier.prepare_file(source, "rust", extractor, analysis, [unit])
    tokens = classifier.sequences["original"][1]
    assert "TOKEN:try" in tokens and not any("_ry" in token for token in tokens)
    assert source.encode() == raw


@pytest.mark.parametrize(
    "prefix",
    [
        'const S:&str="try!(fake)";\n',
        'const S:&str=r##"try!(fake)"##;\n',
        "/* try!(fake) /* nested */ */\n",
        "macro_rules! forward { () => {try!(Ok(1))}; }\n",
    ],
)
def test_opaque_literals_comments_and_macro_token_trees_are_untouched(prefix):
    source = prefix + SOURCE
    assert not TreeSitterExtractor("rust", rust_try_macro=True).analyze(source).diagnostics


def test_macro_spacing_compatibility_composes_with_try_macro():
    source = "macro_rules ! id {($ x:expr)=>{$ x};}\n" + SOURCE
    result = TreeSitterExtractor("rust", rust_try_macro=True).analyze(source)
    assert not result.diagnostics and len(result.methods) == 1
    (method,) = result.methods
    assert source.encode()[method.start : method.end] == SOURCE.rstrip().encode()


@pytest.mark.parametrize(
    "source",
    [
        SOURCE + "fn bad( {",
        SOURCE.replace("Ok(x)", "bad( ) = ;"),
        "fn f()->Result<i32,()>{try!(Ok(1))",
        "fn f()->Result<i32,()>{try!}",
        'fn f(){let s="try!(opaque)";} fn bad( {',
        "fn f(){r#try!(Ok(1));} fn bad( {",
    ],
)
def test_other_errors_retain_exact_original_diagnostics(source):
    extractor = TreeSitterExtractor("rust", rust_try_macro=True)
    raw = source.encode()
    expected = _syntax_diagnostics(extractor.parser.parse(raw).root_node, raw, "rust")
    assert expected
    assert extractor.analyze(source).diagnostics == expected


@pytest.mark.parametrize(
    "source", ["fn f(){r#try!(Ok(1));}", "fn f(){other_try!(1);}", "fn f(){}", "fn f(){let try=1;}"]
)
def test_clean_sources_bypass_retries(source):
    extractor = TreeSitterExtractor("rust", rust_try_macro=True)
    native, calls = extractor.parser, []

    class Measured:
        def parse(self, data):
            calls.append(data)
            return native.parse(data)

    extractor.parser = Measured()
    assert not extractor.analyze(source).diagnostics
    assert calls == [source.encode()]


def test_failed_native_tree_is_released_before_retry():
    import weakref

    extractor = TreeSitterExtractor("rust", rust_try_macro=True)
    native, previous = extractor.parser, []

    class Tree:
        def __init__(self, tree):
            self.root_node = tree.root_node

    class Measured:
        def parse(self, data):
            if previous:
                assert previous[-1]() is None
            tree = Tree(native.parse(data))
            previous.append(weakref.ref(tree))
            return tree

    extractor.parser = Measured()
    assert not extractor.parse(SOURCE.encode()).root_node.has_error
    assert len(previous) == 2


def test_wrong_candidate_macro_shape_restores_original_errors():
    extractor = TreeSitterExtractor("rust", rust_try_macro=True)
    native, calls = extractor.parser, []

    class Changed:
        def parse(self, data):
            calls.append(data)
            return native.parse(b"fn unrelated(){}" if len(calls) == 2 else data)

    extractor.parser = Changed()
    assert extractor.parse(SOURCE.encode()).root_node.has_error
    assert calls[-1] == SOURCE.encode() and len(calls) == 3


def configuration(root, *options, command="extract"):
    return load_config(
        parser().parse_args([command, str(root), "--min-lines", "1", "--output", "-", *options])
    )


def test_cli_reports_explicit_profile_and_original_ids(tmp_path, capsys):
    (tmp_path / "source.rs").write_text(SOURCE)
    args = ["extract", str(tmp_path), "--min-lines", "1", "--output", "-"]
    assert main(args) == 3
    rejected = json.loads(capsys.readouterr().out)
    assert not rejected["units"]
    assert main([*args, "--rust-try-macro"]) == 0
    accepted = json.loads(capsys.readouterr().out)
    (unit,) = accepted["units"]
    assert unit["rust_try_macro"] is True and unit["representation"]["version"] == 9
    assert accepted["run"]["config"]["representation"]["rust_try_macro"] is True
    assert unit["source_hash"] == hashlib.sha256(SOURCE.rstrip().encode()).hexdigest()
    assert "edition" not in unit and "_ry" not in unit.get("source", "")
    assert main([*args, "--rust-try-macro", "--no-rust-try-macro"]) == 3
    ordinary = json.loads(capsys.readouterr().out)
    assert (
        ordinary["run"]["config"]["representation"] == rejected["run"]["config"]["representation"]
    )


def test_inactive_fingerprints_and_report_shape_are_historical(tmp_path):
    default = Normalization()
    identity = {"version": 2, **asdict(default)}
    # Reconstruct the pre-change raw fingerprint independently of production.
    for key in [
        "rust_try_macro",
        "java_underscore_identifiers",
        "cpp_local_for_macros",
        "cpp_stream_macros",
        "python_whitespace",
        "layout_literals",
        "python_dialect",
        "python_soft_keywords",
        "preserve_calls",
    ]:
        identity.pop(key)
    assert (
        default.fingerprint
        == hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    )
    assert Normalization(rust_try_macro=False).fingerprint == default.fingerprint
    enabled = Normalization(rust_try_macro=True)
    assert enabled.version == 9 and enabled.fingerprint != default.fingerprint
    (tmp_path / "ordinary.rs").write_text("fn f(){}\n")
    report = detect(configuration(tmp_path), extract_only=True)
    assert "rust_try_macro" not in report["units"][0]
    assert "rust_try_macro" not in report["run"]["config"]["representation"]
    assert "rust_try_macro" not in report["run"]["extractors"]["rust"]


def test_compatibility_requires_explicit_threshold(tmp_path):
    with pytest.raises(ConfigError, match="explicit --threshold"):
        configuration(tmp_path, "--rust-try-macro", command="detect")


@pytest.mark.parametrize("value", [1, "true", None])
def test_non_boolean_settings_are_rejected(value):
    with pytest.raises(ConfigError):
        Normalization(rust_try_macro=value).validate_language("rust")
    with pytest.raises(ConfigError):
        TreeSitterExtractor("rust", rust_try_macro=value)


def test_other_languages_and_python_policies_are_rejected(tmp_path):
    with pytest.raises(ConfigError, match="Rust only"):
        configuration(tmp_path, "--rust-try-macro", "--force-language", "java")
    with pytest.raises(ConfigError):
        configuration(tmp_path, "--rust-try-macro", "--python-dialect", "python2")


def test_toml_and_cli_override(tmp_path):
    config = tmp_path / "config.toml"
    config.write_text("[representation]\nrust_try_macro=true\n")
    enabled = configuration(tmp_path, "--config", str(config))
    disabled = configuration(tmp_path, "--config", str(config), "--no-rust-try-macro")
    assert enabled.normalization.rust_try_macro and not disabled.normalization.rust_try_macro


def test_serial_spawn_and_bundle_preserve_the_explicit_profile(tmp_path):
    from semclore.bundle import BundleReader

    root = tmp_path / "src"
    root.mkdir()
    for name in ["a", "b"]:
        (root / (name + ".rs")).write_text(SOURCE + "fn good()->i32{2}\n")
    reports = []
    for workers in [1, 2]:
        config = configuration(
            root,
            "--rust-try-macro",
            "--no-include-source",
            "--primary",
            "exact",
            "--threshold",
            "1",
            "--secondary",
            "nicad-lcs",
            "--classify-clones",
            "--workers",
            str(workers),
            "--extraction-workers",
            str(workers),
            command="detect",
        )
        reports.append(detect(config))
    left, right = reports
    assert (
        left["units"] == right["units"]
        and left["pairs"] == right["pairs"]
        and left["diagnostics"] == right["diagnostics"]
    )
    assert (
        len(left["units"]) == 4 and len(left["pairs"]) == 2 and left["run"]["status"] == "complete"
    )
    assert all(u["rust_try_macro"] and u["representation"]["version"] == 9 for u in left["units"])
    assert all(
        p["clone_type"] == "T1" and p["secondary_scores"]["nicad-lcs"] == 0 for p in left["pairs"]
    )
    output = tmp_path / "bundle"
    args = [
        "detect",
        str(root),
        "--rust-try-macro",
        "--primary",
        "exact",
        "--threshold",
        "1",
        "--secondary",
        "nicad-lcs",
        "--classify-clones",
        "--min-lines",
        "1",
        "--format",
        "bundle",
        "--output",
        str(output),
    ]
    assert main(args) == 0
    reader = BundleReader(output)
    assert sorted(
        reader.records("units"), key=lambda row: json.dumps(row, sort_keys=True)
    ) == sorted(left["units"], key=lambda row: json.dumps(row, sort_keys=True))
    assert sorted(list(reader.records("pairs")), key=lambda p: p["left"]) == sorted(
        left["pairs"], key=lambda p: p["left"]
    )
    assert reader.manifest["run"]["config"]["representation"]["rust_try_macro"]


def test_unrelated_failure_keeps_partial_and_strict_semantics(tmp_path):
    (tmp_path / "source.rs").write_text(SOURCE + "fn good(){} fn bad( {")
    report = detect(configuration(tmp_path, "--rust-try-macro"), extract_only=True)
    assert report["run"]["status"] == "partial" and report["diagnostics"]
    assert all(u["rust_try_macro"] for u in report["units"])
    assert (
        main(
            [
                "extract",
                str(tmp_path),
                "--rust-try-macro",
                "--parse-errors",
                "strict",
                "--output",
                "-",
            ]
        )
        == 1
    )


def test_whole_file_mode_parses_and_records_compatibility(tmp_path):
    # The expected whole-file span is measured in the exact fixture bytes.
    (tmp_path / "source.rs").write_bytes(SOURCE.encode("utf-8"))
    report = detect(configuration(tmp_path, "--rust-try-macro", "--file"), extract_only=True)
    (unit,) = report["units"]
    assert unit["unit"] == "file" and unit["rust_try_macro"] and unit["parse_status"] == "clean"
    assert unit["start_byte"] == 0 and unit["end_byte"] == len(SOURCE.encode())


def test_syntax_rendering_rejected_before_discovery(tmp_path):
    with pytest.raises(ConfigError, match="source rendering"):
        configuration(tmp_path, "--rust-try-macro", "--render", "syntax", "--threshold", "1")
