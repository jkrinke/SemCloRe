"""Explicit underscore compatibility preserves source and profile provenance."""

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
from semclore.normalization import Normalization, normalize
from semclore.rendering import render_syntax

SOURCE = "class C { int _(int value){return value+1;} int good(){return _(1);} }\n"


def test_underscore_method_requires_explicit_compatibility():
    assert TreeSitterExtractor("java").analyze(SOURCE).diagnostics
    result = TreeSitterExtractor("java", java_underscore_identifiers=True).analyze(SOURCE)
    assert not result.diagnostics
    assert [m.name for m in result.methods] == ["_", "good"]


@pytest.mark.parametrize("newline", ["\n", "\r\n", "\r\r\n"])
@pytest.mark.parametrize(
    "source",
    [
        "class C {int _(int _){return _+1;}}",
        "class C {int _=1; int f(){return _;}}",
        "class _ { _(){} }",
        "class C {int f(int[] values){int n=0; for(int _:values){n+=_;} return n;}}",
        "class C {int f(){try{return 1;}catch(Exception _){return _.hashCode();}}}",
    ],
)
def test_original_names_tokens_and_utf8_lf_spans(newline, source):
    source = "// café" + newline + source + newline
    raw = source.encode()
    extractor = TreeSitterExtractor("java", java_underscore_identifiers=True)
    analysis = extractor.analyze(source)
    assert not analysis.diagnostics and analysis.methods
    for method in analysis.methods:
        assert method.start_line == raw[: method.start].count(b"\n") + 1
        assert method.end_line == raw[: method.end - 1].count(b"\n") + 1
        assert raw[method.body_start : method.body_end].startswith(b"{")
    names = [
        raw[s.start : s.end]
        for s in analysis.lexical
        if s.kind in {"identifier", "call_identifier"}
    ]
    assert b"_" in names and b"X" not in names
    classifier = CloneClassifier()
    units = [
        SimpleNamespace(id=str(i), start_byte=m.start, end_byte=m.end)
        for i, m in enumerate(analysis.methods)
    ]
    classifier.prepare_file(source, "java", extractor, analysis, units)
    tokens = [token for _, raw_tokens, _ in classifier.sequences.values() for token in raw_tokens]
    assert "TOKEN:X" not in tokens


def test_variable_declarations_and_uses_are_consistently_normalized():
    source = "class C {int f(int _){return _+1;}}"
    options = Normalization(identifiers="consistent", java_underscore_identifiers=True)
    parser = TreeSitterExtractor("java", java_underscore_identifiers=True)
    actual = parser.analyze(source)
    reference = parser.analyze(source.replace("_", "v"))
    assert not actual.diagnostics
    assert normalize(source, "java", options, lexical_spans=actual.lexical) == normalize(
        source.replace("_", "v"), "java", options, lexical_spans=reference.lexical
    )


@pytest.mark.parametrize("literal", ['"_() _"', "'_'", '"""\n_()\n"""'])
def test_literals_and_comments_never_become_parser_aliases(literal):
    source = "class C {Object _(){/* _ */ return " + literal + ";} }"
    result = TreeSitterExtractor("java", java_underscore_identifiers=True).analyze(source)
    assert not result.diagnostics
    raw = source.encode()
    assert [raw[s.start : s.end].decode() for s in result.lexical if s.kind == "STR"] == [literal]
    assert any(raw[s.start : s.end] == b"/* _ */" for s in result.lexical if s.kind == "comment")


@pytest.mark.parametrize(
    "source",
    [
        SOURCE + "class Bad { void f( {",
        SOURCE.replace("return value+1;", "return ; bad( ;"),
        "class C { int _(",
        "class C {int _(){return 1;} void f(){ F x = _ -> 1; }}",
    ],
)
def test_unrelated_or_unsupported_errors_restore_original_diagnostics(source):
    extractor = TreeSitterExtractor("java", java_underscore_identifiers=True)
    raw = source.encode()
    expected = _syntax_diagnostics(extractor.parser.parse(raw).root_node, raw, "java")
    assert expected
    assert extractor.analyze(source).diagnostics == expected


@pytest.mark.parametrize(
    "source",
    [
        "class C {void f(){ F x = _ -> 1; }}",
        "class C {void f(Object o){switch(o){case P(int _) -> {} default -> {}}}}",
    ],
)
def test_modern_unnamed_contexts_keep_the_original_tree(source):
    ordinary = TreeSitterExtractor("java").analyze(source)
    active = TreeSitterExtractor("java", java_underscore_identifiers=True).analyze(source)
    assert active == ordinary


def test_syntax_rendering_uses_original_underscore_names():
    source = SOURCE
    options = Normalization(java_underscore_identifiers=True)
    text = render_syntax(source, "java", options)
    assert "_ (" in text and "X" not in text
    with pytest.raises(ConfigError, match="policies differ"):
        render_syntax(source, "java", options, extractor=TreeSitterExtractor("java"))


def test_clean_without_underscore_does_not_retry():
    extractor = TreeSitterExtractor("java", java_underscore_identifiers=True)
    native, calls = extractor.parser, []

    class Measured:
        def parse(self, data):
            calls.append(data)
            return native.parse(data)

    extractor.parser = Measured()
    source = b"class C {int _value=1_000; int f(){return _value;}}"
    assert not extractor.parse(source).root_node.has_error
    assert calls == [source]


def test_native_tree_is_released_before_retry():
    import weakref

    extractor = TreeSitterExtractor("java", java_underscore_identifiers=True)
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


def test_wrong_candidate_identifier_shape_restores_original_errors():
    extractor = TreeSitterExtractor("java", java_underscore_identifiers=True)
    native, calls = extractor.parser, []

    class Changed:
        def parse(self, data):
            calls.append(data)
            return native.parse(b"class Different {}" if len(calls) == 2 else data)

    extractor.parser = Changed()
    assert extractor.parse(SOURCE.encode()).root_node.has_error
    assert calls[-1] == SOURCE.encode() and len(calls) == 3


def configuration(root, *options, command="extract"):
    return load_config(
        parser().parse_args([command, str(root), "--min-lines", "1", "--output", "-", *options])
    )


def test_cli_reports_compatibility_without_version_inference(tmp_path, capsys):
    (tmp_path / "C.java").write_text(SOURCE)
    args = ["extract", str(tmp_path), "--min-lines", "1", "--output", "-"]
    assert main(args) == 3
    ordinary = json.loads(capsys.readouterr().out)
    assert main([*args, "--java-underscore-identifiers"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["run"]["config"]["representation"]["java_underscore_identifiers"]
    assert all(
        u["java_underscore_identifiers"] and u["representation"]["version"] == 10
        for u in report["units"]
    )
    assert all("java_version" not in u and "source_version" not in u for u in report["units"])
    assert main([*args, "--java-underscore-identifiers", "--no-java-underscore-identifiers"]) == 3
    disabled = json.loads(capsys.readouterr().out)
    assert (
        disabled["units"] == ordinary["units"]
        and disabled["diagnostics"] == ordinary["diagnostics"]
    )
    assert (
        disabled["run"]["config"]["representation"] == ordinary["run"]["config"]["representation"]
    )


def test_inactive_raw_fingerprint_is_historical(tmp_path):
    options = Normalization()
    identity = {"version": 2, **asdict(options)}
    for key in [
        "java_underscore_identifiers",
        "cpp_local_for_macros",
        "cpp_stream_macros",
        "rust_try_macro",
        "python_whitespace",
        "layout_literals",
        "python_dialect",
        "python_soft_keywords",
        "preserve_calls",
    ]:
        identity.pop(key)
    assert (
        options.fingerprint
        == hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    )
    assert Normalization(java_underscore_identifiers=True).version == 10
    assert Normalization(java_underscore_identifiers=True).fingerprint != options.fingerprint
    (tmp_path / "C.java").write_text("class C {int f(){return 1;}}")
    report = detect(configuration(tmp_path), extract_only=True)
    assert "java_underscore_identifiers" not in report["units"][0]
    assert "java_underscore_identifiers" not in report["run"]["config"]["representation"]


def test_threshold_and_incompatible_policies_are_rejected(tmp_path):
    with pytest.raises(ConfigError, match="explicit --threshold"):
        configuration(tmp_path, "--java-underscore-identifiers", command="detect")
    for extra in [
        ["--force-language", "rust"],
        ["--rust-try-macro"],
        ["--python-dialect", "python2"],
    ]:
        with pytest.raises(ConfigError):
            configuration(tmp_path, "--java-underscore-identifiers", *extra)


@pytest.mark.parametrize("value", [1, "true", None])
def test_non_boolean_policy_rejected(value):
    with pytest.raises(ConfigError):
        Normalization(java_underscore_identifiers=value).validate_language("java")
    with pytest.raises(ConfigError):
        TreeSitterExtractor("java", java_underscore_identifiers=value)


def test_toml_cli_override(tmp_path):
    path = tmp_path / "config.toml"
    path.write_text("[representation]\njava_underscore_identifiers=true\n")
    assert configuration(tmp_path, "--config", str(path)).normalization.java_underscore_identifiers
    assert not configuration(
        tmp_path, "--config", str(path), "--no-java-underscore-identifiers"
    ).normalization.java_underscore_identifiers


def test_serial_spawn_syntax_and_bundle_preserve_explicit_policy(tmp_path):
    from semclore.bundle import BundleReader

    root = tmp_path / "src"
    root.mkdir()
    for name in ["a", "b"]:
        (root / (name + ".java")).write_text(SOURCE)
    reports = []
    for workers in [1, 2]:
        config = configuration(
            root,
            "--java-underscore-identifiers",
            "--no-include-source",
            "--primary",
            "exact",
            "--threshold",
            "1",
            "--secondary",
            "nicad-lcs",
            "--classify-clones",
            "--render",
            "syntax",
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
    assert all(
        u["java_underscore_identifiers"] and u["representation"]["version"] == 10
        for u in left["units"]
    )
    assert all(
        p["clone_type"] == "T1" and p["secondary_scores"]["nicad-lcs"] == 0 for p in left["pairs"]
    )
    output = tmp_path / "bundle"
    args = [
        "detect",
        str(root),
        "--java-underscore-identifiers",
        "--primary",
        "exact",
        "--threshold",
        "1",
        "--secondary",
        "nicad-lcs",
        "--classify-clones",
        "--render",
        "syntax",
        "--min-lines",
        "1",
        "--format",
        "bundle",
        "--output",
        str(output),
    ]
    assert main(args) == 0
    reader = BundleReader(output)

    def canonical(rows):
        return sorted(rows, key=lambda row: json.dumps(row, sort_keys=True))

    assert canonical(reader.records("units")) == canonical(left["units"])
    assert canonical(reader.records("pairs")) == canonical(left["pairs"])
    assert reader.manifest["run"]["config"]["representation"]["java_underscore_identifiers"]


def test_whole_file_compatibility_and_strict_semantics(tmp_path):
    (tmp_path / "C.java").write_text(SOURCE)
    report = detect(
        configuration(tmp_path, "--java-underscore-identifiers", "--file"), extract_only=True
    )
    assert len(report["units"]) == 1 and report["units"][0]["parse_status"] == "clean"
    (tmp_path / "C.java").write_text(SOURCE + "class Bad {void bad( {")
    report = detect(configuration(tmp_path, "--java-underscore-identifiers"), extract_only=True)
    assert report["run"]["status"] == "partial"
    assert (
        main(
            [
                "extract",
                str(tmp_path),
                "--java-underscore-identifiers",
                "--parse-errors",
                "strict",
                "--output",
                "-",
            ]
        )
        == 1
    )


def test_missing_candidate_lambda_parameter_field_cannot_authorize_renaming():
    from semclore.java_underscore import parse_java_underscore

    raw = b"class C {int _(){return 1;} void f(){F x = _ -> 1;}}"
    native = TreeSitterExtractor("java").parser

    class Node:
        def __init__(self, node):
            self.node = node

        def __getattr__(self, name):
            value = getattr(self.node, name)
            if name == "children":
                return [Node(n) for n in value]
            if name == "parent":
                return Node(value) if value is not None else None
            return value

        def child_by_field_name(self, name):
            if self.node.type == "lambda_expression" and name == "parameters":
                return None
            value = self.node.child_by_field_name(name)
            return Node(value) if value is not None else None

    class UnexpectedParser:
        def parse(self, data):
            return SimpleNamespace(root_node=Node(native.parse(data).root_node))

    # Even if failed-tree discovery missed the lambda context, candidate checks
    # must fail closed when a native grammar no longer exposes that field.
    positions = tuple(i for i, byte in enumerate(raw) if byte == ord("_"))
    assert parse_java_underscore(UnexpectedParser(), raw, positions).root_node.has_error
