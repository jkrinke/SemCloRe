"""Stream setup macros retain their original spelling and definition evidence."""

from hashlib import sha256

import pytest

from semclore.bundle import BundleReader
from semclore.cli import main
from semclore.extraction import TreeSitterExtractor
from semclore.normalization import Normalization

SOURCE = """// π keeps original byte offsets distinct from character offsets.
struct ios_base { static void sync_with_stdio(bool); };
#define SETUP ios_base::sync_with_stdio(false);
int example() {
    SETUP
    int value=0;
    return value;
}
"""


def test_bare_stream_macro_recovers_original_method():
    raw = SOURCE.encode()
    ordinary = TreeSitterExtractor("cpp").analyze(SOURCE)
    assert len(ordinary.diagnostics) == 1 and not ordinary.methods

    result = TreeSitterExtractor("cpp", cpp_stream_macros=True).analyze(SOURCE)

    assert not result.diagnostics
    (method,) = result.methods
    assert (method.start, method.end) == (raw.index(b"int example"), len(raw) - 1)
    recovery = result.macro_recovery
    assert "SETUP int value = 0 ;" in recovery.comparison
    assert "SETUP ;" not in recovery.comparison
    assert recovery.metadata["policy"] == "stream-statement-v1"
    start, end = recovery.metadata["invocation_span"]
    assert raw[start:end] == b"SETUP"
    start, end = recovery.metadata["definition_span"]
    assert raw[start:end] == b"#define SETUP ios_base::sync_with_stdio(false);\n"
    assert recovery.metadata["definition_sha256"] == sha256(raw[start:end]).hexdigest()


def test_stream_macro_after_opening_brace_retains_exact_comparison_and_spans():
    parser = TreeSitterExtractor("cpp", cpp_stream_macros=True, cpp_local_for_macros=True)
    original = parser.analyze(SOURCE).macro_recovery
    source = (
        SOURCE.replace("{\n    SETUP", "{ SETUP // π inside the method")
        .replace("value=0;", "value=0; // trailing declaration comment")
        .replace("\n", "\r\r\n")
    )
    recovery = parser.analyze(source).macro_recovery

    assert recovery.comparison == original.comparison
    assert recovery.metadata["policy"] == "stream-statement-v1"
    assert recovery.metadata["definition_sha256"] != original.metadata["definition_sha256"]
    start, end = recovery.metadata["invocation_span"]
    assert source.encode()[start:end] == b"SETUP"


@pytest.mark.parametrize(
    "source",
    [
        SOURCE.replace("int example", "#undef SETUP\nint example"),
        SOURCE.replace("int example", "%:define SETUP other();\nint example"),
        SOURCE.replace("int example", "#define SET\\\nUP other();\nint example"),
        SOURCE.replace("int example", "#include <iostream>\nint example"),
        SOURCE.replace("int example", '#pragma pop_macro("SETUP")\nint example'),
        SOURCE.replace("#define SETUP", '#pragma push_macro("SETUP")\n#define SETUP').replace(
            "    SETUP\n", r'    _Pragma("pop_macro(\"SETUP\")");' + "\n    SETUP\n"
        ),
        SOURCE.replace("#define SETUP", "#ifdef OPTION\n#define SETUP").replace(
            "int example", "#endif\nint example"
        ),
        SOURCE.replace("false);", "false)"),
        SOURCE.replace("sync_with_stdio(false);", "other_call(0);"),
        SOURCE.replace("false);", "false); /* definition comment */"),
        SOURCE.replace("int example", "#define false true\nint example"),
        SOURCE.replace("    SETUP\n", "    int anchor=0; SETUP\n"),
        SOURCE + "int invalid = ;\n",
    ],
)
def test_stream_macro_retains_diagnostics_when_scope_or_binding_is_uncertain(source):
    ordinary = TreeSitterExtractor("cpp").analyze(source)
    assert ordinary.diagnostics
    assert TreeSitterExtractor("cpp", cpp_stream_macros=True).analyze(source) == ordinary


def test_stream_macro_flag_is_independent_of_loop_macro_recovery():
    loop_source = """#define LOOP(i,n) for(int i=0;i<n;++i)
void step(int);
void visit(int n) {
    LOOP(j,n)
        step(j);
}
"""
    stream = TreeSitterExtractor("cpp", cpp_stream_macros=True)
    loop = TreeSitterExtractor("cpp", cpp_local_for_macros=True)
    both = TreeSitterExtractor("cpp", cpp_stream_macros=True, cpp_local_for_macros=True)

    assert stream.analyze(loop_source).diagnostics and loop.analyze(SOURCE).diagnostics
    assert both.analyze(loop_source) == loop.analyze(loop_source)
    assert both.analyze(SOURCE) == stream.analyze(SOURCE)
    for_macro = Normalization(strip_comments=True, cpp_local_for_macros=True)
    stream_macro = Normalization(strip_comments=True, cpp_stream_macros=True)
    assert for_macro.version == 11 and stream_macro.version == 12
    combined = Normalization(strip_comments=True, cpp_stream_macros=True, cpp_local_for_macros=True)
    assert len({for_macro.fingerprint, stream_macro.fingerprint, combined.fingerprint}) == 3


def test_stream_macro_toml_spawned_bundle_and_disable_override(tmp_path):
    sources = tmp_path / "src"
    sources.mkdir()
    # The definition hash below is computed from the LF fixture bytes.
    for name in ("a.cpp", "b.cpp"):
        (sources / name).write_bytes(SOURCE.encode("utf-8"))
    config = tmp_path / "semclore.toml"
    config.write_text(
        '[representation]\nrendering = "syntax"\nstrip_comments = true\ncpp_stream_macros = true\n'
    )
    output = tmp_path / "bundle"
    flags = [
        "detect",
        str(sources),
        "--config",
        str(config),
        "--force-language",
        "cpp",
        "--method",
        "--primary",
        "exact",
        "--threshold",
        "1",
        "--min-lines",
        "1",
        "--format",
        "bundle",
    ]
    assert main([*flags, "--extraction-workers", "2", "--output", str(output)]) == 0
    bundle = BundleReader(output)
    units = list(bundle.records("units"))
    assert len(units) == 2 and len(list(bundle.records("pairs"))) == 1
    assert list(bundle.records("diagnostics")) == []
    assert bundle.manifest["run"]["extractors"]["cpp"]["cpp_stream_macros"]["policy"] == (
        "stream-statement-v1"
    )
    for unit in units:
        proof = unit["cpp_macro_recovery"]
        start, end = proof["definition_span"]
        assert proof["definition_sha256"] == sha256(SOURCE.encode()[start:end]).hexdigest()
    disabled = tmp_path / "disabled"
    assert main([*flags, "--no-cpp-stream-macros", "--output", str(disabled)]) == 3
    inactive = BundleReader(disabled)
    assert not list(inactive.records("units"))
    assert "cpp_stream_macros" not in inactive.manifest["run"]["config"]["representation"]


@pytest.mark.parametrize("invalid", [["--scope", "body"], ["--force-language", "c"]])
def test_stream_macro_incompatible_cli_fails_before_publication(tmp_path, invalid):
    (tmp_path / "example.cpp").write_text(SOURCE, encoding="utf-8")
    output = tmp_path / "invalid"
    with pytest.raises(SystemExit) as error:
        main(
            [
                "detect",
                str(tmp_path),
                "--force-language",
                "cpp",
                "--method",
                "--render",
                "syntax",
                "--strip-comments",
                "--cpp-stream-macros",
                "--primary",
                "exact",
                "--threshold",
                "1",
                "--output",
                str(output),
                *invalid,
            ]
        )
    assert error.value.code == 2
    assert not output.exists()
