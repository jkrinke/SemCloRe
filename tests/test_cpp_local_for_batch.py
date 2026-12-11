"""Batch recovery preserves original loop calls and method byte ranges."""

from hashlib import sha256

import pytest

from semclore.bundle import BundleReader
from semclore.cli import main
from semclore.extraction import TreeSitterExtractor

SOURCE = """// π
#define EACH(i,n) for(int i=0;i<n;++i)
#define ANOTHER(i,n) for(int i=0;i<n;++i)
void step(int);
void visit(int count) {
    EACH(i,count)
        step(i);
    ANOTHER(j,count)
        step(j);
}
"""


def test_independent_loop_macros_recover_one_original_method():
    raw = SOURCE.encode()
    ordinary = TreeSitterExtractor("cpp").analyze(SOURCE)
    assert len(ordinary.diagnostics) == 2 and not ordinary.methods

    result = TreeSitterExtractor("cpp", cpp_local_for_macros=True).analyze(SOURCE)

    assert not result.diagnostics
    (method,) = result.methods
    assert (method.start, method.end) == (raw.index(b"void visit"), len(raw) - 1)
    recovery = result.macro_recovery
    assert "EACH ( i , count )" in recovery.comparison
    assert "ANOTHER ( j , count )" in recovery.comparison
    assert "for (" not in recovery.comparison
    assert recovery.metadata["policy"] == "batch-local-for-v1"
    for entry, call in zip(
        recovery.metadata["invocations"], (b"EACH(i,count)", b"ANOTHER(j,count)"), strict=True
    ):
        start, end = entry["invocation_span"]
        assert raw[start:end] == call
        start, end = entry["definition_span"]
        assert raw[start:end].startswith(b"#define " + call.split(b"(")[0])
        assert entry["definition_sha256"] == sha256(raw[start:end]).hexdigest()


def test_unresolved_second_invocation_keeps_both_original_diagnostics():
    source = SOURCE.replace("    ANOTHER(j,count)", "    UNKNOWN(j,count)")
    original = TreeSitterExtractor("cpp").analyze(source)
    enabled = TreeSitterExtractor("cpp", cpp_local_for_macros=True).analyze(source)

    assert len(original.diagnostics) == 2
    assert enabled == original


@pytest.mark.parametrize(
    "source",
    [
        SOURCE.replace("void step", "#undef ANOTHER\nvoid step"),
        SOURCE.replace("#define EACH", '#pragma push_macro("ANOTHER")\n#define EACH').replace(
            "    ANOTHER(j,count)",
            r'    _Pragma("pop_macro(\"ANOTHER\")");' + "\n    ANOTHER(j,count)",
        ),
        SOURCE.replace("void step", "#define ANOTHER(i,n) for(;;)\nvoid step"),
        SOURCE.replace("    ANOTHER(j,count)", "#if SELECT\n    ANOTHER(j,count)").replace(
            "        step(j);", "        step(j);\n#endif"
        ),
        SOURCE + "int malformed = ;\n",
        SOURCE.replace("void visit", "void broken() { 1 + ; }\nvoid visit"),
    ],
)
def test_batch_declines_uncertain_binding_and_unrelated_errors(source):
    original = TreeSitterExtractor("cpp").analyze(source)
    enabled = TreeSitterExtractor("cpp", cpp_local_for_macros=True).analyze(source)

    assert len(original.diagnostics) >= 2
    assert enabled == original


def test_batch_diagnostic_limit_bounds_the_retry():
    enabled = TreeSitterExtractor("cpp", cpp_local_for_macros=True)
    original = TreeSitterExtractor("cpp")
    at_limit = SOURCE.replace(
        "        step(j);", "        step(j);\n" + "    EACH(i,count) step(i);\n" * 10
    )
    beyond_limit = at_limit.replace(
        "        step(j);", "        step(j);\n    EACH(i,count) step(i);"
    )

    assert len(original.analyze(at_limit).diagnostics) == 12
    assert not enabled.analyze(at_limit).diagnostics
    previous = original.analyze(beyond_limit)
    assert len(previous.diagnostics) == 13
    assert enabled.analyze(beyond_limit) == previous


def test_pragma_after_the_last_invocation_preserves_preceding_bindings():
    source = SOURCE.replace("#define EACH", '#pragma push_macro("ANOTHER")\n#define EACH').replace(
        "        step(j);", "        step(j);\n" + r'    _Pragma("pop_macro(\"ANOTHER\")");'
    )
    result = TreeSitterExtractor("cpp", cpp_local_for_macros=True).analyze(source)

    assert not result.diagnostics
    assert len(result.macro_recovery.metadata["invocations"]) == 2


def test_batch_provenance_includes_forward_and_type_alias():
    source = SOURCE.replace(
        "#define EACH(i,n) for(int i=0;i<n;++i)",
        "#define INNER(i,n) for(int i=0;i<n;++i)\n#define EACH(i,n) INNER(i,n)",
    ).replace(
        "#define ANOTHER(i,n) for(int i=0;i<n;++i)",
        "#define Index long long\n#define ANOTHER(i,n) for(Index i=0;i<n;++i)",
    )
    result = TreeSitterExtractor("cpp", cpp_local_for_macros=True).analyze(source)

    first, second = result.macro_recovery.metadata["invocations"]
    for entry, prefix, name in (
        (first, "forwarded_", b"INNER"),
        (second, "type_alias_", b"Index"),
    ):
        a, b = entry[prefix + "definition_span"]
        definition = source.encode()[a:b]
        assert definition.startswith(b"#define " + name)
        assert entry[prefix + "definition_sha256"] == sha256(definition).hexdigest()


def test_batch_serializes_each_recovered_method_with_its_own_calls(tmp_path):
    source = (
        SOURCE.replace("    ANOTHER(j,count)", "}\nvoid other(int count) {\n    ANOTHER(j,count)")
        + "int unaffected() { return 0; }\n"
    )
    # The provenance assertions below index the original LF fixture bytes.
    (tmp_path / "a.cpp").write_bytes(source.encode("utf-8"))
    output = tmp_path / "bundle"
    assert (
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
                "--cpp-local-for-macros",
                "--primary",
                "exact",
                "--threshold",
                "1",
                "--min-lines",
                "1",
                "--format",
                "bundle",
                "--include-source",
                "--output",
                str(output),
            ]
        )
        == 0
    )
    bundle = BundleReader(output)
    assert not list(bundle.records("diagnostics"))
    units = {unit["name"]: unit for unit in bundle.records("units")}
    for name, expected in (("visit", b"EACH(i,count)"), ("other", b"ANOTHER(j,count)")):
        record = units[name]["cpp_macro_recovery"]
        assert record["policy"] == "batch-local-for-v1"
        (invocation,) = record["invocations"]
        start, end = invocation["invocation_span"]
        assert source.encode()[start:end] == expected
        assert expected.split(b"(")[0].decode() + " (" in units[name]["comparison_text"]
    assert "cpp_macro_recovery" not in units["unaffected"]
