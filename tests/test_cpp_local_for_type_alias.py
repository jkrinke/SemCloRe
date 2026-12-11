"""Local type aliases supply parser tokens and retain original comparison evidence."""

from hashlib import sha256

import pytest

from semclore.bundle import BundleReader
from semclore.cli import main
from semclore.extraction import TreeSitterExtractor

SOURCE = """// π keeps character and byte offsets distinct.
#define Index long long
#define EACH(i,n) for(Index i=0;i<n;++i)
void step(long long);
void test(long long upper){
    EACH(j,upper)
        step(j);
}
"""


def test_local_type_alias_preserves_method_invocation_and_both_definitions():
    raw = SOURCE.encode()
    ordinary = TreeSitterExtractor("cpp").analyze(SOURCE)
    assert len(ordinary.diagnostics) == 1 and not ordinary.methods

    parser = TreeSitterExtractor("cpp", cpp_local_for_macros=True)
    analysis = parser.analyze(SOURCE)

    assert not analysis.diagnostics
    (method,) = analysis.methods
    assert (method.start, method.end) == (raw.index(b"void test"), len(raw) - 1)
    assert (method.start_line, method.end_line) == (5, 8)
    recovery = analysis.macro_recovery
    assert "EACH ( j , upper )\nstep ( j ) ;" in recovery.comparison
    assert "Index" not in recovery.comparison and "for (" not in recovery.comparison
    metadata = recovery.metadata
    assert metadata["policy"] == "type-alias-local-for-v1"
    call = b"EACH(j,upper)"
    assert metadata["invocation_span"] == (raw.index(call), raw.index(call) + len(call))
    for prefix, spelling in (
        ("", b"#define EACH(i,n) for(Index i=0;i<n;++i)\n"),
        ("type_alias_", b"#define Index long long\n"),
    ):
        lo = raw.index(spelling)
        assert metadata[prefix + "definition_span"] == (lo, lo + len(spelling))
        assert metadata[prefix + "definition_sha256"] == sha256(spelling).hexdigest()


def test_alias_defined_after_loop_and_used_twice_preserves_comparison():
    parser = TreeSitterExtractor("cpp", cpp_local_for_macros=True)
    first = parser.analyze(SOURCE).macro_recovery
    lines = SOURCE.splitlines(keepends=True)
    lines[1], lines[2] = (
        lines[2].replace("i<n", "i<(Index)n"),
        lines[1].replace("long long", "long\tlong int"),
    )
    renamed = parser.analyze("".join(lines)).macro_recovery

    assert renamed.comparison == first.comparison
    assert renamed.metadata["definition_sha256"] != first.metadata["definition_sha256"]
    assert (
        renamed.metadata["type_alias_definition_sha256"]
        != first.metadata["type_alias_definition_sha256"]
    )


@pytest.mark.parametrize(
    "source",
    [
        SOURCE.replace("Index", "int"),
        SOURCE.replace("Index", "_Index"),
        SOURCE.replace("void step", "#define Index long long\nvoid step"),
        SOURCE + "#define Index long long\n",
        SOURCE.replace("void step", "%:define Index long long\nvoid step"),
        SOURCE.replace("void step", "#define In\\\ndex long long\nvoid step"),
        SOURCE.replace("void step", "/* binding */ #undef /* name */ Index\nvoid step"),
        SOURCE.replace("void step", '#pragma pop_macro("Index")\nvoid step'),
        SOURCE.replace("void step", "#include <vector>\nvoid step"),
        SOURCE.replace("#define Index long long", "#if 1\n#define Index long long\n#endif"),
        SOURCE.replace("#define Index long long\n", "") + "#define Index long long\n",
        SOURCE.replace("#define Index long long", "#define Index long \\\nlong"),
        SOURCE.replace("#define Index long long", "#define Index long long /* type comment */"),
        SOURCE.replace("#define Index long long", "#define Lower long long\n#define Index Lower"),
        SOURCE.replace("#define Index long long", "#define Index unsigned long long"),
        SOURCE.replace("#define Index long long", "#define Index() long long"),
        SOURCE.replace("#define Index", "#define long int\n#define Index"),
        SOURCE.replace("EACH(i,n) for(Index i=0;i<n", "EACH(i,long) for(Index i=0;i<long"),
        SOURCE.replace("void step", "#define Limit 10\nvoid step").replace(
            "EACH(j,upper)", "EACH(j,Limit)"
        ),
        SOURCE.replace("void step", "#define Limit 10\nvoid step").replace("i<n", "i<Limit"),
        SOURCE.replace("EACH(i,n) for", "INNER(i,n) for").replace(
            "void step", "#define EACH(i,n) INNER(i,n)\nvoid step"
        ),
    ],
)
def test_alias_declines_unbound_or_unsupported_expansion(source):
    ordinary = TreeSitterExtractor("cpp").analyze(source)
    enabled = TreeSitterExtractor("cpp", cpp_local_for_macros=True).analyze(source)

    assert ordinary.diagnostics
    assert enabled == ordinary


def test_bundle_keeps_original_type_alias_provenance(tmp_path):
    # The alias span and hash below refer to these exact source bytes.
    (tmp_path / "loop.cpp").write_bytes(SOURCE.encode("utf-8"))
    output = tmp_path / "report"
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
    (unit,) = bundle.records("units")
    assert list(bundle.records("diagnostics")) == []
    assert bundle.manifest["run"]["extractors"]["cpp"]["cpp_local_for_macros"]["policy"] == (
        "local-for-v8"
    )
    recovery = unit["cpp_macro_recovery"]
    start, end = recovery["type_alias_definition_span"]
    assert SOURCE.encode()[start:end] == b"#define Index long long\n"
    assert (
        recovery["type_alias_definition_sha256"] == sha256(SOURCE.encode()[start:end]).hexdigest()
    )
    assert "EACH ( j , upper )" in unit["comparison_text"]
