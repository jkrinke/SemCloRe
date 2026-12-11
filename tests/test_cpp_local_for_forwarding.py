"""One local forwarding macro preserves original syntax tokens and both bindings."""

from hashlib import sha256

import pytest

from semclore.extraction import TreeSitterExtractor

SOURCE = """#define INNER(index, lower, upper) for(int index=lower;index<upper;++index)
#define EACH(i,n) INNER(i,0,n)
void step(int);
void test(int upper){
    EACH(j,upper)
        step(j);
}
"""


def test_one_forwarded_local_loop_exposes_original_method_and_bindings():
    source = SOURCE.encode()
    analysis = TreeSitterExtractor("cpp", cpp_local_for_macros=True).analyze(SOURCE)

    assert not analysis.diagnostics
    (method,) = analysis.methods
    assert source[method.start : method.end] == source[source.index(b"void test") : -1]
    recovery = analysis.macro_recovery
    assert "EACH ( j , upper )\nstep ( j ) ;" in recovery.comparison
    assert "INNER" not in recovery.comparison and "for (" not in recovery.comparison
    report = recovery.metadata
    assert report["policy"] == "forwarded-local-for-v1"
    for prefix, spelling in (("", b"#define EACH"), ("forwarded_", b"#define INNER")):
        lo, hi = report[prefix + "definition_span"]
        assert source[lo:hi].startswith(spelling)
        assert sha256(source[lo:hi]).hexdigest() == report[prefix + "definition_sha256"]


def test_forwarding_accepts_parenthesized_argument_and_later_target():
    outer, inner = SOURCE.splitlines()[:2][::-1]
    source = SOURCE.replace(inner + "\n" + outer, outer + "\n" + inner)
    source = source.replace("INNER(i,0,n)", "INNER(i,(1, 0),(n) - 1)")
    source = source.replace("EACH(j,upper)", "EACH(j,(upper + 1))")

    result = TreeSitterExtractor("cpp", cpp_local_for_macros=True).analyze(source)

    assert not result.diagnostics
    assert "EACH ( j , ( upper + 1 ) )\nstep ( j ) ;" in result.macro_recovery.comparison


def test_forwarding_keeps_original_spelling_distinct_from_equivalent_target():
    parser = TreeSitterExtractor("cpp", cpp_local_for_macros=True)
    first = parser.analyze(SOURCE).macro_recovery
    renamed = parser.analyze(SOURCE.replace("EACH", "ITERATE")).macro_recovery
    shifted = parser.analyze(SOURCE.replace("\n", "\r\r\n")).macro_recovery

    assert first.comparison != renamed.comparison
    assert first.comparison == shifted.comparison
    assert (
        first.metadata["forwarded_definition_sha256"]
        == renamed.metadata["forwarded_definition_sha256"]
    )
    assert first.metadata["definition_sha256"] != renamed.metadata["definition_sha256"]


@pytest.mark.parametrize(
    "source",
    [
        SOURCE.replace("void step", "#undef INNER\nvoid step"),
        SOURCE.replace("void step", "#define INNER(i,a,b) for(;;)\nvoid step"),
        SOURCE.replace("void step", "#define IN\\\nNER(i,a,b) for(;;)\nvoid step"),
        SOURCE.replace("void step", "/* binding */ #undef /* comment */ INNER\nvoid step"),
        SOURCE.replace("void step", '#pragma pop_macro("INNER")\nvoid step'),
        SOURCE.replace("void step", "#include <vector>\nvoid step"),
        SOURCE.replace("#define INNER", "#ifdef FLAG\n#define INNER").replace(
            "#define EACH", "#endif\n#define EACH"
        ),
        SOURCE.replace("void test", "#ifdef FLAG\nvoid test") + "#endif\n",
        SOURCE.replace("#define EACH", "#define MID(i,n) INNER(i,0,n)\n#define EACH").replace(
            "#define EACH(i,n) INNER(i,0,n)", "#define EACH(i,n) MID(i,n)"
        ),
        SOURCE.replace("INNER(i,0,n)", "INNER(i,DEFAULT_LIMIT,n)"),
        SOURCE.replace("INNER(i,0,n)", "INNER(i,0,n) + 1"),
        SOURCE.replace("#define EACH(i,n)", "#define EACH(INNER,n)"),
        SOURCE.replace("INNER(i,0,n)", "EACH(i,n)"),
        SOURCE.replace("INNER(i,0,n)", "INNER(i,0)"),
        SOURCE + "int malformed = ;\n",
    ],
)
def test_forwarding_refuses_uncertain_binding_without_recovering(source):
    previous = TreeSitterExtractor("cpp").analyze(source)
    result = TreeSitterExtractor("cpp", cpp_local_for_macros=True).analyze(source)

    assert previous.diagnostics
    assert result == previous


def test_forwarded_callee_allows_horizontal_space_before_open_parenthesis():
    source = SOURCE.replace("INNER(i,0,n)", "INNER \t (i,0,n)")
    result = TreeSitterExtractor("cpp", cpp_local_for_macros=True).analyze(source)

    assert not result.diagnostics
    assert result.macro_recovery.metadata["policy"] == "forwarded-local-for-v1"
    assert "EACH ( j , upper )" in result.macro_recovery.comparison


def test_forwarding_allows_empty_argument_list_for_zero_parameters():
    source = SOURCE.replace("INNER(index, lower, upper)", "INNER()")
    source = source.replace("for(int index=lower;index<upper;++index)", "for(int j=0;j<10;++j)")
    source = source.replace("EACH(i,n) INNER(i,0,n)", "EACH() INNER()")
    source = source.replace("EACH(j,upper)", "EACH()")
    parser = TreeSitterExtractor("cpp", cpp_local_for_macros=True)
    result = parser.analyze(source)

    assert not result.diagnostics
    assert parser.metadata["cpp_local_for_macros"]["policy"] == "local-for-v8"
    assert result.macro_recovery.metadata["policy"] == "forwarded-local-for-v1"
    assert "EACH ( )" in result.macro_recovery.comparison


def test_discovery_refuses_diagnostic_covering_both_direct_and_forwarded_calls():
    from semclore.cpp_local_macros import prepare_local_for

    raw = SOURCE.replace("EACH(j,upper)\n        step(j);", "INNER(i,0,upper); EACH(j,upper);")
    data = raw.encode()
    # Exercise discovery with a correlated error covering both full calls.
    # A sole error record is insufficient when it identifies two bindings.
    lo = data.index(b"INNER(i,0,upper)")
    hi = data.index(b"EACH(j,upper)") + len(b"EACH(j,upper)")
    root = TreeSitterExtractor("cpp").parse(data).root_node
    assert prepare_local_for(data, root, ({"start_byte": lo, "end_byte": hi},)) is None
