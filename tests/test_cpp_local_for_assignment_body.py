"""A fused loop call and assignment must retain the original body tokens."""

import pytest

from semclore.extraction import TreeSitterExtractor

SOURCE = """// π distinguishes byte from character offsets.
#define EACH(i,n) for(int i=0;i<n;++i)
void use(int);
int total(int count) {
    int result = 0;
    EACH(i,count)
        use(i);
    EACH(j,count) result += j;
    return result;
}
"""


@pytest.mark.parametrize("operator", ["+=", "="])
def test_fused_assignment_recovers_original_target_and_operator(operator):
    source = SOURCE.replace("+=", operator)
    raw = source.encode()
    ordinary = TreeSitterExtractor("cpp").analyze(source)
    assert [d["node_type"] for d in ordinary.diagnostics] == [";", "ERROR"]
    assert not ordinary.methods

    found = TreeSitterExtractor("cpp", cpp_local_for_macros=True).analyze(source)

    assert not found.diagnostics
    (method,) = found.methods
    assert (method.start, method.end) == (raw.index(b"int total"), len(raw) - 1)
    proof = found.macro_recovery
    assert "EACH ( j , count )" in proof.comparison
    assert f"result {operator} j" in proof.comparison
    assert "for (" not in proof.comparison
    first, second = proof.metadata["invocations"]
    assert "assignment_operand_spans" not in first
    evidence = second["assignment_operand_spans"]
    base = raw.index(f"result {operator} j;".encode())
    end = base + len(f"result {operator} j".encode())
    assert evidence == {
        "target": (base, base + len("result")),
        "operator": (base + len("result "), end - len(" j")),
        "value": (end - 1, end),
    }
    assert raw[slice(*second["invocation_span"])] == b"EACH(j,count)"


def test_fused_assignment_can_supply_the_first_bound_diagnostic():
    source = SOURCE.replace(
        "    EACH(i,count)\n        use(i);\n    EACH(j,count) result += j;",
        "    EACH(j,count)result += j;\n    EACH(i,count)\n        use(i);",
    )
    found = TreeSitterExtractor("cpp", cpp_local_for_macros=True).analyze(source)

    assert not found.diagnostics
    first, second = found.macro_recovery.metadata["invocations"]
    assert "assignment_operand_spans" in first and "assignment_operand_spans" not in second


@pytest.mark.parametrize(
    "source",
    [
        SOURCE.replace("EACH(j,count)", "UNKNOWN(j,count)"),
        SOURCE.replace("EACH(i,count)", "UNKNOWN(i,count)"),
        SOURCE.replace(") result +=", ") /* boundary */ result +="),
        SOURCE.replace("result += j;", "result += j, use(j);"),
        SOURCE.replace("result += j;", "result += (j + );"),
        SOURCE + "int unrelated = ;\n",
    ],
)
def test_fused_assignment_requires_a_proven_clean_batch(source):
    original = TreeSitterExtractor("cpp").analyze(source)
    found = TreeSitterExtractor("cpp", cpp_local_for_macros=True).analyze(source)

    assert original.diagnostics
    assert found == original


@pytest.mark.parametrize("fused_first", [True, False])
def test_consistent_assignment_proves_original_fields_and_preserves_operators(fused_first):
    source = SOURCE
    if fused_first:
        source = SOURCE.replace(
            "    EACH(i,count)\n        use(i);\n    EACH(j,count) result += j;",
            "    EACH(j,count)result += j;\n    EACH(i,count)\n        use(i);",
        )
    # Rename the method, parameter, local, and both loop variables while
    # keeping the macro definition identical. A changed operator must differ.
    renamed = (
        source.replace("int total", "int sum")
        .replace("count", "limit")
        .replace("result", "acc")
        .replace("EACH(i,limit)", "EACH(p,limit)")
        .replace("use(i)", "use(p)")
        .replace("EACH(j,limit)", "EACH(q,limit)")
        .replace("+= j", "+= q")
    )
    candidates = [
        (source, b"int total(", (b"result", b"+=", b"j")),
        (renamed, b"int sum(", (b"acc", b"+=", b"q")),
        (renamed.replace("+= q", "= q"), b"int sum(", (b"acc", b"=", b"q")),
    ]
    native = TreeSitterExtractor("cpp")
    consistent = TreeSitterExtractor(
        "cpp", cpp_local_for_macros=True, cpp_consistent_local_for=True
    )
    comparisons = []
    for text, signature, tokens in candidates:
        raw = text.encode()
        assert native.analyze(text).diagnostics
        recovered = consistent.analyze(text)
        assert not recovered.diagnostics
        (method,) = recovered.methods
        assert (method.start, method.end) == (raw.index(signature), raw.rindex(b"}") + 1)
        proof = recovered.macro_recovery
        assert proof.metadata["policy"] == "consistent-batch-local-for-v1"
        ((invocation, spans),) = [
            (entry, entry["assignment_operand_spans"])
            for entry in proof.metadata["invocations"]
            if "assignment_operand_spans" in entry
        ]
        assert raw[slice(*invocation["invocation_span"])].startswith(b"EACH(")
        assert (
            tuple(raw[slice(*spans[field])] for field in ("target", "operator", "value")) == tokens
        )
        assert f" {tokens[1].decode('ascii')} " in proof.comparison
        comparisons.append(proof.comparison)
    assert comparisons[0] == comparisons[1]
    assert comparisons[1] != comparisons[2]


@pytest.mark.parametrize("replacement", ["OTHER(i,count)", "EACH(i,count*2)"])
def test_consistent_assignment_rolls_back_if_the_companion_call_lacks_proof(replacement):
    source = SOURCE.replace("EACH(i,count)", replacement)
    native = TreeSitterExtractor("cpp").analyze(source)
    consistent = TreeSitterExtractor(
        "cpp", cpp_local_for_macros=True, cpp_consistent_local_for=True
    ).analyze(source)
    assert native.diagnostics and consistent == native
