"""Verify jointly bound C++ loop bodies with distinct native recovery shapes."""

import pytest

from semclore.cpp_local_macros import _FUSED_PREPARERS, BATCH_DIAGNOSTIC_LIMIT, _fused_errors
from semclore.extraction import TreeSitterExtractor

SOURCE = """// π distinguishes byte and character offsets.
#define EACH(i,n) for(int i=0;i<n;++i)
void use(int);
void visit(int *values, int n) {
    int sum = 0;
    EACH(i,n) values[i] = i;
    EACH(j,n) sum += j;
    use(sum);
}
"""


def test_subscript_and_assignment_recover_as_one_batch():
    raw = SOURCE.encode()
    parser = TreeSitterExtractor("cpp", cpp_local_for_macros=True)
    native = TreeSitterExtractor("cpp").analyze(SOURCE)
    assert len(native.diagnostics) == 2 and not native.methods
    root = parser.parse(raw).root_node
    for diagnostic, shape, invocation in zip(
        native.diagnostics,
        ("subscript_expression", "assignment_expression"),
        (b"EACH(i,n)", b"EACH(j,n)"),
        strict=True,
    ):
        (node,) = _fused_errors(root, [diagnostic], shape).values()
        plan = _FUSED_PREPARERS[shape](raw, root, node, diagnostic)
        assert raw[plan.start : plan.end] == invocation

    found = parser.analyze(SOURCE)

    assert not found.diagnostics
    (method,) = found.methods
    assert (method.start, method.end) == (raw.index(b"void visit"), len(raw) - 1)
    proof = found.macro_recovery
    indexed, assigned = proof.metadata["invocations"]
    spans = indexed["indexed_operand_spans"]
    assert raw[slice(*spans["receiver"])] == b"values"
    assert raw[slice(*spans["indices"])] == b"[i]"
    spans = assigned["assignment_operand_spans"]
    assert {key: raw[slice(*span)] for key, span in spans.items()} == {
        "target": b"sum",
        "operator": b"+=",
        "value": b"j",
    }
    assert "EACH ( i , n )" in proof.comparison
    assert "values [ i ] = i" in proof.comparison and "sum += j" in proof.comparison
    assert "for (" not in proof.comparison


@pytest.mark.parametrize(
    ("statement", "field"),
    [("    EACH(k,n) sum << k;", "shift_operand_spans"), ("    EACH(k,n)\n        use(k);", None)],
)
def test_mixed_batch_can_include_a_third_independently_bound_call(statement, field):
    source = SOURCE.replace("    use(sum);", f"{statement}\n    use(sum);")
    original = TreeSitterExtractor("cpp").analyze(source)
    assert len(original.diagnostics) == 3

    found = TreeSitterExtractor("cpp", cpp_local_for_macros=True).analyze(source)

    assert not found.diagnostics
    first, second, third = found.macro_recovery.metadata["invocations"]
    assert "indexed_operand_spans" in first and "assignment_operand_spans" in second
    assert source.encode()[slice(*third["invocation_span"])] == b"EACH(k,n)"
    fields = {key for key in third if key.endswith("_operand_spans")}
    assert fields == ({field} if field else set())


@pytest.mark.parametrize(
    "source",
    [
        SOURCE.replace("EACH(j,n)", "UNKNOWN(j,n)"),
        SOURCE.replace(") values[", ") /* boundary */ values["),
        SOURCE.replace("void use", '#define KEEP _Pragma("once")\nvoid use'),
        SOURCE + "int unrelated = ;\n",
    ],
)
def test_mixed_batch_requires_every_binding_and_a_clean_view(source):
    original = TreeSitterExtractor("cpp").analyze(source)
    assert original.diagnostics
    assert TreeSitterExtractor("cpp", cpp_local_for_macros=True).analyze(source) == original


def test_mixed_batch_obeys_the_existing_diagnostic_cap():
    calls = "    EACH(i,n) values[i] = i;\n    EACH(j,n) sum += j;\n"
    source = SOURCE.replace(calls, calls * (BATCH_DIAGNOSTIC_LIMIT // 2 + 1))
    original = TreeSitterExtractor("cpp").analyze(source)
    assert len(original.diagnostics) == BATCH_DIAGNOSTIC_LIMIT + 2
    assert TreeSitterExtractor("cpp", cpp_local_for_macros=True).analyze(source) == original


def test_consistent_indexed_recovery_declines_mixed_assignment_body():
    native = TreeSitterExtractor("cpp").analyze(SOURCE)
    original = TreeSitterExtractor("cpp", cpp_local_for_macros=True).analyze(SOURCE)
    consistent = TreeSitterExtractor(
        "cpp", cpp_local_for_macros=True, cpp_consistent_local_for=True
    ).analyze(SOURCE)
    assert native.diagnostics and not original.diagnostics
    assert consistent == native
