"""Verify a loop body recovered from a fused left-shift chain."""

import pytest

from semclore.extraction import TreeSitterExtractor

SOURCE = """// π distinguishes file bytes from characters.
#define EACH(i,n) for(int i=0;i<n;++i)
struct Sink {};
Sink &operator<<(Sink &, int);
void use(int);
void visit(Sink &out, int n) {
    EACH(i,n) out << i << 7;
    EACH(j,n)
        use(j);
}
"""


@pytest.mark.parametrize("values", [("i",), ("i", "7"), ("i", "(7 + 2)", "9")])
def test_recovered_shift_chain_preserves_every_original_link(values):
    chain = " << ".join(("out", *values))
    source = SOURCE.replace("out << i << 7", chain)
    raw = source.encode()
    original = TreeSitterExtractor("cpp").analyze(source)
    assert [d["node_type"] for d in original.diagnostics] == ["ERROR", ";"]
    assert not original.methods

    found = TreeSitterExtractor("cpp", cpp_local_for_macros=True).analyze(source)

    assert not found.diagnostics
    (method,) = found.methods
    assert (method.start, method.end) == (raw.index(b"void visit"), len(raw) - 1)
    proof = found.macro_recovery
    first, second = proof.metadata["invocations"]
    assert raw[slice(*first["invocation_span"])] == b"EACH(i,n)"
    assert "shift_operand_spans" not in second
    spans = first["shift_operand_spans"]
    target = raw.index(chain.encode())
    assert spans["target"] == (target, target + len("out"))
    assert len(spans["links"]) == len(values)
    cursor = target + len("out")
    for link, value in zip(spans["links"], values, strict=True):
        op = cursor + 1
        start = op + len("<< ")
        cursor = start + len(value)
        assert link == {"operator": (op, op + 2), "value": (start, cursor)}
    rendered_chain = chain.replace("(7 + 2)", "( 7 + 2 )")
    assert rendered_chain in proof.comparison and "for (" not in proof.comparison


@pytest.mark.parametrize(
    "source",
    [
        SOURCE.replace("EACH(i,n) out", "UNKNOWN(i,n) out"),
        SOURCE.replace("EACH(j,n)", "UNKNOWN(j,n)"),
        SOURCE.replace(") out", ") /* intervening */ out"),
        SOURCE.replace("out << i << 7", "out << i >> 7"),
        SOURCE.replace("out << i << 7", "out << i << 7, use(i)"),
        SOURCE + "int unrelated = ;\n",
        SOURCE.replace("#define EACH(i,n) for(int i=0;i<n;++i)", ""),
        SOURCE.replace("    EACH(j,n)\n        use(j);\n", ""),
    ],
)
def test_unverified_shift_chain_retains_the_original_analysis(source):
    original = TreeSitterExtractor("cpp").analyze(source)
    found = TreeSitterExtractor("cpp", cpp_local_for_macros=True).analyze(source)

    assert original.diagnostics
    assert found == original


def test_consistent_shift_chain_reuses_identifiers_and_preserves_every_link():
    source = SOURCE
    renamed = (
        source.replace("void visit(Sink &out, int n)", "void print(Sink &sink, int count)")
        .replace("EACH(i,n) out << i", "EACH(index,count) sink << index")
        .replace("EACH(j,n)", "EACH(other,count)")
        .replace("use(j)", "use(other)")
    )
    cases = (
        (source, b"void visit(", b"out", b"i", b"7"),
        (renamed, b"void print(", b"sink", b"index", b"7"),
        (renamed.replace("<< 7;", "<< 9;"), b"void print(", b"sink", b"index", b"9"),
        (
            renamed.replace("sink << index", "sink << count"),
            b"void print(",
            b"sink",
            b"count",
            b"7",
        ),
    )
    native = TreeSitterExtractor("cpp")
    consistent = TreeSitterExtractor(
        "cpp", cpp_local_for_macros=True, cpp_consistent_local_for=True
    )
    comparisons = []
    for text, signature, target, value, literal in cases:
        raw = text.encode()
        assert native.analyze(text).diagnostics
        result = consistent.analyze(text)
        assert not result.diagnostics
        (method,) = result.methods
        assert (method.start, method.end) == (raw.index(signature), raw.rindex(b"}") + 1)
        proof = result.macro_recovery
        assert proof.metadata["policy"] == "consistent-batch-local-for-v1"
        (spans,) = [
            entry["shift_operand_spans"]
            for entry in proof.metadata["invocations"]
            if "shift_operand_spans" in entry
        ]
        assert raw[slice(*spans["target"])] == target
        assert [
            (raw[slice(*link["operator"])], raw[slice(*link["value"])]) for link in spans["links"]
        ] == [(b"<<", value), (b"<<", literal)]
        comparisons.append(proof.comparison)
    assert comparisons[0] == comparisons[1]
    assert comparisons[1] != comparisons[2]
    assert comparisons[1] != comparisons[3]


@pytest.mark.parametrize(
    "source",
    [
        SOURCE.replace("EACH(j,n)", "UNKNOWN(j,n)"),
        SOURCE.replace("EACH(j,n)", "EACH(j,n*2)"),
        SOURCE.replace("out << i << 7", "out << i >> 7"),
        # This order yields one umbrella diagnostic for both calls.
        SOURCE.replace(
            "    EACH(i,n) out << i << 7;\n    EACH(j,n)\n        use(j);",
            "    EACH(j,n)\n        use(j);\n    EACH(i,n) out << i << 7;",
        ),
    ],
)
def test_consistent_shift_chain_retains_native_diagnostics_if_proof_fails(source):
    native = TreeSitterExtractor("cpp").analyze(source)
    consistent = TreeSitterExtractor(
        "cpp", cpp_local_for_macros=True, cpp_consistent_local_for=True
    ).analyze(source)
    assert native.diagnostics and consistent == native
