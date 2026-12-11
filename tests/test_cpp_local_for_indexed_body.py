"""An indexed expression fused with a macro call still has original boundaries."""

import pytest

from semclore.extraction import TreeSitterExtractor

SOURCE = """// π separates byte and character offsets.
#define EACH(i,n) for(int i=0;i<n;++i)
void use(int);
void visit(int *values, int count) {
    EACH(i,count) values[i] = i;
    EACH(j,count)
        use(j);
}
"""


def test_fused_subscript_recovers_original_indexed_loop_body():
    raw = SOURCE.encode()
    ordinary = TreeSitterExtractor("cpp").analyze(SOURCE)
    assert len(ordinary.diagnostics) == 2 and not ordinary.methods

    found = TreeSitterExtractor("cpp", cpp_local_for_macros=True).analyze(SOURCE)

    assert not found.diagnostics
    (method,) = found.methods
    assert (method.start, method.end) == (raw.index(b"void visit"), len(raw) - 1)
    proof = found.macro_recovery
    assert "EACH ( i , count )" in proof.comparison
    assert "values [ i ] = i" in proof.comparison and "for (" not in proof.comparison
    first, second = proof.metadata["invocations"]
    evidence = first["indexed_operand_spans"]
    assert raw[slice(*evidence["receiver"])] == b"values"
    assert raw[slice(*evidence["indices"])] == b"[i]"
    assert raw[slice(*first["invocation_span"])] == b"EACH(i,count)"
    assert second["invocation_span"][0] > evidence["indices"][1]


def test_fused_subscript_can_follow_an_ordinary_batch_site():
    source = SOURCE.replace(
        "    EACH(i,count) values[i] = i;\n    EACH(j,count)\n        use(j);",
        "    EACH(j,count)\n        use(j);\n    EACH(i,count)values[i] = i;",
    )
    found = TreeSitterExtractor("cpp", cpp_local_for_macros=True).analyze(source)

    assert not found.diagnostics
    first, second = found.macro_recovery.metadata["invocations"]
    spans = second["indexed_operand_spans"]
    assert "indexed_operand_spans" not in first
    assert source.encode()[slice(*spans["receiver"])] == b"values"
    assert source.encode()[slice(*spans["indices"])] == b"[i]"


@pytest.mark.parametrize(
    "source",
    [
        SOURCE.replace("    EACH(i,count)", "    UNKNOWN(i,count)"),
        SOURCE.replace("    EACH(j,count)", "    UNKNOWN(j,count)"),
        SOURCE.replace(") values[i]", ") /* boundary */ values[i]"),
        SOURCE.replace("void use", "#undef EACH\nvoid use"),
        SOURCE + "int unrelated = ;\n",
    ],
)
def test_unverified_or_unclean_fused_batch_preserves_diagnostics(source):
    originals = TreeSitterExtractor("cpp").analyze(source)
    recovered = TreeSitterExtractor("cpp", cpp_local_for_macros=True).analyze(source)

    assert originals.diagnostics
    assert recovered == originals


@pytest.mark.parametrize("format", ["json", "bundle"])
def test_consistent_indexed_body_projects_receiver_and_indices(tmp_path, format):
    import json
    from hashlib import sha256

    from semclore.bundle import BundleReader
    from semclore.cli import main

    inputs = tmp_path / "inputs"
    inputs.mkdir()
    renamed = (
        SOURCE.replace("void visit", "void apply")
        .replace("values", "items")
        .replace("int count", "int limit")
        .replace("EACH(i,count)", "EACH(p,limit)")
        .replace("[i] = i", "[p] = p")
        .replace("EACH(j,count)", "EACH(q,limit)")
        .replace("use(j)", "use(q)")
    )
    # Recovery proves each index span against its own source. A different
    # identifier reuse is recoverable but must not match the other methods.
    variants = {
        "original.cpp": SOURCE,
        "renamed.cpp": renamed,
        "different-index-use.cpp": renamed.replace("[p] = p", "[limit] = p"),
    }
    for name, source in variants.items():
        (inputs / name).write_bytes(source.encode())
    output = tmp_path / "output"
    assert (
        main(
            [
                "detect",
                str(inputs),
                "--force-language",
                "cpp",
                "--method",
                "--render",
                "syntax",
                "--strip-comments",
                "--cpp-local-for-macros",
                "--normalize-identifiers",
                "consistent",
                "--primary",
                "exact",
                "--threshold",
                "1",
                "--min-lines",
                "1",
                "--format",
                format,
                "--output",
                str(output),
                "--extraction-workers",
                "2" if format == "bundle" else "1",
            ]
        )
        == 0
    )
    if format == "bundle":
        reader = BundleReader(output)
        report = {name: list(reader.records(name)) for name in ("units", "pairs", "diagnostics")}
    else:
        report = json.loads((output / "results.json").read_text())
    assert not report["diagnostics"]
    units = {row["path"]: row for row in report["units"]}
    assert units.keys() == variants.keys()
    (pair,) = report["pairs"]
    assert {pair["left"], pair["right"]} == {
        units["original.cpp"]["id"],
        units["renamed.cpp"]["id"],
    }
    for name, unit in units.items():
        raw = variants[name].encode()
        start, end = unit["start_byte"], unit["end_byte"]
        assert (
            raw[start:end]
            == raw[raw.index(b"void " + (b"visit" if name == "original.cpp" else b"apply")) : -1]
        )
        assert unit["source_hash"] == sha256(raw[start:end]).hexdigest()
        proof = unit["cpp_macro_recovery"]
        assert proof["policy"] == "consistent-batch-local-for-v1"
        indexed, ordinary = proof["invocations"]
        receiver = b"values" if name == "original.cpp" else b"items"
        indices = {
            "original.cpp": b"[i]",
            "renamed.cpp": b"[p]",
            "different-index-use.cpp": b"[limit]",
        }
        assert raw[slice(*indexed["indexed_operand_spans"]["receiver"])] == receiver
        assert raw[slice(*indexed["indexed_operand_spans"]["indices"])] == indices[name]
        assert "indexed_operand_spans" not in ordinary


@pytest.mark.parametrize(
    "change", [("EACH(j,count)", "OTHER(j,count)"), ("EACH(j,count)", "EACH(j,count*2)")]
)
def test_consistent_indexed_batch_rolls_back_if_a_later_call_lacks_proof(change):
    source = SOURCE.replace(*change)
    native = TreeSitterExtractor("cpp").analyze(source)
    actual = TreeSitterExtractor(
        "cpp", cpp_local_for_macros=True, cpp_consistent_local_for=True
    ).analyze(source)
    assert native.diagnostics and actual == native
