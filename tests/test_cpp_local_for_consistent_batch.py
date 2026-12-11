"""Direct-loop batches share a method's lexical numbering and binding evidence."""

import json
from hashlib import sha256

import pytest

from semclore.bundle import BundleReader
from semclore.cli import main
from semclore.extraction import TreeSitterExtractor

DEFINITIONS = (
    "#define EACH(i, end) for (int i = 0; i < (end); ++i)\n"
    "#define NEXT(i, end) for (int i = 1; i < (end); ++i)\n"
)
METHOD = """int work(int n, int other) {
    int total = 0;
    EACH(i, n)
        visit(i);
    NEXT(j, n)
        visit(j);
    return total + other;
}"""
RENAMED = """int solve(int limit, int spare) {
    int result = 0;
    EACH(p, limit)
        visit(p);
    NEXT(q, limit)
        visit(q);
    return result + spare;
}"""


@pytest.mark.parametrize("format", ["json", "bundle"])
def test_batch_uses_one_numbering_map_and_preserves_each_binding(tmp_path, format):
    inputs = tmp_path / "inputs"
    inputs.mkdir()
    variants = {
        "original.cpp": (DEFINITIONS, METHOD),
        "renamed.cpp": (DEFINITIONS, RENAMED),
        "changed-binding.cpp": (DEFINITIONS.replace("= 1;", "= 2;"), RENAMED),
        "changed-reuse.cpp": (DEFINITIONS, RENAMED.replace("NEXT(q, limit)", "NEXT(q, spare)")),
    }
    for name, (definitions, method) in variants.items():
        (inputs / name).write_bytes((definitions + "void visit(int);\n" + method + "\n").encode())
    output = tmp_path / "out"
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
                "--extraction-workers",
                "2" if format == "bundle" else "1",
                "--output",
                str(output),
            ]
        )
        == 0
    )
    if format == "bundle":
        bundle = BundleReader(output)
        data = {key: list(bundle.records(key)) for key in ("units", "pairs", "diagnostics")}
    else:
        data = json.loads((output / "results.json").read_text())
    assert data["diagnostics"] == []
    units = {item["path"]: item for item in data["units"]}
    assert units.keys() == variants.keys()
    (pair,) = data["pairs"]
    assert {pair["left"], pair["right"]} == {
        units["original.cpp"]["id"],
        units["renamed.cpp"]["id"],
    }
    for path, unit in units.items():
        raw = (inputs / path).read_bytes()
        assert raw[unit["start_byte"] : unit["end_byte"]] == variants[path][1].encode()
        proof = unit["cpp_macro_recovery"]
        assert proof["policy"] == "consistent-batch-local-for-v1"
        assert len(proof["invocations"]) == 2
        for invocation, name in zip(proof["invocations"], (b"EACH", b"NEXT"), strict=True):
            start, end = invocation["invocation_span"]
            assert raw[start:end].startswith(name + b"(")
            start, end = invocation["definition_span"]
            assert raw[start:end].startswith(b"#define " + name + b"(")
            assert sha256(raw[start:end]).hexdigest() == invocation["definition_sha256"]


def test_batch_declines_every_recovery_if_an_argument_cannot_be_proved():
    source = (
        DEFINITIONS
        + "void visit(int);\nint unaffected(int v) { return v; }\n"
        + METHOD.replace("NEXT(j, n)", "NEXT(j, n * 2)")
        + "\n"
    )
    baseline = TreeSitterExtractor("cpp").analyze(source)
    original = TreeSitterExtractor("cpp", cpp_local_for_macros=True).analyze(source)
    renamed = TreeSitterExtractor(
        "cpp", cpp_local_for_macros=True, cpp_consistent_local_for=True
    ).analyze(source)
    assert len(baseline.diagnostics) >= 2
    assert not original.diagnostics and len(original.macro_recoveries) == 1
    assert renamed == baseline


def test_renaming_requires_binding_evidence_for_every_batch_diagnostic():
    from semclore.cpp_local_macros import prepare_local_for_batch
    from semclore.extraction import _syntax_diagnostics

    data = (DEFINITIONS + METHOD + "\nint unaffected(int a) { return a; }\n").encode()
    extractor = TreeSitterExtractor("cpp")
    root = extractor.parse(data).root_node
    diagnostics = _syntax_diagnostics(root, data, "cpp")
    assert len(prepare_local_for_batch(data, root, diagnostics, require_all_diagnostics=True)) == 2
    # Simulate a later diagnostic outside either call to exercise the stricter
    # evidence gate independently of whether an expanded parser view clears it.
    start = data.rindex(b"return")
    diagnostics += (
        {
            "start_byte": start,
            "end_byte": start + 6,
            "reason": "syntax error",
            "node_type": "ERROR",
        },
    )
    assert len(prepare_local_for_batch(data, root, diagnostics)) == 2
    assert not prepare_local_for_batch(data, root, diagnostics, require_all_diagnostics=True)


def test_separate_methods_keep_local_binding_markers_and_source_batch_policy():
    # The calls have identical spelling but distinct byte addresses. A shared
    # batch must produce the same comparison as each standalone recovery.
    proto = "void visit(int);\n"
    first = "void first(int n) {\n    EACH(i, n)\n        visit(i);\n}\n"
    second = first.replace("first", "second")
    original = TreeSitterExtractor("cpp", cpp_local_for_macros=True)
    consistent = TreeSitterExtractor(
        "cpp", cpp_local_for_macros=True, cpp_consistent_local_for=True
    )
    raw_result = original.analyze(DEFINITIONS + proto + first + second)
    batch = consistent.analyze(DEFINITIONS + proto + first + second)
    standalone = consistent.analyze(DEFINITIONS + proto + first)
    assert original.metadata["cpp_local_for_macros"] == {
        "version": "8",
        "policy": "local-for-v8",
    }
    assert consistent.metadata["cpp_local_for_macros"] == {
        "version": "6",
        "policy": "consistent-local-for-v6",
    }
    assert raw_result.methods == batch.methods
    assert not raw_result.diagnostics and not batch.diagnostics
    assert len(batch.macro_recoveries) == 2
    for raw, recovered in zip(raw_result.macro_recoveries, batch.macro_recoveries, strict=True):
        assert raw.metadata["policy"] == "batch-local-for-v1"
        assert recovered.metadata["policy"] == "consistent-batch-local-for-v1"
        assert len(raw.metadata["invocations"]) == len(recovered.metadata["invocations"]) == 1
        assert raw.metadata["invocations"] == recovered.metadata["invocations"]
        assert "EACH ( i , n )" in raw.comparison
        assert recovered.comparison == standalone.macro_recovery.comparison
    assert (
        batch.macro_recoveries[0].metadata["invocations"]
        != batch.macro_recoveries[1].metadata["invocations"]
    )


def test_batch_uses_offset_identifier_in_the_same_method_map():
    prelude = DEFINITIONS + "void visit(int);\n"
    parser = TreeSitterExtractor("cpp", cpp_local_for_macros=True, cpp_consistent_local_for=True)
    declarations = [
        METHOD.replace("NEXT(j, n)", "NEXT(j, n - 1)"),
        RENAMED.replace("NEXT(q, limit)", "NEXT(q, limit - 1)"),
        RENAMED.replace("NEXT(q, limit)", "NEXT(q, spare - 1)"),
    ]
    left, right, different = [parser.analyze(prelude + method) for method in declarations]
    assert not left.diagnostics and not right.diagnostics and not different.diagnostics
    assert left.macro_recovery.metadata["policy"] == "consistent-batch-local-for-v1"
    assert left.macro_recovery.comparison == right.macro_recovery.comparison
    assert left.macro_recovery.comparison != different.macro_recovery.comparison


def test_batch_rolls_back_if_an_offset_reassociates_after_an_atomic_call():
    definitions = DEFINITIONS.replace("i < (end); ++i)\n", "i < end * 2; ++i)\n")
    source = definitions + "void visit(int);\n" + METHOD.replace("NEXT(j, n)", "NEXT(j, n + 1)")
    native = TreeSitterExtractor("cpp").analyze(source)
    original = TreeSitterExtractor("cpp", cpp_local_for_macros=True).analyze(source)
    consistent = TreeSitterExtractor(
        "cpp", cpp_local_for_macros=True, cpp_consistent_local_for=True
    ).analyze(source)
    assert len(native.diagnostics) >= 2 and not original.diagnostics
    assert consistent == native
