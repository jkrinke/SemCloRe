"""Consistent renaming uses proven invocation roles and keeps the macro binding."""

import json
from hashlib import sha256

import pytest

from semclore.cli import main

COMMAND = (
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
)

DEFINITION = "#define LOOP(i, n) for (int i=0; i<((n)+(n)); ++i)\n"
METHOD = "int fn(int n) {\n  int total = 0;\n  LOOP(i, n)\n    consume(i);\n  return total;\n}"
RENAMED = (
    "int run(int limit) {\n  int cost = 0;\n  LOOP(j, limit)\n    consume(j);\n  return cost;\n}"
)


def test_consistent_renaming_keeps_macro_binding_and_original_spans(tmp_path):
    inputs = tmp_path / "inputs"
    inputs.mkdir()
    sources = {
        "a.cpp": (DEFINITION, METHOD),
        "b.cpp": (DEFINITION, RENAMED),
        "c.cpp": (DEFINITION.replace("i<", "i<="), RENAMED),
    }
    for name, (definition, method) in sources.items():
        (inputs / name).write_bytes((definition + "void consume(int);\n" + method + "\n").encode())
    out = tmp_path / "out"
    assert main(["detect", str(inputs), *COMMAND, "--format", "json", "--output", str(out)]) == 0
    report = json.loads((out / "results.json").read_text())
    units = {row["path"]: row for row in report["units"]}
    assert set(units) == sources.keys()
    (pair,) = report["pairs"]
    assert {pair["left"], pair["right"]} == {units["a.cpp"]["id"], units["b.cpp"]["id"]}
    assert pair["primary_score"] == 1
    assert report["diagnostics"] == []
    for name, (definition, method) in sources.items():
        unit = units[name]
        raw = (inputs / name).read_bytes()
        assert raw[unit["start_byte"] : unit["end_byte"]] == method.encode()
        proof = unit["cpp_macro_recovery"]
        start, end = proof["invocation_span"]
        assert raw[start:end] in (b"LOOP(i, n)", b"LOOP(j, limit)")
        assert proof["definition_sha256"] == sha256(definition.encode()).hexdigest()


def test_consistent_macro_renaming_preserves_argument_reuse(tmp_path):
    from semclore.bundle import BundleReader

    inputs = tmp_path / "inputs"
    inputs.mkdir()
    definition = "#define LOOP(i, start, n) for (int i=start; i<((n)+(n)); ++i)\n"
    method = METHOD.replace("LOOP(i, n)", "LOOP(i, 0, n)")
    variants = {
        "a.cpp": method,
        "b.cpp": method.replace("fn", "run")
        .replace("int n", "int limit")
        .replace(", n)", ", limit)"),
        "c.cpp": method.replace("consume(i)", "consume(n)"),
    }
    for name, variant in variants.items():
        (inputs / name).write_bytes((definition + "void consume(int);\n" + variant + "\n").encode())
    out = tmp_path / "out"
    assert (
        main(
            [
                "detect",
                str(inputs),
                *COMMAND,
                "--format",
                "bundle",
                "--output",
                str(out),
                "--extraction-workers",
                "2",
            ]
        )
        == 0
    )
    report = BundleReader(out)
    units = {row["path"]: row for row in report.records("units")}
    assert set(units) == variants.keys()
    (pair,) = report.records("pairs")
    assert {pair["left"], pair["right"]} == {units["a.cpp"]["id"], units["b.cpp"]["id"]}
    assert list(report.records("diagnostics")) == []
    assert report.summary["run"]["config"]["representation"]["version"] == 18
    assert all(
        unit["cpp_macro_recovery"]["policy"] == "consistent-direct-local-for-v1"
        for unit in units.values()
    )


@pytest.mark.parametrize(
    ("definition", "method"),
    [
        (DEFINITION, METHOD.replace("LOOP(i, n)", "LOOP(i, n*2)")),
        (
            "#define LOOP() for (int i=0; i<4; ++i)\n",
            METHOD.replace("LOOP(i, n)", "LOOP()"),
        ),
        (DEFINITION.replace("i=0", "i=base"), METHOD),
        (
            "#define FOR(i, n) for (int i=0; i<((n)+(n)); ++i)\n#define LOOP(i, n) FOR(i, n)\n",
            METHOD,
        ),
        (
            "#define LOOP(T, i, n) for (T i=0; i<((n)+(n)); ++i)\n",
            METHOD.replace("LOOP(i, n)", "LOOP(Index, i, n)"),
        ),
    ],
)
def test_unproved_arguments_retain_native_diagnostics(definition, method):
    from semclore.extraction import TreeSitterExtractor

    source = definition + "void consume(int);\n" + method + "\n"
    native = TreeSitterExtractor("cpp").analyze(source)
    original_spelling = TreeSitterExtractor("cpp", cpp_local_for_macros=True).analyze(source)
    consistent = TreeSitterExtractor(
        "cpp", cpp_local_for_macros=True, cpp_consistent_local_for=True
    ).analyze(source)
    assert native.diagnostics and original_spelling.methods and not original_spelling.diagnostics
    assert consistent == native


@pytest.mark.parametrize("operator", ["+", "-"])
def test_consistent_renaming_accepts_proved_offset_argument(operator):
    from semclore.extraction import TreeSitterExtractor

    parser = TreeSitterExtractor("cpp", cpp_local_for_macros=True, cpp_consistent_local_for=True)
    prelude = DEFINITION + "void consume(int);\n"
    left = parser.analyze(prelude + METHOD.replace("LOOP(i, n)", f"LOOP(i, n {operator} 1)"))
    compact = f"LOOP(j, limit{operator}1)"
    compact_source = prelude + RENAMED.replace("LOOP(j, limit)", compact)
    right = parser.analyze(compact_source)
    different = parser.analyze(
        prelude + RENAMED.replace("LOOP(j, limit)", f"LOOP(j, limit {operator} 2)")
    )
    assert not left.diagnostics and not right.diagnostics and not different.diagnostics
    assert left.macro_recovery.comparison == right.macro_recovery.comparison
    assert left.macro_recovery.comparison != different.macro_recovery.comparison
    start, end = right.macro_recovery.metadata["invocation_span"]
    assert compact_source.encode()[start:end] == compact.encode()


def test_consistent_renaming_declines_reassociated_offset_argument():
    from semclore.extraction import TreeSitterExtractor

    definition = "#define LOOP(i, n) for (int i=(n); i<n*2; ++i)\n"
    source = definition + "void consume(int);\n" + METHOD.replace("LOOP(i, n)", "LOOP(i, n + 1)")
    native = TreeSitterExtractor("cpp").analyze(source)
    original = TreeSitterExtractor("cpp", cpp_local_for_macros=True).analyze(source)
    renamed = TreeSitterExtractor(
        "cpp", cpp_local_for_macros=True, cpp_consistent_local_for=True
    ).analyze(source)
    assert native.diagnostics and not original.diagnostics
    assert renamed == native
