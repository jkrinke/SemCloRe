"""Opt-in loop recovery compares the original C++ macro invocation."""

import json
from hashlib import sha256

import pytest

from semclore.cli import main
from semclore.extraction import TreeSitterExtractor
from semclore.normalization import Normalization

SOURCE = """#define LOOP(i, end) for(int i=0;i<((end)+(end));++i)
void consume(int);
int f(int n){
  int total = 0;
  LOOP(i, n)
    consume(i);
  return total;
}
"""


def test_local_for_macro_recovers_original_comparison(tmp_path):
    # The report must preserve the exact fixture spelling, including line endings.
    (tmp_path / "a.cpp").write_bytes(SOURCE.encode("utf-8"))
    report_dir = tmp_path / "out"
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
                "json",
                "--include-source",
                "--output",
                str(report_dir),
            ]
        )
        == 0
    )
    report = json.loads((report_dir / "results.json").read_text())
    (unit,) = report["units"]
    assert report["diagnostics"] == []
    assert report["run"]["config"]["representation"]["cpp_local_for_macros"] is True
    assert unit["cpp_macro_recovery"]["conditional_selection"] is None
    assert unit["source"] == SOURCE[SOURCE.index("int f") :].rstrip("\n")
    assert "LOOP ( i , n )\nconsume ( i ) ;" in unit["comparison_text"]
    assert "for (" not in unit["comparison_text"]


def test_local_macro_only_uses_diagnosed_unconditional_calls():
    baseline = TreeSitterExtractor("cpp")
    enabled = TreeSitterExtractor("cpp", cpp_local_for_macros=True)
    assert baseline.analyze(SOURCE).diagnostics
    assert not enabled.analyze(SOURCE).diagnostics
    variants = [
        SOURCE.replace("int f", "#ifdef FLAG\nint f") + "#endif\n",
        SOURCE.replace("void consume", "#undef LOOP\nvoid consume"),
        SOURCE.replace("void consume", "#define LOOP(i, end) for(;;)\nvoid consume"),
        SOURCE.replace("LOOP(i, n)\n", "LOOP(i, \\\n n)\n"),
        SOURCE + "int broken = ;\n",
    ]
    for raw in variants:
        outcome = enabled.analyze(raw)
        assert outcome.diagnostics and outcome == baseline.analyze(raw)


def test_local_macro_spelling_defines_comparison_and_definition_is_provenance():
    parser = TreeSitterExtractor("cpp", cpp_local_for_macros=True)
    native = parser.analyze(SOURCE).macro_recovery
    renamed = parser.analyze(SOURCE.replace("LOOP", "ITERATE")).macro_recovery
    variant = parser.analyze(SOURCE.replace("i<", "i<=")).macro_recovery
    assert native.comparison != renamed.comparison
    assert native.comparison == variant.comparison
    assert native.metadata["definition_sha256"] != variant.metadata["definition_sha256"]
    start, end = native.metadata["invocation_span"]
    assert SOURCE.encode()[start:end] == b"LOOP(i, n)"
    start, end = native.metadata["definition_span"]
    assert sha256(SOURCE.encode()[start:end]).hexdigest() == native.metadata["definition_sha256"]


def test_local_macro_representation_is_explicit():
    stock = Normalization(strip_comments=True)
    enabled = Normalization(strip_comments=True, cpp_local_for_macros=True)
    assert enabled.fingerprint != stock.fingerprint
    assert enabled.version == 11


def test_local_macro_preserves_conditional_branch_text():
    source = SOURCE.replace(
        "  int total = 0;",
        "#ifdef FLAG // discard this\n int total = 1;\n#else\n int total = 0;\n#endif",
    ).replace("\n", "\r\r\n")
    analysis = TreeSitterExtractor("cpp", cpp_local_for_macros=True).analyze(source)
    assert not analysis.diagnostics
    result = analysis.macro_recovery.comparison
    assert "#ifdef FLAG" in result and "#else" in result and "#endif" in result
    assert "int total = 0 ;" in result and "int total = 1 ;" in result
    assert "discard this" not in result


def test_local_macro_keeps_nested_method_regions():
    source = SOURCE.replace(
        "  return total;",
        "  struct Local { int value() const { return 1; } };\n  return total;",
    )
    previous = TreeSitterExtractor("cpp").analyze(source)
    result = TreeSitterExtractor("cpp", cpp_local_for_macros=True).analyze(source)

    assert previous.diagnostics and not result.diagnostics
    assert any(method.name == "value" for method in previous.methods)
    assert all(method in result.methods for method in previous.methods)
    assert [method.name for method in result.methods if method not in previous.methods] == ["f"]


def test_comment_before_directive_does_not_hide_preprocessing_barrier():
    parser = TreeSitterExtractor("cpp", cpp_local_for_macros=True)
    examples = [
        SOURCE.replace("int f", "/* preceding comment */ #ifdef FLAG\nint f") + "#endif\n",
        SOURCE.replace("void consume", "/* preceding comment */ #undef LOOP\nvoid consume"),
        SOURCE.replace("void consume", "#undef /* before the name */ LOOP\nvoid consume"),
    ]
    for data in examples:
        assert parser.analyze(data).diagnostics


def test_original_shift_operator_and_elif_arms_survive():
    raw = SOURCE.replace(
        "  int total = 0;",
        "#if FIRST\n int total=1;\n#elif SECOND\n int total=2;\n#else\n int total=0;\n#endif",
    ).replace("LOOP(i, n)", "LOOP(i, n >> 1)")
    result = TreeSitterExtractor("cpp", cpp_local_for_macros=True).analyze(raw)
    assert not result.diagnostics
    text = result.macro_recovery.comparison
    assert "LOOP ( i , n >> 1 )" in text
    assert "#elif SECOND" in text and "int total = 2 ;" in text


def test_classification_is_refused_before_recovery(tmp_path, capsys):
    (tmp_path / "a.cpp").write_text(SOURCE, encoding="utf-8")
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
                "--cpp-local-for-macros",
                "--primary",
                "exact",
                "--threshold",
                "1",
                "--classify-clones",
            ]
        )
    assert error.value.code == 2
    assert "full-method exact syntax comparison" in capsys.readouterr().err


def test_continued_redefinition_is_recognised_by_binding_guard():
    from semclore.cpp_local_macros import directive_inventory

    raw = b"#define LOOP(i) for(int i=0;i<4;++i)\n#de\\\nfine LO\\\nOP(i) for(;;)\n"
    directives, groups = directive_inventory(raw, ())
    assert not groups
    assert directives == [(0, b"define", b"LOOP"), (raw.index(b"#de\\\n"), b"define", b"LOOP")]
