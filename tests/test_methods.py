"""Real-grammar extraction and detector policy regressions for every supported language."""

import hashlib
import importlib.util
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

from semclore.cli import parser
from semclore.config import load_config
from semclore.engine import detect
from semclore.extraction import GRAMMARS, TreeSitterExtractor
from semclore.models import ConfigError, RunError
from semclore.normalization import Normalization, normalize
from tests.method_fixtures import expected_methods, load_fixtures


class ExtractionTests(unittest.TestCase):
    """Use authored source expectations, not another parser, as the boundary oracle."""

    def test_cpp_repeated_cr_does_not_hide_main_in_macro(self):
        source = "#define N\r\r\nint main(){return 0;}\r\r\n"
        analysis = TreeSitterExtractor("cpp").analyze(source)
        self.assertFalse(analysis.diagnostics)
        self.assertEqual(["main"], [method.name for method in analysis.methods])

    def test_c_family_newline_views_preserve_original_spans_and_opaque_text(self):
        for language in ("c", "cpp"):
            for newline in ("\n", "\r\n", "\r\r\n"):
                with self.subTest(language=language, newline=newline):
                    source = newline.join(
                        [
                            "// café",
                            "#include <x>",
                            "#define N",
                            "int main(){",
                            "#define V 1",
                            'const char *s = "héllo";',
                            "return V;",
                            "}",
                            "",
                        ]
                    )
                    analysis = self.analyze(language, source)
                    method = analysis.methods[0]
                    data = source.encode()
                    self.assertEqual(data.index(b"int main"), method.start)
                    self.assertEqual(data.index(b"}") + 1, method.end)
                    self.assertEqual(4, method.start_line)
                    self.assertEqual(8, method.end_line)
                    self.assertEqual(b"{", data[method.body_start : method.body_start + 1])
                    self.assertEqual(b"}", data[method.body_end - 1 : method.body_end])
                    literals = [
                        data[s.start : s.end].decode() for s in analysis.lexical if s.kind == "STR"
                    ]
                    self.assertIn('"héllo"', literals)

    def test_cpp_raw_literal_retains_repeated_cr_bytes(self):
        source = '#define N\r\r\nconst char *f(){return R"tag(a\r\r\nb)tag";}\r\r\n'
        analysis = self.analyze("cpp", source)
        data = source.encode()
        literals = [data[s.start : s.end] for s in analysis.lexical if s.kind == "STR"]
        self.assertIn(b'R"tag(a\r\r\nb)tag"', literals)
        self.assertEqual(["f"], [m.name for m in analysis.methods])

    def test_cpp_repeated_cr_keeps_second_terminator_after_macro_continuation(self):
        source = "#define V 1\\\r\r\n+2\r\r\nint main(){return V;}"
        analysis = TreeSitterExtractor("cpp").analyze(source)
        self.assertTrue(analysis.diagnostics)
        for diagnostic in analysis.diagnostics:
            self.assertEqual(
                source.encode()[: diagnostic["start_byte"]].count(b"\n") + 1,
                diagnostic["start_line"],
            )
        self.assertEqual(["main"], [m.name for m in analysis.methods])

    def test_python_empty_function_body_is_diagnosed(self):
        source = "def broken():\nvalue = 1\n"
        analysis = TreeSitterExtractor("python").analyze(source)
        self.assertTrue(analysis.diagnostics)
        self.assertEqual("missing Python function body", analysis.diagnostics[0]["reason"])
        self.assertFalse(analysis.methods)

    def test_python_missing_body_preserves_utf8_ranges_and_unaffected_functions(self):
        for header in ("def broken():", "async def broken():", "@mark\ndef broken():"):
            with self.subTest(header=header):
                source = "# café\n" + header + "\n    # no statement\n\ndef intact():\n    pass\n"
                analysis = TreeSitterExtractor("python").analyze(source)
                self.assertEqual(1, len(analysis.diagnostics))
                diagnostic = analysis.diagnostics[0]
                self.assertEqual("error", diagnostic["severity"])
                self.assertEqual("enclosing-node", diagnostic["location_precision"])
                start = source.encode().index(header.splitlines()[-1].encode())
                self.assertEqual(start, diagnostic["start_byte"])
                self.assertEqual(start + len(header.splitlines()[-1]), diagnostic["end_byte"])
                self.assertEqual(3 if header.startswith("@") else 2, diagnostic["start_line"])
                self.assertEqual(["intact"], [method.name for method in analysis.methods])

    def test_python_valid_minimal_bodies_are_preserved(self):
        for statement in ("pass", "...", '"docstring"'):
            with self.subTest(statement=statement):
                result = self.analyze("python", "def valid():\n    " + statement + "\n")
                self.assertEqual(["valid"], [method.name for method in result.methods])

    def test_python_empty_nested_body_excludes_uncertain_enclosing_method(self):
        source = "def outer():\n    def broken():\n    return 1\n\ndef intact():\n    pass\n"
        analysis = TreeSitterExtractor("python").analyze(source)
        self.assertEqual(1, len(analysis.diagnostics))
        self.assertEqual("missing Python function body", analysis.diagnostics[0]["reason"])
        self.assertEqual(["intact"], [method.name for method in analysis.methods])

    def test_hidden_missing_token_has_diagnostic_and_preserves_unaffected_method(self):
        source = "namespace X { sealed fe {} }\nclass C { int good(){return 1;} }"
        extractor = TreeSitterExtractor("c_sharp")
        self.assertTrue(extractor.parser.parse(source.encode()).root_node.has_error)
        analysis = extractor.analyze(source)
        self.assertTrue(analysis.diagnostics)
        diagnostic = analysis.diagnostics[0]
        self.assertEqual("error", diagnostic["severity"])
        self.assertEqual("enclosing-node", diagnostic["location_precision"])
        self.assertEqual(source.index("fe") + 2, diagnostic["start_byte"])
        self.assertEqual(1, diagnostic["start_line"])
        self.assertLessEqual(diagnostic["end_byte"], source.index("int good"))
        self.assertEqual(["good"], [method.name for method in analysis.methods])

    def test_extraction_matches_authored_spans(self):
        for fixture in load_fixtures():
            if fixture["id"] == "cpp_recovery":
                continue
            with self.subTest(fixture=fixture["id"]):
                analysis = TreeSitterExtractor(fixture["language"]).analyze(fixture["source"])
                actual = [
                    {
                        "name": m.name,
                        "start": m.start,
                        "end": m.end,
                        "body_start": m.body_start,
                        "body_end": m.body_end,
                    }
                    for m in analysis.methods
                ]
                self.assertEqual(expected_methods(fixture), actual)

    def test_c_named_function_pointer_return_and_declarations(self):
        source = "int absent(int); int add(int x) { return x+1; }"
        methods = self.analyze("c", source).methods
        self.assertEqual(["add"], [m.name for m in methods])
        self.assertEqual(
            "int add(int x) { return x+1; }", source[methods[0].start : methods[0].end]
        )

    def analyze(self, language, source, variant=None):
        module = GRAMMARS[language][0]
        if importlib.util.find_spec(module) is None:
            self.skipTest(f"Missing optional grammar {module}")
        result = TreeSitterExtractor(language, variant).analyze(source)
        self.assertFalse(result.diagnostics, result.diagnostics)
        return result

    def test_javascript_functions_arrows_generators_and_anonymous_exclusion(self):
        source = (
            "export function add(x) { return x+1; } "
            "const arrow = (x) => x+1; const named = function internal() { return 1; }; "
            "function* values() { yield 1; } items.map(x => x+1); "
            "class C { constructor() {} get() { return 1; } }"
        )
        result = self.analyze("javascript", source)
        self.assertEqual(
            ["add", "arrow", "named", "values", "constructor", "get"],
            [m.name for m in result.methods],
        )
        self.assertEqual(1, sum(m.constructor for m in result.methods))
        self.assertTrue(
            source[result.methods[0].start : result.methods[0].end].startswith("export")
        )
        self.assertEqual(
            "const arrow = (x) => x+1;", source[result.methods[1].start : result.methods[1].end]
        )

    def test_typescript_overload_signatures_tsx_and_typed_arrows(self):
        source = (
            "function f(x: number): number; function f(x: number) { return x; } "
            "const arrow = (x: number): number => x+1;"
        )
        self.assertEqual(
            ["f", "arrow"], [m.name for m in self.analyze("typescript", source).methods]
        )
        tsx = "export const View = () => <div>hello</div>;"
        self.assertEqual(["View"], [m.name for m in self.analyze("typescript", tsx, "tsx").methods])

    def test_csharp_constructors_expression_bodies_operators_accessors_local_functions(self):
        source = (
            "class C { C() {} ~C() {} int F(int x) => x+1; "
            "int P { get { return 1; } set { } } "
            "int Outer() { int Inner() => 1; return Inner(); } "
            "public static C operator +(C a, C b) => a; }"
        )
        result = self.analyze("c_sharp", source)
        self.assertEqual(
            ["C", "~C", "F", "get", "set", "Outer", "Inner", "operator +"],
            [m.name for m in result.methods],
        )
        self.assertEqual(1, sum(m.nested for m in result.methods))
        self.assertEqual(1, sum(m.constructor for m in result.methods))

    def test_go_receivers_and_function_literals(self):
        source = (
            "package example\nfunc Add(x int) int { return x+1 }\n"
            "type Server struct{}\nfunc (s *Server) Read() int { return 1 }\n"
            "var anonymous = func() int { return 2 }\n"
        )
        result = self.analyze("go", source)
        self.assertEqual(["Add", "Read"], [m.name for m in result.methods])
        self.assertEqual("Server.Read", result.methods[1].qualified_name)

    def test_rust_attributes_impls_traits_and_bodyless_signatures(self):
        source = (
            "#[inline]\nfn add(x: i32) -> i32 { x+1 }\n"
            "struct A; impl A { fn read(&self) -> i32 { 1 } }\n"
            "trait T { fn absent(&self); fn value(&self) -> i32 { 2 } }\n"
        )
        result = self.analyze("rust", source)
        self.assertEqual(["add", "read", "value"], [m.name for m in result.methods])
        self.assertEqual(0, result.methods[0].start)
        self.assertEqual(["add", "A::read", "T::value"], [m.qualified_name for m in result.methods])

    def test_java_cpp_comment_and_literal_lexical_spans(self):
        for language, source in [
            ("java", 'class A { String f() { /* note */ return "// string"; } }'),
            ("cpp", 'const char* f() { /* note */ return R"tag(// string)tag"; }'),
        ]:
            with self.subTest(language=language):
                analysis = self.analyze(language, source)
                result = normalize(
                    source,
                    language,
                    Normalization(strip_comments=True),
                    lexical_spans=analysis.lexical,
                )
                self.assertNotIn("note", result)
                self.assertIn("// string", result)
                result = normalize(
                    source, language, Normalization(literals=True), lexical_spans=analysis.lexical
                )
                self.assertIn("STR", result)


class MethodEngineTests(unittest.TestCase):
    """Exercise full scans rather than only checking parser output in isolation."""

    def test_clean_sources_without_methods_are_successful_coverage_outcomes(self):
        self.write("script.py", "print(1)\n")
        self.write("header.h", "int declared(int);\n")
        self.write("Interface.java", "interface I { void declared(); }\n")
        result = detect(self.config())
        self.assertEqual("complete", result["run"]["status"])
        self.assertFalse(result["units"])
        self.assertEqual(3, result["statistics"]["source_outcomes"]["no_methods"])
        self.assertEqual(3, len(result["diagnostics"]))
        self.assertTrue(all(d["severity"] == "info" for d in result["diagnostics"]))

    def test_cpp_repeated_cr_rendering_classification_and_original_identity(self):
        source = "#define N\r\r\nint main(){\r\r\n#define V 1\r\r\nreturn V;\r\r\n}\r\r\n"
        for name in ("a.cpp", "b.cpp"):
            (self.root / name).write_bytes(source.encode())
        results = []
        for workers in (1, 2):
            config = self.config(
                "--render", "syntax", "--classify-clones", "--extraction-workers", str(workers)
            )
            result = detect(replace(config, parse_errors="strict"))
            self.assertEqual("complete", result["run"]["status"])
            self.assertFalse(result["diagnostics"])
            self.assertEqual(2, len(result["units"]))
            self.assertEqual(1, len(result["pairs"]))
            for unit in result["units"]:
                self.assertEqual(
                    hashlib.sha256(source.encode()).hexdigest(), unit["original_bytes_hash"]
                )
                original = source.encode()[unit["start_byte"] : unit["end_byte"]]
                self.assertEqual(hashlib.sha256(original).hexdigest(), unit["source_hash"])
                self.assertEqual(2, unit["start_line"])
                self.assertEqual(5, unit["end_line"])
            results.append((result["units"], result["pairs"]))
        self.assertEqual(results[0], results[1])

    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="semclore-methods-")
        self.root = Path(self.temporary.name)
        self.addCleanup(self.temporary.cleanup)

    def config(self, *options):
        return load_config(
            parser().parse_args(
                [
                    "detect",
                    str(self.root),
                    "--min-lines",
                    "1",
                    "--primary",
                    "exact",
                    "--threshold",
                    "1",
                    "--output",
                    "-",
                    *options,
                ]
            )
        )

    def write(self, name, source):
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(source.encode())

    def test_disjoint_methods_in_same_file_are_compared_with_secondary_scores(self):
        source = "# 😀\ndef first(x):\n    return x+1\n\ndef second(x):\n    return x+1\n"
        self.write("a.py", source)
        result = detect(self.config("--scope", "body", "--secondary", "edit-distance"))
        self.assertEqual(2, len(result["units"]))
        self.assertEqual(1, len(result["pairs"]))
        self.assertEqual({"edit-distance": 0}, result["pairs"][0]["secondary_scores"])
        for unit in result["units"]:
            raw = source.encode()[unit["start_byte"] : unit["end_byte"]].decode()
            self.assertEqual(raw, unit["source"])
            self.assertEqual("return x+1", unit["comparison_text"])
            self.assertEqual("method", unit["unit"])

    def test_overlap_nesting_and_line_bounds(self):
        self.write(
            "a.py",
            "def outer():\n    def inner():\n        return 1\n    return inner()\n"
            "def other():\n    return 2\n",
        )
        config = self.config("--threshold", "0")
        result = detect(config)
        self.assertEqual(1, result["statistics"]["overlap_exclusions"])
        self.assertEqual(2, result["statistics"]["primary_comparisons"])
        self.assertEqual(
            3,
            detect(replace(config, include_overlapping=True))["statistics"]["primary_comparisons"],
        )
        self.assertEqual(2, len(detect(replace(config, include_nested=False))["units"]))
        self.assertEqual(1, len(detect(replace(config, min_lines=3))["units"]))

    def test_constructor_filter_and_layout_ignore_class_depth(self):
        self.write(
            "a.py",
            "class A:\n    def __init__(self): pass\n    @mark\n"
            "    def read(self):\n        return 1\n",
        )
        self.write("b.py", "@mark\ndef read(self):\n    return 1\n")
        result = detect(self.config("--profile", "comments", "--no-include-constructors"))
        self.assertEqual(2, len(result["units"]))
        self.assertEqual(1, len(result["pairs"]))
        self.assertEqual(1, result["statistics"]["methods_filtered"]["constructor"])

    def test_parse_failure_is_partial_or_strict_without_fallback(self):
        self.write("a.py", "def broken(:\n    return 0\ndef intact():\n    return 1\n")
        config = self.config()
        result = detect(config)
        self.assertEqual("partial", result["run"]["status"])
        self.assertEqual(["intact"], [unit["name"] for unit in result["units"]])
        with self.assertRaises(RunError):
            detect(replace(config, parse_errors="strict"))

    def test_hidden_recovery_is_partial_and_strict_in_serial_and_workers(self):
        self.write("a.cs", "namespace X { sealed fe {} }\nclass C { int good(){return 1;} }")
        for workers in (1, 2):
            with self.subTest(workers=workers):
                config = self.config("--extraction-workers", str(workers))
                result = detect(config)
                self.assertEqual("partial", result["run"]["status"])
                self.assertEqual(1, result["statistics"]["files_with_parse_errors"])
                self.assertEqual(["good"], [unit["name"] for unit in result["units"]])
                self.assertEqual("recovered-file", result["units"][0]["parse_status"])
                with self.assertRaises(RunError):
                    detect(replace(config, parse_errors="strict"))

    def test_python_missing_body_is_partial_or_strict_with_extraction_workers(self):
        self.write("a.py", "def broken():\n\ndef intact():\n    pass\n")
        for workers in (1, 2):
            with self.subTest(workers=workers):
                config = self.config("--extraction-workers", str(workers))
                result = detect(config)
                self.assertEqual("partial", result["run"]["status"])
                self.assertEqual(1, result["statistics"]["files_with_parse_errors"])
                self.assertEqual(["intact"], [unit["name"] for unit in result["units"]])
                self.assertEqual("recovered-file", result["units"][0]["parse_status"])
                with self.assertRaises(RunError):
                    detect(replace(config, parse_errors="strict"))

    def test_file_size_limit_is_independent_of_method_line_limit(self):
        self.write("a.py", "def a(): return 1\n")
        self.assertEqual(1, len(detect(self.config())["units"]))
        self.assertFalse(detect(replace(self.config(), max_file_bytes=2))["units"])
        self.assertEqual(
            1,
            len(detect(replace(self.config(), unit="file", min_lines=100, max_lines=200))["units"]),
        )

    def test_tsx_uses_the_right_grammar_variant(self):
        if importlib.util.find_spec("tree_sitter_typescript") is None:
            self.skipTest("TypeScript grammar unavailable")
        self.write("view.tsx", "export const View = () => <div>hello</div>;")
        result = detect(self.config())
        self.assertEqual("View", result["units"][0]["name"])
        self.assertEqual("tsx", result["run"]["extractors"]["typescript:tsx"]["variant"])

    def test_scope_and_size_config_validation(self):
        for options in [
            ("--file", "--scope", "body"),
            ("--min-lines", "0"),
            ("--min-lines", "20", "--max-lines", "10"),
        ]:
            with self.subTest(options=options), self.assertRaises(ConfigError):
                self.config(*options)
