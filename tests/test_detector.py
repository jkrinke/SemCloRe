"""Functional tests of file units, normalization, primary gating, and plugin lifecycle."""

import contextlib
import io
import json
import os
import sys
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from semclore.cli import main, parser
from semclore.config import load_config
from semclore.engine import detect, resolved_config, write_report
from semclore.measures import TextMeasure, accepts, load_measure, score
from semclore.models import ConfigError, MeasureMetadata, RunError
from semclore.normalization import PROFILES, Normalization, normalize


class DetectorTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="semclore-detect-test-")
        self.root = Path(self.temporary.name)
        self.addCleanup(self.temporary.cleanup)

    def files(self, content):
        for name, source in content.items():
            path = self.root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(source.encode() if isinstance(source, str) else source)

    def config(self, *options):
        args = parser().parse_args(
            [
                "detect",
                str(self.root),
                "--file",
                "--threshold",
                "1",
                "--primary",
                "exact",
                "--output",
                "-",
                *options,
            ]
        )
        return load_config(args)

    def test_whole_files_keep_source_and_full_utf8_spans(self):
        source = "# 😀\r\ndef a(): return 1\r\ndef b(): return 2\r\n"
        self.files({"a.py": source, "b.py": source})
        result = detect(self.config())
        self.assertEqual(2, len(result["units"]))
        self.assertEqual(1, len(result["pairs"]))
        for unit in result["units"]:
            self.assertEqual("file", unit["unit"])
            self.assertEqual(source, unit["source"])
            self.assertEqual(len(source.encode()), unit["end_byte"])
            self.assertEqual(3, unit["end_line"])

    def test_whole_file_line_spans_count_original_lf_terminators(self):
        self.files({"a.py": b"value=1\r\r\nother=2\r\r\n"})
        result = detect(self.config("--profile", "raw"))
        self.assertEqual(1, len(result["units"]))
        unit = result["units"][0]
        self.assertEqual((1, 2), (unit["start_line"], unit["end_line"]))

    def test_primary_distance_alone_gates_and_all_secondaries_are_reported(self):
        self.files({"a.py": "ab", "b.py": "ac", "c.py": "zz"})
        result = detect(
            self.config(
                "--primary",
                "edit-distance",
                "--threshold",
                "1",
                "--secondary",
                "exact",
                "--secondary",
                "token-jaccard",
            )
        )
        self.assertEqual(3, result["statistics"]["primary_comparisons"])
        self.assertEqual(1, len(result["pairs"]))
        pair = result["pairs"][0]
        self.assertEqual(1, pair["primary_score"])  # Inclusive boundary.
        self.assertEqual({"exact": 0, "token-jaccard": 0}, pair["secondary_scores"])
        self.assertEqual(
            {"exact": 1, "token-jaccard": 1}, result["statistics"]["secondary_comparisons"]
        )

    def test_secondary_preparation_is_lazy_and_respects_corpus_dependence(self):
        self.files({"a.py": "ab", "b.py": "ac", "c.py": "zz"})
        for dependent in (False, True):
            secondary = RecordingMeasure("record", dependent)
            with patch(
                "semclore.engine.load_measure",
                side_effect=lambda name, options, secondary=secondary: (
                    secondary if name == "record" else load_measure(name, options)
                ),
            ):
                result = detect(
                    self.config(
                        "--primary", "edit-distance", "--threshold", "1", "--secondary", "record"
                    )
                )
            self.assertEqual(3 if dependent else 2, secondary.prepared_units)
            self.assertEqual(1, secondary.scored)
            self.assertEqual(1, secondary.closed)
            self.assertEqual(0.25, result["pairs"][0]["secondary_scores"]["record"])
        secondary = RecordingMeasure("record", False)
        with patch(
            "semclore.engine.load_measure",
            side_effect=lambda name, options: (
                secondary if name == "record" else load_measure(name, options)
            ),
        ):
            result = detect(self.config("--secondary", "record"))
        self.assertFalse(result["pairs"])
        self.assertIsNone(secondary.prepared_units)
        self.assertEqual(0, secondary.scored)

    def test_secondary_failure_is_an_error_instead_of_a_missing_or_negative_score(self):
        self.files({"a.py": "ab", "b.py": "ab"})
        secondary = RecordingMeasure("record", False, value=float("nan"))
        with patch(
            "semclore.engine.load_measure",
            side_effect=lambda name, options: (
                secondary if name == "record" else load_measure(name, options)
            ),
        ):
            with self.assertRaises(RunError):
                detect(self.config("--secondary", "record"))
        self.assertEqual(1, secondary.closed)

    def test_plugins_receive_runtime_options_but_reports_redact_them(self):
        self.files({"a.py": "ab", "b.py": "ab"})
        secondary = RecordingMeasure("record", False)
        config = replace(
            self.config("--secondary", "record"), measure_options={"record": {"api_key": "private"}}
        )
        with patch(
            "semclore.engine.load_measure",
            side_effect=lambda name, options: (
                secondary if name == "record" else load_measure(name, options)
            ),
        ):
            result = detect(config)
        self.assertEqual("private", secondary.config["measure_options"]["record"]["api_key"])
        self.assertEqual(
            "<redacted>", result["run"]["config"]["measure_options"]["record"]["api_key"]
        )

    def test_between_mode_excludes_physical_self_comparisons(self):
        self.files({"left/a.py": "same", "right/b.py": "same"})
        os.link(self.root / "left/a.py", self.root / "right/alias.py")
        config = replace(
            self.config(), roots=(self.root / "left", self.root / "right"), mode="between"
        )
        result = detect(config)
        self.assertEqual(1, result["statistics"]["physical_self_exclusions"])
        self.assertEqual(1, len(result["pairs"]))

    def test_language_policy_and_explicit_text_include(self):
        self.files(
            {
                "a.py": "same",
                "b.java": "same",
                "c.txt": "same",
                ".hidden.py": "same",
                "node_modules/vendor.py": "same",
            }
        )
        result = detect(self.config())
        self.assertEqual(2, len(result["units"]))
        self.assertFalse(result["pairs"])
        result = detect(self.config("--include", "**/*", "--cross-language"))
        self.assertEqual(3, len(result["pairs"]))

    def test_malformed_python_is_valid_raw_text_but_lexical_failure_is_partial(self):
        self.files({"bad.py": 'x = """broken', "a.py": "same", "b.py": "same"})
        self.assertEqual("complete", detect(self.config())["run"]["status"])
        result = detect(self.config("--strip-comments"))
        self.assertEqual("partial", result["run"]["status"])
        self.assertEqual(2, len(result["units"]))
        self.assertEqual(1, len(result["pairs"]))

    def test_unsupported_normalization_rejected_before_transforming_files(self):
        self.files({"a.txt": "plain text"})
        with patch("semclore.engine.normalize") as transform:
            with self.assertRaises(ConfigError):
                detect(self.config("--strip-comments", "--include", "**/*.txt"))
        transform.assert_not_called()

    def test_source_omission_and_credential_redaction(self):
        self.files({"a.py": "ab", "b.py": "ab"})
        result = detect(self.config("--no-include-source"))
        self.assertTrue(
            all("source" not in unit and "comparison_text" not in unit for unit in result["units"])
        )
        config = replace(
            self.config(),
            measure_options={
                "exact": {
                    "api_key": "secret",
                    "url": "https://user:password@example.org/api?token=secret",
                }
            },
        )
        encoded = json.dumps(resolved_config(config))
        self.assertNotIn("password", encoded)
        self.assertNotIn("secret", encoded)
        self.assertIn("https://example.org/api", encoded)

    def test_components_do_not_invent_transitive_pairs(self):
        self.files({"a.py": "a", "b.py": "ab", "c.py": "abc"})
        result = detect(self.config("--primary", "edit-distance", "--threshold", "1"))
        self.assertEqual(2, len(result["pairs"]))
        self.assertEqual(3, len(result["groups"][0]["members"]))

    def test_atomic_report_and_existing_output_are_protected(self):
        self.files({"a.py": "a"})
        result = detect(self.config())
        output = self.root / "report"
        report = write_report(result, output)
        self.assertEqual(result["pairs"], json.loads(report.read_text())["pairs"])
        with self.assertRaises(FileExistsError):
            write_report(result, output)
        write_report(result, output, overwrite=True)
        self.assertEqual(["results.json"], [p.name for p in output.iterdir()])

    def test_invalid_selection_and_thresholds_fail(self):
        for options in [
            ("--threshold", "nan"),
            ("--threshold", "2"),
            ("--secondary", "exact"),
            ("--secondary", "missing"),
            ("--secondary", "line-lcs", "--secondary", "line-lcs"),
        ]:
            with self.subTest(options=options), self.assertRaises(ConfigError):
                detect(self.config(*options))
        self.assertEqual([], detect(replace(self.config(), unit="method"))["units"])

    def test_toml_paths_and_explicit_cli_overrides(self):
        self.files({"src/a.py": "x", "src/b.py": "x"})
        config_path = self.root / "scan.toml"
        config_path.write_text(
            'schema_version = 1\n[input]\nroots=["src"]\n'
            '[comparison]\nunit="file"\nprimary="exact"\nthreshold=1\n'
            'secondary=["line-lcs"]\n[report]\ndirectory="report"\n'
        )
        args = parser().parse_args(
            [
                "detect",
                "--config",
                str(config_path),
                "--output",
                "-",
                "--primary",
                "edit-distance",
                "--threshold",
                "0",
            ]
        )
        config = load_config(args)
        self.assertEqual(((self.root / "src").resolve(),), config.roots)
        self.assertIsNone(config.output)
        self.assertEqual("edit-distance", config.primary)
        self.assertEqual(1, len(detect(config)["pairs"]))
        config_path.write_text('[input]\nroots=["src"]\n[comparison]\nthreshold=1\nunknwon=1\n')
        with self.assertRaises(ConfigError):
            load_config(args)

    def test_cli_json_and_exit_codes(self):
        self.files({"a.py": "same", "b.py": "same"})
        stdout, stderr = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
            code = main(
                [
                    "detect",
                    str(self.root),
                    "--file",
                    "--primary",
                    "exact",
                    "--threshold",
                    "1",
                    "--secondary",
                    "line-lcs",
                    "--output",
                    "-",
                    "--fail-on-clones",
                ]
            )
        self.assertEqual(4, code)
        result = json.loads(stdout.getvalue())
        self.assertEqual({"line-lcs": 1}, result["pairs"][0]["secondary_scores"])
        self.assertIn("accepted pairs", stderr.getvalue())


class RecordingMeasure:
    def __init__(self, name, dependent, value=0.25):
        self.metadata = MeasureMetadata(name, "similarity", 0, 1, corpus_dependent=dependent)
        self.prepared_units = None
        self.scored = self.closed = 0
        self.value = value

    def prepare(self, corpus, context):
        self.prepared_units = len(corpus)
        self.config = context.config
        return self

    def score(self, left, right):
        self.scored += 1
        return self.value

    def close(self):
        self.closed += 1


class NormalizationTests(unittest.TestCase):
    def test_soft_keyword_spellings_are_conservatively_preserved(self):
        source = "match value:\n    case 1:\n        pass\n"
        result = normalize(source, "python", Normalization(identifiers="blind"))
        self.assertEqual("match ID:\n    case 1:\n        pass\n", result)

    def test_comments_preserve_strings_docstrings_and_line_endings(self):
        source = '"""# docstring 😀"""\r\nx = "# café" # comment\r\n'
        result = normalize(source, "python", Normalization(strip_comments=True))
        self.assertEqual('"""# docstring 😀"""\r\nx = "# café" \r\n', result)

    def test_layout_and_lexical_options_are_independent(self):
        source = "    x = 1  \r\n\r\n    # comment\r\n"
        self.assertEqual("x = 1\n# comment", normalize(source, "python", PROFILES["layout"]))
        self.assertEqual("x = 1", normalize(source, "python", PROFILES["comments"]))
        self.assertEqual(source, normalize(source, "java", PROFILES["raw"]))

    def test_identifier_consistency_and_typed_literal_replacements(self):
        a = "def add(x):\n    return x + 1 # note\n"
        b = "def sum(y):\n    return y + 2\n"
        self.assertEqual(
            normalize(a, "python", PROFILES["consistent"]),
            normalize(b, "python", PROFILES["consistent"]),
        )
        self.assertNotEqual(
            normalize("x+x", "python", PROFILES["consistent"]),
            normalize("x+y", "python", PROFILES["consistent"]),
        )
        self.assertEqual(
            "ID=STR; ID=NUM; ID=BOOL; ID=NONE",
            normalize('s="x"; n=42; b=True; z=None', "python", PROFILES["blind"]),
        )

    def test_interpolated_strings_are_preserved_or_replaced_as_whole_literals(self):
        source = 'x = f"# value {value}" # outside\n'
        self.assertEqual(
            'x = f"# value {value}" \n',
            normalize(source, "python", Normalization(strip_comments=True)),
        )
        self.assertEqual(
            "x = STR # outside\n", normalize(source, "python", Normalization(literals=True))
        )


class MeasureTests(unittest.TestCase):
    def test_installed_entry_point_discovery_does_not_load_unrelated_plugins(self):
        with tempfile.TemporaryDirectory(prefix="semclore-plugin-test-") as temporary:
            root = Path(temporary)
            (root / "trial_plugin.py").write_text(
                "from semclore.models import MeasureMetadata\n"
                "class LengthDistance:\n"
                '    metadata = MeasureMetadata("length-distance", "distance", 0, None)\n'
                "    def validate_config(self, options):\n"
                '        if options: raise ValueError("No options accepted")\n'
                "    def prepare(self, corpus, context): return self\n"
                "    def score(self, left, right): return abs(len(left)-len(right))\n"
                "    def close(self): pass\n"
            )
            info = root / "trial_plugin-1.0.dist-info"
            info.mkdir()
            (info / "METADATA").write_text(
                "Metadata-Version: 2.1\nName: trial-plugin\nVersion: 1.0\n"
            )
            (info / "entry_points.txt").write_text(
                "[semclore.measures]\nlength-distance = trial_plugin:LengthDistance\n"
                "unrelated-broken = nonexistent_module:Missing\n"
            )
            try:
                with patch.object(sys, "path", [str(root), *sys.path]):
                    measure = load_measure("length-distance", {})
                    self.assertEqual(3, measure.score("😀", "abcd"))
                    self.assertEqual("distance", measure.metadata.kind)
            finally:
                sys.modules.pop("trial_plugin", None)

    def test_analytic_scores_and_direction(self):
        cases = [
            ("levenshtein", "kitten", "sitting", 4 / 7),
            ("edit-distance", "a😀", "a", 1),
            ("line-lcs", "a\nb", "a\nc", 0.5),
            ("token-jaccard", "a b", "b c", 1 / 3),
            ("char-ngram-dice", "abcd", "abce", 0.5),
            ("exact", "a", "a", 1),
        ]
        for name, left, right, expected in cases:
            measure = load_measure(name, {})
            self.assertAlmostEqual(expected, measure.score(left, right))
            self.assertAlmostEqual(expected, measure.score(right, left))
            self.assertTrue(accepts(measure.metadata, expected, expected))
        for name in ("levenshtein", "line-lcs", "token-jaccard", "char-ngram-dice"):
            self.assertEqual(1, TextMeasure(name).score("", ""))

    def test_invalid_scores_and_options(self):
        for value in (float("nan"), float("inf"), -1, 2, True):
            measure = RecordingMeasure("bad", False, value)
            with self.assertRaises(RunError):
                score(measure, measure.metadata, "a", "b")
        with self.assertRaises(ConfigError):
            load_measure("char-ngram-dice", {"n": 0})
        with self.assertRaises(ConfigError):
            load_measure("exact", {"typo": True})
