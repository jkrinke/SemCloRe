"""Analytical, independent-oracle and workflow checks for NiCad-style line distance."""

import builtins
import json
import math
from unittest.mock import patch

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from semclore.cli import main
from semclore.measures import accepts, available, line_lcs, load_measure, validate_threshold
from semclore.models import ConfigError, RunContext, Snippet


def reference_lcs(left, right):
    """Use a full matrix, independently of the production rolling-row/native kernels."""
    matrix = [[0] * (len(right) + 1) for _ in range(len(left) + 1)]
    for i, a in enumerate(left, 1):
        for j, b in enumerate(right, 1):
            matrix[i][j] = (
                matrix[i - 1][j - 1] + 1 if a == b else max(matrix[i - 1][j], matrix[i][j - 1])
            )
    return matrix[-1][-1]


@pytest.mark.parametrize(
    "left,right,expected",
    [
        ("", "", 0.0),
        ("", "a", 1.0),
        ("a", "", 1.0),
        ("a", "a", 0.0),
        ("a", "b", 1.0),
        ("a\nb", "a\nb\nc", 1 / 3),
        ("a\nb", "b\na", 0.5),
        ("a\na\na", "a", 2 / 3),
        ("a\nb", "a\nc", 0.5),
        ("a\r\nb\r\n", "a\nb", 0.0),
        ("\n", "", 1.0),
        (" a ", "a", 1.0),
        ("}", "", 1.0),
        ("INDENT", "DEDENT", 1.0),
    ],
)
def test_analytical_distances_and_exact_line_policy(left, right, expected):
    """Pin edge cases and ensure the kernel does not silently normalize input lines."""
    measure = load_measure("nicad-lcs", {"backend": "python"})
    assert measure.score(left, right) == expected
    assert measure.score(right, left) == expected


@given(
    st.text(alphabet="ab😀 \t\n", max_size=45),
    st.text(alphabet="ab😀 \t\n", max_size=45),
)
@settings(max_examples=100)
def test_backends_match_independent_lcs_and_both_fragment_decision_rule(left, right):
    """Compare both kernels to an independent oracle and the published decision rule."""
    a, b = left.splitlines(), right.splitlines()
    length = reference_lcs(a, b)
    expected = (max(len(a), len(b)) - length) / max(len(a), len(b)) if a or b else 0.0
    for backend in ("python", "rapidfuzz"):
        measure = load_measure("nicad-lcs", {"backend": backend})
        value = measure.score(left, right)
        assert value == expected == measure.score(right, left)
        assert measure.score(left, left) == 0.0
        assert 0 <= value <= 1
        if a and b:
            for threshold in (0.0, 0.1, 0.2, 0.3, 0.5, 1.0):
                definition = (len(a) - length) / len(a) <= threshold and (len(b) - length) / len(
                    b
                ) <= threshold
                assert accepts(measure.metadata, value, threshold) == definition
    # Preserve the old Dice score exactly, including unequal-length cases.
    assert line_lcs(left, right) == (2 * length / (len(a) + len(b)) if a or b else 1.0)


def test_distance_domain_boundary_and_difference_from_dice():
    """Keep native distance metadata and inclusive thresholds distinct from Dice."""
    measure = load_measure("nicad-lcs", {})
    assert "nicad-lcs" in available()
    assert (measure.metadata.kind, measure.metadata.lower, measure.metadata.upper) == (
        "distance",
        0.0,
        1.0,
    )
    longer = "\n".join(str(i) for i in range(10))
    shorter = "\n".join(str(i) for i in range(7))
    value = measure.score(longer, shorter)
    assert value == 0.3
    assert accepts(measure.metadata, value, 0.3)
    assert not accepts(measure.metadata, value, math.nextafter(0.3, 0))
    assert line_lcs(longer, shorter) == 14 / 17
    for boundary in (0.0, 1.0):
        validate_threshold(measure.metadata, boundary)
    for invalid in (-0.01, 1.01, math.nan, math.inf):
        with pytest.raises(ConfigError):
            validate_threshold(measure.metadata, invalid)


def test_prepared_lines_cleanup_and_backend_reset():
    """Verify reusable representations, scalar fallback and clean backend switching."""
    measure = load_measure("nicad-lcs", {"backend": "rapidfuzz"})
    assert measure.metadata.implementation == "rapidfuzz"
    assert measure.metadata.implementation_version
    snippets = [Snippet(str(i), "text", t) for i, t in enumerate(("a\nb", "a", "a"))]
    measure.prepare(snippets, RunContext({}))
    assert measure.lines == {"a\nb": ("a", "b"), "a": ("a",)}
    assert measure.score("a\nb", "a") == 0.5
    # Public score also works on snippets outside the prepared occurrence set.
    assert measure.score("a\nb", "b") == 0.5
    measure.validate_config({"backend": "python"})
    assert measure.metadata.implementation == "python"
    assert measure.metadata.implementation_version is None
    assert measure.score("a\nb", "a") == 0.5
    measure.close()
    assert not measure.lines


def test_no_native_dependency_is_required_and_invalid_options_fail():
    """Exercise optional dependency failure without hiding explicit backend mistakes."""
    original_import = builtins.__import__

    def without_rapidfuzz(name, *args, **kwargs):
        """Simulate a standard-library-only installation, even on development hosts."""
        if name.startswith("rapidfuzz"):
            raise ImportError("native kernel unavailable")
        return original_import(name, *args, **kwargs)

    with patch("builtins.__import__", side_effect=without_rapidfuzz):
        measure = load_measure("nicad-lcs", {})
        assert measure.metadata.implementation == "python"
        assert measure.score("a\nb", "a") == 0.5
        with pytest.raises(ConfigError, match="RapidFuzz is not installed"):
            load_measure("nicad-lcs", {"backend": "rapidfuzz"})
    for options in ({"backend": "wrong"}, {"threshold": 0.3}, {"strip_lines": True}):
        with pytest.raises(ConfigError):
            load_measure("nicad-lcs", options)


@pytest.mark.parametrize("as_primary", [True, False])
def test_cli_reports_native_distance_as_primary_or_secondary(tmp_path, capsys, as_primary):
    """Check acceptance and reported scores through real configuration and file scanning."""
    for name, text in {"a.py": "a\nb\nc", "b.py": "a\nb", "c.py": "z"}.items():
        (tmp_path / name).write_text(text)
    primary, secondary = ("nicad-lcs", "line-lcs") if as_primary else ("line-lcs", "nicad-lcs")
    code = main(
        [
            "detect",
            str(tmp_path),
            "--file",
            "--profile",
            "raw",
            "--primary",
            primary,
            "--threshold",
            "0.34" if as_primary else "0.8",
            "--secondary",
            secondary,
            "--output",
            "-",
        ]
    )
    assert code == 0
    report = json.loads(capsys.readouterr().out)
    assert len(report["pairs"]) == 1
    pair = report["pairs"][0]
    assert pair["primary_score"] == (1 / 3 if as_primary else 0.8)
    assert pair["secondary_scores"][secondary] == (0.8 if as_primary else 1 / 3)
