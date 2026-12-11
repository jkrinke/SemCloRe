"""Independent lexical, LCS, taxonomy and report contracts for clone labels."""

import json
import shutil
import subprocess
from pathlib import Path

import pytest
from hypothesis import given
from hypothesis import strategies as st

from semclore.classification import LABELS, CloneClassifier, lcs_similarity, type3_label
from semclore.cli import parser
from semclore.config import load_config
from semclore.engine import detect
from semclore.html_report import SCRIPT
from semclore.models import ConfigError, RunError


def run_pair(tmp_path, left, right, *, language="python", extra=()):
    """Accept every eligible pair, making classification independent of the primary."""
    extension = {
        "python": "py",
        "java": "java",
        "cpp": "cpp",
        "c": "c",
        "javascript": "js",
        "typescript": "ts",
        "c_sharp": "cs",
        "go": "go",
        "rust": "rs",
    }.get(language, "txt")
    for name, text in [("left", left), ("right", right)]:
        (tmp_path / f"{name}.{extension}").write_text(text)
    args = parser().parse_args(
        [
            "detect",
            str(tmp_path),
            "--file",
            "--profile",
            "raw",
            "--primary",
            "exact",
            "--threshold",
            "0",
            "--classify-clones",
            "--no-include-source",
            *extra,
        ]
    )
    return detect(load_config(args))


@given(
    st.lists(st.sampled_from(["α", "b", "c"]), max_size=16),
    st.lists(st.sampled_from(["α", "b", "c"]), max_size=16),
)
def test_lcs_matches_independent_full_matrix(left, right):
    """Check order/multiplicity, empty inputs and symmetry against a simple oracle."""
    matrix = [[0] * (len(right) + 1) for _ in range(len(left) + 1)]
    for i, a in enumerate(left, 1):
        for j, b in enumerate(right, 1):
            matrix[i][j] = (
                matrix[i - 1][j - 1] + 1 if a == b else max(matrix[i - 1][j], matrix[i][j - 1])
            )
    expected = matrix[-1][-1] / max(len(left), len(right)) if left or right else 1.0
    assert lcs_similarity(tuple(left), tuple(right)) == expected
    assert lcs_similarity(tuple(right), tuple(left)) == expected


@pytest.mark.parametrize(
    "value,label",
    [
        (1, "T3S"),
        (0.9, "T3S"),
        (0.7, "T3S"),
        (0.69999, "T3M"),
        (0.5, "T3M"),
        (0.49999, "T3W"),
        (0, "T3W"),
    ],
)
def test_strength_boundaries(value, label):
    """The compact taxonomy combines very-strong with strong, with inclusive ties."""
    assert type3_label(value) == label


@pytest.mark.parametrize("shared,label", [(7, "T3S"), (5, "T3M"), (4, "T3W")])
def test_type3_classification_supporting_score(shared, label):
    """Known subsequences exercise pair annotation independently of source parsing."""
    classifier = CloneClassifier()
    left = tuple(map(str, range(10)))
    right = (*left[:shared], *(f"different-{i}" for i in range(10 - shared)))
    classifier.sequences = {"a": ("python", ("left",), left), "b": ("python", ("right",), right)}
    assert classifier.classify("a", "b") == {
        "clone_type": label,
        "classification_similarity": shared / 10,
    }
    assert classifier.counts[label] == 1


@pytest.mark.parametrize(
    "language,left,right,label",
    [
        (
            "python",
            "def f(x):\n    return x + 1 # explanation\n",
            "def f( x ):\n  # new comment\n  return x+1\n",
            "T1",
        ),
        ("python", "def f(x):\n    return x + 1\n", "def other(y):\n    return y + 99\n", "T2"),
        (
            "cpp",
            "int f(int x) { return x+1; } // c\n",
            "int f( int x ){ /* c */ return x + 1; }\n",
            "T1",
        ),
        ("cpp", "int f(int x) { return x+1; }", "int g(int z) { return z+9; }", "T2"),
        (
            "java",
            "class A { int f(int x) { return x+1; } }",
            "class B { int g(int z) { return z+9; } }",
            "T2",
        ),
        ("python", "# only comments\n", "# different comments\n", "T1"),
    ],
)
def test_live_grammar_labels(tmp_path, language, left, right, label):
    """Original lexical identity survives a raw primary and omitted report source."""
    report = run_pair(tmp_path, left, right, language=language)
    assert report["run"]["status"] == "complete"
    assert len(report["pairs"]) == 1
    assert report["pairs"][0]["clone_type"] == label
    assert report["pairs"][0]["classification_similarity"] == 1
    assert report["statistics"]["clone_types"] == {key: int(key == label) for key in LABELS}
    assert all("source" not in u for u in report["units"])
    assert report["statistics"]["timings"]["classification_preparation"]["calls"] == 2
    assert report["statistics"]["timings"]["classification_scoring"]["calls"] == 1


def test_literals_comments_and_operators_are_opaque(tmp_path):
    """Neither string interiors nor distinct C++ operators are whitespace noise."""
    report = run_pair(tmp_path, "int f(){return a++;}", "int f(){return a+ +b;}", language="cpp")
    assert report["pairs"][0]["clone_type"] not in {"T1", "T2"}
    for p in tmp_path.iterdir():
        p.unlink()
    report = run_pair(tmp_path, 'def f():\n    return "x // y"\n', 'def f():\n    return "x//y"\n')
    assert report["pairs"][0]["clone_type"] == "T2"


def test_python_indentation_structure_matters(tmp_path):
    """Moving a statement out of an if changes structure even with identical leaves."""
    left = "def f(x):\n    if x:\n        x+=1\n        return x\n"
    right = "def f(x):\n    if x:\n        x+=1\n    return x\n"
    report = run_pair(tmp_path, left, right)
    assert report["pairs"][0]["clone_type"] not in {"T1", "T2"}


def test_methods_reuse_full_file_context_and_original_source(tmp_path):
    """Classification ignores blind primary text, scope and display omissions."""
    (tmp_path / "a.py").write_text(
        "class A:\n    def f(self,x):\n        return x+1\n    def g(self,y):\n        return y+2\n"
    )
    args = parser().parse_args(
        [
            "detect",
            str(tmp_path),
            "--min-lines",
            "1",
            "--profile",
            "blind",
            "--scope",
            "body",
            "--primary",
            "exact",
            "--threshold",
            "1",
            "--classify-clones",
        ]
    )
    report = detect(load_config(args))
    assert len(report["pairs"]) == 1
    assert report["pairs"][0]["clone_type"] == "T2"
    assert report["statistics"]["classification"]["basis"] == "original full method/file"


def test_flag_and_toml_precedence_and_extract(tmp_path):
    """The opt-in is boolean, CLI can disable TOML, extract never annotates pairs."""
    (tmp_path / "a.py").write_text("def f():\n    return 1\n")
    cfg = tmp_path / "config.toml"
    cfg.write_text('schema_version=1\n[input]\nroots=["."]\n[comparison]\nclassify_clones=true\n')
    assert load_config(parser().parse_args(["detect", "--config", str(cfg)])).classify_clones
    assert not load_config(
        parser().parse_args(["detect", "--config", str(cfg), "--no-classify-clones"])
    ).classify_clones
    report = detect(
        load_config(parser().parse_args(["extract", str(tmp_path), "--classify-clones"])),
        extract_only=True,
    )
    assert "clone_types" not in report["statistics"]
    cfg.write_text('schema_version=1\n[comparison]\nclassify_clones="yes"\n')
    with pytest.raises(ConfigError, match="boolean"):
        load_config(parser().parse_args(["detect", str(tmp_path), "--config", str(cfg)]))


def test_disabled_no_matches_and_unknown_language(tmp_path):
    """No labels leak into default reports and unsupported lexical modes fail clearly."""
    report = run_pair(tmp_path, "x=1\n", "y=2\n", extra=["--no-classify-clones"])
    assert "clone_type" not in report["pairs"][0]
    report = run_pair(tmp_path, "x=1\n", "y=2\n", extra=["--threshold", "1"])
    assert report["pairs"] == []
    assert not any(report["statistics"]["clone_types"].values())
    with pytest.raises(ConfigError, match="lexical grammars"):
        run_pair(
            tmp_path, "a", "b", language="text", extra=["--language", "text", "--include", "*.txt"]
        )


def test_empty_units_and_cross_language_identity():
    """No token preparation for empty selections; T1/T2 require matching languages."""
    classifier = CloneClassifier()
    classifier.prepare_file("", "python", None, None, [])
    classifier.sequences = {"a": ("python", ("x",), ("x",)), "b": ("java", ("x",), ("x",))}
    assert classifier.classify("a", "b")["clone_type"] == "T3S"


def test_parse_errors_fail_instead_of_dropping_pairs(tmp_path):
    """An annotation request must not silently remove raw-file detection inputs."""
    with pytest.raises(RunError, match="Cannot classify file with syntax errors"):
        run_pair(tmp_path, "def f(:\n", "x=1\n")


def test_classified_html_executes(tmp_path):
    """Exercise report JavaScript with classification enabled, including inert data."""
    if not shutil.which("node"):
        pytest.skip("Node is optional")
    report = run_pair(tmp_path, "x=1\n", "y=2\n")
    completed = subprocess.run(
        ["node", str(Path(__file__).with_name("html_review.cjs"))],
        input=json.dumps({"data": report, "script": SCRIPT}),
        text=True,
        capture_output=True,
    )
    assert completed.returncode == 0, completed.stderr


@pytest.mark.parametrize(
    "language,left,right",
    [
        ("c", "int f(int x){return x+1;}", "int g(int y){return y+2;}"),
        ("javascript", "function f(x){return x+1;}", "function g(y){return y+2;}"),
        ("typescript", "function f(x: number){return x+1;}", "function g(y: number){return y+2;}"),
        ("c_sharp", "class A{int F(int x){return x+1;}}", "class B{int G(int y){return y+2;}}"),
        (
            "go",
            "package p\nfunc f(x int) int {return x+1}\n",
            "package q\nfunc g(y int) int {return y+2}\n",
        ),
        ("rust", "fn f(x:i32)->i32{x+1}", "fn g(y:i32)->i32{y+2}"),
    ],
)
def test_remaining_grammar_roles(tmp_path, language, left, right):
    """Every supported language uses its adapter's detached lexical roles."""
    report = run_pair(tmp_path, left, right, language=language)
    assert report["run"]["status"] == "complete"
    assert report["pairs"][0]["clone_type"] == "T2"


@pytest.mark.parametrize(
    "right,expected",
    [
        ("int g(){int x=2;return x;}", "T3M"),
        ("int g(){for(int x=0;x<10;x++){doSomething(x);}throw error;}", "T3W"),
    ],
)
def test_medium_and_weak_end_to_end(tmp_path, right, expected):
    """Structural edits reach medium/weak labels despite unconditional acceptance."""
    report = run_pair(tmp_path, "int f(){return 1;}", right, language="cpp")
    assert report["pairs"][0]["clone_type"] == expected


def test_enclosing_python_block_does_not_leak_into_method(tmp_path):
    """Identical methods in differently sized classes remain exact token clones."""
    (tmp_path / "a.py").write_text("class A:\n    def f(self):\n        return 1\n")
    (tmp_path / "b.py").write_text(
        "class B:\n    def f(self):\n        return 1\n    def unrelated(self):\n        return 2\n"
    )
    args = parser().parse_args(
        [
            "detect",
            str(tmp_path),
            "--min-lines",
            "1",
            "--primary",
            "exact",
            "--threshold",
            "0",
            "--classify-clones",
        ]
    )
    report = detect(load_config(args))
    units = {u["id"]: u for u in report["units"]}
    matching = [
        p
        for p in report["pairs"]
        if units[p["left"]]["name"] == "f" and units[p["right"]]["name"] == "f"
    ]
    assert len(matching) == 1
    assert matching[0]["clone_type"] == "T1"


def test_annotations_preserve_between_filter_and_secondary_decisions(tmp_path):
    """Typing adds evidence without changing retrieval, primary or secondary scores."""
    from dataclasses import replace

    roots = []
    for name, source in [
        ("a", "def f(x):\n    return x+1\n"),
        ("b", "def g(y):\n    return y+2\n"),
    ]:
        folder = tmp_path / name
        folder.mkdir()
        (folder / "source.py").write_text(source)
        roots.append(str(folder))
    config = load_config(
        parser().parse_args(
            [
                "detect",
                *roots,
                "--min-lines",
                "1",
                "--profile",
                "blind",
                "--primary",
                "nicad-lcs",
                "--threshold",
                "0.3",
                "--secondary",
                "token-jaccard",
                "--pair-filter",
                "bounds",
                "--classify-clones",
            ]
        )
    )
    baseline = detect(replace(config, classify_clones=False))
    classified = detect(config)
    assert len(classified["pairs"]) == 1
    assert [
        {k: v for k, v in pair.items() if k not in {"clone_type", "classification_similarity"}}
        for pair in classified["pairs"]
    ] == baseline["pairs"]
    assert (
        classified["statistics"]["primary_comparisons"]
        == baseline["statistics"]["primary_comparisons"]
    )
    assert (
        classified["statistics"]["candidates"]["index"]["representation"]
        == baseline["statistics"]["candidates"]["index"]["representation"]
    )
