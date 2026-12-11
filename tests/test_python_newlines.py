"""Python universal-newline syntax views retain original source coordinates."""

import pytest

from semclore.extraction import TreeSitterExtractor


@pytest.mark.parametrize("dialect", [None, "python2", "python3"])
def test_bare_carriage_return_method_is_extracted_at_original_bytes(dialect):
    source = "def f():\r    if True:\r        return 1\r"
    analysis = TreeSitterExtractor("python", python_dialect=dialect).analyze(source)
    assert not analysis.diagnostics
    assert len(analysis.methods) == 1
    method = analysis.methods[0]
    assert source.encode()[method.start : method.end] == b"def f():\r    if True:\r        return 1"
    assert (method.start_line, method.end_line) == (1, 1)


@pytest.mark.parametrize("dialect", [None, "python2", "python3"])
@pytest.mark.parametrize("scope", ["full", "body"])
def test_bare_cr_class_method_normalization_matches_lf(tmp_path, dialect, scope):
    import json

    from semclore.cli import main

    text = "class C:\n    def f(self, x):\n        if x:\n            return x\n        return 0\n"
    reports = []
    for name, newline in (("lf", "\n"), ("cr", "\r")):
        path = tmp_path / f"{name}.py"
        source = text.replace("\n", newline)
        path.write_bytes(source.encode())
        output = tmp_path / name
        args = [
            "extract",
            str(path),
            "--scope",
            scope,
            "--profile",
            "comments",
            "--min-lines",
            "1",
            "--format",
            "json",
            "--output",
            str(output),
        ]
        if dialect is not None:
            args.extend(["--python-dialect", dialect])
        assert main(args) == 0
        report = json.loads((output / "results.json").read_text())
        assert len(report["units"]) == 1
        unit = report["units"][0]
        assert source.encode()[unit["start_byte"] : unit["end_byte"]] == unit["source"].encode()
        reports.append(unit)
    assert reports[0]["comparison_text"] == reports[1]["comparison_text"]


@pytest.mark.parametrize("dialect", [None, "python2", "python3"])
@pytest.mark.parametrize("newline", ["\n", "\r\n", "\r", "\r\r\n"])
def test_python_newline_views_keep_literal_bytes_comments_and_coordinates(dialect, newline):
    text = (
        "# café\nclass C:\n    def f(self):\n"
        '        value = u"""first\n# literal content\nlast"""\n'
        "        if value: # gone\n            return value\n"
    )
    source = text.replace("\n", newline)
    raw = source.encode()
    extractor = TreeSitterExtractor("python", python_dialect=dialect)
    analysis = extractor.analyze(source)
    assert not analysis.diagnostics
    assert len(analysis.methods) == 1
    method = analysis.methods[0]
    assert method.start == raw.index(b"def f")
    assert method.end == raw.index(b"return value") + len(b"return value")
    assert method.start_line == raw[: method.start].count(b"\n") + 1
    assert method.end_line == raw[: method.end - 1].count(b"\n") + 1
    literal = next(span for span in analysis.lexical if span.kind == "STR")
    assert (
        raw[literal.start : literal.end]
        == ('u"""first' + newline + "# literal content" + newline + 'last"""').encode()
    )
    assert any(
        raw[span.start : span.end].rstrip(b"\r") == b"# gone"
        for span in analysis.lexical
        if span.kind == "comment"
    )
    assert extractor.metadata["adapter_version"] == "3"


@pytest.mark.parametrize("dialect", [None, "python2", "python3"])
@pytest.mark.parametrize("newline", ["\n", "\r\n", "\r"])
def test_python_escaped_newlines_are_not_split(dialect, newline):
    literal = '"first\\' + newline + 'second"'
    source = "def f():" + newline + "    value=" + literal + newline + "    return value" + newline
    raw = source.encode()
    analysis = TreeSitterExtractor("python", python_dialect=dialect).analyze(source)
    assert not analysis.diagnostics
    assert len(analysis.methods) == 1
    assert any(
        raw[span.start : span.end] == literal.encode()
        for span in analysis.lexical
        if span.kind == "STR"
    )


@pytest.mark.parametrize("dialect", [None, "python2", "python3"])
def test_python_mixed_newline_diagnostics_use_original_lf_coordinates(dialect):
    source = "# café\ndef f():\r    if True\r        pass\r"
    raw = source.encode()
    analysis = TreeSitterExtractor("python", python_dialect=dialect).analyze(source)
    assert analysis.diagnostics
    for diagnostic in analysis.diagnostics:
        start, end = diagnostic["start_byte"], diagnostic["end_byte"]
        assert 0 <= start <= end <= len(raw)
        assert diagnostic["start_line"] == raw[:start].count(b"\n") + 1


@pytest.mark.parametrize("dialect", [None, "python2", "python3"])
def test_python_cr_serial_json_and_parallel_bundle_keep_units_and_clone_types(tmp_path, dialect):
    import hashlib
    import json

    from semclore.bundle import BundleReader
    from semclore.cli import main

    source = tmp_path / "source"
    source.mkdir()
    text = "class C:\n    def f(self, x):\n        if x:\n            return x\n        return 0\n"
    for name, newline in (("a", "\n"), ("b", "\r")):
        (source / f"{name}.py").write_bytes(text.replace("\n", newline).encode())
    reports = []
    for workers, fmt in ((1, "json"), (2, "bundle")):
        output = tmp_path / fmt
        args = [
            "detect",
            str(source),
            "--min-lines",
            "1",
            "--profile",
            "comments",
            "--primary",
            "exact",
            "--threshold",
            "1",
            "--classify-clones",
            "--extraction-workers",
            str(workers),
            "--groups",
            "none",
            "--format",
            fmt,
            "--output",
            str(output),
            "--no-include-source",
        ]
        if dialect is not None:
            args.extend(["--python-dialect", dialect])
        assert main(args) == 0
        if fmt == "json":
            reports.append(json.loads((output / "results.json").read_text()))
        else:
            reader = BundleReader(output)
            reports.append(
                {kind: list(reader.records(kind)) for kind in ("units", "pairs", "diagnostics")}
            )
    for kind in ("units", "pairs", "diagnostics"):
        assert reports[0][kind] == reports[1][kind]
    assert len(reports[0]["units"]) == 2
    assert len(reports[0]["pairs"]) == 1
    assert reports[0]["pairs"][0]["clone_type"] == "T1"
    for unit in reports[0]["units"]:
        raw = (source / unit["path"]).read_bytes()
        assert (
            unit["source_hash"]
            == hashlib.sha256(raw[unit["start_byte"] : unit["end_byte"]]).hexdigest()
        )
