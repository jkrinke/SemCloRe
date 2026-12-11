"""Explicit dialects must preserve Python source occurrences and original spans."""

import json

from semclore.cli import main


def test_python2_mixed_indent_and_old_syntax_extracts_without_rewriting_source(tmp_path):
    source = "def f((x, y)):\n\tif x:\n        \tprint x, y\n\treturn 1L\n"
    path = tmp_path / "old.py"
    path.write_bytes(source.encode())
    output = tmp_path / "report"
    assert (
        main(
            [
                "extract",
                str(path),
                "--python-dialect",
                "python2",
                "--profile",
                "comments",
                "--min-lines",
                "1",
                "--format",
                "json",
                "--output",
                str(output),
            ]
        )
        == 0
    )
    report = json.loads((output / "results.json").read_text())
    assert report["run"]["status"] == "complete"
    assert len(report["units"]) == 1
    unit = report["units"][0]
    assert source.encode()[unit["start_byte"] : unit["end_byte"]] == unit["source"].encode()
    assert unit["parse_status"] == "clean"
    assert "print x, y" in unit["comparison_text"]


def extract(tmp_path, source, dialect, *options, name="report"):
    path = tmp_path / "input.py"
    path.write_bytes(source.encode())
    output = tmp_path / name
    code = main(
        [
            "extract",
            str(path),
            "--python-dialect",
            dialect,
            "--min-lines",
            "1",
            "--format",
            "json",
            "--output",
            str(output),
            *options,
        ]
    )
    return code, json.loads((output / "results.json").read_text())


def test_python2_keywords_calls_old_literals_and_exception_syntax(tmp_path):
    source = (
        "def F(match, async, await):\n"
        "    try:\n"
        "        print Upper(match), obj.lower(await), `0755`, 1L, ur'# literal' # gone\n"
        "    except Exception, error:\n"
        "        exec 'pass' in {}\n"
        "    return None\n"
    )
    code, report = extract(
        tmp_path, source, "python2", "--profile", "blind", "--preserve-calls", "all"
    )
    assert code == 0
    text = report["units"][0]["comparison_text"]
    assert "def ID(ID, ID, ID)" in text
    assert "print Upper(ID), ID.lower(ID), `NUM`, NUM, STR" in text
    assert "except ID, ID:" in text and "exec STR in {}" in text
    assert "return NONE" in text and "gone" not in text


def test_python2_future_print_context_survives_method_and_body_extraction(tmp_path):
    source = (
        "from __future__ import print_function\n"
        "class C:\n"
        "    def f(self):\n"
        "        print('hello')\n"
        "        return print\n"
    )
    for scope in ("full", "body"):
        code, report = extract(
            tmp_path,
            source,
            "python2",
            "--scope",
            scope,
            "--profile",
            "blind",
            "--preserve-calls",
            "all",
            name=scope,
        )
        assert code == 0
        text = report["units"][0]["comparison_text"]
        assert "print(STR)" in text
        assert "return ID" in text
    code, report = extract(
        tmp_path, "from __future__ import print_function\nprint 1\n", "python2", name="invalid"
    )
    assert code == 3 and not report["units"]


def test_explicit_dialects_reject_syntax_from_other_version_even_in_raw_file_mode(tmp_path):
    cases = [
        ("python3", "def f():\n    print 1\n"),
        ("python3", "def f():\n    return 1L\n"),
        ("python3", "def f((x,y)):\n    return x\n"),
        ("python2", "def f(x: int):\n    return x\n"),
        ("python2", "def f():\n    return f'{1}'\n"),
        ("python2", "def f():\n    yield from x\n"),
        ("python2", "def f():\n    x=1\n  return x\n"),
    ]
    for index, (dialect, source) in enumerate(cases):
        code, report = extract(tmp_path, source, dialect, "--file", name=str(index))
        assert code == 3, (dialect, source)
        assert report["run"]["status"] == "partial"
        assert not report["units"]
        assert report["statistics"]["source_outcomes"]["parse_error"] == 1
        assert report["diagnostics"][0]["node_type"] == "python_dialect"


def test_python3_keywords_soft_keywords_and_modern_syntax(tmp_path):
    source = (
        "def f(value: int):\n    match value:\n        case _:\n            return f'{value}'\n"
    )
    code, report = extract(
        tmp_path, source, "python3", "--profile", "blind", "--python-soft-keywords", "syntax"
    )
    assert code == 0
    text = report["units"][0]["comparison_text"]
    assert "match ID:" in text and "case _:" in text and "return STR" in text
    assert report["run"]["config"]["representation"]["python_soft_keywords"] == "syntax"
    assert report["run"]["extractors"]["python"]["python_adapter"]["dialect"] == "python3"


def test_python2_original_unicode_crlf_spans_and_opaque_strings(tmp_path):
    source = (
        "# café\r\nclass C:\r\n    @decorator\r\n    def f(self):\r\n"
        '        value = u"""# café\r\nnot indentation\r\n"""\r\n'
        "        print value # gone\r\n"
    )
    code, report = extract(tmp_path, source, "python2", "--profile", "comments")
    assert code == 0
    unit = report["units"][0]
    assert source.encode()[unit["start_byte"] : unit["end_byte"]] == unit["source"].encode()
    assert unit["start_line"] == 3 and unit["end_line"] == 8
    assert "# café" in unit["comparison_text"] and "gone" not in unit["comparison_text"]
    assert "not indentation" in unit["comparison_text"]
    assert source.count("\r\n") == 8


def test_configuration_provenance_cache_identity_and_legacy_defaults(tmp_path):
    from dataclasses import replace

    import pytest

    from semclore.cli import parser
    from semclore.config import load_config
    from semclore.models import ConfigError
    from semclore.normalization import Normalization

    path = tmp_path / "run.toml"
    path.write_text('[representation]\npython_dialect="python2"\n[comparison]\nthreshold=1\n')
    config = load_config(parser().parse_args(["detect", str(tmp_path), "--config", str(path)]))
    assert config.normalization.python_dialect == "python2"
    override = load_config(
        parser().parse_args(
            ["detect", str(tmp_path), "--config", str(path), "--python-dialect", "python3"]
        )
    )
    assert override.normalization.python_dialect == "python3"
    legacy = Normalization()
    assert legacy.version == 2
    assert (
        len(
            {
                legacy.fingerprint,
                config.normalization.fingerprint,
                override.normalization.fingerprint,
            }
        )
        == 3
    )
    for dialect in ("python2", "python3"):
        with pytest.raises(ConfigError, match="explicit.*threshold"):
            load_config(parser().parse_args(["detect", str(tmp_path), "--python-dialect", dialect]))
    with pytest.raises(ConfigError, match="dialect"):
        replace(legacy, python_dialect="bogus").validate_language("python")
    code, report = extract(tmp_path, "def f():\n    print 1\n", "python2", "--profile", "comments")
    assert code == 0
    representation = report["run"]["config"]["representation"]
    assert representation["python_dialect"] == "python2" and representation["version"] == 6
    assert report["run"]["extractors"]["python"]["python_adapter"]["backend_version"] == "0.7.1"


def test_python2_serial_parallel_bundle_and_classification_agree(tmp_path):
    from semclore.bundle import BundleReader

    source = tmp_path / "source"
    source.mkdir()
    for index, literal in enumerate(("one", "two")):
        (source / f"{index}.py").write_text(f"def f():\n    print '{literal}'\n")
    reports = []
    for workers in (1, 2):
        output = tmp_path / str(workers)
        fmt = "json" if workers == 1 else "bundle"
        assert (
            main(
                [
                    "detect",
                    str(source),
                    "--python-dialect",
                    "python2",
                    "--min-lines",
                    "1",
                    "--profile",
                    "blind",
                    "--primary",
                    "exact",
                    "--threshold",
                    "1",
                    "--secondary",
                    "line-lcs",
                    "--classify-clones",
                    "--groups",
                    "none",
                    "--extraction-workers",
                    str(workers),
                    "--format",
                    fmt,
                    "--no-include-source",
                    "--output",
                    str(output),
                ]
            )
            == 0
        )
        if workers == 1:
            reports.append(json.loads((output / "results.json").read_text()))
        else:
            reader = BundleReader(output)
            reports.append(
                {kind: list(reader.records(kind)) for kind in ("units", "pairs", "diagnostics")}
            )
    for kind in ("units", "pairs", "diagnostics"):
        assert reports[0][kind] == reports[1][kind]
    assert len(reports[0]["pairs"]) == 1
    assert reports[0]["pairs"][0]["clone_type"] == "T2"


def test_python2_direct_normalization_indented_context_and_missing_extra(monkeypatch):
    import importlib.metadata

    import pytest

    from semclore.models import ConfigError
    from semclore.normalization import Normalization, normalize
    from semclore.python_dialects import _python2, dialect_metadata

    source = '    value = u"""# café\nno indentation\n"""\n    (obj.Call)(value) # gone\n'
    result = normalize(
        source,
        "python",
        Normalization(
            python_dialect="python2",
            strip_comments=True,
            identifiers="blind",
            preserve_calls="all",
        ),
    )
    assert 'u"""# café\nno indentation\n"""' in result
    assert "(ID.Call)(ID)" in result and "gone" not in result
    assert "Call(ID)" in normalize(
        "Call(value)\n",
        "python",
        Normalization(
            python_dialect="python2",
            identifiers="blind",
            preserve_calls="all",
        ),
        parser_prefix="    ",
    )
    original_version = importlib.metadata.version

    def missing(name):
        if name == "parso":
            raise importlib.metadata.PackageNotFoundError(name)
        return original_version(name)

    _python2.cache_clear()
    with monkeypatch.context() as patch:
        patch.setattr(importlib.metadata, "version", missing)
        with pytest.raises(ConfigError, match="parso==0.7.1"):
            dialect_metadata("python2")
        # Unset behaviour remains available without the optional Python 2 backend.
        assert normalize("x=1\n", "python", Normalization(identifiers="blind")) == "ID=1\n"
    _python2.cache_clear()


def test_python2_reserved_python3_names_keep_original_extraction_identity(tmp_path):
    import hashlib

    source = "def async(True, False):\n    await = nonlocal = True\n    return False\n"
    code, report = extract(tmp_path, source, "python2", "--profile", "blind")
    assert code == 0
    unit = report["units"][0]
    assert unit["name"] == "async" and unit["qualified_name"] == "async"
    original = source.encode()[unit["start_byte"] : unit["end_byte"]]
    assert unit["source"].encode() == original
    assert unit["source_hash"] == hashlib.sha256(original).hexdigest()
    assert "await" not in unit["comparison_text"] and "nonlocal" not in unit["comparison_text"]
    code, report = extract(tmp_path, "def café():\n    return 1\n", "python2", name="unicode-name")
    assert code == 3
    assert report["diagnostics"][0]["reason"].startswith("python2:")


def test_multiline_crlf_comment_prefixes_map_to_original_utf8_bytes():
    from semclore.python_dialects import python2_spans

    source = "# line café\r\n\r\n# line 2\r\nx = 1 # inline\r\n# final"
    spans = python2_spans(source)
    comments = [span for span in spans if span.kind == "comment"]
    raw = source.encode()
    assert [raw[span.start : span.end].decode() for span in comments] == [
        "# line café",
        "# line 2",
        "# inline",
        "# final",
    ]
    assert [span.start for span in comments] == [
        raw.index(text.encode())
        for text in (
            "# line café",
            "# line 2",
            "# inline",
            "# final",
        )
    ]


def test_explicit_python2_respects_configured_file_encoding(tmp_path):
    import hashlib

    path = tmp_path / "latin1.py"
    raw = b"# coding: latin-1\ndef f():\n    return u'\xe9'\n"
    path.write_bytes(raw)
    output = tmp_path / "report"
    assert (
        main(
            [
                "extract",
                str(path),
                "--python-dialect",
                "python2",
                "--encoding",
                "latin-1",
                "--min-lines",
                "1",
                "--format",
                "json",
                "--output",
                str(output),
            ]
        )
        == 0
    )
    report = json.loads((output / "results.json").read_text())
    unit = report["units"][0]
    assert unit["original_bytes_hash"] == hashlib.sha256(raw).hexdigest()
    assert unit["source_hash"] == hashlib.sha256(unit["source"].encode()).hexdigest()
    decoded = raw.decode("latin-1").encode()
    assert decoded[unit["start_byte"] : unit["end_byte"]] == unit["source"].encode()


def test_python2_backend_pin_and_full_file_indentation_are_explicit(monkeypatch, tmp_path):
    import importlib.metadata

    import pytest

    from semclore.models import ConfigError
    from semclore.python_dialects import _python2, dialect_metadata

    original_version = importlib.metadata.version
    _python2.cache_clear()
    with monkeypatch.context() as patch:
        patch.setattr(
            importlib.metadata,
            "version",
            lambda name: "0.8.0" if name == "parso" else original_version(name),
        )
        with pytest.raises(ConfigError, match="parso==0.7.1"):
            dialect_metadata("python2")
    _python2.cache_clear()
    with pytest.raises(ConfigError, match="dialect"):
        dialect_metadata("unknown")
    for dialect in ("python2", "python3"):
        code, report = extract(tmp_path, "    def f():\n        pass\n", dialect, name=dialect)
        assert code == 3 and not report["units"]


def test_python2_indentation_uses_eight_column_tab_stops(tmp_path):
    source = "def f(x):\n    if x:\n\tprint x\n    return x\n"
    code, report = extract(tmp_path, source, "python2", "--profile", "comments")
    assert code == 0
    unit = report["units"][0]
    assert "\tprint x" in unit["source"]
    assert unit["parse_status"] == "clean"


def test_python2_syntax_diagnostic_maps_expanded_indentation_to_original_bytes():
    from semclore.extraction import TreeSitterExtractor

    source = 'def f(x):\n    if x:\n\tprint u"é", )\n'
    analysis = TreeSitterExtractor("python", python_dialect="python2").analyze(source)
    assert analysis.diagnostics[0]["node_type"] == "python_dialect"
    assert analysis.diagnostics[0]["start_byte"] == source.encode().rfind(b")")


def test_python2_tab_stop_view_keeps_multiline_literal_bytes_and_continuations():
    from semclore.normalization import Normalization, normalize
    from semclore.python_dialects import python2_spans

    source = (
        'def f(x):\n    if x:\n\ttext = u"""one\n\tinside literal\n\t"""\n'
        "\tprint (\n\t    text\n\t) # gone\n    return x\n"
    )
    spans = python2_spans(source)
    literal = next(span for span in spans if span.kind == "STR")
    raw = source.encode()
    assert raw[literal.start : literal.end] == b'u"""one\n\tinside literal\n\t"""'
    result = normalize(
        source, "python", Normalization(python_dialect="python2", strip_comments=True)
    )
    assert 'u"""one\n\tinside literal\n\t"""' in result
    assert "gone" not in result
    continued = "\\\nprint 1\n"
    assert (
        normalize(continued, "python", Normalization(python_dialect="python2", literals=True))
        == "\\\nprint NUM\n"
    )


def test_python2_fingerprints_ignore_python3_soft_keyword_policy():
    from dataclasses import replace

    from semclore.normalization import Normalization

    options = Normalization(python_dialect="python2", identifiers="blind")
    assert options.fingerprint == replace(options, python_soft_keywords="syntax").fingerprint


def test_python2_future_print_function_alias_selects_the_same_grammar(tmp_path):
    source = (
        "from __future__ import print_function as printer\n"
        "print = lambda x: x\ndef f():\n    return print(1)\n"
    )
    code, report = extract(
        tmp_path, source, "python2", "--profile", "blind", "--preserve-calls", "all"
    )
    assert code == 0
    assert "return print(NUM)" in report["units"][0]["comparison_text"]


def test_python2_multiline_prefix_comments_and_formfeed_map_exactly():
    from semclore.python_dialects import python2_spans

    source = "def f():\n    # very long comment on first line\n\f\tx = 1\n"
    raw = source.encode()
    spans = python2_spans(source)
    comment = next(span for span in spans if span.kind == "comment")
    name = next(span for span in spans if raw[span.start : span.end] == b"x")
    assert (comment.start, comment.end) == (
        source.index("#"),
        source.index("\n", source.index("#")),
    )
    assert (name.start, name.end) == (source.index("x"), source.index("x") + 1)


def test_python2_method_and_body_roles_shift_once_from_original_file(tmp_path):
    source = (
        '# café\r\nclass C:\r\n    @First("decorator")\r\n'
        '    def left(self):\r\n        u"""docstring"""\r\n'
        '        obj.Call("body") # gone\r\n'
        '    @Second("decorator")\r\n    def right(self):\r\n'
        '        obj.Call("other") # gone\r\n'
    )
    for scope in ("full", "body"):
        code, report = extract(
            tmp_path,
            source,
            "python2",
            "--profile",
            "blind",
            "--preserve-calls",
            "all",
            "--scope",
            scope,
            name=scope,
        )
        assert code == 0 and len(report["units"]) == 2
        for unit in report["units"]:
            text = unit["comparison_text"]
            assert "ID.Call(STR)" in text and "gone" not in text
            assert source.encode()[unit["start_byte"] : unit["end_byte"]] == unit["source"].encode()
            if scope == "full":
                assert ("@First(STR)" if unit["name"] == "left" else "@Second(STR)") in text
            else:
                assert "@" not in text


def test_explicit_dialect_truncated_and_empty_inputs_have_bounded_diagnostics():
    from semclore.extraction import TreeSitterExtractor

    for dialect in ("python2", "python3"):
        parser = TreeSitterExtractor("python", python_dialect=dialect)
        assert parser.analyze("").diagnostics == ()
        for source in ("def f(", 'def f():\n\treturn u"""', "def f():\n    return (1\n"):
            analysis = parser.analyze(source)
            assert analysis.diagnostics
            assert not analysis.methods
            for diagnostic in analysis.diagnostics:
                # Missing syntax at EOF has a valid zero-width original span.
                assert (
                    0 <= diagnostic["start_byte"] <= diagnostic["end_byte"] <= len(source.encode())
                )


def test_python2_decorator_calls_follow_the_existing_call_policy():
    from semclore.normalization import Normalization, normalize

    source = '@obj.Upper("value")\n@bare\ndef f():\n    pass\n'
    for policy in ("none", "capitalized", "all"):
        text = normalize(
            source,
            "python",
            Normalization(
                python_dialect="python2",
                identifiers="blind",
                literals=True,
                preserve_calls=policy,
            ),
        )
        assert ("Upper" in text) == (policy != "none")
        assert "obj" not in text and "bare" not in text and "STR" in text
