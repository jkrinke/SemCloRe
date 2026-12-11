"""Bounded streamed report equivalence and publication regressions."""

import json

from semclore.cli import main


def test_bundle_cli_matches_json_without_source_by_default(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    for name in ("a.py", "b.py"):
        (source / name).write_text("def f():\n    return 1\n")
    options = ["detect", str(source), "--min-lines", "1", "--primary", "exact", "--threshold", "1"]
    assert (
        main(
            [
                *options,
                "--format",
                "json",
                "--no-include-source",
                "--output",
                str(tmp_path / "json"),
            ]
        )
        == 0
    )
    assert main([*options, "--format", "bundle", "--output", str(tmp_path / "bundle")]) == 0
    from semclore.bundle import BundleReader

    reader = BundleReader(tmp_path / "bundle")
    assert reader.manifest["format"] == "semclore-bundle"
    original = json.loads((tmp_path / "json/results.json").read_text())
    for kind in ("units", "pairs", "diagnostics"):
        assert sorted(reader.records(kind), key=lambda x: json.dumps(x, sort_keys=True)) == sorted(
            original[kind], key=lambda x: json.dumps(x, sort_keys=True)
        )
    assert reader.summary["statistics"]["accepted_pairs"] == 1
    assert reader.manifest["run"]["status"] == "complete"
    assert all("source" not in unit for unit in reader.records("units"))


def report(records=()):
    return {
        "schema_version": 1,
        "run": {"status": "complete"},
        "units": records,
        "pairs": [],
        "diagnostics": [],
        "groups": [],
        "statistics": {"units": len(records), "accepted_pairs": 0},
    }


def test_shards_are_bounded_hashed_and_keep_duplicate_records(tmp_path):
    import hashlib

    from semclore.bundle import BundleReader, BundleWriter

    rows = [{"id": "duplicate", "padding": "x" * 100} for _ in range(20)]
    writer = BundleWriter(tmp_path / "bundle", shard_bytes=1024)
    summary = writer.publish(report(rows))
    reader = BundleReader(tmp_path / "bundle")
    assert list(reader.records("units")) == rows
    assert len(reader.manifest["shards"]["units"]) > 1
    assert not {"units", "pairs", "diagnostics", "groups"} & summary.keys()
    assert not (tmp_path / "bundle/INCOMPLETE.json").exists()
    for entry in reader.manifest["shards"]["units"]:
        path = tmp_path / "bundle" / entry["path"]
        assert path.stat().st_size < 1024
        assert hashlib.sha256(path.read_bytes()).hexdigest() == entry["sha256"]
    path.write_bytes(b"corrupted")
    import pytest

    from semclore.models import RunError

    with pytest.raises(RunError, match="hash"):
        list(reader.records("units"))


def test_disk_spool_retains_mutations_and_duplicates_across_shards(tmp_path, monkeypatch):
    from semclore import bundle

    monkeypatch.setattr(bundle, "SPOOL_BYTES", 512)
    spool = bundle.RecordSpool(tmp_path / "spool")
    for _ in range(100):
        spool.append({"left": "a", "right": "b", "secondary_scores": {}})
    assert len(spool) == 100 and not isinstance(spool, list)
    assert len(spool.paths) > 1
    for row in spool:
        row["secondary_scores"]["score"] = 0.5
    assert all(row["secondary_scores"] == {"score": 0.5} for row in spool)
    assert len(list(spool)) == 100
    spool.close()


def test_bundle_partial_status_secondary_scores_and_fail_gate(tmp_path):
    from semclore.bundle import BundleReader

    source = tmp_path / "source"
    source.mkdir()
    for name in ("a.py", "b.py"):
        (source / name).write_text("def f():\n    return 1\n")
    (source / "bad.py").write_bytes(b"\xff")
    args = [
        "detect",
        str(source),
        "--min-lines",
        "1",
        "--primary",
        "exact",
        "--threshold",
        "1",
        "--secondary",
        "token-jaccard",
        "--classify-clones",
        "--groups",
        "connected-components",
        "--fail-on-clones",
    ]
    for fmt in ("json", "bundle"):
        assert (
            main([*args, "--format", fmt, "--no-include-source", "--output", str(tmp_path / fmt)])
            == 3
        )
    original = json.loads((tmp_path / "json/results.json").read_text())
    reader = BundleReader(tmp_path / "bundle")
    assert list(reader.records("pairs")) == original["pairs"]
    assert list(reader.records("diagnostics")) == original["diagnostics"]
    assert list(reader.records("groups")) == original["groups"]
    assert reader.summary["run"]["status"] == "partial"
    (source / "bad.py").unlink()
    assert main([*args, "--format", "bundle", "--output", str(tmp_path / "gate")]) == 4


def test_failed_detection_and_write_leave_incomplete_evidence(tmp_path, monkeypatch):
    import pytest

    from semclore import bundle, engine
    from semclore.models import RunError

    source = tmp_path / "source"
    source.mkdir()
    (source / "a.py").write_text("def f():\n    pass\n")
    args = [
        "detect",
        str(source),
        "--min-lines",
        "1",
        "--primary",
        "exact",
        "--threshold",
        "1",
        "--format",
        "bundle",
    ]
    with monkeypatch.context() as patcher:
        patcher.setattr(
            engine,
            "_compare_primary",
            lambda *a, **k: (_ for _ in ()).throw(RunError("score failed")),
        )
        assert main([*args, "--output", str(tmp_path / "detect-fail")]) == 1
    stages = list(tmp_path.glob(".detect-fail.incomplete-*"))
    assert len(stages) == 1 and (stages[0] / "INCOMPLETE.json").exists()
    assert not (stages[0] / "manifest.json").exists()
    with monkeypatch.context() as patcher:
        patcher.setattr(
            bundle.gzip, "open", lambda *a, **k: (_ for _ in ()).throw(OSError("write failed"))
        )
        assert main([*args, "--output", str(tmp_path / "write-fail")]) == 1
    stage = next(tmp_path.glob(".write-fail.incomplete-*"))
    assert (stage / "INCOMPLETE.json").exists()
    with pytest.raises(RunError, match="Incomplete"):
        bundle.BundleReader(stage)
    replace = bundle.os.replace

    def fail_commit(source, destination):
        if destination.name == "manifest.json":
            raise OSError("commit failed")
        return replace(source, destination)

    with monkeypatch.context() as patcher:
        patcher.setattr(bundle.os, "replace", fail_commit)
        assert main([*args, "--output", str(tmp_path / "commit-fail")]) == 1
    assert (tmp_path / "commit-fail/INCOMPLETE.json").exists()
    assert not (tmp_path / "commit-fail/manifest.json").exists()


def test_bundle_source_opt_in_extract_and_config_guards(tmp_path):
    import pytest

    from semclore.bundle import BundleReader

    source = tmp_path / "a.py"
    source.write_text("def f():\n    pass\n")
    args = ["extract", str(source), "--min-lines", "1", "--format", "bundle"]
    assert main([*args, "--include-source", "--output", str(tmp_path / "yes")]) == 0
    assert "source" in next(BundleReader(tmp_path / "yes").records("units"))
    for extra in (
        ["--output", "-"],
        ["--format", "json"],
        ["--output", str(tmp_path / "yes"), "--overwrite"],
    ):
        with pytest.raises(SystemExit):
            main([*args, *extra])
    with pytest.raises(SystemExit):
        main(
            [
                "detect",
                str(source),
                "--primary",
                "exact",
                "--threshold",
                "1",
                "--format",
                "bundle",
                "--validate-pairs",
                "--decision-model",
                "unused",
                "--output",
                str(tmp_path / "validation"),
            ]
        )


def test_oversized_record_and_reader_metadata_failures(tmp_path):
    import pytest

    from semclore.bundle import BundleReader, BundleWriter
    from semclore.models import ConfigError, RunError

    writer = BundleWriter(tmp_path / "too-big", shard_bytes=1024)
    with pytest.raises(RunError, match="record exceeds") as error:
        writer.publish(report([{"text": "x" * 1000}]))
    writer.fail(error.value)
    assert (writer.directory / "INCOMPLETE.json").exists()
    with pytest.raises(ConfigError):
        BundleWriter(tmp_path / "invalid", shard_bytes=1)
    writer = BundleWriter(tmp_path / "good")
    writer.publish(report([{"id": "x"}]))
    path = tmp_path / "good/manifest.json"
    manifest = json.loads(path.read_text())
    manifest["schema_version"] = 99
    path.write_text(json.dumps(manifest))
    with pytest.raises(RunError, match="schema"):
        BundleReader(path.parent)
    manifest["schema_version"] = 1
    manifest["summary"]["path"] = "../summary.json"
    path.write_text(json.dumps(manifest))
    with pytest.raises(RunError, match="Unsafe"):
        BundleReader(path.parent)


def test_reader_rejects_duplicate_count_size_and_metadata_mismatches(tmp_path):
    import copy

    import pytest

    from semclore.bundle import BundleReader, BundleWriter
    from semclore.models import RunError

    BundleWriter(tmp_path / "bundle").publish(report([{"id": "x"}]))
    reader = BundleReader(tmp_path / "bundle")
    pristine = copy.deepcopy(reader.manifest)
    for field in ("records", "uncompressed_bytes", "bytes"):
        reader.manifest = copy.deepcopy(pristine)
        reader.manifest["shards"]["units"][0][field] += 1
        with pytest.raises(RunError):
            list(reader.records("units"))
    reader.manifest = copy.deepcopy(pristine)
    reader.manifest["shards"]["units"] *= 2
    with pytest.raises(RunError, match="Duplicate"):
        list(reader.records("units"))
    reader.manifest = pristine
    reader.summary["record_counts"]["units"] += 1
    with pytest.raises(RunError, match="total count"):
        list(reader.records("units"))
    with pytest.raises(RunError, match="Unknown"):
        list(reader.records("unknown"))


def test_bundle_correlated_secondary_scores_match_json(tmp_path):
    from semclore.bundle import BundleReader

    source = tmp_path / "source"
    source.mkdir()
    for i, text in enumerate(("return a + b", "return a * b", "return c")):
        (source / f"{i}.py").write_text(f"def f(a,b,c):\n    {text}\n")
    args = [
        "detect",
        str(source),
        "--primary",
        "token-jaccard",
        "--threshold",
        "0",
        "--secondary",
        "tfidf-cosine",
        "--secondary",
        "line-lcs",
        "--min-lines",
        "1",
        "--groups",
        "none",
        "--no-include-source",
    ]
    for fmt in ("json", "bundle"):
        assert main([*args, "--format", fmt, "--output", str(tmp_path / fmt)]) == 0
    original = json.loads((tmp_path / "json/results.json").read_text())
    reader = BundleReader(tmp_path / "bundle")

    def key(row):
        return (row["left"], row["right"])

    assert sorted(reader.records("pairs"), key=key) == original["pairs"]
    for field in (
        "units",
        "eligible_pairs",
        "accepted_pairs",
        "primary_comparisons",
        "secondary_comparisons",
        "secondary_preparation_units",
        "files_discovered",
        "methods_extracted",
        "methods_filtered",
        "files_with_parse_errors",
        "source_outcomes",
    ):
        assert reader.summary["statistics"][field] == original["statistics"][field]


def test_spool_rejects_oversized_record_and_destination_race(tmp_path, monkeypatch):
    import pytest

    from semclore import bundle
    from semclore.models import ConfigError, RunError

    monkeypatch.setattr(bundle, "SPOOL_BYTES", 20)
    spool = bundle.RecordSpool(tmp_path / "spool")
    assert not spool
    with pytest.raises(RunError, match="spool record"):
        spool.append({"too-large": "x" * 100})
    writer = bundle.BundleWriter(tmp_path / "race")
    (tmp_path / "race").mkdir()
    with pytest.raises(ConfigError, match="appeared") as error:
        writer.publish(report())
    assert json.loads((writer.directory / "INCOMPLETE.json").read_text())["status"] == "incomplete"
    writer.fail(error.value)
    assert (writer.directory / "INCOMPLETE.json").exists()
    with pytest.raises(ConfigError, match="new directory"):
        bundle.BundleWriter(tmp_path / "race")


def test_spool_updates_survive_commit_boundaries(tmp_path):
    from semclore.bundle import RecordSpool

    spool = RecordSpool(tmp_path / "spool")
    for _ in range(1000):
        spool.append({"left": "a", "right": "b", "secondary_scores": {}})
    for index, pair in enumerate(spool):
        pair["secondary_scores"]["position"] = index
    assert [pair["secondary_scores"]["position"] for pair in spool] == list(range(1000))
    assert len(spool) == 1000
    spool.close()


def test_aggregate_metadata_obeys_file_bound(tmp_path, monkeypatch):
    import pytest

    from semclore import bundle
    from semclore.models import RunError

    monkeypatch.setattr(bundle, "METADATA_BYTES", 1024)
    writer = bundle.BundleWriter(tmp_path / "bundle")
    data = report()
    data["statistics"]["plugin_value"] = "x" * 2000
    with pytest.raises(RunError, match="metadata exceeds") as error:
        writer.publish(data)
    writer.fail(error.value)
    assert (writer.directory / "INCOMPLETE.json").exists()
    assert not (writer.directory / "manifest.json").exists()
    assert (writer.directory / "summary.json").stat().st_size < 1024


def test_spool_early_close_retains_yielded_mutations(tmp_path):
    from semclore.bundle import RecordSpool

    spool = RecordSpool(tmp_path / "spool")
    for _ in range(20):
        spool.append({"value": 0})
    iterator = iter(spool)
    for index, row in enumerate(iterator):
        row["value"] = index + 1
        if index == 9:
            break
    iterator.close()
    assert [row["value"] for row in spool] == list(range(1, 11)) + [0] * 10


def test_shard_cleanup_failure_preserves_original_error(tmp_path, monkeypatch):
    import pytest

    from semclore import bundle
    from semclore.models import RunError

    class FailingClose:
        def write(self, data):
            pass

        def close(self):
            raise OSError("cleanup failed")

    def records():
        yield {"id": "first"}
        raise RunError("original failure")

    monkeypatch.setattr(bundle.gzip, "open", lambda *a, **k: FailingClose())
    writer = bundle.BundleWriter(tmp_path / "bundle")
    with pytest.raises(RunError, match="original failure"):
        writer._records("units", records())


def test_spool_new_database_page_size_and_read_only_pass(tmp_path):
    import hashlib

    import pytest

    from semclore.bundle import RecordSpool

    directory = tmp_path / "spool"
    spool = RecordSpool(directory)
    spool.append({"unicode": "héllo", "nested": {"float": -0.0, "value": 0.12345678901234567}})
    assert spool.connection.execute("PRAGMA page_size").fetchone()[0] == 4096
    assert spool.connection.execute("PRAGMA max_page_count").fetchone()[0] == 131072
    spool.close()
    before = hashlib.sha256(spool.paths[0].read_bytes()).hexdigest()
    assert len(list(spool)) == 1
    assert hashlib.sha256(spool.paths[0].read_bytes()).hexdigest() == before
    with pytest.raises(FileExistsError):
        RecordSpool(directory)


def test_metadata_counts_physical_utf8_bytes(tmp_path, monkeypatch):
    import pytest

    from semclore import bundle
    from semclore.models import RunError

    monkeypatch.setattr(bundle, "METADATA_BYTES", 512)
    writer = bundle.BundleWriter(tmp_path / "bundle")
    writer._metadata("unicode.json", {"value": "é" * 10})
    assert (writer.directory / "unicode.json").stat().st_size < 512
    with pytest.raises(RunError, match="metadata exceeds"):
        writer._metadata("too-large.json", {"value": "é" * 200})
    assert (writer.directory / "too-large.json").stat().st_size < 512


def test_programmatic_bundle_rejects_mixed_formats_before_writing(tmp_path):
    from dataclasses import replace

    import pytest

    from semclore.cli import parser
    from semclore.config import load_config
    from semclore.engine import detect
    from semclore.models import ConfigError

    source = tmp_path / "a.py"
    source.write_text("def f():\n    pass\n")
    output = tmp_path / "output"
    config = load_config(
        parser().parse_args(
            [
                "detect",
                str(source),
                "--primary",
                "exact",
                "--threshold",
                "1",
                "--output",
                str(output),
            ]
        )
    )
    with pytest.raises(ConfigError, match="exclusive"):
        detect(replace(config, formats=("bundle", "json")))
    assert not output.exists()


def test_nonobject_records_cannot_publish_an_unreadable_bundle(tmp_path):
    import pytest

    from semclore.bundle import BundleWriter, RecordSpool
    from semclore.models import RunError

    writer = BundleWriter(tmp_path / "bundle")
    with pytest.raises(RunError, match="objects"):
        writer.publish(report([123]))
    assert not (writer.directory / "manifest.json").exists()
    assert (writer.directory / "INCOMPLETE.json").exists()
    spool = RecordSpool(tmp_path / "spool")
    with pytest.raises(RunError, match="objects"):
        spool.append(["not an object"])


def test_parallel_bundle_retains_worker_diagnostics(tmp_path):
    from semclore.bundle import BundleReader

    source = tmp_path / "source"
    source.mkdir()
    (source / "good.py").write_text("def f():\n    return 1\n")
    (source / "bad.py").write_bytes(b"\xff")
    args = [
        "extract",
        str(source),
        "--min-lines",
        "1",
        "--extraction-workers",
        "2",
        "--no-include-source",
    ]
    for fmt in ("json", "bundle"):
        assert main([*args, "--format", fmt, "--output", str(tmp_path / fmt)]) == 3
    original = json.loads((tmp_path / "json/results.json").read_text())
    reader = BundleReader(tmp_path / "bundle")
    assert list(reader.records("diagnostics")) == original["diagnostics"]
    assert original["diagnostics"]
    assert list(reader.records("units")) == original["units"]


def test_programmatic_bundle_rejects_existing_destination(tmp_path):
    import pytest

    from semclore.cli import parser
    from semclore.config import load_config
    from semclore.engine import detect
    from semclore.models import ConfigError

    source = tmp_path / "a.py"
    source.write_text("def f():\n    return 1\n")
    output = tmp_path / "bundle"
    config = load_config(
        parser().parse_args(
            [
                "extract",
                str(source),
                "--format",
                "bundle",
                "--output",
                str(output),
            ]
        )
    )
    output.mkdir()
    with pytest.raises(ConfigError, match="new directory"):
        detect(config, extract_only=True)
    assert list(output.iterdir()) == []
