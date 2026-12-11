"""Version-one sharded report publication and bounded disk record storage."""

from __future__ import annotations

import gzip
import hashlib
import json
import os
import shutil
import sqlite3
import sys
import tempfile
from collections.abc import Iterable, Iterator
from contextlib import suppress
from pathlib import Path

from semclore.models import ConfigError, RunError

SHARD_BYTES = 256 * 1024**2  # Conservative physical bound, well below 2 GiB.
SPOOL_BYTES = 32 * 1024**2
METADATA_BYTES = SHARD_BYTES
KINDS = ("units", "pairs", "diagnostics", "groups")


def _line(record: dict) -> bytes:
    if not isinstance(record, dict):
        raise RunError("Bundle records must be objects")
    return (json.dumps(record, ensure_ascii=True, allow_nan=False) + "\n").encode()


def _hash(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


class RecordSpool:
    """Append/iterate record sink; yielded dict mutations persist on resume.

    No pair deduplication. Each SQLite file is capped at 512 MiB, including
    annotation growth; initial payloads rotate at 32 MiB. Journals are bounded
    by one database. Unsupported random-access list operations are not used.
    """

    def __init__(self, directory: Path):
        self.directory = directory
        directory.mkdir()
        self.paths: list[Path] = []
        self.connection: sqlite3.Connection | None = None
        self.size = 0
        self._length = 0

    def __len__(self):
        return self._length

    def __bool__(self):
        return self._length != 0

    def close(self):
        connection, self.connection = self.connection, None
        if connection is not None:
            try:
                connection.commit()
            finally:
                connection.close()

    def append(self, record: dict) -> None:
        payload = _line(record)
        if len(payload) > SPOOL_BYTES:
            raise RunError("Bundle spool record exceeds 32 MiB")
        if self.connection is None or self.size + len(payload) > SPOOL_BYTES:
            self.close()
            path = self.directory / f"{len(self.paths):06d}.sqlite"
            self.paths.append(path)
            self.connection = sqlite3.connect(path)
            self.connection.execute("PRAGMA page_size=4096")
            self.connection.execute("PRAGMA max_page_count=131072")  # 4096-byte pages.
            self.connection.execute("CREATE TABLE records(id INTEGER PRIMARY KEY, payload TEXT)")
            self.size = 0
        self.connection.execute("INSERT INTO records(payload) VALUES(?)", (payload.decode(),))
        self._length += 1
        self.size += len(payload)
        if self._length % 256 == 0:
            self.connection.commit()

    def extend(self, records: Iterable[dict]) -> None:
        for record in records:
            self.append(record)

    def __iter__(self) -> Iterator[dict]:
        self.close()
        for path in self.paths:
            connection = sqlite3.connect(path)
            try:
                connection.execute("PRAGMA max_page_count=131072")
                for identity, payload in connection.execute(
                    "SELECT id,payload FROM records ORDER BY id"
                ):
                    record = json.loads(payload)
                    try:
                        yield record
                    finally:
                        updated = _line(record).decode()
                        if updated != payload:
                            connection.execute(
                                "UPDATE records SET payload=? WHERE id=?", (updated, identity)
                            )
                    if identity % 256 == 0:
                        connection.commit()
                connection.commit()
            finally:
                try:
                    connection.commit()
                finally:
                    connection.close()


class BundleWriter:
    """Retain incomplete staging evidence on error; publish manifest last."""

    def __init__(self, output: Path, *, shard_bytes: int = SHARD_BYTES):
        if output.exists():
            raise ConfigError("Bundle output requires a new directory")
        if not 1024 <= shard_bytes <= SHARD_BYTES:
            raise ConfigError("Invalid bundle shard bound")
        output.parent.mkdir(parents=True, exist_ok=True)
        self.output = output
        self.directory = Path(
            tempfile.mkdtemp(prefix=f".{output.name}.incomplete-", dir=output.parent)
        )
        self.shard_bytes = shard_bytes
        self.marker = self.directory / "INCOMPLETE.json"
        self.marker.write_text('{"status":"incomplete"}\n')
        self.work = self.directory / ".work"
        self.work.mkdir()
        self.pairs = RecordSpool(self.work / "pairs")
        self.diagnostics = RecordSpool(self.work / "diagnostics")

    def fail(self, error):
        for spool in (self.pairs, self.diagnostics):
            with suppress(OSError, sqlite3.Error):
                spool.close()
        with suppress(OSError):
            (self.directory / "manifest.json").unlink(missing_ok=True)
            (self.directory / "INCOMPLETE.json").write_text(
                json.dumps({"status": "incomplete", "error_type": type(error).__name__}) + "\n"
            )

    def _metadata(self, name: str, value: dict):
        """Bound aggregate metadata too, without assembling one encoded string."""
        size = 0
        encoder = json.JSONEncoder(indent=2, allow_nan=False)
        with (self.directory / name).open("w", encoding="utf-8", newline="\n") as stream:
            for part in encoder.iterencode(value):
                size += len(part.encode("utf-8"))
                if size + 1 >= METADATA_BYTES:
                    raise RunError("Bundle metadata exceeds file bound")
                stream.write(part)
            stream.write("\n")

    def _records(self, kind: str, records: Iterable[dict]) -> list[dict]:
        entries: list[dict] = []
        stream = None
        path = None
        raw_bytes = count = 0
        # Deflate's overhead is far smaller than this deliberately generous margin.
        raw_limit = (self.shard_bytes - 128) // 2

        def close():
            if stream is None or path is None:
                return
            stream.close()
            size = path.stat().st_size
            if size >= self.shard_bytes:
                raise RunError("Compressed shard exceeds bundle bound")
            entries.append(
                {
                    "path": path.name,
                    "records": count,
                    "bytes": size,
                    "uncompressed_bytes": raw_bytes,
                    "sha256": _hash(path),
                }
            )

        try:
            for record in records:
                payload = _line(record)
                if len(payload) > raw_limit:
                    raise RunError(f"One {kind} record exceeds bundle shard bound")
                if stream is None or raw_bytes + len(payload) > raw_limit:
                    close()
                    path = self.directory / f"{kind}-{len(entries) + 1:04d}.jsonl.gz"
                    stream = gzip.open(path, "wb", compresslevel=1)
                    raw_bytes = count = 0
                stream.write(payload)
                raw_bytes += len(payload)
                count += 1
            close()
            stream = None
        finally:
            if stream is not None:
                if sys.exc_info()[0] is None:
                    stream.close()
                else:
                    with suppress(OSError):
                        stream.close()
        return entries

    def publish(self, report: dict) -> dict:
        try:
            return self._publish(report)
        except BaseException as error:
            self.fail(error)
            raise

    def _publish(self, report: dict) -> dict:
        shards = {kind: self._records(kind, report[kind]) for kind in KINDS}
        self.pairs.close()
        self.diagnostics.close()
        shutil.rmtree(self.work)
        summary = {key: value for key, value in report.items() if key not in KINDS}
        summary["record_counts"] = {
            kind: sum(s["records"] for s in files) for kind, files in shards.items()
        }
        summary_path = self.directory / "summary.json"
        self._metadata("summary.json", summary)
        manifest = {
            "format": "semclore-bundle",
            "schema_version": 1,
            "record_schema_version": report["schema_version"],
            "run": report["run"],
            "shards": shards,
            "summary": {"path": "summary.json", "sha256": _hash(summary_path)},
        }
        self._metadata("manifest.pending", manifest)
        # The marker itself becomes the prepared manifest. The final rename
        # atomically swaps incomplete -> committed, including on process death.
        os.replace(self.directory / "manifest.pending", self.directory / "INCOMPLETE.json")
        # Renaming into a fresh destination publishes closed shards, never replacing
        # an earlier version. Readers reject the directory until manifest commit.
        if self.output.exists():
            raise ConfigError("Bundle destination appeared during detection")
        os.rename(self.directory, self.output)
        self.directory = self.output
        os.replace(self.directory / "INCOMPLETE.json", self.directory / "manifest.json")
        return summary


class BundleReader:
    """Validate version, safe paths and hashes before streaming each shard."""

    def __init__(self, directory: Path):
        self.directory = Path(directory).resolve()
        if (self.directory / "INCOMPLETE.json").exists():
            raise RunError("Incomplete bundle")
        self.manifest = json.loads((self.directory / "manifest.json").read_text())
        if (
            self.manifest.get("format") != "semclore-bundle"
            or self.manifest.get("schema_version") != 1
            or self.manifest.get("record_schema_version") != 1
        ):
            raise RunError("Unsupported bundle schema")
        self.summary = json.loads(self._checked(self.manifest["summary"]).read_text())
        if self.manifest["run"] != self.summary["run"]:
            raise RunError("Bundle run metadata mismatch")

    def _checked(self, entry):
        name = entry["path"]
        if not isinstance(name, str) or Path(name).name != name:
            raise RunError("Unsafe bundle path")
        path = (self.directory / name).resolve()
        if path.parent != self.directory or _hash(path) != entry["sha256"]:
            raise RunError("Bundle path/hash mismatch")
        if "bytes" in entry and path.stat().st_size != entry["bytes"]:
            raise RunError("Bundle shard size mismatch")
        return path

    def records(self, kind: str) -> Iterator[dict]:
        if kind not in KINDS:
            raise RunError("Unknown bundle record kind")
        total = 0
        names = set()
        for entry in self.manifest["shards"][kind]:
            if entry["path"] in names:
                raise RunError("Duplicate bundle shard")
            names.add(entry["path"])
            path = self._checked(entry)
            count = raw = 0
            with gzip.open(path, "rb") as stream:
                while line := stream.readline(SHARD_BYTES):
                    if len(line) >= SHARD_BYTES or not line.endswith(b"\n"):
                        raise RunError("Invalid bundle record length/terminator")
                    record = json.loads(line)
                    if not isinstance(record, dict):
                        raise RunError("Bundle records must be objects")
                    count += 1
                    raw += len(line)
                    yield record
            if count != entry["records"] or raw != entry["uncompressed_bytes"]:
                raise RunError("Bundle shard record count/size mismatch")
            total += count
        if total != self.summary["record_counts"][kind]:
            raise RunError("Bundle total count mismatch")
