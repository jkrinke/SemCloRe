"""Transactional persistence of embeddings without storing plaintext source.

Opaque keys are constructed by the provider from all vector-affecting identities.
This layer stores JSON vectors and checksums under a versioned SQLite schema.
Checksums detect damaged serialization; the caller separately validates dimension,
finite components and nonzero norms before trusting a cached vector. Row writes
are transactional and independent of report output.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
from pathlib import Path

from semclore.models import RunError


class VectorCache:
    """Store vector payloads under caller-qualified opaque cache keys.

    Each instance owns one SQLite connection and should be used by its owning thread.
    Checksums cover JSON serialization; callers still validate vector semantics.
    Neither source text nor authentication material belongs in this database.
    """

    def __init__(self, directory: Path, *, readonly: bool = False):
        """Open the cache and initialize or verify its transactional schema version."""
        self.path = directory / "vectors.sqlite3"
        self.readonly = readonly
        if readonly:
            if not self.path.is_file():
                raise RunError("Offline embedding cache is missing; no network request was made")
            self.connection = sqlite3.connect(self.path.resolve().as_uri() + "?mode=ro", uri=True)
        else:
            directory.mkdir(parents=True, exist_ok=True)
            self.connection = sqlite3.connect(self.path, timeout=10)
        try:
            # Initialize metadata and payload tables in one transaction so a failed
            # setup cannot leave a partially accepted schema behind.
            if readonly:
                row = self.connection.execute("SELECT version FROM metadata WHERE id=1").fetchone()
                if row is None:
                    raise RunError("Missing vector cache schema")
                elif row[0] != 1:
                    raise RunError("Unsupported vector cache schema")
                self.connection.execute("SELECT key, payload, checksum FROM vectors LIMIT 0")
            else:
                with self.connection:
                    self.connection.execute(
                        "CREATE TABLE IF NOT EXISTS metadata "
                        "(id INTEGER PRIMARY KEY CHECK(id=1), version INTEGER NOT NULL)"
                    )
                    self.connection.execute("INSERT OR IGNORE INTO metadata VALUES (1, 1)")
                    row = self.connection.execute(
                        "SELECT version FROM metadata WHERE id=1"
                    ).fetchone()
                    if row is None:
                        raise RunError("Missing vector cache schema")
                    elif row[0] != 1:
                        raise RunError("Unsupported vector cache schema")
                    self.connection.execute(
                        "CREATE TABLE IF NOT EXISTS vectors "
                        "(key TEXT PRIMARY KEY, payload TEXT NOT NULL, checksum TEXT NOT NULL)"
                    )
        except sqlite3.Error as error:
            self.connection.close()
            raise RunError(f"Cannot use vector cache: {error}") from error
        except BaseException:
            self.connection.close()
            raise

    def get(self, key: str) -> list[float] | None:
        """Return a checksum-verified JSON list, or None for a missing/damaged entry.

        Delete damaged rows so a later provider preparation can replace them. This method
        does not assert numeric dimensions or nonzero norm: provider validation must run
        before using a cached list in cosine scoring.
        """
        row = self.connection.execute(
            "SELECT payload, checksum FROM vectors WHERE key=?", (key,)
        ).fetchone()
        if row is None:
            return None
        payload, checksum = row
        try:
            if hashlib.sha256(payload.encode()).hexdigest() != checksum:
                raise ValueError("checksum mismatch")
            value = json.loads(payload)
            if not isinstance(value, list):
                raise ValueError("not a vector")
            return value
        except (ValueError, TypeError, AttributeError):
            self.delete(key)
            return None

    def put(self, key: str, vector: list[float]) -> None:
        """Commit vector and checksum together; never persist input source text."""
        payload = json.dumps(vector, allow_nan=False, separators=(",", ":"))
        checksum = hashlib.sha256(payload.encode()).hexdigest()
        with self.connection:
            self.connection.execute(
                "INSERT OR REPLACE INTO vectors VALUES (?, ?, ?)", (key, payload, checksum)
            )

    def delete(self, key: str) -> None:
        """Remove one unusable prepared representation."""
        if self.readonly:
            return
        with self.connection:
            self.connection.execute("DELETE FROM vectors WHERE key=?", (key,))

    def close(self) -> None:
        """Release the SQLite handle after preparation, including failure paths."""
        self.connection.close()


def manage_cache(directory: Path, *, clear: bool = False) -> dict:
    """Inspect cache metadata or delete only vector rows when clear=True.

    A missing database is reported without creating it. Inspection opens read-only;
    clearing retains schema and unrelated files. Translate SQLite errors to RunError
    and close the connection even when schema validation or a transaction fails.
    """
    path = directory.resolve() / "vectors.sqlite3"
    if not path.exists():
        return {"exists": False, "entries": 0, "cleared": 0}
    connection = sqlite3.connect(path.as_uri() + f"?mode={'rw' if clear else 'ro'}", uri=True)
    try:
        row = connection.execute("SELECT version FROM metadata WHERE id=1").fetchone()
        if row != (1,):
            raise RunError("Unsupported vector cache schema")
        entries = connection.execute("SELECT COUNT(*) FROM vectors").fetchone()[0]
        if clear:
            with connection:
                connection.execute("DELETE FROM vectors")
        return {
            "exists": True,
            "entries": 0 if clear else entries,
            "cleared": entries if clear else 0,
            "bytes": path.stat().st_size,
        }
    except sqlite3.Error as error:
        raise RunError(f"Cannot use vector cache: {error}") from error
    finally:
        connection.close()
