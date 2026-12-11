"""Immutable source records and the version-one comparator boundary.

Extraction describes original decoded source using UTF-8 byte ranges. Comparison
plugins receive only Snippet text and a per-run context, never parser objects or
filesystem handles. Frozen records keep location and identity stable while the
engine prepares independent comparison representations. Mutable provider state
belongs in RunContext or the prepared comparator, not in shared source records.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from threading import Event
from typing import Protocol


class ConfigError(ValueError):
    """Invalid or currently unsupported configuration."""


class RunError(RuntimeError):
    """A comparison failed; no numeric replacement score is valid."""


@dataclass(frozen=True)
class Snippet:
    """Minimal immutable plugin input; duplicate texts retain distinct occurrence IDs."""

    id: str
    language: str
    text: str


@dataclass(frozen=True)
class SourceUnit:
    """A stable source occurrence with original locations and comparison text.

    source is the full original unit; text may select its body and apply transforms.
    All byte ranges refer to the decoded file encoded as UTF-8, not transformed
    text. Display lines are one-based; byte ranges and columns are half-open and
    zero-based. Body locations can be None for a file unit. physical_identity is
    the open file's device/inode pair, used only for same-run alias exclusions.
    Source and original-byte hashes deliberately describe different representations.
    """

    id: str
    root: str
    path: str
    language: str
    source: str
    text: str
    source_hash: str
    original_bytes_hash: str
    physical_identity: tuple[int, int]
    unit: str = "file"
    start_byte: int = 0
    end_byte: int = 0
    start_line: int = 1
    end_line: int = 1
    name: str | None = None
    qualified_name: str | None = None
    kind: str = "file"
    body_start_byte: int | None = None
    body_end_byte: int | None = None
    comparison_start_byte: int = 0
    comparison_end_byte: int = 0
    start_column: int = 0
    end_column: int = 0
    end_point_line: int = 1
    physical_lines: int = 0
    nonblank_lines: int = 0
    parse_status: str = "not-parsed"
    # Populated for fallback runs only; serialization omits None in ordinary runs.
    # This is the analysis profile, even when whole-source validation rejected both.
    python_dialect: str | None = None
    representation: dict | None = None
    rust_try_macro: bool = False
    java_underscore_identifiers: bool = False
    cpp_macro_recovery: dict | None = None


@dataclass(frozen=True)
class MeasureMetadata:
    """Declare score semantics and preparation requirements for a plugin.

    kind is similarity or distance; lower/upper define its inclusive native domain,
    with upper=None for an unbounded distance. api_version selects the lifecycle
    contract, while version identifies metric semantics. corpus_dependent requests
    the complete eligible corpus even for secondary preparation. Implementation
    fields identify the selected backend independently of the public metric ID.
    """

    id: str
    kind: str
    lower: float
    upper: float | None
    version: str = "1"
    api_version: int = 1
    symmetric: bool = True
    corpus_dependent: bool = False
    implementation: str = "python"
    implementation_version: str | None = None


class RecordSink(Protocol):
    """Append-only diagnostics interface; storage may be disk-backed."""

    def append(self, record: dict, /) -> None: ...
    def extend(self, records: Iterable[dict], /) -> None: ...
    def __iter__(self) -> Iterator[dict]: ...
    def __len__(self) -> int: ...


@dataclass
class RunContext:
    """Own mutable context for one execution and its prepared comparators.

    config can contain authorized provider credentials and must not be copied
    wholesale into public output. Plugins can append diagnostics and statistics;
    they must avoid publishing secrets or submitted source in those fields.
    cancelled is a cooperative signal, including for provider retry backoff.
    """

    config: Mapping[str, object]
    diagnostics: RecordSink = field(default_factory=lambda: list[dict]())
    statistics: dict[str, object] = field(default_factory=dict)
    cancelled: Event = field(default_factory=Event)


class PreparedMeasure(Protocol):
    """Prepared per-run comparator; inputs are comparison text, never parser nodes."""

    def score(self, left: str, right: str) -> float:
        """Return one finite score in the comparator's declared native domain."""
        ...

    def close(self) -> None:
        """Release representations and handles after successful preparation."""
        ...


class Measure(Protocol):
    """Version-one plugin contract, constructed by a zero-argument factory."""

    metadata: MeasureMetadata

    def validate_config(self, options: Mapping[str, object]) -> None:
        """Validate selected options before reading source or contacting providers."""
        ...

    def prepare(self, corpus: Sequence[Snippet], context: RunContext) -> PreparedMeasure:
        """Prepare reusable representations for exactly this eligible corpus."""
        ...
