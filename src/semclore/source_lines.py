"""Original UTF-8/LF reporting positions, independent of parser newline views."""

import re
from array import array
from bisect import bisect_left
from collections.abc import Sequence


class LFLineIndex:
    """Index one decoded UTF-8 snapshot without retaining its complete bytes.

    Report rows count original LF bytes only: bare CR and Unicode separators do
    not advance them, even when a parser treats those characters as newlines.
    Building the index once avoids rescanning source prefixes for every method.
    """

    def __init__(self, data: bytes, *, universal_indentation: bool = False):
        # Fixed-width offsets keep newline-dense inputs within source-worker
        # memory budgets; a Python integer object for every byte is unnecessary.
        self.newlines = array("Q", (match.start() for match in re.finditer(b"\n", data)))
        # Python indentation follows CR as well as LF. Keep that view separate
        # from reported rows/columns, which must always retain original LF rules.
        self.indent_breaks = (
            array("Q", (match.start() for match in re.finditer(b"[\r\n]", data)))
            if universal_indentation and b"\r" in data
            else self.newlines
        )

    def line_at(self, offset: int) -> int:
        """Return the one-based row at a nonnegative original byte position.

        Exclude an LF exactly at offset, matching count(data[:offset]) + 1.
        Callers use end - 1 for inclusive ends and end for exclusive endpoints.
        """
        return bisect_left(self.newlines, offset) + 1

    @staticmethod
    def _start(breaks: Sequence[int], offset: int) -> int:
        index = bisect_left(breaks, offset)
        return breaks[index - 1] + 1 if index else 0

    def column_at(self, offset: int) -> int:
        """Return the original LF-based byte column, including at an LF itself."""
        return offset - self._start(self.newlines, offset)

    def indentation_start(self, offset: int) -> int:
        """Return the source line start under the requested indentation view."""
        return self._start(self.indent_breaks, offset)
