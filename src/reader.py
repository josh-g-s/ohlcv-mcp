"""Byte-level random access into a date-sorted CSV (ARCHITECTURE.md 4).

The whole design rests on one property of the data: ISO-8601 dates sort
lexicographically, so a target row can be located by comparing raw bytes without
parsing a single date. Rows are variable width (65 to 94 bytes in the provided
corpus), so every probe snaps to a line boundary rather than doing record
arithmetic.

Nothing here loads a file into memory. `mmap` maps it, and the pages the binary
search touches are the only ones the kernel faults in.
"""

from __future__ import annotations

import mmap
import os
from pathlib import Path
from typing import Iterator

import obs
from models import MalformedFile

_log = obs.get_logger("reader")

_BOM = b"\xef\xbb\xbf"


def peek_coverage(path: str | os.PathLike[str]) -> tuple[str, str] | None:
    """First and last date in a file, using plain I/O rather than a mapping.

    Constructing an mmap costs roughly 1.2 ms per file, which is 12 seconds across
    1e4 files. mmap is the right tool for repeated random access inside one file
    and the wrong tool for reading two lines once, so catalog coverage reads the
    head directly and seeks to the tail instead (ARCHITECTURE.md 14.2).

    Returns None for an empty or header-only file.
    """
    with open(path, "rb") as fh:
        header = fh.readline()
        if not header:
            return None
        names = [c.strip().decode("utf-8", "replace")
                 for c in header.lstrip(_BOM).strip().split(b",")]
        try:
            date_col = names.index("Date")
        except ValueError:
            return None

        first_line = fh.readline()
        while first_line and not first_line.strip():
            first_line = fh.readline()
        if not first_line or not first_line.strip():
            return None

        size = os.fstat(fh.fileno()).st_size
        fh.seek(max(0, size - 4096))
        tail = fh.read()
        candidates = [line for line in tail.split(b"\n") if line.strip()]
        last_line = candidates[-1] if candidates else first_line

    def date_of(line: bytes) -> str:
        parts = line.strip().split(b",")
        if date_col >= len(parts):
            return ""
        return parts[date_col].strip().decode("ascii", "replace")[:10]

    first, last = date_of(first_line), date_of(last_line)
    return (first, last) if first and last else None


class CsvReader:
    """Read-only view over one CSV file.

    Preconditions, documented rather than verified per query (ARCHITECTURE.md 4.4):
    the file has a header, and data rows ascend by date. `verify_sorted()` checks
    the second at a cost of one full scan, for opt-in startup validation.
    """

    __slots__ = ("path", "_fh", "_mm", "_size", "columns", "date_col", "data_start",
                 "last_probe_count", "_closed", "_avg_width", "_row_count")

    def __init__(self, path: str | os.PathLike[str]) -> None:
        self.path = Path(path)
        self.last_probe_count = 0
        self._closed = False
        self._avg_width: float | None = None
        self._row_count: int | None = None

        self._fh = open(self.path, "rb")
        try:
            self._size = os.fstat(self._fh.fileno()).st_size
            if self._size == 0:
                raise MalformedFile(f"{self.path.name} is empty: no header row")
            self._mm = mmap.mmap(self._fh.fileno(), 0, access=mmap.ACCESS_READ)
        except BaseException:
            self._fh.close()
            raise

        self.columns, self.data_start = self._parse_header()
        self.date_col = self.columns.get("Date", 0)

    # -- lifecycle ---------------------------------------------------------

    def _parse_header(self) -> tuple[dict[str, int], int]:
        nl = self._mm.find(b"\n")
        raw = self._mm[: nl if nl != -1 else self._size]
        data_start = (nl + 1) if nl != -1 else self._size
        if raw.startswith(_BOM):
            raw = raw[len(_BOM):]
        text = raw.decode("utf-8", errors="replace").strip("\r\n")
        names = [c.strip().strip("﻿") for c in text.split(",")]
        if "Date" not in names:
            raise MalformedFile(
                f"{self.path.name} has no Date column; header was {names!r}"
            )
        return {name: i for i, name in enumerate(names)}, data_start

    def close(self) -> None:
        """Idempotent: eviction may race a caller still holding a reference."""
        if self._closed:
            return
        self._closed = True
        try:
            self._mm.close()
        except (BufferError, ValueError):
            # Another thread still has a memoryview over the mapping. Refcounting
            # will release it; forcing the issue here would segfault.
            pass
        try:
            self._fh.close()
        except OSError:
            pass

    def __del__(self) -> None:  # pragma: no cover - GC path
        try:
            self.close()
        except Exception:  # noqa: BLE001
            pass

    def __len__(self) -> int:
        return self._size

    def __repr__(self) -> str:
        return f"<CsvReader {self.path.name} size={self._size}>"

    # -- line geometry -----------------------------------------------------

    def _line_start_containing(self, pos: int) -> int:
        """Start of the line that `pos` falls inside."""
        if pos <= self.data_start:
            return self.data_start
        nl = self._mm.rfind(b"\n", self.data_start, pos)
        return self.data_start if nl == -1 else nl + 1

    def _snap_forward(self, pos: int) -> int:
        """First line start at or after `pos`."""
        if pos <= self.data_start:
            return self.data_start
        if pos >= self._size:
            return self._size
        if self._mm[pos - 1: pos] == b"\n":
            return pos
        nl = self._mm.find(b"\n", pos)
        return self._size if nl == -1 else nl + 1

    def _line_at(self, start: int) -> bytes:
        """The full line beginning at `start`, including its newline if present."""
        nl = self._mm.find(b"\n", start)
        return self._mm[start: (self._size if nl == -1 else nl + 1)]

    def _date_of(self, line: bytes) -> str:
        """Extract the Date field.

        Fast path: when Date is column 0 the first ten bytes are the date, which
        is the case that makes byte-level comparison cheap. Falls back to a split
        when the header puts Date elsewhere, so column order is never assumed.
        """
        if self.date_col == 0:
            return line[:10].decode("ascii", errors="replace")
        parts = line.split(b",")
        if self.date_col >= len(parts):
            return ""
        return parts[self.date_col].strip().decode("ascii", errors="replace")[:10]

    # -- the binary search -------------------------------------------------

    def _seek(self, target: str, *, strict: bool) -> int:
        """First line start whose date is >= target (or > target if strict).

        Returns the file size when no row satisfies the predicate.

        Termination: on a true predicate `hi` drops to a line start <= mid < hi;
        on a false one `lo` advances past the line just read. Both bounds are
        always line starts, so the returned offset is too.
        """
        mm = self._mm
        lo, hi = self.data_start, self._size
        probes = 0

        while lo < hi:
            mid = (lo + hi) // 2
            start = self._line_start_containing(mid)
            if start < lo:
                start = lo
            line = self._line_at(start)
            probes += 1
            if not line:
                hi = start
                continue

            stripped = line.strip()
            if not stripped:
                # Blank line: no date to compare, so step over it rather than
                # letting an empty string sort below every target.
                lo = start + len(line)
                continue

            date = self._date_of(line)
            satisfied = (date > target) if strict else (date >= target)
            if satisfied:
                hi = start
            else:
                lo = start + len(line)

        self.last_probe_count = probes
        return lo

    def seek_ge(self, date: str) -> int:
        """Byte offset of the first row with `Date >= date`."""
        return self._seek(date, strict=False)

    def seek_gt(self, date: str) -> int:
        """Byte offset of the first row with `Date > date`.

        This is what an inclusive upper bound needs. Using `seek_ge(end)` instead
        silently drops the final bar of every window (ARCHITECTURE.md decision 4).
        """
        return self._seek(date, strict=True)

    def window(self, start: str, end: str) -> tuple[int, int]:
        """Byte range covering `start <= Date <= end`, both inclusive."""
        a = self.seek_ge(start)
        probes = self.last_probe_count
        b = self.seek_gt(end)
        self.last_probe_count += probes
        obs.trace(_log, "reader.seek", file=self.path.name, start=start, end=end,
                  probes=self.last_probe_count, offset=a, span=b - a)
        return a, b

    # -- reading -----------------------------------------------------------

    def iter_rows(self, start_offset: int, end_offset: int | None = None) -> Iterator[list[str]]:
        """Yield split rows over a byte range. Lazy: nothing is materialised."""
        end = self._size if end_offset is None else min(end_offset, self._size)
        pos = max(start_offset, self.data_start)
        mm = self._mm
        count = 0

        while pos < end:
            nl = mm.find(b"\n", pos, end)
            stop = end if nl == -1 else nl
            raw = mm[pos:stop]
            pos = stop + 1
            if not raw.strip():
                continue  # blank line
            count += 1
            yield [c.strip() for c in raw.decode("utf-8", errors="replace").lstrip("﻿").split(",")]

        obs.trace(_log, "reader.iter", file=self.path.name, rows=count)

    def rows_before(self, offset: int, n: int) -> list[list[str]]:
        """The `n` rows immediately preceding `offset`, in file order.

        Used by SMA, whose lookback reaches back before the requested window
        (ARCHITECTURE.md 7.3). Variable row widths mean the starting point is an
        estimate: seek back a generous guess, read forward, and widen if the guess
        fell short. Cost is O(n), not O(file).
        """
        if n <= 0 or offset <= self.data_start:
            return []
        estimate = max(64.0, self._average_row_width()) * (n + 2)
        while True:
            begin = self._snap_forward(max(self.data_start, int(offset - estimate)))
            rows = list(self.iter_rows(begin, offset))
            if len(rows) >= n or begin <= self.data_start:
                return rows[-n:]
            estimate *= 2

    def count_rows(self, start_offset: int, end_offset: int | None = None) -> int:
        """Exact row count over a byte range, without parsing any field.

        Newline counting is 0.02 ms for a 45 KB window (ARCHITECTURE.md 14.4),
        which is what makes an exact `total` affordable on every paged response.
        """
        end = self._size if end_offset is None else min(end_offset, self._size)
        start = max(start_offset, self.data_start)
        if end <= start:
            return 0
        chunk = self._mm[start:end]
        if b"\n\n" in chunk or chunk.startswith(b"\n"):
            # Blank lines present: fall back to an exact split. Still no parsing.
            return sum(1 for line in chunk.split(b"\n") if line.strip())
        count = chunk.count(b"\n")
        if not chunk.endswith(b"\n"):
            count += 1
        return count

    # -- metadata ----------------------------------------------------------

    def _average_row_width(self) -> float:
        if self._avg_width is None:
            total = self.total_rows()
            self._avg_width = ((self._size - self.data_start) / total) if total else 96.0
        return self._avg_width

    def total_rows(self) -> int:
        if self._row_count is None:
            self._row_count = self.count_rows(self.data_start, self._size)
        return self._row_count

    def first_date(self) -> str | None:
        for row in self.iter_rows(self.data_start, self._size):
            return row[self.date_col] if self.date_col < len(row) else None
        return None

    def last_date(self) -> str | None:
        """Last row's date, read from a bounded tail window.

        The obvious implementation walks back from EOF with `rfind` bounded at
        `data_start`, which touches every page of the file. Searching a small tail
        window instead keeps this to one or two pages, which matters when a caller
        does it once per file across a large corpus (ARCHITECTURE.md 14.2).
        """
        if self.data_start >= self._size:
            return None
        window = 4096
        while True:
            begin = max(self.data_start, self._size - window)
            chunk = self._mm[begin:self._size]
            if begin > self.data_start:
                # The window may open mid-row; discard the partial leading line.
                nl = chunk.find(b"\n")
                if nl == -1:
                    window *= 4
                    continue
                chunk = chunk[nl + 1:]
            lines = [line for line in chunk.split(b"\n") if line.strip()]
            if lines:
                return self._date_of(lines[-1] + b"\n") or None
            if begin <= self.data_start:
                return None
            window *= 4

    def coverage(self) -> tuple[str, str] | None:
        first, last = self.first_date(), self.last_date()
        return (first, last) if first and last else None

    def fingerprint(self) -> str:
        st = self.path.stat()
        return f"{st.st_mtime_ns}:{st.st_size}"

    def verify_sorted(self) -> bool:
        """One full scan confirming the binary search precondition (4.4)."""
        previous = ""
        for row in self.iter_rows(self.data_start, self._size):
            date = row[self.date_col] if self.date_col < len(row) else ""
            if date < previous:
                obs.warn(_log, "reader.unsorted",
                         f"{self.path.name} is not date-ascending at {date}",
                         file=self.path.name, at=date, previous=previous)
                return False
            previous = date
        return True
