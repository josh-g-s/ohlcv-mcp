"""Naive reference implementations used as test oracles.

Deliberately simple, obviously correct, and far too slow to ship. These exist so
the byte-level binary search in ``src/reader.py`` can be checked against something
whose correctness is self-evident (ARCHITECTURE.md 16.2), and so ``VERIFY_QUERIES=1``
has an oracle to compare live traffic against (17.5).

Nothing in this module may import from ``src/``. If it did, a shared bug would be
invisible to every test that relies on it.
"""

from __future__ import annotations

import csv
from typing import Any

OHLCV_FIELDS = ("Open", "High", "Low", "Close", "Volume")


def load(path: str) -> list[dict[str, str]]:
    """Read a whole CSV into memory. O(n) and unapologetic about it."""
    with open(path, newline="", encoding="utf-8-sig") as fh:
        return [row for row in csv.DictReader(fh) if row.get("Date")]


def scan_window(path: str, start: str, end: str) -> list[dict[str, str]]:
    """Every row with ``start <= Date <= end``, preserving file order.

    Both bounds inclusive. This definition is the contract the binary search must
    match, including the upper bound (ARCHITECTURE.md 4.3, decision 4).
    """
    return [r for r in load(path) if start <= r["Date"] <= end]


def scan_extrema(path: str, start: str, end: str, field: str) -> dict[str, Any] | None:
    """Max and min of ``field`` over the window, with the date each first occurred.

    Ties resolve to the earliest date, matching the implementation contract.
    """
    rows = scan_window(path, start, end)
    if not rows:
        return None
    hi = lo = float(rows[0][field])
    hi_date = lo_date = rows[0]["Date"]
    for r in rows[1:]:
        v = float(r[field])
        if v > hi:
            hi, hi_date = v, r["Date"]
        if v < lo:
            lo, lo_date = v, r["Date"]
    return {
        "max": hi, "max_date": hi_date,
        "min": lo, "min_date": lo_date,
        "bars_examined": len(rows),
    }


def scan_sma(
    path: str, period: int, start: str, end: str, field: str = "Close"
) -> list[tuple[str, float | None]]:
    """SMA over ``period`` BARS (not calendar days) for every row in the window.

    The value at row ``i`` is the mean of rows ``[i - period + 1 .. i]``, which may
    reach back before ``start`` (ARCHITECTURE.md 7.3). Rows without ``period`` bars
    of history behind them yield ``None``, never a short average.
    """
    if period < 1:
        raise ValueError("period must be >= 1")
    rows = load(path)
    out: list[tuple[str, float | None]] = []
    for i, r in enumerate(rows):
        if not (start <= r["Date"] <= end):
            continue
        if i + 1 < period:
            out.append((r["Date"], None))
        else:
            window = rows[i + 1 - period : i + 1]
            out.append((r["Date"], sum(float(w[field]) for w in window) / period))
    return out


def scan_gaps(path: str, threshold_days: int = 5) -> list[dict[str, Any]]:
    """Calendar gaps between consecutive rows exceeding ``threshold_days``.

    Mirrors the threshold heuristic in ARCHITECTURE.md 8.5. Deliberately calendar
    based and calendar-agnostic: no holiday table is consulted.
    """
    import datetime as dt

    rows = load(path)
    gaps = []
    for a, b in zip(rows, rows[1:]):
        da = dt.date.fromisoformat(a["Date"])
        db = dt.date.fromisoformat(b["Date"])
        delta = (db - da).days
        if delta > threshold_days:
            gaps.append({"after": a["Date"], "before": b["Date"], "calendar_days": delta})
    return gaps


def scan_coverage(path: str) -> tuple[str, str] | None:
    """First and last date present in the file."""
    rows = load(path)
    return (rows[0]["Date"], rows[-1]["Date"]) if rows else None


def scan_count(path: str, start: str, end: str) -> int:
    """Exact row count in the window. Oracle for the newline-count fast path."""
    return len(scan_window(path, start, end))
