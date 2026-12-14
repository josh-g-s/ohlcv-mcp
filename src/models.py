"""Shared types, validation and the pagination cursor.

Exception types live here so every layer raises from one vocabulary. They are
re-exported by the module a caller would naturally import them from.
"""

from __future__ import annotations

import base64
import binascii
import datetime as dt
import json
from dataclasses import dataclass
from typing import Any

# Canonical field order. Projection always returns fields in this order regardless
# of the order they were requested in, so `columns` is stable across calls.
FIELDS: tuple[str, ...] = ("Open", "High", "Low", "Close", "Volume")
FIELD_CODES: dict[str, str] = {
    "Date": "d", "Open": "o", "High": "h", "Low": "l", "Close": "c", "Volume": "v",
}
INTEGER_FIELDS = frozenset({"Volume"})
VALID_INTERVALS = frozenset({"daily", "weekly", "monthly"})

MAX_PERIOD = 100_000
DEFAULT_LIMIT = 500
MAX_LIMIT = 5000
DEFAULT_GAP_THRESHOLD_DAYS = 5


class OhlcvError(Exception):
    """Base for every error this server raises deliberately."""


class SymbolNotFound(OhlcvError):
    """The requested symbol is not in the catalog."""


class InvalidDateRange(OhlcvError):
    """A date failed to parse, or start is after end."""


class InvalidCursor(OhlcvError):
    """A pagination cursor was absent, malformed, or belongs to another query."""


class MalformedFile(OhlcvError):
    """A CSV could not be opened as tabular data at all."""


def parse_date(value: Any, *, label: str = "date") -> str:
    """Validate an ISO-8601 date and return it as a canonical string.

    Strict on purpose. Accepting '01/01/2025' or '2025-1-1' would break the
    lexicographic ordering that the byte-level binary search depends on
    (ARCHITECTURE.md 2.1), so a loose parser here is a correctness hazard
    several layers away.
    """
    if not isinstance(value, str):
        raise InvalidDateRange(f"{label} must be an ISO-8601 string, got {type(value).__name__}")
    if len(value) != 10 or value[4] != "-" or value[7] != "-":
        raise InvalidDateRange(f"{label} must be YYYY-MM-DD, got {value!r}")
    try:
        dt.date.fromisoformat(value)
    except ValueError as exc:
        raise InvalidDateRange(f"{label} {value!r} is not a valid date: {exc}") from exc
    return value


def validate_window(start: Any, end: Any) -> tuple[str, str]:
    s = parse_date(start, label="start")
    e = parse_date(end, label="end")
    if s > e:
        raise InvalidDateRange(f"start {s} is after end {e}")
    return s, e


def normalise_fields(fields: list[str] | None) -> tuple[str, ...]:
    """Validate requested fields and return them in canonical order."""
    if fields is None:
        return FIELDS
    if isinstance(fields, str):
        fields = [fields]
    unknown = [f for f in fields if f not in FIELDS]
    if unknown:
        raise ValueError(f"unknown field(s) {unknown}. Valid fields: {list(FIELDS)}")
    return tuple(f for f in FIELDS if f in set(fields))


def validate_limit(limit: int | None, *, default: int = DEFAULT_LIMIT,
                   maximum: int = MAX_LIMIT) -> int:
    """Nonpositive limits are an error. Oversized ones are capped, not refused.

    A model asking for a million rows made a scale mistake, not a syntax one, so
    the useful response is a bounded page plus a truncation flag.
    """
    if limit is None:
        return default
    if isinstance(limit, bool) or not isinstance(limit, int):
        raise ValueError(f"limit must be an integer, got {type(limit).__name__}")
    if limit <= 0:
        raise ValueError(f"limit must be positive, got {limit}")
    return min(limit, maximum)


def validate_period(period: Any) -> int:
    if isinstance(period, bool) or not isinstance(period, int):
        raise ValueError(f"period must be an integer number of bars, got {period!r}")
    if period < 1:
        raise ValueError(f"period must be >= 1, got {period}")
    if period > MAX_PERIOD:
        raise ValueError(f"period {period} exceeds the maximum of {MAX_PERIOD} bars")
    return period


def finite(value: float | None) -> float | None:
    """Map NaN and infinities to None.

    json.dumps emits these as bare NaN/Infinity, which is not valid JSON and which
    a strict client-side parser rejects for the entire message, not just the field
    (ARCHITECTURE.md 16.11).
    """
    if value is None:
        return None
    if value != value or value in (float("inf"), float("-inf")):
        return None
    return value


@dataclass(frozen=True)
class Cursor:
    """Opaque pagination token.

    Carries the window it was issued for so a caller cannot splice a cursor onto a
    wider request and page past its own bounds, and a source fingerprint so an
    append underneath a live pagination is detectable (ARCHITECTURE.md 9.2).
    """

    symbol: str
    after: str
    start: str
    end: str
    fields: tuple[str, ...]
    fingerprint: str
    period: int | None = None
    interval: str | None = None

    def encode(self) -> str:
        payload = {
            "sym": self.symbol, "after": self.after, "start": self.start,
            "end": self.end, "fields": list(self.fields), "fp": self.fingerprint,
        }
        if self.period is not None:
            payload["period"] = self.period
        if self.interval is not None:
            payload["interval"] = self.interval
        raw = json.dumps(payload, separators=(",", ":")).encode()
        return base64.urlsafe_b64encode(raw).decode()

    @classmethod
    def decode(cls, token: Any) -> Cursor:
        if not isinstance(token, str) or not token:
            raise InvalidCursor("cursor must be a non-empty string")
        if len(token) > 4096:
            raise InvalidCursor("cursor is implausibly long")
        try:
            raw = base64.urlsafe_b64decode(token)
        except (binascii.Error, ValueError) as exc:
            raise InvalidCursor(f"cursor is not valid base64: {exc}") from exc
        try:
            payload = json.loads(raw)
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise InvalidCursor(f"cursor does not contain valid JSON: {exc}") from exc
        if not isinstance(payload, dict):
            raise InvalidCursor("cursor payload must be an object")
        missing = {"sym", "after", "start", "end", "fields", "fp"} - payload.keys()
        if missing:
            raise InvalidCursor(f"cursor is missing field(s) {sorted(missing)}")
        return cls(
            symbol=str(payload["sym"]), after=str(payload["after"]),
            start=str(payload["start"]), end=str(payload["end"]),
            fields=tuple(payload["fields"]), fingerprint=str(payload["fp"]),
            period=payload.get("period"), interval=payload.get("interval"),
        )

    def check(self, *, symbol: str, start: str, end: str, period: int | None = None,
              interval: str | None = None) -> None:
        """Reject a cursor issued for a different query."""
        if self.symbol != symbol:
            raise InvalidCursor(
                f"cursor was issued for {self.symbol}, not {symbol}"
            )
        if (self.start, self.end) != (start, end):
            raise InvalidCursor(
                f"cursor was issued for window {self.start}..{self.end}, "
                f"not {start}..{end}"
            )
        if period is not None and self.period is not None and self.period != period:
            raise InvalidCursor(f"cursor was issued for period {self.period}, not {period}")
        # Strict, unlike period above: resuming an aggregated page under a different
        # interval would silently reinterpret the resume point as a different period.
        if self.interval != interval:
            # None is spelled "daily" here: a model reading "not None" cannot tell
            # whether that names an interval or reports a missing argument.
            raise InvalidCursor(
                f"cursor was issued for interval {self.interval or 'daily'!r}, "
                f"not {interval or 'daily'!r}"
            )
