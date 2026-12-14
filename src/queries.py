"""The three capabilities, composed on the reader primitives (ARCHITECTURE.md 7).

Everything here operates on rows produced by a byte-range seek. No capability ever
materialises a whole file, and none of them synthesizes a bar that is not in the
source: the file is the sole authority on which sessions exist (8.2).
"""

from __future__ import annotations

import datetime as dt
import math
import time
from collections import deque
from typing import Any, Iterable, Iterator

import obs
from cache import ReaderCache
from catalog import Catalog
from models import (  # noqa: F401 - re-exported so callers import from one place
    DEFAULT_GAP_THRESHOLD_DAYS,
    DEFAULT_LIMIT,
    FIELD_CODES,
    FIELDS,
    INTEGER_FIELDS,
    MAX_LIMIT,
    VALID_INTERVALS,
    Cursor,
    InvalidCursor,
    InvalidDateRange,
    MalformedFile,
    OhlcvError,
    SymbolNotFound,
    finite,
    normalise_fields,
    parse_date,
    validate_limit,
    validate_period,
    validate_window,
)
from reader import CsvReader

_log = obs.get_logger("queries")

_FLOAT_SIGNIFICANT_DIGITS = 7
_EPOCH = "0000-01-01"
_FOREVER = "9999-12-31"


def _round_source(value: float) -> float:
    """Round a raw feed value to float32's worth of precision.

    Source values arrive as widened float32 (221.5800018310547 is float32 221.58),
    so digits beyond about seven significant figures are storage artifacts rather
    than information (ARCHITECTURE.md 2.4). Computed values such as an SMA are NOT
    rounded: those are genuine float64 results, not widened float32.
    """
    if value == 0.0 or not math.isfinite(value):
        return value
    magnitude = math.floor(math.log10(abs(value)))
    return round(value, _FLOAT_SIGNIFICANT_DIGITS - 1 - magnitude)


def _source_value(value: float | None, *, integer: bool) -> int | float | None:
    """Present a stored feed value: NaN and infinities dropped, float32 artifacts
    rounded off.

    get_ohlcv rounds on projection. A reduction like get_extrema returns those same
    stored values and has to round them identically, or one bar reads 754.95 from
    one tool and 754.9500122070312 from the other.
    """
    clean = finite(value)
    if clean is None:
        return None
    return int(clean) if integer else _round_source(clean)


class QueryEngine:
    """Stateless with respect to data; holds only a catalog, a cache and counters."""

    def __init__(
        self,
        catalog: Catalog,
        cache: ReaderCache,
        *,
        gap_threshold_days: int = DEFAULT_GAP_THRESHOLD_DAYS,
        default_limit: int = DEFAULT_LIMIT,
        max_limit: int = MAX_LIMIT,
    ) -> None:
        self.catalog = catalog
        self.cache = cache
        self.gap_threshold_days = gap_threshold_days
        self.default_limit = default_limit
        self.max_limit = max_limit
        self.stats = obs.Stats()

    # ------------------------------------------------------------------
    # Plumbing
    # ------------------------------------------------------------------

    def _reader(self, symbol: str) -> CsvReader:
        return self.cache.get(self.catalog.resolve(symbol))

    def _canonical_symbol(self, symbol: str) -> str:
        return self.catalog.resolve(symbol).stem

    def _begin(self, tool: str) -> tuple[str, float]:
        obs.set_correlation_id()
        return tool, time.perf_counter()

    def _finish(self, tool: str, started: float, payload: dict[str, Any],
                **fields: Any) -> dict[str, Any]:
        duration_ms = (time.perf_counter() - started) * 1000
        self.stats.record_query(tool, duration_ms)
        settings = obs.settings()

        obs.trace(_log, "query.done", tool=tool, duration_ms=round(duration_ms, 3), **fields)

        if duration_ms > settings.slow_query_ms:
            obs.warn(_log, "query.slow",
                     f"slow query: {tool} took {duration_ms:.1f}ms "
                     f"(threshold {settings.slow_query_ms:.0f}ms)",
                     tool=tool, duration_ms=round(duration_ms, 3))

        if settings.dev_mode:
            tokens = obs.estimate_tokens(payload)
            if tokens > settings.max_payload_warn_tokens:
                obs.warn(_log, "query.payload",
                         f"response is ~{tokens} tokens, above the "
                         f"{settings.max_payload_warn_tokens} warning threshold; "
                         f"consider a narrower window, interval='weekly', or a smaller limit",
                         tool=tool, tokens=tokens)
        return payload

    def _fail(self, exc: BaseException) -> None:
        self.stats.record_error(exc)

    # ------------------------------------------------------------------
    # Row decoding
    # ------------------------------------------------------------------

    def _decode(self, reader: CsvReader, row: list[str],
                fields: Iterable[str]) -> tuple[str, dict[str, Any], bool]:
        """Split one raw row into (date, values, ok).

        A single unparseable cell yields None for that field and flags the row.
        Letting float('') propagate would kill the whole query over one bad cell
        (ARCHITECTURE.md 8.6).
        """
        date = row[reader.date_col] if reader.date_col < len(row) else ""
        values: dict[str, Any] = {}
        ok = True
        for name in fields:
            idx = reader.columns.get(name)
            raw = row[idx] if idx is not None and idx < len(row) else ""
            if raw == "":
                values[name] = None
                ok = False
                continue
            try:
                number = float(raw)
            except ValueError:
                values[name] = None
                ok = False
                continue
            if not math.isfinite(number):
                # NaN compares false against everything and would silently win or
                # lose an extrema comparison.
                values[name] = None
                ok = False
                continue
            values[name] = int(number) if name in INTEGER_FIELDS else number
        return date, values, ok

    def _collect(self, reader: CsvReader, start_off: int, end_off: int,
                 fields: tuple[str, ...], limit: int | None) -> tuple[list, bool, dict]:
        """Read a byte range into rows, collapsing duplicate dates (last wins).

        Returns (rows, has_more, flags). `has_more` is decided by reading one row
        past the limit rather than by comparing counts, so duplicate collapsing
        cannot produce a cursor to an empty page.
        """
        rows: list[tuple[str, dict[str, Any]]] = []
        malformed: list[str] = []
        duplicates: list[str] = []
        has_more = False
        seen_index: dict[str, int] = {}

        for raw in reader.iter_rows(start_off, end_off):
            date, values, ok = self._decode(reader, raw, fields)
            if not date:
                continue
            if not ok:
                malformed.append(date)

            previous = seen_index.get(date)
            if previous is not None:
                duplicates.append(date)
                rows[previous] = (date, values)  # last wins
                continue

            if limit is not None and len(rows) == limit:
                has_more = True
                break

            seen_index[date] = len(rows)
            rows.append((date, values))

        flags: dict[str, Any] = {}
        if malformed:
            flags["malformed_rows"] = malformed[:50]
        if duplicates:
            flags["duplicate_dates"] = sorted(set(duplicates))[:50]
        return rows, has_more, flags

    @staticmethod
    def _project(date: str, values: dict[str, Any], fields: tuple[str, ...]) -> list[Any]:
        out: list[Any] = [date]
        for name in fields:
            value = values.get(name)
            if value is None:
                out.append(None)
            elif name in INTEGER_FIELDS:
                out.append(int(value))
            else:
                out.append(_round_source(float(value)))
        return out

    @staticmethod
    def _columns(fields: tuple[str, ...]) -> list[str]:
        return ["d"] + [FIELD_CODES[f] for f in fields]

    # ------------------------------------------------------------------
    # Gaps (ARCHITECTURE.md 8.4)
    # ------------------------------------------------------------------

    def _gaps(self, dates: list[str]) -> list[dict[str, Any]]:
        """Discontinuities larger than the threshold, surfaced never filled.

        Deliberately a threshold rather than a holiday calendar: 2025-01-09 was an
        unscheduled closure present in no standard calendar, and a large corpus
        spans exchanges with different calendars entirely (8.5).
        """
        gaps: list[dict[str, Any]] = []
        for earlier, later in zip(dates, dates[1:]):
            try:
                delta = (dt.date.fromisoformat(later) - dt.date.fromisoformat(earlier)).days
            except ValueError:
                continue
            if delta > self.gap_threshold_days:
                gaps.append({"after": earlier, "before": later, "calendar_days": delta})
        if gaps:
            obs.info(_log, "query.gaps",
                     f"{len(gaps)} gap(s) exceed {self.gap_threshold_days} calendar days "
                     f"in the returned window",
                     count=len(gaps))
        return gaps

    # ------------------------------------------------------------------
    # Interval aggregation (ARCHITECTURE.md 9.4)
    # ------------------------------------------------------------------

    @staticmethod
    def _period_key(date: str, interval: str) -> str:
        if interval == "monthly":
            return date[:7]
        iso = dt.date.fromisoformat(date).isocalendar()
        return f"{iso.year}-W{iso.week:02d}"

    @staticmethod
    def _period_bounds(key: str, interval: str) -> tuple[str, str]:
        if interval == "monthly":
            year, month = int(key[:4]), int(key[5:7])
            first = dt.date(year, month, 1)
            last = dt.date(year + (month == 12), (month % 12) + 1, 1) - dt.timedelta(days=1)
        else:
            year, week = int(key[:4]), int(key[6:])
            first = dt.date.fromisocalendar(year, week, 1)
            last = first + dt.timedelta(days=6)
        return first.isoformat(), last.isoformat()

    def _aggregate(self, rows: list, fields: tuple[str, ...], interval: str,
                   start: str, end: str) -> tuple[list, list[str], list[list[str]]]:
        """Collapse bars into calendar periods: first open, max high, min low,
        last close, summed volume.

        Returns the session dates behind each period alongside it, so gap detection
        can run against real sessions rather than period boundaries (8.4).
        """
        buckets: dict[str, list] = {}
        order: list[str] = []
        for date, values in rows:
            key = self._period_key(date, interval)
            if key not in buckets:
                buckets[key] = []
                order.append(key)
            buckets[key].append((date, values))

        aggregated = []
        partial: list[str] = []
        spans: list[list[str]] = []
        for key in order:
            members = buckets[key]
            merged: dict[str, Any] = {}
            for name in fields:
                present = [v[1][name] for v in members if v[1].get(name) is not None]
                if not present:
                    merged[name] = None
                elif name == "Open":
                    merged[name] = present[0]
                elif name == "High":
                    merged[name] = max(present)
                elif name == "Low":
                    merged[name] = min(present)
                elif name == "Close":
                    merged[name] = present[-1]
                else:
                    merged[name] = sum(present)
            aggregated.append((members[0][0], merged))
            spans.append([d for d, _ in members])

            first_day, last_day = self._period_bounds(key, interval)
            if start > first_day or end < last_day:
                partial.append(key)
        return aggregated, partial, spans

    # ------------------------------------------------------------------
    # Self-verification (ARCHITECTURE.md 17.5)
    # ------------------------------------------------------------------

    @staticmethod
    def _oracle():
        """Import the naive test oracle. Development only.

        Reusing the test oracle is deliberate: a second implementation written for
        verification would itself need verifying.
        """
        import sys
        from pathlib import Path

        tests_dir = Path(__file__).resolve().parent.parent / "tests"
        if str(tests_dir) not in sys.path:
            sys.path.insert(0, str(tests_dir))
        import reference

        return reference

    def _verify(self, symbol: str, start: str, end: str, dates: list[str]) -> None:
        if not obs.settings().verify_queries:
            return
        try:
            path = self.catalog.resolve(symbol)
            expected = [r["Date"] for r in self._oracle().scan_window(str(path), start, end)]
        except Exception as exc:  # noqa: BLE001
            obs.warn(_log, "verify.unavailable", f"verification skipped: {exc}")
            return
        if dates and expected[: len(dates)] != dates:
            obs.critical(
                _log, "verify.mismatch",
                f"VERIFICATION MISMATCH for {symbol} {start}..{end}: "
                f"seek returned {len(dates)} rows starting {dates[0]!r}, "
                f"oracle expected {len(expected)} starting "
                f"{expected[0] if expected else None!r}",
                symbol=symbol, start=start, end=end,
            )
        elif not dates and expected:
            obs.critical(
                _log, "verify.mismatch",
                f"VERIFICATION MISMATCH for {symbol} {start}..{end}: "
                f"seek returned nothing, oracle expected {len(expected)} rows",
                symbol=symbol, start=start, end=end,
            )

    # ------------------------------------------------------------------
    # list_symbols
    # ------------------------------------------------------------------

    def list_symbols(self, prefix: str | None = None, limit: int | None = None) -> dict:
        tool, started = self._begin("list_symbols")
        try:
            names = self.catalog.symbols()
            if prefix:
                upper = prefix.upper()
                names = [n for n in names if n.startswith(upper)]
            names = names[: validate_limit(limit, default=1000, maximum=100_000)]
            entries = []
            for name in names:
                first, last = self.catalog.coverage(name)
                entries.append({"symbol": name, "first": first, "last": last})
            payload = {"symbols": entries, "returned": len(entries)}
        except BaseException as exc:
            self._fail(exc)
            raise
        return self._finish(tool, started, payload, rows=len(payload["symbols"]))

    # ------------------------------------------------------------------
    # get_ohlcv (ARCHITECTURE.md 7.1)
    # ------------------------------------------------------------------

    def get_ohlcv(self, symbol: str, start: str, end: str, fields: list[str] | None = None,
                  interval: str | None = None, limit: int | None = None,
                  cursor: str | None = None) -> dict:
        tool, started = self._begin("get_ohlcv")
        try:
            window_start, window_end = validate_window(start, end)
            selected = normalise_fields(fields)
            page_size = validate_limit(limit, default=self.default_limit,
                                       maximum=self.max_limit)
            if interval is not None and interval not in VALID_INTERVALS:
                raise ValueError(
                    f"unknown interval {interval!r}. Valid intervals: {sorted(VALID_INTERVALS)}"
                )
            # "daily" is a no-op interval, not an aggregating one. Treating it as
            # aggregating reads the whole window and then never re-applies the page
            # limit, so a caller asking for three bars is served the entire file.
            aggregating = interval is not None and interval != "daily"
            # None and "daily" describe the same page shape, so a cursor issued
            # under one must remain valid under the other.
            cursor_interval = interval if aggregating else None

            canonical = self._canonical_symbol(symbol)
            reader = self._reader(symbol)

            resume_after = None
            if cursor is not None:
                token = Cursor.decode(cursor)
                token.check(symbol=canonical, start=window_start, end=window_end,
                            interval=cursor_interval)
                resume_after = token.after

            full_start, full_end = reader.window(window_start, window_end)
            total = reader.count_rows(full_start, full_end)

            # An aggregated page cannot resume by seeking: the period the cursor
            # stopped on has to be rebuilt from every one of its sessions, so the
            # whole window is read and the resume point applied to the periods.
            seek_after = None if aggregating else resume_after
            read_from = reader.seek_gt(seek_after) if seek_after else full_start
            read_from = max(read_from, full_start)

            # Aggregation reduces the row count, so it must see the whole window
            # rather than one page of it.
            collect_limit = None if aggregating else page_size
            rows, has_more, flags = self._collect(reader, read_from, full_end,
                                                  selected, collect_limit)
            self._verify(canonical, window_start, window_end, [d for d, _ in rows])

            partial: list[str] = []
            spans: list[list[str]] = []
            if aggregating:
                rows, partial, spans = self._aggregate(rows, selected, interval,
                                                       window_start, window_end)
                total = len(rows)
                if resume_after is not None:
                    cut = next((i for i, (d, _) in enumerate(rows) if d > resume_after),
                               len(rows))
                    rows, spans = rows[cut:], spans[cut:]
                has_more = len(rows) > page_size
                if has_more:
                    rows, spans = rows[:page_size], spans[:page_size]
                on_page = {self._period_key(d, interval) for d, _ in rows}
                partial = [k for k in partial if k in on_page]

            dates = [d for d, _ in rows]
            # Gaps describe absent trading sessions, so under aggregation they are
            # measured across the sessions behind the periods returned, never across
            # the period dates themselves: consecutive weekly bars sit seven days
            # apart by construction and are not a discontinuity.
            gap_dates = [d for span in spans for d in span] if aggregating else dates
            payload: dict[str, Any] = {
                "symbol": canonical,
                "columns": self._columns(selected),
                "rows": [self._project(d, v, selected) for d, v in rows],
                "total": total,
                "returned": len(rows),
                "truncated": has_more,
                "next_cursor": None,
                "gaps": self._gaps(gap_dates),
                "coverage": dict(zip(("first", "last"), self.catalog.coverage(canonical))),
            }
            payload.update(flags)
            if partial:
                payload["partial_periods"] = partial
            if has_more and dates:
                payload["next_cursor"] = Cursor(
                    symbol=canonical, after=dates[-1], start=window_start,
                    end=window_end, fields=selected, fingerprint=reader.fingerprint(),
                    interval=cursor_interval,
                ).encode()
            if cursor is not None and Cursor.decode(cursor).fingerprint != reader.fingerprint():
                payload["source_changed"] = True
        except BaseException as exc:
            self._fail(exc)
            raise
        return self._finish(tool, started, payload, rows=payload["returned"],
                            gaps=len(payload["gaps"]), truncated=payload["truncated"])

    # ------------------------------------------------------------------
    # get_extrema (ARCHITECTURE.md 7.2)
    # ------------------------------------------------------------------

    def get_extrema(self, symbol: str, start: str, end: str, field: str = "Close",
                    kind: str | None = None) -> dict:
        tool, started = self._begin("get_extrema")
        try:
            window_start, window_end = validate_window(start, end)
            selected = normalise_fields([field])
            if kind is not None and kind not in {"max", "min", "both"}:
                raise ValueError(f"kind must be 'max', 'min' or 'both', got {kind!r}")
            name = selected[0]

            canonical = self._canonical_symbol(symbol)
            reader = self._reader(symbol)
            begin, finish = reader.window(window_start, window_end)

            # Single pass, O(1) space. Both extremes are computed regardless of
            # `kind`: the second one is free once the rows are in hand (6.3).
            high = low = None
            high_date = low_date = None
            examined = 0
            malformed: list[str] = []

            for raw in reader.iter_rows(begin, finish):
                date, values, ok = self._decode(reader, raw, selected)
                if not date:
                    continue
                examined += 1
                if not ok:
                    malformed.append(date)
                value = values.get(name)
                if value is None:
                    continue
                if high is None or value > high:
                    high, high_date = value, date
                if low is None or value < low:
                    low, low_date = value, date

            integer = name in INTEGER_FIELDS
            payload: dict[str, Any] = {
                "symbol": canonical,
                "field": name,
                "max": _source_value(high, integer=integer),
                "max_date": high_date,
                "min": _source_value(low, integer=integer),
                "min_date": low_date,
                "bars_examined": examined,
                "window": {"start": window_start, "end": window_end},
                "coverage": dict(zip(("first", "last"), self.catalog.coverage(canonical))),
            }
            if malformed:
                payload["malformed_rows"] = malformed[:50]
        except BaseException as exc:
            self._fail(exc)
            raise
        return self._finish(tool, started, payload, rows=payload["bars_examined"])

    # ------------------------------------------------------------------
    # get_sma (ARCHITECTURE.md 7.3, 8.3)
    # ------------------------------------------------------------------

    def get_sma(self, symbol: str, period: int, start: str | None = None,
                end: str | None = None, field: str = "Close", limit: int | None = None,
                cursor: str | None = None) -> dict:
        tool, started = self._begin("get_sma")
        try:
            bars = validate_period(period)
            selected = normalise_fields([field])
            name = selected[0]
            page_size = validate_limit(limit, default=self.default_limit,
                                       maximum=self.max_limit)

            canonical = self._canonical_symbol(symbol)
            first_seen, last_seen = self.catalog.coverage(canonical)
            window_start, window_end = validate_window(
                start if start is not None else (first_seen or _EPOCH),
                end if end is not None else (last_seen or _FOREVER),
            )

            reader = self._reader(symbol)

            resume_after = None
            if cursor is not None:
                token = Cursor.decode(cursor)
                token.check(symbol=canonical, start=window_start, end=window_end,
                            period=bars)
                resume_after = token.after

            full_start, full_end = reader.window(window_start, window_end)
            total = reader.count_rows(full_start, full_end)

            # The lookback reaches back BEFORE the window start, and the number of
            # calendar days it spans is unknowable because trading days are not
            # calendar days. Walk back BARS instead (7.3, 8.3).
            preceding = reader.rows_before(full_start, bars - 1)
            history = deque(maxlen=bars)
            missing = 0
            history_dates: list[str] = []
            for raw in preceding:
                date, values, _ok = self._decode(reader, raw, selected)
                value = values.get(name)
                history.append(value)
                history_dates.append(date)
                if value is None:
                    missing += 1

            read_from = reader.seek_gt(resume_after) if resume_after else full_start
            read_from = max(read_from, full_start)
            if resume_after:
                # Resuming mid-series still needs a full lookback behind the
                # resume point, not behind the original window start.
                history.clear()
                history_dates = []
                missing = 0
                for raw in reader.rows_before(read_from, bars - 1):
                    date, values, _ok = self._decode(reader, raw, selected)
                    value = values.get(name)
                    history.append(value)
                    history_dates.append(date)
                    if value is None:
                        missing += 1

            index_before = reader.count_rows(reader.data_start, read_from)
            rows: list[list[Any]] = []
            dates: list[str] = []
            has_more = False
            malformed: list[str] = []
            running = sum(v for v in history if v is not None)
            since_recompute = 0

            for offset, raw in enumerate(reader.iter_rows(read_from, full_end)):
                date, values, ok = self._decode(reader, raw, selected)
                if not date:
                    continue
                if len(rows) == page_size:
                    has_more = True
                    break
                if not ok:
                    malformed.append(date)

                value = values.get(name)
                if len(history) == bars:
                    evicted = history[0]
                    if evicted is None:
                        missing -= 1
                    else:
                        running -= evicted
                history.append(value)
                history_dates.append(date)
                if value is None:
                    missing += 1
                else:
                    running += value

                since_recompute += 1
                if since_recompute >= bars * 100:
                    # Bound floating-point drift from repeated add/subtract without
                    # paying O(period) per bar (7.3).
                    running = sum(v for v in history if v is not None)
                    since_recompute = 0

                enough = (index_before + offset + 1) >= bars and len(history) == bars
                average = (running / bars) if (enough and missing == 0) else None
                rows.append([date, finite(average)])
                dates.append(date)

            note = None
            if bars > reader.total_rows():
                note = (f"period {bars} exceeds the {reader.total_rows()} bars available "
                        f"for {canonical}; every value is null")

            payload: dict[str, Any] = {
                "symbol": canonical,
                "period": bars,
                "field": name,
                "columns": ["d", "sma"],
                "rows": rows,
                "total": total,
                "returned": len(rows),
                "truncated": has_more,
                "next_cursor": None,
                # Gap context spans the lookback too: an average reaching across a
                # discontinuity should say so (8.4).
                "gaps": self._gaps(history_dates[:-len(dates)] + dates if dates else history_dates),
                "coverage": {"first": first_seen, "last": last_seen},
                "window": {"start": window_start, "end": window_end},
            }
            if note:
                payload["note"] = note
            if malformed:
                payload["malformed_rows"] = malformed[:50]
            if has_more and dates:
                payload["next_cursor"] = Cursor(
                    symbol=canonical, after=dates[-1], start=window_start,
                    end=window_end, fields=selected, fingerprint=reader.fingerprint(),
                    period=bars,
                ).encode()
        except BaseException as exc:
            self._fail(exc)
            raise
        return self._finish(tool, started, payload, rows=payload["returned"],
                            period=bars, truncated=payload["truncated"])

    # ------------------------------------------------------------------
    # Diagnostics (ARCHITECTURE.md 17.6)
    # ------------------------------------------------------------------

    def server_stats(self) -> dict:
        return {
            "uptime_s": self.stats.uptime_s(),
            "queries": dict(self.stats.queries),
            "cache": self.cache.stats(),
            "catalog": self.catalog.stats(),
            "latency_ms": self.stats.percentiles(),
            "errors": dict(self.stats.errors),
            "settings": {
                "dev_mode": obs.settings().dev_mode,
                "verify_queries": obs.settings().verify_queries,
                "gap_threshold_days": self.gap_threshold_days,
                "default_limit": self.default_limit,
                "max_limit": self.max_limit,
            },
        }
