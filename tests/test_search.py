"""get_ohlcv: windowed search (ARCHITECTURE.md 7.1).

Happy path first, then the boundary and validation cases from 16.3.
"""

from __future__ import annotations

import pytest

import reference as R
from conftest import SYMBOLS, requires_impl

pytestmark = requires_impl


# --------------------------------------------------------------------------
# Happy path
# --------------------------------------------------------------------------


def test_returns_the_requested_window(engine, spy):
    res = engine.get_ohlcv("SPY", "2025-01-01", "2025-01-31")
    expected = R.scan_window(str(spy), "2025-01-01", "2025-01-31")
    assert res["returned"] == len(expected) == 20
    assert [r[0] for r in res["rows"]] == [e["Date"] for e in expected]


def test_values_match_the_source(engine, spy):
    res = engine.get_ohlcv("SPY", "2025-01-02", "2025-01-06")
    expected = R.scan_window(str(spy), "2025-01-02", "2025-01-06")
    for row, exp in zip(res["rows"], expected):
        assert row[1] == pytest.approx(float(exp["Open"]))
        assert row[2] == pytest.approx(float(exp["High"]))
        assert row[3] == pytest.approx(float(exp["Low"]))
        assert row[4] == pytest.approx(float(exp["Close"]))
        assert row[5] == int(float(exp["Volume"]))


@pytest.mark.parametrize("symbol", SYMBOLS)
def test_every_symbol_is_queryable(engine, data_dir, symbol):
    res = engine.get_ohlcv(symbol, "2025-06-01", "2025-06-30")
    assert res["returned"] == len(
        R.scan_window(str(data_dir / f"{symbol}.csv"), "2025-06-01", "2025-06-30")
    )


def test_response_carries_coverage(engine):
    cov = engine.get_ohlcv("SPY", "2025-01-01", "2025-01-31")["coverage"]
    assert cov == {"first": "2024-07-22", "last": "2026-07-17"}


def test_field_projection(engine):
    res = engine.get_ohlcv("SPY", "2025-01-01", "2025-01-10", fields=["Close"])
    assert res["columns"] == ["d", "c"]
    assert all(len(r) == 2 for r in res["rows"])


def test_field_projection_preserves_canonical_order(engine):
    """Requested out of order, returned in OHLCV order, so columns stay stable."""
    res = engine.get_ohlcv("SPY", "2025-01-01", "2025-01-10", fields=["Volume", "Open"])
    assert res["columns"] == ["d", "o", "v"]


def test_total_is_exact_and_matches_the_oracle(engine, spy):
    res = engine.get_ohlcv("SPY", "2025-01-01", "2025-06-30", limit=5)
    assert res["total"] == R.scan_count(str(spy), "2025-01-01", "2025-06-30")
    assert res["returned"] == 5


def test_list_symbols(engine):
    res = engine.list_symbols()
    assert sorted(s["symbol"] for s in res["symbols"]) == SYMBOLS
    assert all("first" in s and "last" in s for s in res["symbols"])


def test_list_symbols_prefix_filter(engine):
    assert [s["symbol"] for s in engine.list_symbols(prefix="S")["symbols"]] == ["SLV", "SPY"]


# --------------------------------------------------------------------------
# Boundaries (ARCHITECTURE.md 16.3)
# --------------------------------------------------------------------------


def test_window_entirely_before_coverage_is_empty_not_an_error(engine):
    res = engine.get_ohlcv("SPY", "2000-01-01", "2000-12-31")
    assert res["rows"] == [] and res["total"] == 0
    assert res["coverage"]["first"] == "2024-07-22"


def test_window_entirely_after_coverage_is_empty(engine):
    assert engine.get_ohlcv("SPY", "2099-01-01", "2099-12-31")["rows"] == []


def test_window_straddling_the_start_of_coverage(engine):
    res = engine.get_ohlcv("SPY", "2020-01-01", "2024-07-24")
    assert [r[0] for r in res["rows"]] == ["2024-07-22", "2024-07-23", "2024-07-24"]


def test_window_straddling_the_end_of_coverage(engine):
    res = engine.get_ohlcv("SPY", "2026-07-16", "2030-01-01")
    assert [r[0] for r in res["rows"]] == ["2026-07-16", "2026-07-17"]


def test_first_row_of_the_file_is_reachable(engine):
    assert engine.get_ohlcv("SPY", "2024-07-22", "2024-07-22")["returned"] == 1


def test_last_row_of_the_file_is_reachable(engine):
    assert engine.get_ohlcv("SPY", "2026-07-17", "2026-07-17")["returned"] == 1


def test_single_trading_day(engine):
    res = engine.get_ohlcv("SPY", "2025-03-04", "2025-03-04")
    assert res["returned"] == 1 and res["rows"][0][0] == "2025-03-04"


@pytest.mark.parametrize("holiday", [
    "2024-11-28",  # Thanksgiving
    "2024-12-25",  # Christmas
    "2025-01-01",  # New Year
    "2025-01-09",  # national day of mourning, in no standard calendar
    "2025-07-04",  # Independence Day
    "2026-01-19",  # MLK Day
])
def test_market_holiday_returns_empty_not_an_error(engine, holiday):
    """Absence of a session is a valid answer (ARCHITECTURE.md 8.2)."""
    res = engine.get_ohlcv("SPY", holiday, holiday)
    assert res["rows"] == []
    assert res["total"] == 0


@pytest.mark.parametrize("weekend", [("2025-03-08", "2025-03-09"), ("2025-06-14", "2025-06-15")])
def test_weekend_returns_empty(engine, weekend):
    assert engine.get_ohlcv("SPY", *weekend)["rows"] == []


def test_full_range_returns_every_row(engine, spy):
    res = engine.get_ohlcv("SPY", "1900-01-01", "2100-01-01", limit=10_000)
    assert res["returned"] == len(R.load(str(spy)))


# --------------------------------------------------------------------------
# Validation (ARCHITECTURE.md 6.2)
# --------------------------------------------------------------------------


def test_start_after_end_is_rejected(engine):
    from queries import InvalidDateRange

    with pytest.raises(InvalidDateRange):
        engine.get_ohlcv("SPY", "2025-06-01", "2025-01-01")


@pytest.mark.parametrize("bad", [
    "2025-13-01", "2025-02-30", "01/01/2025", "2025-1-1",
    "yesterday", "", "2025", "2025-01-01T00:00:00Z", "١٤٤٦-٠١-٠١",
])
def test_malformed_dates_are_rejected(engine, bad):
    from queries import InvalidDateRange

    with pytest.raises(InvalidDateRange):
        engine.get_ohlcv("SPY", bad, "2025-12-31")


def test_unknown_symbol_raises_with_a_usable_message(engine):
    from catalog import SymbolNotFound

    with pytest.raises(SymbolNotFound) as exc:
        engine.get_ohlcv("APPL", "2025-01-01", "2025-01-31")
    assert "APPL" in str(exc.value)


def test_unknown_field_is_rejected(engine):
    with pytest.raises((ValueError, KeyError)):
        engine.get_ohlcv("SPY", "2025-01-01", "2025-01-31", fields=["Adj Close"])


@pytest.mark.parametrize("limit", [0, -1, -100])
def test_nonpositive_limit_is_rejected(engine, limit):
    with pytest.raises(ValueError):
        engine.get_ohlcv("SPY", "2025-01-01", "2025-01-31", limit=limit)


def test_limit_above_the_hard_maximum_is_capped_not_honoured(engine):
    """Resource exhaustion guard (ARCHITECTURE.md 10)."""
    res = engine.get_ohlcv("SPY", "1900-01-01", "2100-01-01", limit=10**9)
    assert res["returned"] <= 5000


# --------------------------------------------------------------------------
# Aggregation (ARCHITECTURE.md 9.4)
# --------------------------------------------------------------------------


def test_weekly_interval_aggregates_correctly(engine, spy):
    """Open of first bar, max high, min low, close of last, summed volume."""
    res = engine.get_ohlcv("SPY", "2025-01-06", "2025-01-10", interval="weekly")
    src = R.scan_window(str(spy), "2025-01-06", "2025-01-10")
    assert res["returned"] == 1
    row = res["rows"][0]
    assert row[1] == pytest.approx(float(src[0]["Open"]))
    assert row[2] == pytest.approx(max(float(r["High"]) for r in src))
    assert row[3] == pytest.approx(min(float(r["Low"]) for r in src))
    assert row[4] == pytest.approx(float(src[-1]["Close"]))
    assert row[5] == sum(int(float(r["Volume"])) for r in src)


def test_monthly_interval_reduces_row_count(engine):
    daily = engine.get_ohlcv("SPY", "2025-01-01", "2025-12-31", limit=5000)
    monthly = engine.get_ohlcv("SPY", "2025-01-01", "2025-12-31", interval="monthly")
    assert monthly["returned"] == 12
    assert daily["returned"] > 200


def test_partial_period_at_the_window_edge_is_flagged(engine):
    """Open question 2: partials are included and marked, never dropped."""
    res = engine.get_ohlcv("SPY", "2025-01-15", "2025-02-15", interval="monthly")
    assert res["rows"][0][0].startswith("2025-01")
    assert res.get("partial_periods")


def test_unknown_interval_is_rejected(engine):
    with pytest.raises(ValueError):
        engine.get_ohlcv("SPY", "2025-01-01", "2025-01-31", interval="fortnightly")


def test_daily_interval_still_honours_the_page_limit(engine):
    """'daily' is a no-op interval, not an aggregating one. Treating it as
    aggregating read the whole window and never re-applied the limit."""
    res = engine.get_ohlcv("SPY", "2024-01-01", "2026-12-31", interval="daily",
                           limit=3)
    assert res["returned"] == 3
    assert res["truncated"] is True
    assert res["next_cursor"]
