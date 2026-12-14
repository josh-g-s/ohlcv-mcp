"""get_sma: rolling average over a bar-counted lookback (ARCHITECTURE.md 7.3, 8.3).

The two properties that matter, and that a naive implementation gets wrong:

* the lookback reaches back BEFORE the requested window start;
* the period counts BARS, not calendar days, so gaps are irrelevant.
"""

from __future__ import annotations

import pytest

import reference as R
from conftest import SYMBOLS, requires_impl

pytestmark = requires_impl


def _values(res):
    return [row[1] for row in res["rows"]]


# --------------------------------------------------------------------------
# Happy path
# --------------------------------------------------------------------------


@pytest.mark.parametrize("period", [2, 3, 5, 10, 20, 50, 200])
def test_matches_the_oracle_across_periods(engine, spy, period):
    got = engine.get_sma("SPY", period, start="2025-06-01", end="2025-09-30")
    exp = R.scan_sma(str(spy), period, "2025-06-01", "2025-09-30")
    assert [r[0] for r in got["rows"]] == [d for d, _ in exp]
    for (_, a), (_, b) in zip(got["rows"], exp):
        assert a == pytest.approx(b) if b is not None else a is None


@pytest.mark.parametrize("symbol", SYMBOLS)
def test_matches_the_oracle_for_every_symbol(engine, data_dir, symbol):
    got = engine.get_sma(symbol, 20, start="2025-06-01", end="2025-07-31")
    exp = R.scan_sma(str(data_dir / f"{symbol}.csv"), 20, "2025-06-01", "2025-07-31")
    for (_, a), (_, b) in zip(got["rows"], exp):
        assert a == pytest.approx(b)


@pytest.mark.parametrize("field", ["Open", "High", "Low", "Close", "Volume"])
def test_works_on_every_field(engine, spy, field):
    got = engine.get_sma("SPY", 10, start="2025-06-01", end="2025-06-30", field=field)
    exp = R.scan_sma(str(spy), 10, "2025-06-01", "2025-06-30", field)
    for (_, a), (_, b) in zip(got["rows"], exp):
        assert a == pytest.approx(b)


def test_defaults_to_close(engine, spy):
    a = _values(engine.get_sma("SPY", 10, start="2025-06-02", end="2025-06-30"))
    b = _values(engine.get_sma("SPY", 10, start="2025-06-02", end="2025-06-30", field="Close"))
    assert a == b


def test_hand_checked_values(make_engine, basic_csv):
    """Closes 11,12,13,14,15. SMA(3) is None,None,12,13,14."""
    got = make_engine(basic_csv.parent).get_sma("BASIC", 3, start="2025-01-02", end="2025-01-08")
    assert _values(got) == [None, None, 12.0, 13.0, 14.0]


# --------------------------------------------------------------------------
# The lookback crosses the window start (ARCHITECTURE.md 7.3)
# --------------------------------------------------------------------------


def test_lookback_reaches_before_the_window(make_engine, basic_csv):
    """Asking only for the last day still requires the two before it."""
    got = make_engine(basic_csv.parent).get_sma("BASIC", 3, start="2025-01-08", end="2025-01-08")
    assert _values(got) == [14.0]


def test_single_day_window_equals_the_same_day_in_a_wide_window(engine):
    wide = engine.get_sma("SPY", 20, start="2025-01-01", end="2025-12-31")
    narrow = engine.get_sma("SPY", 20, start="2025-06-16", end="2025-06-16")
    target = [v for d, v in ((r[0], r[1]) for r in wide["rows"]) if d == "2025-06-16"]
    assert narrow["rows"][0][1] == pytest.approx(target[0])


def test_window_start_within_period_of_file_start_yields_nulls(engine):
    """First 19 bars of the file have no SMA(20). Null, not a short average."""
    got = engine.get_sma("SPY", 20, start="2024-07-22", end="2024-08-30")
    assert _values(got)[:19] == [None] * 19
    assert _values(got)[19] is not None


def test_insufficient_history_never_produces_a_short_average(engine, spy):
    """The failure mode this guards: a 6-bar mean labelled SMA(20)."""
    got = engine.get_sma("SPY", 20, start="2024-07-22", end="2024-07-26")
    assert all(v is None for v in _values(got))


# --------------------------------------------------------------------------
# Bars, not calendar days (ARCHITECTURE.md 8.3)
# --------------------------------------------------------------------------


def test_period_counts_bars_across_a_five_week_gap(make_engine, big_gap_csv):
    got = make_engine(big_gap_csv.parent).get_sma("GAP", 3, start="2025-02-10", end="2025-02-10")
    assert got["rows"][0][1] == pytest.approx((12.0 + 11.0 + 51.0) / 3)


def test_period_counts_bars_across_market_holidays(engine, spy):
    """The window spans Thanksgiving and Christmas. Bar counting is unaffected."""
    got = engine.get_sma("SPY", 10, start="2024-11-25", end="2025-01-10")
    exp = R.scan_sma(str(spy), 10, "2024-11-25", "2025-01-10")
    for (_, a), (_, b) in zip(got["rows"], exp):
        assert a == pytest.approx(b)


def test_result_dates_contain_no_synthesized_sessions(engine):
    """Never invents a bar for a closed market (8.2)."""
    got = engine.get_sma("SPY", 5, start="2024-12-20", end="2025-01-05")
    assert "2024-12-25" not in [r[0] for r in got["rows"]]
    assert "2025-01-01" not in [r[0] for r in got["rows"]]


# --------------------------------------------------------------------------
# Degenerate periods
# --------------------------------------------------------------------------


def test_period_one_equals_the_raw_field(engine, spy):
    got = engine.get_sma("SPY", 1, start="2025-01-02", end="2025-01-31")
    exp = R.scan_window(str(spy), "2025-01-02", "2025-01-31")
    for row, e in zip(got["rows"], exp):
        assert row[1] == pytest.approx(float(e["Close"]))


def test_period_longer_than_the_file_is_all_null_with_a_reason(engine):
    got = engine.get_sma("SPY", 10_000, start="2025-01-01", end="2025-01-31")
    assert all(v is None for v in _values(got))
    assert got.get("note")


@pytest.mark.parametrize("period", [0, -1, -20])
def test_nonpositive_period_is_rejected(engine, period):
    with pytest.raises(ValueError):
        engine.get_sma("SPY", period, start="2025-01-01", end="2025-01-31")


def test_absurd_period_is_rejected_before_doing_work(engine):
    """Resource guard (ARCHITECTURE.md 10)."""
    with pytest.raises(ValueError):
        engine.get_sma("SPY", 10**9, start="2025-01-01", end="2025-01-31")


def test_non_integer_period_is_rejected(engine):
    with pytest.raises((ValueError, TypeError)):
        engine.get_sma("SPY", 20.5, start="2025-01-01", end="2025-01-31")


# --------------------------------------------------------------------------
# Numerical behaviour (ARCHITECTURE.md 7.3, float drift)
# --------------------------------------------------------------------------


def test_rolling_sum_agrees_with_recomputation_over_a_long_series(make_engine, dense_csv):
    """Add/subtract accumulates error. Over 400 bars it must not have drifted."""
    got = make_engine(dense_csv.parent).get_sma("DENSE", 50, start="2024-01-01", end="2025-12-31")
    exp = R.scan_sma(str(dense_csv), 50, "2024-01-01", "2025-12-31")
    for (_, a), (_, b) in zip(got["rows"], exp):
        if b is None:
            assert a is None
        else:
            assert a == pytest.approx(b, rel=1e-12)


def test_extreme_magnitudes_do_not_destroy_precision(make_engine, wide_variance_csv):
    got = make_engine(wide_variance_csv.parent).get_sma(
        "WIDE", 3, start="2025-01-01", end="2025-12-31"
    )
    exp = R.scan_sma(str(wide_variance_csv), 3, "2025-01-01", "2025-12-31")
    for (_, a), (_, b) in zip(got["rows"], exp):
        if b is not None:
            assert a == pytest.approx(b, rel=1e-9)


def test_defaults_to_full_coverage_when_no_window_given(engine, spy):
    got = engine.get_sma("SPY", 20, limit=5000)
    assert got["total"] == len(R.load(str(spy)))
