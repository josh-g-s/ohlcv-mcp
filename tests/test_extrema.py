"""get_extrema: max and min over a window (ARCHITECTURE.md 7.2)."""

from __future__ import annotations

import pytest

import reference as R
from conftest import SYMBOLS, requires_impl

pytestmark = requires_impl

FIELDS = ["Open", "High", "Low", "Close", "Volume"]


# --------------------------------------------------------------------------
# Happy path
# --------------------------------------------------------------------------


@pytest.mark.parametrize("field", FIELDS)
def test_matches_the_oracle_for_every_field(engine, spy, field):
    got = engine.get_extrema("SPY", "2025-01-01", "2025-03-31", field=field)
    exp = R.scan_extrema(str(spy), "2025-01-01", "2025-03-31", field)
    assert got["max"] == pytest.approx(exp["max"])
    assert got["min"] == pytest.approx(exp["min"])
    assert got["max_date"] == exp["max_date"]
    assert got["min_date"] == exp["min_date"]


@pytest.mark.parametrize("symbol", SYMBOLS)
def test_matches_the_oracle_for_every_symbol(engine, data_dir, symbol):
    got = engine.get_extrema(symbol, "2025-01-01", "2025-12-31", field="Close")
    exp = R.scan_extrema(str(data_dir / f"{symbol}.csv"), "2025-01-01", "2025-12-31", "Close")
    assert got["max"] == pytest.approx(exp["max"])
    assert got["min"] == pytest.approx(exp["min"])


def test_reports_the_date_of_each_extreme(engine):
    """An agent asking for the high almost always needs when (6.3)."""
    got = engine.get_extrema("SPY", "2025-01-01", "2025-01-31", field="High")
    assert got["max_date"] == "2025-01-24"
    assert got["min_date"] == "2025-01-13"


def test_reports_bars_examined(engine):
    """Distinguishes a max over 3 bars from one over 250 (6.3)."""
    got = engine.get_extrema("SPY", "2025-01-01", "2025-01-31", field="Close")
    assert got["bars_examined"] == 20


def test_both_extremes_returned_even_when_one_is_requested(engine):
    """The second is free during the single pass (7.2)."""
    got = engine.get_extrema("SPY", "2025-01-01", "2025-01-31", field="Close", kind="max")
    assert "max" in got and "min" in got


def test_full_range(engine, spy):
    got = engine.get_extrema("SPY", "1900-01-01", "2100-01-01", field="High")
    exp = R.scan_extrema(str(spy), "1900-01-01", "2100-01-01", "High")
    assert got["max"] == pytest.approx(exp["max"])
    assert got["bars_examined"] == len(R.load(str(spy)))


# --------------------------------------------------------------------------
# Edge cases
# --------------------------------------------------------------------------


def test_single_bar_window_max_equals_min_only_if_the_field_says_so(engine, spy):
    got = engine.get_extrema("SPY", "2025-03-04", "2025-03-04", field="Close")
    assert got["bars_examined"] == 1
    assert got["max"] == got["min"] == pytest.approx(
        float(R.scan_window(str(spy), "2025-03-04", "2025-03-04")[0]["Close"])
    )


def test_empty_window_returns_nulls_not_an_exception(engine):
    """A holiday-only window has no bars. That is an answer, not a failure (8.2)."""
    got = engine.get_extrema("SPY", "2025-07-04", "2025-07-04", field="Close")
    assert got["max"] is None and got["min"] is None
    assert got["bars_examined"] == 0


def test_window_outside_coverage_returns_nulls(engine):
    got = engine.get_extrema("SPY", "2000-01-01", "2000-12-31", field="Close")
    assert got["max"] is None and got["bars_examined"] == 0


def test_ties_resolve_to_the_earliest_date(engine, make_engine, tmp_path):
    p = tmp_path / "TIE.csv"
    p.write_text(
        "Date,Open,High,Low,Close,Volume\n"
        "2025-01-02,1,5.0,1,1,10\n"
        "2025-01-03,1,5.0,1,1,10\n"
        "2025-01-06,1,4.0,1,1,10\n"
    )
    got = make_engine(tmp_path).get_extrema("TIE", "2025-01-01", "2025-12-31", field="High")
    assert got["max_date"] == "2025-01-02"


def test_volume_extrema_are_integers(engine):
    got = engine.get_extrema("SPY", "2025-01-01", "2025-01-31", field="Volume")
    assert isinstance(got["max"], int) and isinstance(got["min"], int)


def test_extrema_is_never_paginated(engine):
    """A reduction returns one value regardless of window size (9.5)."""
    got = engine.get_extrema("SPY", "1900-01-01", "2100-01-01", field="Close")
    assert "next_cursor" not in got


def test_start_after_end_is_rejected(engine):
    from queries import InvalidDateRange

    with pytest.raises(InvalidDateRange):
        engine.get_extrema("SPY", "2025-06-01", "2025-01-01", field="Close")


def test_unknown_field_is_rejected(engine):
    with pytest.raises((ValueError, KeyError)):
        engine.get_extrema("SPY", "2025-01-01", "2025-01-31", field="Vwap")


def test_high_is_never_below_low_over_any_window(engine):
    """Cross-field sanity: max High must dominate min Low."""
    hi = engine.get_extrema("SPY", "2025-01-01", "2025-12-31", field="High")
    lo = engine.get_extrema("SPY", "2025-01-01", "2025-12-31", field="Low")
    assert hi["max"] >= lo["min"]


def test_extremes_render_identically_to_the_same_bar_from_get_ohlcv(engine):
    """754.95 from one tool and 754.9500122070312 from the other is the same
    stored number twice. Extrema returns feed values, so it rounds like any other
    feed value (2.4)."""
    ex = engine.get_extrema("SPY", "2025-01-01", "2025-12-31", field="Close")
    bars = engine.get_ohlcv("SPY", "2025-01-01", "2025-12-31", fields=["Close"],
                            limit=5000)
    close_on = dict(bars["rows"])
    assert ex["max"] == close_on[ex["max_date"]]
    assert ex["min"] == close_on[ex["min_date"]]


def test_volume_extremes_stay_integers(engine):
    ex = engine.get_extrema("SPY", "2025-01-01", "2025-12-31", field="Volume")
    assert isinstance(ex["max"], int) and isinstance(ex["min"], int)
