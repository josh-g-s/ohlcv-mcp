"""Gap handling and data-quality defence (ARCHITECTURE.md 8).

The governing rule under test: the file is the source of truth for which sessions
exist. Nothing is ever synthesized.
"""

from __future__ import annotations

import pytest

from conftest import SYMBOLS, requires_impl

pytestmark = requires_impl


# --------------------------------------------------------------------------
# Structural absence is not a gap (8.1)
# --------------------------------------------------------------------------


@pytest.mark.parametrize("symbol", SYMBOLS)
def test_no_gaps_reported_for_clean_corpus_data(engine, symbol):
    """Every absence in the corpus is a weekend or holiday. None should flag."""
    res = engine.get_ohlcv(symbol, "2024-07-22", "2026-07-17", limit=5000)
    assert res["gaps"] == []


def test_a_long_holiday_weekend_does_not_flag(engine):
    """Thu 2026-07-02 to Mon 2026-07-06 is four calendar days, under threshold."""
    res = engine.get_ohlcv("SPY", "2026-06-29", "2026-07-10")
    assert res["gaps"] == []


def test_thanksgiving_week_does_not_flag(engine):
    assert engine.get_ohlcv("SPY", "2024-11-25", "2024-12-02")["gaps"] == []


# --------------------------------------------------------------------------
# True gaps are surfaced, never filled (8.2, 8.4)
# --------------------------------------------------------------------------


def test_a_five_week_hole_is_reported(make_engine, big_gap_csv):
    res = make_engine(big_gap_csv.parent).get_ohlcv("GAP", "2025-01-01", "2025-12-31")
    assert len(res["gaps"]) == 1
    g = res["gaps"][0]
    assert g["after"] == "2025-01-03" and g["before"] == "2025-02-10"


def test_gap_report_includes_a_magnitude(make_engine, big_gap_csv):
    g = make_engine(big_gap_csv.parent).get_ohlcv("GAP", "2025-01-01", "2025-12-31")["gaps"][0]
    assert g["calendar_days"] == 38


def test_rows_are_never_synthesized_for_a_gap(make_engine, big_gap_csv):
    """The single most important assertion in this module."""
    res = make_engine(big_gap_csv.parent).get_ohlcv("GAP", "2025-01-01", "2025-12-31")
    assert [r[0] for r in res["rows"]] == [
        "2025-01-02", "2025-01-03", "2025-02-10", "2025-02-11"
    ]


def test_no_forward_fill_anywhere_in_a_window(engine):
    """A returned window contains only dates that exist in the file."""
    import reference as R

    res = engine.get_ohlcv("SPY", "2024-12-20", "2025-01-10")
    actual = {r["Date"] for r in R.load("data/SPY.csv")}
    assert all(row[0] in actual for row in res["rows"])


def test_gap_threshold_is_configurable(make_engine, big_gap_csv):
    """Different exchanges need different tolerances (8.5)."""
    eng = make_engine(big_gap_csv.parent, gap_threshold_days=60)
    assert eng.get_ohlcv("GAP", "2025-01-01", "2025-12-31")["gaps"] == []


def test_gaps_reported_only_for_the_requested_window(make_engine, big_gap_csv):
    """A window that ends before the hole must not mention it."""
    res = make_engine(big_gap_csv.parent).get_ohlcv("GAP", "2025-01-01", "2025-01-31")
    assert res["gaps"] == []


def test_sma_response_carries_gap_context(make_engine, big_gap_csv):
    """An average spanning a discontinuity should say so (8.4)."""
    res = make_engine(big_gap_csv.parent).get_sma("GAP", 3, start="2025-02-10", end="2025-02-11")
    assert res["gaps"]


# --------------------------------------------------------------------------
# Malformed data (8.6)
# --------------------------------------------------------------------------


def test_empty_field_yields_null_not_a_crash(make_engine, empty_field_csv):
    """float("") raises. One bad cell must not kill the whole query."""
    res = make_engine(empty_field_csv.parent).get_ohlcv("EMPTYFIELD", "2025-01-01", "2025-12-31")
    bad = [r for r in res["rows"] if r[0] == "2025-01-06"][0]
    assert bad[4] is None
    assert res["returned"] == 5


def test_malformed_rows_are_flagged_in_the_response(make_engine, empty_field_csv):
    res = make_engine(empty_field_csv.parent).get_ohlcv("EMPTYFIELD", "2025-01-01", "2025-12-31")
    assert res.get("malformed_rows")


def test_nan_does_not_poison_extrema(make_engine, nan_field_csv):
    """float('NaN') compares false against everything and silently wins or loses."""
    got = make_engine(nan_field_csv.parent).get_extrema(
        "NAN", "2025-01-01", "2025-12-31", field="High"
    )
    assert got["max"] == pytest.approx(16.0)
    assert got["max"] == got["max"]  # not NaN


def test_nan_is_excluded_from_sma(make_engine, nan_field_csv):
    res = make_engine(nan_field_csv.parent).get_sma(
        "NAN", 2, start="2025-01-01", end="2025-12-31", field="High"
    )
    assert not any(v != v for v in (r[1] for r in res["rows"]) if v is not None)


def test_duplicate_dates_resolve_last_wins_and_are_flagged(make_engine, duplicate_dates_csv):
    res = make_engine(duplicate_dates_csv.parent).get_ohlcv("DUP", "2025-01-03", "2025-01-03")
    assert res["returned"] == 1
    assert res["rows"][0][4] == pytest.approx(99.0)
    assert res.get("duplicate_dates")


def test_zero_volume_is_valid_data_not_an_error(make_engine, tmp_path):
    """An illiquid session legitimately trades nothing."""
    p = tmp_path / "ILLIQ.csv"
    p.write_text("Date,Open,High,Low,Close,Volume\n2025-01-02,1,1,1,1,0\n")
    res = make_engine(tmp_path).get_ohlcv("ILLIQ", "2025-01-01", "2025-12-31")
    assert res["rows"][0][5] == 0
    assert not res.get("malformed_rows")


def test_coverage_is_reported_so_mismatches_are_visible(engine):
    """Cross-symbol comparison over unaligned windows is misleading (8.6)."""
    for s in engine.list_symbols()["symbols"]:
        assert s["first"] and s["last"]


# --------------------------------------------------------------------------
# Aggregation does not manufacture gaps (8.4)
# --------------------------------------------------------------------------


@pytest.mark.parametrize("interval", ["weekly", "monthly"])
def test_period_boundaries_are_not_reported_as_gaps(engine, interval):
    """Consecutive weekly bars sit 7 days apart and monthly bars ~30 by
    construction. Measuring the threshold against period dates flagged every
    boundary as a discontinuity and told the model a clean corpus was full of
    holes."""
    res = engine.get_ohlcv("SPY", "2025-01-01", "2025-12-31", interval=interval,
                           limit=5000)
    assert res["returned"] > 1
    assert res["gaps"] == []


def test_a_real_hole_survives_aggregation(make_engine, big_gap_csv):
    """The five-week hole spans two monthly periods, so the aggregated bars are
    adjacent. The gap is still reported, measured across the sessions behind
    them."""
    res = make_engine(big_gap_csv.parent).get_ohlcv(
        "GAP", "2025-01-01", "2025-12-31", interval="monthly")
    assert res["returned"] == 2
    assert len(res["gaps"]) == 1
    g = res["gaps"][0]
    assert (g["after"], g["before"], g["calendar_days"]) == ("2025-01-03", "2025-02-10", 38)
