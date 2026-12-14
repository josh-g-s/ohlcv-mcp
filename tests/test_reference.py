"""Tests for the oracle itself, plus assumptions about the provided corpus.

Everything here runs without ``src/``. If the oracle is wrong, every property test
that trusts it is worthless, so it gets its own hand-checked expectations.
"""

from __future__ import annotations

import datetime as dt

import pytest

import reference as R
from conftest import CORPUS_FIRST, CORPUS_LAST, CORPUS_ROWS, SYMBOLS


# --------------------------------------------------------------------------
# Oracle correctness, against hand-derived values
# --------------------------------------------------------------------------


def test_window_is_inclusive_at_both_ends(basic_csv):
    rows = R.scan_window(str(basic_csv), "2025-01-03", "2025-01-07")
    assert [r["Date"] for r in rows] == ["2025-01-03", "2025-01-06", "2025-01-07"]


def test_window_single_day(basic_csv):
    assert len(R.scan_window(str(basic_csv), "2025-01-06", "2025-01-06")) == 1


def test_window_on_absent_weekend_day_is_empty(basic_csv):
    """2025-01-04 is a Saturday. Absent, and correctly so."""
    assert R.scan_window(str(basic_csv), "2025-01-04", "2025-01-05") == []


def test_extrema_hand_checked(basic_csv):
    e = R.scan_extrema(str(basic_csv), "2025-01-02", "2025-01-08", "High")
    assert e["max"] == 16.0 and e["max_date"] == "2025-01-08"
    assert e["min"] == 12.0 and e["min_date"] == "2025-01-02"
    assert e["bars_examined"] == 5


def test_extrema_ties_resolve_to_earliest_date(tmp_path):
    p = tmp_path / "TIE.csv"
    p.write_text(
        "Date,Open,High,Low,Close,Volume\n"
        "2025-01-02,1,5.0,1,1,10\n"
        "2025-01-03,1,5.0,1,1,10\n"
    )
    e = R.scan_extrema(str(p), "2025-01-01", "2025-12-31", "High")
    assert e["max_date"] == "2025-01-02"


def test_extrema_empty_window_is_none(basic_csv):
    assert R.scan_extrema(str(basic_csv), "2030-01-01", "2030-12-31", "Close") is None


def test_sma_hand_checked(basic_csv):
    """Closes are 11,12,13,14,15. SMA(3) at row 3 is (11+12+13)/3 = 12."""
    got = R.scan_sma(str(basic_csv), 3, "2025-01-02", "2025-01-08")
    assert got == [
        ("2025-01-02", None),
        ("2025-01-03", None),
        ("2025-01-06", 12.0),
        ("2025-01-07", 13.0),
        ("2025-01-08", 14.0),
    ]


def test_sma_reaches_back_before_the_window(basic_csv):
    """The defining edge case (ARCHITECTURE.md 7.3).

    Asking only for 2025-01-08 still requires the two bars preceding it.
    """
    got = R.scan_sma(str(basic_csv), 3, "2025-01-08", "2025-01-08")
    assert got == [("2025-01-08", 14.0)]


def test_sma_period_one_is_the_raw_field(basic_csv):
    got = R.scan_sma(str(basic_csv), 1, "2025-01-02", "2025-01-08")
    assert [v for _, v in got] == [11.0, 12.0, 13.0, 14.0, 15.0]


def test_sma_period_longer_than_file_is_all_none(basic_csv):
    got = R.scan_sma(str(basic_csv), 99, "2025-01-02", "2025-01-08")
    assert all(v is None for _, v in got)


def test_sma_rejects_zero_period(basic_csv):
    with pytest.raises(ValueError):
        R.scan_sma(str(basic_csv), 0, "2025-01-02", "2025-01-08")


def test_sma_counts_bars_not_calendar_days(big_gap_csv):
    """Across a five-week hole, SMA(3) still averages three BARS (8.3)."""
    got = R.scan_sma(str(big_gap_csv), 3, "2025-02-10", "2025-02-10")
    assert got[0][1] == pytest.approx((12.0 + 11.0 + 51.0) / 3)


def test_gap_detection_threshold(big_gap_csv, basic_csv):
    assert len(R.scan_gaps(str(big_gap_csv), threshold_days=5)) == 1
    assert R.scan_gaps(str(basic_csv), threshold_days=5) == []


def test_oracle_tolerates_bom(bom_csv):
    """utf-8-sig, so the first column is 'Date' and not '\\ufeffDate'."""
    assert len(R.scan_window(str(bom_csv), "2025-01-01", "2025-12-31")) == 5


def test_oracle_skips_blank_lines(blank_line_csv):
    assert len(R.scan_window(str(blank_line_csv), "2025-01-01", "2025-12-31")) == 5


def test_oracle_reads_row_without_trailing_newline(no_trailing_newline_csv):
    rows = R.scan_window(str(no_trailing_newline_csv), "2025-01-01", "2025-12-31")
    assert rows[-1]["Date"] == "2025-01-08"


# --------------------------------------------------------------------------
# Corpus assumptions
#
# The design in ARCHITECTURE.md rests on these being true. If the data is swapped
# for something that violates them, this fails loudly rather than letting the
# binary search return quietly wrong answers.
# --------------------------------------------------------------------------


@pytest.mark.parametrize("symbol", SYMBOLS)
def test_corpus_file_exists_and_has_expected_shape(data_dir, symbol):
    rows = R.load(str(data_dir / f"{symbol}.csv"))
    assert len(rows) == CORPUS_ROWS
    assert rows[0]["Date"] == CORPUS_FIRST
    assert rows[-1]["Date"] == CORPUS_LAST


@pytest.mark.parametrize("symbol", SYMBOLS)
def test_corpus_is_date_ascending(data_dir, symbol):
    """The binary search precondition (ARCHITECTURE.md 4.4, 2.2)."""
    dates = [r["Date"] for r in R.load(str(data_dir / f"{symbol}.csv"))]
    assert dates == sorted(dates)


@pytest.mark.parametrize("symbol", SYMBOLS)
def test_corpus_has_no_duplicate_dates(data_dir, symbol):
    dates = [r["Date"] for r in R.load(str(data_dir / f"{symbol}.csv"))]
    assert len(dates) == len(set(dates))


@pytest.mark.parametrize("symbol", SYMBOLS)
def test_corpus_iso_dates_sort_lexicographically(data_dir, symbol):
    """Byte comparison must equal chronological comparison (2.1).

    This is the property the whole seek mechanism depends on.
    """
    dates = [r["Date"] for r in R.load(str(data_dir / f"{symbol}.csv"))]
    assert sorted(dates) == sorted(dates, key=dt.date.fromisoformat)


@pytest.mark.parametrize("symbol", SYMBOLS)
def test_corpus_fields_all_parse(data_dir, symbol):
    for r in R.load(str(data_dir / f"{symbol}.csv")):
        for f in R.OHLCV_FIELDS:
            assert r[f] not in ("", None)
            float(r[f])


@pytest.mark.parametrize("symbol", SYMBOLS)
def test_corpus_ohlc_relationships_hold(data_dir, symbol):
    """High is the high and Low is the low. Cheap sanity on the feed itself."""
    for r in R.load(str(data_dir / f"{symbol}.csv")):
        o, h, l, c = (float(r[k]) for k in ("Open", "High", "Low", "Close"))
        assert l <= o <= h, r["Date"]
        assert l <= c <= h, r["Date"]


@pytest.mark.parametrize("symbol", SYMBOLS)
def test_corpus_has_no_gaps_above_threshold(data_dir, symbol):
    """Every absence in this corpus is a weekend or holiday (8.1).

    Longest real gap is 4 calendar days (a holiday long weekend), so a threshold
    of 5 produces no false positives here.
    """
    assert R.scan_gaps(str(data_dir / f"{symbol}.csv"), threshold_days=5) == []


def test_corpus_symbols_share_a_trading_calendar(data_dir):
    """All six carry identical date sets, so cross-symbol windows align."""
    sets = {s: {r["Date"] for r in R.load(str(data_dir / f"{s}.csv"))} for s in SYMBOLS}
    ref = sets["SPY"]
    for s, v in sets.items():
        assert v == ref, f"{s} has a different calendar to SPY"


def test_corpus_rows_are_variable_width(data_dir):
    """Justifies boundary snapping over record arithmetic (2.3, 4.2)."""
    widths = {len(line) for line in (data_dir / "SPY.csv").read_bytes().split(b"\n") if line}
    assert len(widths) > 1, "fixed-width rows would permit a different design"
