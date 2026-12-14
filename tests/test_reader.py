"""CsvReader: the byte-level seek primitives (ARCHITECTURE.md 4).

The property test in this module is the highest-value test in the suite. Every
performance claim in the design depends on the binary search being correct, and
the only trustworthy check is comparison against an obviously-correct scan.
"""

from __future__ import annotations

import random

import pytest

import reference as R
from conftest import SYMBOLS, requires_impl

pytestmark = requires_impl


def _reader(path):
    from reader import CsvReader

    return CsvReader(str(path))


def _dates_between(reader, start: str, end: str) -> list[str]:
    """Read a window through the reader and return just the dates."""
    a = reader.seek_ge(start)
    b = reader.seek_gt(end)
    return [row[0] for row in reader.iter_rows(a, b)]


# --------------------------------------------------------------------------
# Happy path
# --------------------------------------------------------------------------


def test_header_is_parsed_into_column_indices(basic_csv):
    r = _reader(basic_csv)
    assert r.columns["Date"] == 0
    assert r.columns["Close"] == 4
    assert r.columns["Volume"] == 5


def test_data_start_is_past_the_header(basic_csv):
    r = _reader(basic_csv)
    assert r.data_start == len("Date,Open,High,Low,Close,Volume\n")


def test_seek_ge_finds_an_exact_date(basic_csv):
    r = _reader(basic_csv)
    assert r.iter_rows(r.seek_ge("2025-01-06"), None).__next__()[0] == "2025-01-06"


def test_window_matches_oracle_on_a_simple_case(basic_csv):
    r = _reader(basic_csv)
    assert _dates_between(r, "2025-01-03", "2025-01-07") == [
        "2025-01-03", "2025-01-06", "2025-01-07"
    ]


def test_first_and_last_date(spy):
    r = _reader(spy)
    assert (r.first_date(), r.last_date()) == R.scan_coverage(str(spy))


# --------------------------------------------------------------------------
# Bound semantics (decision 4: the off-by-one that hides)
# --------------------------------------------------------------------------


def test_upper_bound_is_inclusive(basic_csv):
    """seek_gt, not seek_ge. Using the wrong one drops the last bar silently."""
    r = _reader(basic_csv)
    assert "2025-01-07" in _dates_between(r, "2025-01-02", "2025-01-07")


def test_lower_bound_is_inclusive(basic_csv):
    r = _reader(basic_csv)
    assert _dates_between(r, "2025-01-03", "2025-01-08")[0] == "2025-01-03"


def test_seek_ge_on_absent_date_lands_on_the_next_present_one(basic_csv):
    """2025-01-04 is a Saturday, so the next bar is Monday the 6th."""
    r = _reader(basic_csv)
    assert next(r.iter_rows(r.seek_ge("2025-01-04"), None))[0] == "2025-01-06"


def test_seek_gt_on_present_date_skips_it(basic_csv):
    r = _reader(basic_csv)
    assert next(r.iter_rows(r.seek_gt("2025-01-06"), None))[0] == "2025-01-07"


def test_seek_before_first_row_returns_data_start(basic_csv):
    r = _reader(basic_csv)
    assert r.seek_ge("1990-01-01") == r.data_start


def test_seek_after_last_row_returns_eof(basic_csv):
    r = _reader(basic_csv)
    assert r.seek_ge("2099-01-01") == basic_csv.stat().st_size


# --------------------------------------------------------------------------
# Degenerate files
# --------------------------------------------------------------------------


def test_single_row_file(single_row_csv):
    r = _reader(single_row_csv)
    assert _dates_between(r, "2025-01-01", "2025-12-31") == ["2025-01-02"]


def test_two_row_file_both_reachable(two_row_csv):
    r = _reader(two_row_csv)
    assert _dates_between(r, "2025-01-01", "2025-12-31") == ["2025-01-02", "2025-01-03"]
    assert _dates_between(r, "2025-01-03", "2025-01-03") == ["2025-01-03"]


def test_header_only_file_yields_nothing(header_only_csv):
    r = _reader(header_only_csv)
    assert _dates_between(r, "1990-01-01", "2099-12-31") == []


def test_zero_byte_file_is_rejected_cleanly(zero_byte_csv):
    """An empty file has no header. Must raise something typed, not IndexError."""
    from reader import MalformedFile

    with pytest.raises(MalformedFile):
        _reader(zero_byte_csv)


def test_row_without_trailing_newline_is_still_returned(no_trailing_newline_csv):
    r = _reader(no_trailing_newline_csv)
    assert _dates_between(r, "2025-01-01", "2025-12-31")[-1] == "2025-01-08"


def test_crlf_line_endings(crlf_csv):
    """A stray \\r in the last column silently breaks int() on Volume."""
    r = _reader(crlf_csv)
    rows = list(r.iter_rows(r.data_start, None))
    assert rows[0][0] == "2025-01-02"
    assert int(rows[0][5]) == 100


def test_bom_does_not_corrupt_the_first_column(bom_csv):
    r = _reader(bom_csv)
    assert "Date" in r.columns
    assert _dates_between(r, "2025-01-01", "2025-12-31")[0] == "2025-01-02"


def test_blank_lines_are_skipped(blank_line_csv):
    r = _reader(blank_line_csv)
    assert len(_dates_between(r, "2025-01-01", "2025-12-31")) == 5


def test_column_order_is_taken_from_the_header(reordered_columns_csv):
    """Never assume Date,O,H,L,C,V positionally."""
    r = _reader(reordered_columns_csv)
    assert r.columns["Close"] == 1
    assert r.columns["Volume"] == 6


# --------------------------------------------------------------------------
# Boundary snapping (4.2)
# --------------------------------------------------------------------------


def test_variable_row_widths_do_not_break_seeking(wide_variance_csv):
    """Rows span ~30 to ~120 bytes. Record arithmetic fails only here."""
    r = _reader(wide_variance_csv)
    every = _dates_between(r, "2025-01-01", "2025-12-31")
    assert len(every) == 7
    for d in every:
        assert _dates_between(r, d, d) == [d], f"failed to isolate {d}"


@pytest.mark.parametrize("target", [
    "2025-01-02", "2025-01-03", "2025-01-06", "2025-01-07",
    "2025-01-08", "2025-01-09", "2025-01-10",
])
def test_every_row_is_individually_addressable(wide_variance_csv, target):
    r = _reader(wide_variance_csv)
    assert _dates_between(r, target, target) == [target]


# --------------------------------------------------------------------------
# Counting (9.3)
# --------------------------------------------------------------------------


@pytest.mark.parametrize("start,end", [
    ("2025-01-01", "2025-12-31"), ("2025-01-03", "2025-01-07"),
    ("2025-01-06", "2025-01-06"), ("2030-01-01", "2030-12-31"),
])
def test_count_rows_matches_oracle(basic_csv, start, end):
    r = _reader(basic_csv)
    n = r.count_rows(r.seek_ge(start), r.seek_gt(end))
    assert n == R.scan_count(str(basic_csv), start, end)


def test_count_does_not_parse(dense_csv):
    r = _reader(dense_csv)
    assert r.count_rows(r.data_start, None) == 400


# --------------------------------------------------------------------------
# The property test (ARCHITECTURE.md 16.2)
# --------------------------------------------------------------------------


@pytest.mark.parametrize("symbol", SYMBOLS)
def test_binary_search_equals_linear_scan_over_random_windows(data_dir, symbol):
    """The oracle test. Randomised windows, byte-identical results required.

    Inputs deliberately include weekends, holidays, dates outside coverage and
    dates landing exactly on row boundaries.
    """
    import datetime as dt

    path = data_dir / f"{symbol}.csv"
    r = _reader(path)
    rng = random.Random(f"seed-{symbol}")
    lo, hi = dt.date(2024, 6, 1), dt.date(2026, 9, 1)
    span = (hi - lo).days

    for _ in range(300):
        a = lo + dt.timedelta(days=rng.randrange(span))
        b = a + dt.timedelta(days=rng.choice([0, 1, 3, 7, 30, 120, 400]))
        start, end = a.isoformat(), b.isoformat()
        expected = [row["Date"] for row in R.scan_window(str(path), start, end)]
        assert _dates_between(r, start, end) == expected, f"{symbol} {start}..{end}"


@pytest.mark.parametrize("symbol", SYMBOLS)
def test_every_real_date_is_individually_addressable(data_dir, symbol):
    """Exhaustive, not sampled: all 499 rows of every file."""
    path = data_dir / f"{symbol}.csv"
    r = _reader(path)
    for row in R.load(str(path)):
        d = row["Date"]
        assert _dates_between(r, d, d) == [d]


def test_full_file_window_returns_every_row(spy):
    r = _reader(spy)
    assert len(_dates_between(r, "1990-01-01", "2099-12-31")) == len(R.load(str(spy)))


# --------------------------------------------------------------------------
# Probe budget: proves the seek is logarithmic (17.4)
# --------------------------------------------------------------------------


def test_probe_count_is_logarithmic_not_linear(dense_csv):
    """400 rows must cost roughly log2(bytes) probes, not 400.

    If boundary snapping regresses into a scan this is the test that notices.
    """
    r = _reader(dense_csv)
    r.seek_ge("2025-01-15")
    assert r.last_probe_count < 50, f"{r.last_probe_count} probes suggests a scan"


def test_probe_count_grows_slowly_with_file_size(basic_csv, dense_csv):
    small, large = _reader(basic_csv), _reader(dense_csv)
    small.seek_ge("2025-01-06")
    large.seek_ge("2025-01-06")
    assert large.last_probe_count <= small.last_probe_count + 12


# --------------------------------------------------------------------------
# Sortedness precondition (4.4)
# --------------------------------------------------------------------------


def test_unsorted_file_is_detected_by_verify(unsorted_csv):
    r = _reader(unsorted_csv)
    assert r.verify_sorted() is False


def test_sorted_file_passes_verify(basic_csv, spy):
    assert _reader(basic_csv).verify_sorted() is True
    assert _reader(spy).verify_sorted() is True


def test_reader_close_releases_the_mapping(basic_csv):
    r = _reader(basic_csv)
    r.close()
    r.close()  # idempotent: eviction may race a caller
