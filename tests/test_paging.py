"""Cursor paging and response sizing (ARCHITECTURE.md 9).

The invariant that matters: concatenating every page must equal the unpaged
result exactly. No duplicates at boundaries, no dropped rows, no reordering.
"""

from __future__ import annotations

import base64
import json

import pytest

import reference as R
from conftest import requires_impl

pytestmark = requires_impl


def _drain(engine, method="get_ohlcv", limit=7, **kwargs):
    """Page through to exhaustion, returning all rows and the page count."""
    rows, cursor, pages = [], None, 0
    while True:
        res = getattr(engine, method)(cursor=cursor, limit=limit, **kwargs)
        rows.extend(res["rows"])
        pages += 1
        cursor = res.get("next_cursor")
        if not cursor:
            return rows, pages, res
        assert pages < 500, "pagination failed to terminate"


# --------------------------------------------------------------------------
# The core invariant
# --------------------------------------------------------------------------


def test_paged_traversal_equals_the_unpaged_result(engine, spy):
    paged, pages, _ = _drain(engine, symbol="SPY", start="2025-01-01", end="2025-12-31")
    whole = engine.get_ohlcv("SPY", "2025-01-01", "2025-12-31", limit=5000)["rows"]
    assert paged == whole
    assert pages > 1


def test_no_duplicates_across_page_boundaries(engine):
    paged, _, _ = _drain(engine, symbol="SPY", start="2025-01-01", end="2025-12-31", limit=3)
    dates = [r[0] for r in paged]
    assert len(dates) == len(set(dates))


def test_no_rows_are_skipped(engine, spy):
    paged, _, _ = _drain(engine, symbol="SPY", start="2025-01-01", end="2025-06-30", limit=5)
    expected = [r["Date"] for r in R.scan_window(str(spy), "2025-01-01", "2025-06-30")]
    assert [r[0] for r in paged] == expected


@pytest.mark.parametrize("limit", [1, 2, 3, 7, 19, 20, 21, 499, 500])
def test_invariant_holds_at_every_page_size(engine, spy, limit):
    """Page sizes around and on the exact row count are where off-by-ones live."""
    paged, _, _ = _drain(engine, symbol="SPY", start="2025-01-01", end="2025-01-31", limit=limit)
    expected = [r["Date"] for r in R.scan_window(str(spy), "2025-01-01", "2025-01-31")]
    assert [r[0] for r in paged] == expected


def test_sma_pages_identically(engine, spy):
    paged, _, _ = _drain(engine, method="get_sma", symbol="SPY", period=20,
                         start="2025-01-01", end="2025-12-31", limit=11)
    whole = engine.get_sma("SPY", 20, start="2025-01-01", end="2025-12-31", limit=5000)["rows"]
    assert paged == whole


# --------------------------------------------------------------------------
# Envelope
# --------------------------------------------------------------------------


def test_truncated_flag_is_set_only_when_more_remains(engine):
    partial = engine.get_ohlcv("SPY", "2025-01-01", "2025-12-31", limit=5)
    assert partial["truncated"] is True and partial["next_cursor"]

    whole = engine.get_ohlcv("SPY", "2025-01-01", "2025-01-31", limit=5000)
    assert whole["truncated"] is False and whole["next_cursor"] is None


def test_final_page_closes_the_cursor(engine):
    _, _, last = _drain(engine, symbol="SPY", start="2025-01-01", end="2025-01-31")
    assert last["next_cursor"] is None and last["truncated"] is False


def test_total_is_stable_across_pages(engine):
    totals, cursor = [], None
    for _ in range(4):
        res = engine.get_ohlcv("SPY", "2025-01-01", "2025-12-31", limit=10, cursor=cursor)
        totals.append(res["total"])
        cursor = res["next_cursor"]
    assert len(set(totals)) == 1


def test_returned_never_exceeds_limit(engine):
    res = engine.get_ohlcv("SPY", "2025-01-01", "2025-12-31", limit=9)
    assert res["returned"] <= 9


def test_empty_window_pages_cleanly(engine):
    res = engine.get_ohlcv("SPY", "2025-07-04", "2025-07-04", limit=10)
    assert res["rows"] == [] and res["next_cursor"] is None


def test_exactly_one_page_of_data(engine):
    """total == limit must not emit a cursor to an empty next page."""
    res = engine.get_ohlcv("SPY", "2025-01-01", "2025-01-31", limit=20)
    assert res["returned"] == 20 and res["next_cursor"] is None


# --------------------------------------------------------------------------
# Cursor integrity (ARCHITECTURE.md 9.2)
# --------------------------------------------------------------------------


def test_cursor_is_opaque_and_decodable_by_the_server(engine):
    res = engine.get_ohlcv("SPY", "2025-01-01", "2025-12-31", limit=5)
    payload = json.loads(base64.urlsafe_b64decode(res["next_cursor"]))
    assert payload["sym"] == "SPY"
    assert payload["after"] == res["rows"][-1][0]


@pytest.mark.parametrize("bad", [
    "not-base64!!", "", "eyJ", base64.urlsafe_b64encode(b"{}").decode(),
    base64.urlsafe_b64encode(b'{"sym":"SPY"}').decode(),
    base64.urlsafe_b64encode(b"not json").decode(),
    "A" * 10_000,
])
def test_malformed_cursor_raises_cleanly(engine, bad):
    from queries import InvalidCursor

    with pytest.raises(InvalidCursor):
        engine.get_ohlcv("SPY", "2025-01-01", "2025-12-31", cursor=bad)


def test_cursor_for_a_different_symbol_is_rejected(engine):
    """Prevents an agent splicing SPY's cursor onto a QQQ request."""
    from queries import InvalidCursor

    cur = engine.get_ohlcv("SPY", "2025-01-01", "2025-12-31", limit=5)["next_cursor"]
    with pytest.raises(InvalidCursor):
        engine.get_ohlcv("QQQ", "2025-01-01", "2025-12-31", cursor=cur)


def test_cursor_carries_the_window_so_it_cannot_widen_it(engine):
    from queries import InvalidCursor

    cur = engine.get_ohlcv("SPY", "2025-01-01", "2025-03-31", limit=5)["next_cursor"]
    with pytest.raises(InvalidCursor):
        engine.get_ohlcv("SPY", "2025-01-01", "2025-12-31", cursor=cur)


def test_pagination_survives_an_append_after_the_cursor(make_engine, tmp_path):
    """CSVs are append-only, so continuing past an append is safe (9.2)."""
    import time

    p = tmp_path / "APP.csv"
    head = "Date,Open,High,Low,Close,Volume\n"
    p.write_text(head + "".join(f"2025-01-{d:02d},1,1,1,1,1\n" for d in range(1, 11)))
    eng = make_engine(tmp_path)

    res = eng.get_ohlcv("APP", "2025-01-01", "2025-12-31", limit=4)
    time.sleep(0.01)
    with p.open("a") as fh:
        fh.write("2025-01-11,2,2,2,2,2\n")

    nxt = eng.get_ohlcv("APP", "2025-01-01", "2025-12-31", cursor=res["next_cursor"], limit=100)
    assert [r[0] for r in nxt["rows"]][0] == "2025-01-05"
    assert nxt.get("source_changed") is True


# --------------------------------------------------------------------------
# Response size (ARCHITECTURE.md 9.1, 9.4)
# --------------------------------------------------------------------------


def test_default_limit_bounds_an_unbounded_request(engine):
    """No limit given, whole file requested. Must not return 499 rows blindly."""
    res = engine.get_ohlcv("SPY", "1900-01-01", "2100-01-01")
    assert res["returned"] <= 500


def test_hard_maximum_cannot_be_exceeded(engine):
    res = engine.get_ohlcv("SPY", "1900-01-01", "2100-01-01", limit=1_000_000)
    assert res["returned"] <= 5000


def test_columnar_encoding_is_used(engine):
    """Row arrays plus a columns key, not per-row objects (9.4)."""
    res = engine.get_ohlcv("SPY", "2025-01-01", "2025-01-10")
    assert res["columns"][0] == "d"
    assert isinstance(res["rows"][0], list)


def test_payload_is_materially_smaller_than_verbose_json(engine, spy):
    """Measured at 64% smaller in ARCHITECTURE.md 9.4. Assert the direction."""
    res = engine.get_ohlcv("SPY", "1900-01-01", "2100-01-01", limit=5000)
    verbose = json.dumps(R.load(str(spy)))
    assert len(json.dumps(res["rows"])) < len(verbose) * 0.6


def test_rounding_does_not_change_the_value(engine, spy):
    """Source floats are widened float32, so rounding is lossless (2.4)."""
    res = engine.get_ohlcv("SPY", "2025-01-02", "2025-01-31")
    exp = R.scan_window(str(spy), "2025-01-02", "2025-01-31")
    for row, e in zip(res["rows"], exp):
        assert row[4] == pytest.approx(float(e["Close"]), rel=1e-6)


# --------------------------------------------------------------------------
# Aggregated pages page (9.2)
# --------------------------------------------------------------------------


@pytest.mark.parametrize("interval", ["weekly", "monthly"])
def test_aggregated_paged_traversal_equals_the_unpaged_result(engine, interval):
    paged, pages, _ = _drain(engine, symbol="SPY", start="2025-01-01",
                             end="2025-12-31", interval=interval, limit=5)
    whole = engine.get_ohlcv("SPY", "2025-01-01", "2025-12-31", interval=interval,
                             limit=5000)["rows"]
    assert pages > 1
    assert paged == whole


def test_aggregated_truncation_carries_a_cursor(engine):
    """truncated with a null cursor is a dead end: the caller is told more exists
    and given no way to reach it."""
    res = engine.get_ohlcv("SPY", "2025-01-01", "2025-12-31", interval="weekly",
                           limit=5)
    assert res["truncated"] is True
    assert res["next_cursor"]


def test_aggregated_total_counts_periods_not_sessions(engine):
    res = engine.get_ohlcv("SPY", "2025-01-01", "2025-12-31", interval="monthly",
                           limit=5)
    assert res["total"] == 12
    assert res["returned"] == 5


def test_a_cursor_cannot_change_interval_mid_traversal(engine):
    first = engine.get_ohlcv("SPY", "2025-01-01", "2025-12-31", interval="weekly",
                             limit=5)
    with pytest.raises(Exception, match="interval"):
        engine.get_ohlcv("SPY", "2025-01-01", "2025-12-31", interval="monthly",
                         limit=5, cursor=first["next_cursor"])


def test_a_daily_cursor_is_interchangeable_with_an_explicit_daily_one(engine):
    """None and 'daily' describe the same page shape."""
    first = engine.get_ohlcv("SPY", "2025-01-01", "2025-12-31", limit=5)
    res = engine.get_ohlcv("SPY", "2025-01-01", "2025-12-31", interval="daily",
                           limit=5, cursor=first["next_cursor"])
    assert res["returned"] == 5


def test_partial_periods_only_names_periods_on_the_page(engine):
    """A partial period at the far end of the window has no business appearing in
    a page that stops before it."""
    res = engine.get_ohlcv("SPY", "2025-01-15", "2025-06-15", interval="monthly",
                           limit=1)
    assert [r[0] for r in res["rows"]][0].startswith("2025-01")
    assert res.get("partial_periods") == ["2025-01"]


def test_interval_mismatch_names_daily_rather_than_none(engine):
    """'not None' reads as a missing argument, not as an interval."""
    first = engine.get_ohlcv("SPY", "2025-01-01", "2025-12-31", interval="weekly",
                             limit=5)
    with pytest.raises(Exception, match="not 'daily'"):
        engine.get_ohlcv("SPY", "2025-01-01", "2025-12-31", limit=5,
                         cursor=first["next_cursor"])
