"""Shared fixtures.

Two families of fixture data:

* the six real files under ``data/``, used for happy-path and property tests;
* synthetic single-purpose files written to ``tmp_path``, covering the malformed
  and degenerate cases the real data does not contain (ARCHITECTURE.md 16.6).
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests"))

# ---------------------------------------------------------------------------
# Implementation availability
#
# The suite is written against the API specified in ARCHITECTURE.md before that
# API exists. Until src/ is implemented these tests SKIP with a stated reason
# rather than erroring at collection. A run that is entirely skipped is not a
# passing run, and src/tests.py says so explicitly.
# ---------------------------------------------------------------------------

try:  # pragma: no cover - trivial import guard
    import catalog as _catalog
    import cache as _cache
    import queries as _queries
    import reader as _reader

    IMPL = True
    IMPL_REASON = ""
except Exception as exc:  # noqa: BLE001
    IMPL = False
    IMPL_REASON = f"src/ not implemented yet ({type(exc).__name__}: {exc})"

requires_impl = pytest.mark.skipif(not IMPL, reason=IMPL_REASON)

SYMBOLS = ["GLD", "IWM", "QQQ", "SLV", "SPY", "USO"]

# Known-good constants for the provided corpus, asserted in test_reference.py so
# that a data swap fails loudly instead of silently changing every expectation.
CORPUS_FIRST = "2024-07-22"
CORPUS_LAST = "2026-07-17"
CORPUS_ROWS = 499


# ---------------------------------------------------------------------------
# Real data
# ---------------------------------------------------------------------------


@pytest.fixture(scope="session")
def data_dir() -> Path:
    return DATA


@pytest.fixture(scope="session")
def spy() -> Path:
    return DATA / "SPY.csv"


@pytest.fixture(params=SYMBOLS, scope="session")
def any_symbol_path(request) -> Path:
    """Parametrised over every provided file, so tests run against all six."""
    return DATA / f"{request.param}.csv"


# ---------------------------------------------------------------------------
# Synthetic edge-case files
# ---------------------------------------------------------------------------

HEADER = "Date,Open,High,Low,Close,Volume\n"

# Hand-checkable values. 2025-01-04 and 05 are a weekend, so the 03 -> 06 step is
# a structural gap rather than missing data (ARCHITECTURE.md 8.1).
BASIC_ROWS = [
    "2025-01-02,10.0,12.0,9.0,11.0,100\n",
    "2025-01-03,11.0,13.0,10.0,12.0,200\n",
    "2025-01-06,12.0,14.0,11.0,13.0,300\n",
    "2025-01-07,13.0,15.0,12.0,14.0,400\n",
    "2025-01-08,14.0,16.0,13.0,15.0,500\n",
]


def _write(path: Path, text: str, newline: str = "\n") -> Path:
    path.write_bytes(text.replace("\n", newline).encode("utf-8"))
    return path


@pytest.fixture
def basic_csv(tmp_path: Path) -> Path:
    """Five rows, ascending, clean. Expected values are trivially hand-derivable."""
    return _write(tmp_path / "BASIC.csv", HEADER + "".join(BASIC_ROWS))


@pytest.fixture
def single_row_csv(tmp_path: Path) -> Path:
    return _write(tmp_path / "ONE.csv", HEADER + BASIC_ROWS[0])


@pytest.fixture
def two_row_csv(tmp_path: Path) -> Path:
    """Smallest file where bisection actually has to choose."""
    return _write(tmp_path / "TWO.csv", HEADER + BASIC_ROWS[0] + BASIC_ROWS[1])


@pytest.fixture
def header_only_csv(tmp_path: Path) -> Path:
    return _write(tmp_path / "EMPTY.csv", HEADER)


@pytest.fixture
def zero_byte_csv(tmp_path: Path) -> Path:
    p = tmp_path / "ZERO.csv"
    p.write_bytes(b"")
    return p


@pytest.fixture
def no_trailing_newline_csv(tmp_path: Path) -> Path:
    """Last row lacks a terminating newline. A readline loop must still see it."""
    return _write(tmp_path / "NONL.csv", (HEADER + "".join(BASIC_ROWS)).rstrip("\n"))


@pytest.fixture
def crlf_csv(tmp_path: Path) -> Path:
    """Windows line endings. Byte-level parsing must not leave \\r in the Volume."""
    return _write(tmp_path / "CRLF.csv", HEADER + "".join(BASIC_ROWS), newline="\r\n")


@pytest.fixture
def bom_csv(tmp_path: Path) -> Path:
    """UTF-8 BOM ahead of the header. Naive parsing yields a '\\ufeffDate' column."""
    p = tmp_path / "BOM.csv"
    p.write_bytes(b"\xef\xbb\xbf" + (HEADER + "".join(BASIC_ROWS)).encode())
    return p


@pytest.fixture
def unsorted_csv(tmp_path: Path) -> Path:
    """Violates the sortedness precondition (ARCHITECTURE.md 4.4).

    Must be rejected by --verify, never served with silently wrong answers.
    """
    rows = [BASIC_ROWS[0], BASIC_ROWS[3], BASIC_ROWS[1], BASIC_ROWS[4], BASIC_ROWS[2]]
    return _write(tmp_path / "UNSORTED.csv", HEADER + "".join(rows))


@pytest.fixture
def duplicate_dates_csv(tmp_path: Path) -> Path:
    """Same date twice with different values. Contract is last-wins, flagged."""
    dup = "2025-01-03,99.0,99.0,99.0,99.0,999\n"
    return _write(
        tmp_path / "DUP.csv",
        HEADER + BASIC_ROWS[0] + BASIC_ROWS[1] + dup + "".join(BASIC_ROWS[2:]),
    )


@pytest.fixture
def empty_field_csv(tmp_path: Path) -> Path:
    """Empty Close. A bare float("") raises and would kill the whole query."""
    bad = "2025-01-06,12.0,14.0,11.0,,300\n"
    return _write(
        tmp_path / "EMPTYFIELD.csv", HEADER + "".join(BASIC_ROWS[:2]) + bad + "".join(BASIC_ROWS[3:])
    )


@pytest.fixture
def nan_field_csv(tmp_path: Path) -> Path:
    """Literal NaN. float('NaN') succeeds, then poisons every comparison."""
    bad = "2025-01-06,12.0,NaN,11.0,13.0,300\n"
    return _write(
        tmp_path / "NAN.csv", HEADER + "".join(BASIC_ROWS[:2]) + bad + "".join(BASIC_ROWS[3:])
    )


@pytest.fixture
def blank_line_csv(tmp_path: Path) -> Path:
    """Stray blank line mid-file. Must be skipped, not parsed as a row."""
    return _write(
        tmp_path / "BLANK.csv", HEADER + "".join(BASIC_ROWS[:2]) + "\n" + "".join(BASIC_ROWS[2:])
    )


@pytest.fixture
def reordered_columns_csv(tmp_path: Path) -> Path:
    """Different column order plus an extra column. Header must be honoured."""
    head = "Date,Close,Open,High,Low,Adj Close,Volume\n"
    rows = [
        "2025-01-02,11.0,10.0,12.0,9.0,11.0,100\n",
        "2025-01-03,12.0,11.0,13.0,10.0,12.0,200\n",
        "2025-01-06,13.0,12.0,14.0,11.0,13.0,300\n",
    ]
    return _write(tmp_path / "REORDER.csv", head + "".join(rows))


@pytest.fixture
def wide_variance_csv(tmp_path: Path) -> Path:
    """Extreme row-width variance, stressing boundary snapping (4.2).

    Rows range from ~30 to ~120 bytes, so any implementation doing record
    arithmetic instead of snapping to newlines will fail here and nowhere else.
    """
    rows = [
        "2025-01-02,1.0,1.0,1.0,1.0,1\n",
        "2025-01-03,123456.7890123456,123456.7890123456,123456.7890123456,123456.7890123456,999999999\n",
        "2025-01-06,2.5,2.5,2.5,2.5,22\n",
        "2025-01-07,987654.3210987654,987654.3210987654,987654.3210987654,987654.3210987654,888888888\n",
        "2025-01-08,3.0,3.0,3.0,3.0,3\n",
        "2025-01-09,4.25,4.25,4.25,4.25,44\n",
        "2025-01-10,555555.5555555555,555555.5555555555,555555.5555555555,555555.5555555555,777777777\n",
    ]
    return _write(tmp_path / "WIDE.csv", HEADER + "".join(rows))


@pytest.fixture
def big_gap_csv(tmp_path: Path) -> Path:
    """A five-week hole: halt, delisting boundary or feed outage (8.1)."""
    rows = [
        "2025-01-02,10.0,12.0,9.0,11.0,100\n",
        "2025-01-03,11.0,13.0,10.0,12.0,200\n",
        "2025-02-10,50.0,52.0,49.0,51.0,300\n",
        "2025-02-11,51.0,53.0,50.0,52.0,400\n",
    ]
    return _write(tmp_path / "GAP.csv", HEADER + "".join(rows))


@pytest.fixture
def dense_csv(tmp_path: Path) -> Path:
    """400 consecutive weekdays. Long enough for meaningful bisection and paging."""
    import datetime as dt

    out, d, n = [], dt.date(2024, 1, 1), 0
    while n < 400:
        if d.weekday() < 5:
            out.append(f"{d.isoformat()},{n}.0,{n + 2}.0,{n - 1}.0,{n + 1}.0,{(n + 1) * 100}\n")
            n += 1
        d += dt.timedelta(days=1)
    return _write(tmp_path / "DENSE.csv", HEADER + "".join(out))


@pytest.fixture
def corpus_dir(
    tmp_path_factory, basic_csv_content=None
):  # noqa: ANN001
    """A small directory of well-formed files, for catalog and cache tests."""
    d = tmp_path_factory.mktemp("corpus")
    for i, sym in enumerate(["AAA", "BBB", "CCC", "DDD"]):
        rows = [
            f"2025-01-0{j + 2},{i + j}.0,{i + j + 2}.0,{i + j - 1}.0,{i + j + 1}.0,{(j + 1) * 100}\n"
            for j in range(5)
        ]
        _write(d / f"{sym}.csv", HEADER + "".join(rows))
    (d / "notes.txt").write_text("not a csv, must be ignored")
    return d


# ---------------------------------------------------------------------------
# Environment hygiene
# ---------------------------------------------------------------------------


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    """Dev-mode switches must never leak between tests (ARCHITECTURE.md 17.2)."""
    for var in ("DEV_MODE", "LOG_LEVEL", "LOG_FORMAT", "VERIFY_QUERIES",
                "SLOW_QUERY_MS", "MAX_PAYLOAD_WARN_TOKENS", "CACHE_SIZE", "DATA_DIR"):
        monkeypatch.delenv(var, raising=False)


def pytest_report_header(config):  # noqa: ANN001
    state = "present" if IMPL else f"ABSENT ({IMPL_REASON})"
    return [f"implementation under src/: {state}", f"corpus: {DATA}"]


# ---------------------------------------------------------------------------
# Engine construction
# ---------------------------------------------------------------------------


@pytest.fixture
def make_engine():
    """Factory building a QueryEngine over an arbitrary directory.

    Returns a callable so tests can point an engine at ``tmp_path`` fixtures as
    easily as at the real corpus, and can vary cache size.
    """
    built = []

    def _make(root, cache_size: int = 256, **kwargs):
        import cache as cache_mod
        import catalog as catalog_mod
        import queries as queries_mod

        cat = catalog_mod.Catalog(Path(root))
        rc = cache_mod.ReaderCache(maxsize=cache_size)
        built.append(rc)
        return queries_mod.QueryEngine(cat, rc, **kwargs)

    yield _make
    for rc in built:
        rc.close_all()


@pytest.fixture
def engine(make_engine):
    """Engine over the six provided files."""
    return make_engine(DATA)
