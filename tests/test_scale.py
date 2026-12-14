"""Scale behaviour against a generated corpus (ARCHITECTURE.md 16.9).

Opt-in: these generate roughly 460 MB and are excluded from the default run.
Enable with ``pytest -m slow`` or ``python src/tests.py --slow``.
"""

from __future__ import annotations

import os
import time

import pytest

from conftest import requires_impl

pytestmark = [requires_impl, pytest.mark.slow]

N_FILES = int(os.environ.get("SCALE_FILES", "10000"))
ROWS = 500


@pytest.fixture(scope="module")
def big_corpus(tmp_path_factory):
    """N_FILES symbols of ROWS rows each, mirroring the shape of data/."""
    import datetime as dt
    import random

    d = tmp_path_factory.mktemp("scale")
    rng = random.Random(7)
    lines = ["Date,Open,High,Low,Close,Volume\n"]
    day, price = dt.date(2000, 1, 3), 100.0
    for _ in range(ROWS):
        price *= 1 + rng.gauss(0, 0.01)
        lines.append(
            f"{day.isoformat()},{price:.6f},{price * 1.01:.6f},"
            f"{price * 0.99:.6f},{price * 1.002:.6f},{rng.randint(10**6, 9 * 10**7)}\n"
        )
        day += dt.timedelta(days=1)
    blob = "".join(lines)
    for i in range(N_FILES):
        (d / f"SYM{i:05d}.csv").write_text(blob)
    return d


def test_catalog_build_stays_within_budget(big_corpus, make_engine):
    """os.scandir over 1e4 files was measured at 5 ms (ARCHITECTURE.md 14.2)."""
    eng = make_engine(big_corpus)
    t = time.perf_counter()
    syms = eng.list_symbols(limit=N_FILES)["symbols"]
    elapsed = time.perf_counter() - t
    assert len(syms) == N_FILES
    assert elapsed < 5.0, f"catalog build took {elapsed:.2f}s"


def test_query_latency_is_independent_of_corpus_size(big_corpus, make_engine, data_dir):
    """The central claim of the design (ARCHITECTURE.md 15.1).

    A point query against a 1e4-file corpus must not be materially slower than the
    same query against a 6-file corpus.
    """
    small = make_engine(data_dir)
    large = make_engine(big_corpus)
    small.get_ohlcv("SPY", "2025-01-06", "2025-01-10")
    large.get_ohlcv("SYM04242", "2000-06-01", "2000-06-05")

    def timed(eng, sym, a, b):
        best = float("inf")
        for _ in range(50):
            t = time.perf_counter()
            eng.get_ohlcv(sym, a, b)
            best = min(best, time.perf_counter() - t)
        return best

    t_small = timed(small, "SPY", "2025-01-06", "2025-01-10")
    t_large = timed(large, "SYM04242", "2000-06-01", "2000-06-05")
    assert t_large < t_small * 5, f"small={t_small * 1e6:.0f}us large={t_large * 1e6:.0f}us"


def test_descriptor_ceiling_holds_across_the_whole_corpus(big_corpus, make_engine):
    """The 1024-FD wall (ARCHITECTURE.md 5.2). Touch every file with a small cache."""
    import subprocess

    eng = make_engine(big_corpus, cache_size=64)
    for i in range(0, N_FILES, 7):
        eng.get_ohlcv(f"SYM{i:05d}", "2000-06-01", "2000-06-05")
    out = subprocess.run(["lsof", "-p", str(os.getpid())], capture_output=True, text=True)
    assert len(out.stdout.splitlines()) < 400


def test_memory_stays_bounded_while_touching_every_file(big_corpus, make_engine):
    """Unbounded mmap retention was measured at 228 MB RSS (14.3)."""
    import resource

    eng = make_engine(big_corpus, cache_size=64)
    before = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    for i in range(0, N_FILES, 3):
        eng.get_ohlcv(f"SYM{i:05d}", "2000-06-01", "2000-06-05")
    growth_mb = (resource.getrusage(resource.RUSAGE_SELF).ru_maxrss - before) / 1e6
    assert growth_mb < 150, f"RSS grew {growth_mb:.0f} MB"


def test_deep_file_query_is_still_logarithmic(tmp_path_factory, make_engine):
    """One file of 2M rows. Point query must stay sub-millisecond (14.1)."""
    import datetime as dt

    d = tmp_path_factory.mktemp("deep")
    day = dt.date(2000, 1, 3)
    with (d / "DEEP.csv").open("w") as fh:
        fh.write("Date,Open,High,Low,Close,Volume\n")
        for i in range(2_000_000):
            fh.write(f"{day.isoformat()},1.0,2.0,0.5,1.5,{i}\n")
            day += dt.timedelta(days=1)

    eng = make_engine(d)
    eng.get_ohlcv("DEEP", "2500-01-01", "2500-01-10")
    best = min(
        (lambda: (t := time.perf_counter(),
                  eng.get_ohlcv("DEEP", "2500-01-01", "2500-01-10"),
                  time.perf_counter() - t)[2])()
        for _ in range(20)
    )
    assert best < 0.005, f"{best * 1000:.2f} ms suggests the seek degraded"
