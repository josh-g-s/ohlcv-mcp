"""ReaderCache: the bounded LRU (ARCHITECTURE.md 5).

The cache exists to stop descriptor exhaustion, not to make queries fast. A miss
costs 22 microseconds (14.2), so these tests care about bounds and invalidation
rather than hit rates.
"""

from __future__ import annotations

import os
import time

import pytest

from conftest import requires_impl

pytestmark = requires_impl


def _cache(maxsize=4):
    from cache import ReaderCache

    return ReaderCache(maxsize=maxsize)


def _open_fds() -> int:
    import subprocess

    out = subprocess.run(["lsof", "-p", str(os.getpid())], capture_output=True, text=True)
    return len(out.stdout.splitlines())


# --------------------------------------------------------------------------
# Basic behaviour
# --------------------------------------------------------------------------


def test_repeated_get_returns_the_same_reader(spy):
    c = _cache()
    assert c.get(spy) is c.get(spy)
    assert c.hits == 1 and c.misses == 1


def test_size_never_exceeds_maxsize(corpus_dir):
    c = _cache(maxsize=2)
    for name in ["AAA", "BBB", "CCC", "DDD"]:
        c.get(corpus_dir / f"{name}.csv")
    assert len(c) == 2
    assert c.evictions == 2


def test_eviction_is_least_recently_used(corpus_dir):
    c = _cache(maxsize=2)
    a = c.get(corpus_dir / "AAA.csv")
    c.get(corpus_dir / "BBB.csv")
    c.get(corpus_dir / "AAA.csv")          # refresh AAA
    c.get(corpus_dir / "CCC.csv")          # should evict BBB, not AAA
    assert c.get(corpus_dir / "AAA.csv") is a


def test_results_stay_correct_under_constant_eviction(data_dir):
    """A cache far smaller than the working set must not change any answer."""
    import reference as R

    c = _cache(maxsize=1)
    for _ in range(3):
        for sym in ["SPY", "QQQ", "GLD", "IWM", "SLV", "USO"]:
            r = c.get(data_dir / f"{sym}.csv")
            got = [row[0] for row in r.iter_rows(r.seek_ge("2025-03-03"), r.seek_gt("2025-03-07"))]
            exp = [x["Date"] for x in R.scan_window(str(data_dir / f"{sym}.csv"),
                                                    "2025-03-03", "2025-03-07")]
            assert got == exp


# --------------------------------------------------------------------------
# Descriptor discipline (the 1024-FD wall, ARCHITECTURE.md 5.2)
# --------------------------------------------------------------------------


def test_descriptors_do_not_leak_across_many_evictions(corpus_dir):
    c = _cache(maxsize=2)
    before = _open_fds()
    for _ in range(200):
        for name in ["AAA", "BBB", "CCC", "DDD"]:
            c.get(corpus_dir / f"{name}.csv")
    assert _open_fds() - before < 20, "evicted readers are not being closed"
    c.close_all()


def test_close_all_releases_everything(corpus_dir):
    c = _cache(maxsize=8)
    for name in ["AAA", "BBB", "CCC", "DDD"]:
        c.get(corpus_dir / f"{name}.csv")
    c.close_all()
    assert len(c) == 0


def test_maxsize_of_one_still_works(spy):
    c = _cache(maxsize=1)
    assert c.get(spy) is not None


def test_rejects_nonsense_maxsize():
    from cache import ReaderCache

    with pytest.raises(ValueError):
        ReaderCache(maxsize=0)


# --------------------------------------------------------------------------
# Invalidation (ARCHITECTURE.md 5.4)
# --------------------------------------------------------------------------


def test_appended_file_is_reread(tmp_path):
    p = tmp_path / "APP.csv"
    p.write_text("Date,Open,High,Low,Close,Volume\n2025-01-02,1,1,1,1,1\n")
    c = _cache()
    assert c.get(p).last_date() == "2025-01-02"

    time.sleep(0.01)
    with p.open("a") as fh:
        fh.write("2025-01-03,2,2,2,2,2\n")
    assert c.get(p).last_date() == "2025-01-03", "stale mmap served after append"


def test_rewritten_file_is_reread(tmp_path):
    """A backfill or correction rewrites in place. Size may not change."""
    p = tmp_path / "FIX.csv"
    head = "Date,Open,High,Low,Close,Volume\n"
    p.write_text(head + "2025-01-02,1,1,1,1,1\n")
    c = _cache()
    r = c.get(p)
    first = list(r.iter_rows(r.data_start, None))[0][4]

    time.sleep(0.01)
    p.write_text(head + "2025-01-02,1,1,1,9,1\n")
    r2 = c.get(p)
    assert list(r2.iter_rows(r2.data_start, None))[0][4] != first


def test_invalidation_counts_as_a_miss(tmp_path):
    p = tmp_path / "INV.csv"
    p.write_text("Date,Open,High,Low,Close,Volume\n2025-01-02,1,1,1,1,1\n")
    c = _cache()
    c.get(p)
    before = c.misses
    time.sleep(0.01)
    with p.open("a") as fh:
        fh.write("2025-01-03,2,2,2,2,2\n")
    c.get(p)
    assert c.misses == before + 1


def test_deleted_file_raises_rather_than_serving_a_ghost(tmp_path):
    p = tmp_path / "GONE.csv"
    p.write_text("Date,Open,High,Low,Close,Volume\n2025-01-02,1,1,1,1,1\n")
    c = _cache()
    c.get(p)
    p.unlink()
    with pytest.raises(FileNotFoundError):
        c.get(p)


# --------------------------------------------------------------------------
# Concurrency (ARCHITECTURE.md 11)
# --------------------------------------------------------------------------


def test_concurrent_access_during_eviction_does_not_crash(corpus_dir):
    """Eviction closing an mmap another thread is reading segfaults, not raises."""
    import threading

    c = _cache(maxsize=1)
    errors: list[BaseException] = []

    def worker(name):
        try:
            for _ in range(100):
                r = c.get(corpus_dir / f"{name}.csv")
                list(r.iter_rows(r.data_start, None))
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    threads = [threading.Thread(target=worker, args=(n,)) for n in ["AAA", "BBB", "CCC", "DDD"]]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors, errors
