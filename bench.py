#!/usr/bin/env python3
"""Benchmark harness for the numbers in ARCHITECTURE.md section 14.

Lives at the project root rather than under src/ because src/ is server code, and
server code may not write to stdout (ARCHITECTURE.md 17.1). This is a developer
tool, so it prints freely.

    python bench.py              # full run, generates ~640 MB under .bench/
    python bench.py --quick      # 1000 files instead of 10000, 200k-row deep file
    python bench.py --memory     # adds the rejected-alternative memory figures
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import mmap
import os
import random
import resource
import shutil
import statistics
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests"))

from cache import ReaderCache  # noqa: E402
from catalog import Catalog  # noqa: E402
from queries import QueryEngine  # noqa: E402
from reader import CsvReader  # noqa: E402

BENCH = ROOT / ".bench"
HEADER = "Date,Open,High,Low,Close,Volume\n"


def _rows(n: int, seed: int = 7) -> str:
    rng = random.Random(seed)
    out = [HEADER]
    day, price = dt.date(2000, 1, 3), 100.0
    for _ in range(n):
        price *= 1 + rng.gauss(0, 0.01)
        out.append(
            f"{day.isoformat()},{price:.14f},{price * 1.01:.14f},"
            f"{price * 0.99:.14f},{price * 1.002:.14f},{rng.randint(10**6, 9 * 10**7)}\n"
        )
        day += dt.timedelta(days=1)
    return "".join(out)


def generate(n_files: int, deep_rows: int) -> tuple[Path, Path]:
    many = BENCH / "many"
    many.mkdir(parents=True, exist_ok=True)
    if len(list(many.glob("*.csv"))) < n_files:
        blob = _rows(500)
        for i in range(n_files):
            (many / f"SYM{i:05d}.csv").write_text(blob)

    deep_dir = BENCH / "deep"
    deep_dir.mkdir(parents=True, exist_ok=True)
    deep = deep_dir / "DEEP.csv"
    if not deep.exists() or deep.stat().st_size < deep_rows * 50:
        deep.write_text(_rows(deep_rows))
    return many, deep_dir


def best_of(fn, n: int = 20) -> float:
    times = []
    for _ in range(n):
        t = time.perf_counter()
        fn()
        times.append(time.perf_counter() - t)
    return min(times)


def mb(path: Path) -> float:
    if path.is_dir():
        return sum(f.stat().st_size for f in path.glob("*.csv")) / 1e6
    return path.stat().st_size / 1e6


def rss_mb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6


def raise_fd_limit(target: int) -> int:
    """Best-effort raise of the soft descriptor limit. Holding 10,000 files open
    needs far more than the default 256."""
    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    want = target if hard == resource.RLIM_INFINITY else min(target, hard)
    if soft < want:
        try:
            resource.setrlimit(resource.RLIMIT_NOFILE, (want, hard))
        except (ValueError, OSError):
            pass
    return resource.getrlimit(resource.RLIMIT_NOFILE)[0]


MEMORY_CASES = ("open", "fault", "pandas")


def wire_sizes() -> int:
    """Measure what a client actually receives, not what json.dumps produces.

    The encoding figures below compare encodings. They say nothing about framing,
    and framing is where the payload actually lands: the spec asks a tool with
    structured output to send the serialized JSON twice, and the SDK indents the
    text copy. Measuring json.dumps and calling it "as served" hides both.
    """
    import asyncio

    try:
        from mcp import ClientSession, StdioServerParameters
        from mcp.client.stdio import stdio_client
    except ImportError:
        print("  mcp client not available; skipped")
        return 0

    params = StdioServerParameters(
        command=sys.executable, args=[str(ROOT / "src" / "main.py")],
        env={**os.environ, "DEV_MODE": "0"},
    )

    async def measure():
        async with stdio_client(params) as (r, w):
            async with ClientSession(r, w) as session:
                await session.initialize()
                res = await session.call_tool(
                    "get_ohlcv",
                    {"symbol": "SPY", "start": "1900-01-01", "end": "2100-01-01",
                     "limit": 5000})
                text = res.content[0].text
                body = json.loads(text)
                structured = getattr(res, "structured_content", None)
                whole = res.model_dump_json(exclude_none=True)
                ideal = len(json.dumps(body, separators=(",", ":")))
                return text, structured, whole, ideal, body["returned"]

    text, structured, whole, ideal, rows = asyncio.run(measure())
    struct_len = len(json.dumps(structured, separators=(",", ":"))) if structured else 0
    for label, size in (
        (f"{rows} rows, payload compacted once", ideal),
        ("text content, as the SDK indents it", len(text)),
        ("structuredContent copy (spec SHOULD)", struct_len),
        ("whole CallToolResult, on the wire", len(whole)),
    ):
        print(f"  {label:38s} {size:9,} bytes  ~{size // 4:6,} tokens")
    print(f"  {'wire / compacted once':38s} {whole and len(whole) / ideal:9.2f}x")
    return 0


def memory_case(case: str) -> int:
    """Measure what one rejected alternative would have cost in RSS.

    Runs in its own process on purpose: ru_maxrss is a high-water mark, so three
    cases measured in sequence would each inherit the peak of the one before it
    and only the first would mean anything.
    """
    many = BENCH / "many"
    paths = sorted(many.glob("*.csv"))
    if not paths:
        print("  no corpus; run bench.py first")
        return 1

    before = rss_mb()
    if case == "pandas":
        try:
            import pandas as pd
        except ImportError:
            print(f"  {'pandas holding all files parsed':46s} {'skipped':>8s}   (not installed)")
            return 0
        held = [pd.read_csv(p) for p in paths]
        label = f"pandas holding all {len(held):,} parsed"
    else:
        limit = raise_fd_limit(len(paths) + 128)
        if limit < len(paths) + 16:
            print(f"  {'files held open and mmap d':46s} {'skipped':>8s}   "
                  f"(fd limit {limit} < {len(paths)})")
            return 0
        handles, maps = [], []
        for p in paths:
            fh = open(p, "rb")
            mm = mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ)
            handles.append(fh)
            maps.append(mm)
            mm[0]  # fault the header page only
        if case == "fault":
            # One byte per page faults it in without allocating a copy of the file.
            page = mmap.PAGESIZE
            for mm in maps:
                for offset in range(0, len(mm), page):
                    mm[offset]
        label = (f"{len(maps):,} files open and mmap'd, "
                 + ("all pages faulted" if case == "fault" else "headers touched"))
    print(f"  {label:46s} {rss_mb() - before:8.1f} MB")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--clean", action="store_true", help="remove generated corpora and exit")
    ap.add_argument("--memory", action="store_true",
                    help="also measure the rejected alternatives' memory cost")
    ap.add_argument("--wire", action="store_true",
                    help="also measure the served payload over a real MCP session")
    ap.add_argument("--memory-case", choices=MEMORY_CASES,
                    help=argparse.SUPPRESS)  # internal: one case, one process
    args = ap.parse_args(argv)

    if args.memory_case:
        return memory_case(args.memory_case)

    if args.clean:
        shutil.rmtree(BENCH, ignore_errors=True)
        print(f"removed {BENCH}")
        return 0

    n_files = 1000 if args.quick else 10_000
    deep_rows = 200_000 if args.quick else 2_000_000

    print(f"generating corpora ({n_files} files, {deep_rows:,}-row deep file)...")
    t = time.perf_counter()
    many, deep_dir = generate(n_files, deep_rows)
    print(f"  ready in {time.perf_counter() - t:.1f}s  "
          f"many={mb(many):.1f} MB  deep={mb(deep_dir / 'DEEP.csv'):.1f} MB\n")

    deep_path = deep_dir / "DEEP.csv"
    reader = CsvReader(deep_path)
    total = reader.total_rows()
    mid = dt.date(2000, 1, 3) + dt.timedelta(days=total // 2)
    lo, hi = mid.isoformat(), (mid + dt.timedelta(days=29)).isoformat()

    print(f"== window query inside a {total:,}-row / {mb(deep_path):.0f} MB file ==")

    def via_seek():
        a, b = reader.window(lo, hi)
        return sum(1 for _ in reader.iter_rows(a, b))

    seek_t = best_of(via_seek, 50)
    rows_found = via_seek()
    print(f"  {'CsvReader binary search':32s} {seek_t * 1000:9.3f} ms   "
          f"({rows_found} rows, {reader.last_probe_count} probes)")

    def via_scan():
        import csv

        n = 0
        with open(deep_path, newline="") as fh:
            r = csv.reader(fh)
            next(r)
            for row in r:
                if lo <= row[0] <= hi:
                    n += 1
                elif row[0] > hi:
                    break
        return n

    scan_t = best_of(via_scan, 3)
    print(f"  {'csv linear scan, early exit':32s} {scan_t * 1000:9.3f} ms   "
          f"({scan_t / seek_t:,.0f}x slower)")

    try:
        import pandas as pd

        def via_pandas():
            df = pd.read_csv(deep_path)
            return len(df[(df.Date >= lo) & (df.Date <= hi)])

        pandas_t = best_of(via_pandas, 3)
        print(f"  {'pandas.read_csv full parse':32s} {pandas_t * 1000:9.3f} ms   "
              f"({pandas_t / seek_t:,.0f}x slower)")
    except ImportError:
        print(f"  {'pandas.read_csv full parse':32s} {'skipped':>9s}      (pandas not installed)")

    print(f"\n== {n_files:,}-file corpus ({mb(many):.1f} MB) ==")
    catalog = Catalog(many)
    cache = ReaderCache(maxsize=256)
    engine = QueryEngine(catalog, cache)

    print(f"  {'catalog build (os.scandir)':32s} "
          f"{best_of(lambda: Catalog(many).symbols(), 5) * 1000:9.2f} ms   "
          f"({len(catalog.symbols())} symbols)")

    def coverage_all():
        # A fresh catalog each time: coverage is memoised per file version, so
        # reusing one would measure the dict, not the two-line read.
        fresh = Catalog(many)
        for name in fresh.symbols():
            fresh.coverage(name)

    print(f"  {'coverage, first+last all symbols':32s} "
          f"{best_of(coverage_all, 3) * 1000:9.1f} ms   "
          f"({len(catalog.symbols()):,} files, 2 lines each)")

    # Hit versus miss must be measured across a working set of DISTINCT files.
    # Re-querying one file with maxsize=1 measures a maximally hot mapping and
    # makes a miss look free, which it is not.
    working = [f"SYM{i:05d}" for i in range(min(500, n_files))]
    for name in working:  # equalise page-cache state
        (many / f"{name}.csv").read_bytes()

    def sweep(cache_size: int) -> tuple[float, float]:
        eng = QueryEngine(Catalog(many), ReaderCache(maxsize=cache_size))
        for name in working:
            eng.get_ohlcv(name, "2000-06-01", "2000-06-05")
        per = []
        for _ in range(7):
            t0 = time.perf_counter()
            for name in working:
                eng.get_ohlcv(name, "2000-06-01", "2000-06-05")
            per.append((time.perf_counter() - t0) / len(working))
        return min(per) * 1000, eng.cache.stats()["hit_rate"]

    fits_ms, fits_rate = sweep(len(working) * 2)
    thrash_ms, thrash_rate = sweep(1)
    print(f"  {'point query, cache fits set':32s} {fits_ms:9.4f} ms   "
          f"(hit rate {fits_rate:.2f})")
    print(f"  {'point query, cache thrashing':32s} {thrash_ms:9.4f} ms   "
          f"(hit rate {thrash_rate:.2f}, {thrash_ms / fits_ms:.1f}x slower)")

    engine = QueryEngine(catalog, cache)

    def fanout():
        highest = 0.0
        for name in catalog.symbols():
            result = engine.get_extrema(name, "2000-01-01", "2010-01-01", field="Close")
            highest = max(highest, result["max"] or 0.0)
        return highest

    t = time.perf_counter()
    fanout()
    print(f"  {'fan-out: max Close, all files':32s} {time.perf_counter() - t:9.3f} s")

    print("\n== memory and descriptors ==")
    before = rss_mb()
    bounded = QueryEngine(Catalog(many), ReaderCache(maxsize=64))
    for i in range(0, n_files, 3):
        bounded.get_ohlcv(f"SYM{i:05d}", "2000-06-01", "2000-06-05")
    print(f"  {'RSS growth, bounded LRU(64)':32s} {rss_mb() - before:9.1f} MB   "
          f"(touched {len(range(0, n_files, 3)):,} files, "
          f"{bounded.cache.stats()['open_fds']} fds held)")

    if args.memory:
        print("  rejected alternatives, each in a fresh process:")
        # Children write straight to the fd; without this the parent's buffered
        # output lands after theirs whenever stdout is a pipe.
        sys.stdout.flush()
        for case in MEMORY_CASES:
            subprocess.run([sys.executable, str(Path(__file__).resolve()),
                            "--memory-case", case], check=False)
    else:
        print("  rejected alternatives not measured (pass --memory)")

    print("\n== payload ==")
    spy = QueryEngine(Catalog(ROOT / "data"), ReaderCache(8))
    body = spy.get_ohlcv("SPY", "1900-01-01", "2100-01-01", limit=5000)
    compact = json.dumps(body["rows"])
    import reference

    verbose = json.dumps(reference.load(str(ROOT / "data" / "SPY.csv")))
    print(f"  {'499 rows, verbose JSON objects':32s} {len(verbose):9,} bytes  "
          f"~{len(verbose) // 4:,} tokens")
    print(f"  {'499 rows, columnar + rounded':32s} {len(compact):9,} bytes  "
          f"~{len(compact) // 4:,} tokens  "
          f"({100 - 100 * len(compact) // len(verbose)}% smaller)")

    if args.wire:
        print("\n== served payload, over a real MCP stdio session ==")
        sys.stdout.flush()
        wire_sizes()

    a, b = reader.window(lo, hi)
    print(f"  {'exact count, one window':32s} "
          f"{best_of(lambda: reader.count_rows(a, b), 200) * 1000:9.4f} ms")
    print(f"  {'exact count, whole deep file':32s} "
          f"{best_of(lambda: reader.count_rows(reader.data_start, None), 5) * 1000:9.1f} ms")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
