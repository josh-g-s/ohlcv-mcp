# OHLCV MCP Server

An MCP server exposing OHLCV market data held as CSV files, operating directly on
the files with no database of any kind.

## Running

```bash
pip install -r requirements.txt

python src/main.py                 # serve MCP over stdio
DEV_MODE=1 python src/main.py      # ...with full request tracing on stderr
python src/tests.py                # 410 tests
python src/tests.py --slow         # ...including the 1e4-file scale suite
python src/main.py --verify        # check every CSV is date-ascending
python bench.py                    # regenerate the benchmark numbers
```

The offline harness reaches every capability without an MCP client attached:

```bash
python src/main.py --symbols
python src/main.py --query SPY 2025-01-01 2025-01-31
python src/main.py --extrema SPY 2025-01-01 2025-12-31 --field High
python src/main.py --sma SPY 20 --start 2025-01-01 --end 2025-03-01
```

## Design

**[ARCHITECTURE.md](ARCHITECTURE.md)** carries the full design: the mechanism
(mmap plus byte-level binary search over date-sorted CSVs), 35 numbered decisions
with rationale, 10 rejected alternatives, measured benchmarks, the gap and paging
policies, development mode, and the known limits.

Layout:

| Path | Contents |
|---|---|
| `src/reader.py` | The core: byte-level binary search with boundary snapping |
| `src/queries.py` | Search, extrema and SMA, plus paging and gap detection |
| `src/catalog.py` | Symbol index and path safety |
| `src/cache.py` | Bounded LRU of open readers |
| `src/server.py` | MCP tool surface |
| `src/obs.py` | stderr-only logging and dev-mode tracing |
| `tests/` | 410 tests, including the naive oracle in `tests/reference.py` |
| `bench.py` | Benchmark harness |
