# OHLCV MCP Server: Architecture and Design Rationale

**Status:** implemented. Benchmarks in section 14 are measured against the real
server via `python bench.py`, not a prototype. The suite is 410 tests, all passing
(`python src/tests.py`, add `--slow` for the 1e4-file scale suite).

**Last updated:** 2026-08-19

---

## 1. Problem and constraints

Agents need to query market data held as CSV files on a server. Three
capabilities are required:

1. **Search** OHLCV values for an asset over a time window.
2. **Extrema**: maximum and minimum OHLCV values over a time window.
3. **SMA**: simple moving average of an OHLCV field over a variable lookback period.

Constraints:

| Constraint | Consequence for this design |
|---|---|
| Must operate on the CSV files directly | No SQLite, DuckDB, Parquet conversion, or persisted index |
| No in-memory or filestore database | Only *file metadata* may be cached, never the data itself (see 5.3) |
| Must scale to ~1e4 CSV files | File count must not appear in single-query cost |
| Design decisions should be justified | Every decision below carries a rationale and, where possible, a measurement |

The constraint set is the design. Forbidding a database removes the usual answer
(index the data, query the index), so the entire problem becomes: *how do you get
random access into a flat text file without building an index?* Section 4 is the
answer, and everything else follows from it.

---

## 2. Data profile (measured)

Measured from `data/` on 2026-08-19:

| Property | Value |
|---|---|
| Files | 6 (GLD, IWM, QQQ, SLV, SPY, USO) |
| Rows per file | 499 data rows + 1 header |
| File size | 44,473 to 46,131 bytes |
| Bytes per row | 88 to 91 average; **individual rows 65 to 94 bytes** |
| Schema | `Date,Open,High,Low,Close,Volume` |
| Date format | ISO-8601 `YYYY-MM-DD` |
| Date range | 2024-07-22 to 2026-07-17 (identical across all six) |
| Sorted ascending | Yes, all files |
| Duplicate dates | None |
| Empty or malformed fields | None |
| Zero-volume rows | None |
| Weekend gaps | 90 per file |
| Missing weekdays | 21 per file, **identical set across all six symbols** |

Four properties of this data drive the design:

**2.1 Dates are ISO-8601, so lexicographic order equals chronological order.**
This is what makes byte-level binary search possible without parsing dates.

**2.2 Rows are date-ascending.** Binary search requires this. It is a
*precondition*, not something the design verifies per query. See 4.4.

**2.3 Rows are variable width** (65 to 94 bytes). Record arithmetic
(`offset = header + n * row_width`) would be incorrect. Probes must snap to line
boundaries. See 4.2.

**2.4 Float precision is an artifact.** Values appear as `221.5800018310547`,
which is the float32 representation of `221.58`. The upstream feed stored float32
and widened to float64. Trailing digits beyond ~7 significant figures carry no
information, which makes response rounding lossless. See 9.4.

The 21 missing weekdays are US market holidays: Labor Day, Thanksgiving,
Christmas, New Year, MLK Day, Presidents Day, Good Friday, Memorial Day,
Juneteenth, Independence Day. One of them, **2025-01-09**, is the national day of
mourning for Jimmy Carter. It appears in no standard holiday calendar. This single
date is the argument for the gap policy in section 8.

---

## 3. Architectural overview

### 3.1 Layers

```
+-------------------------------------------------------------+
|  MCP transport (stdio)                                       |
+-------------------------------------------------------------+
|  server.py     tool definitions, JSON schema, error mapping  |
+-------------------------------------------------------------+
|  queries.py    search / extrema / sma, paging, gap detection |
+-------------------------------------------------------------+
|  reader.py     mmap + binary search + row iteration          |
+-------------------------------------------------------------+
|  cache.py      bounded LRU of handles       catalog.py       |
|                                             symbol -> path   |
+-------------------------------------------------------------+
|  filesystem    data/*.csv                                    |
+-------------------------------------------------------------+
```

Dependencies flow one direction only: `server -> queries -> reader -> {cache, catalog}`.

**Rationale.** `reader.py` is the only module that knows the storage format is CSV.
Everything above it operates on parsed rows. If the constraint were lifted and the
data moved to Parquet or a columnar store, one file changes. This is not
speculative generality: it is the natural seam, and placing it here costs nothing.

### 3.2 Module map

```
src/
  main.py       entrypoint: env config, server construction, stdio transport
  server.py     MCP tool registration, argument schemas, error translation
  queries.py    the three capabilities, cursor paging, gap annotation
  catalog.py    lazy symbol index, symbol validation, path resolution
  reader.py     CsvReader: mmap, header parse, seek_ge/seek_gt, iter_rows
  cache.py      ReaderCache: bounded LRU, mtime/size invalidation
  models.py     Bar, Field enum, date parsing, Cursor encode/decode
  obs.py        logging setup, dev-mode tracing, counters, timers
  tests.py      pytest entrypoint (matches the .cpad `test` target)

bench.py        benchmark harness (project root, not src/: it prints, and
                src/ may not write to stdout while serving MCP)
tests/          suite plus the naive oracle in tests/reference.py
```

### 3.3 Request flow

```
tool call
  -> validate args (schema + date parse + field enum)
  -> catalog.resolve(symbol)            ~0 ms, cached; rejects unknown symbols
  -> cache.get(path)                    LRU hit (~50 us), or open+mmap on miss
  -> reader.seek_ge(start)              O(log n), ~41 readline probes at 2M rows
  -> reader.iter_rows() until > end     O(window), lazy, no full materialization
  -> queries: reduce / roll / paginate
  -> annotate gaps, encode response
```

---

## 4. Core mechanism: byte-level binary search

### 4.1 Why it works

The file is sorted by an ISO-8601 date in column 0. ISO-8601 has the property that
lexicographic byte comparison is equivalent to chronological comparison. Therefore
a target date can be located by comparing the **first 10 raw bytes** of a row
against the target string, with no date parsing at all.

This eliminates one `strptime` call per row examined. On the 2M-row benchmark file
that is 2,000,000 parse operations avoided in favour of ~27.

### 4.2 Boundary snapping

Because rows are variable width (2.3), a byte offset chosen by bisection almost
never lands on a row start. The probe therefore:

1. Seeks to the midpoint byte.
2. Discards the remainder of the partial line (unless at position 0).
3. Records the position, reads the full next line, compares its first 10 bytes.

This costs up to two `readline()` calls per bisection step, which is why locating a
window start in a 2M-row file takes **41 readline calls** rather than the
`log2(176MB) = 27.4` a naive count suggests. The constant factor is acceptable and
the correctness is not negotiable.

### 4.3 Primitives

| Primitive | Semantics | Use |
|---|---|---|
| `seek_ge(d)` | byte offset of first row with `date >= d` | inclusive window start |
| `seek_gt(d)` | byte offset of first row with `date > d` | inclusive window end |
| `iter_rows(a, b)` | yields raw line slices in `[a, b)` | payload read |
| `count_rows(a, b)` | `\n` count in byte range, no parsing | pagination totals (9.3) |

An inclusive upper bound is `seek_gt(end)`, not `seek_ge(end)`. Getting this wrong
produces an off-by-one that silently drops the final bar of every window. It was
in fact the first bug found in the prototype, which is why the property test in
16.2 exists.

### 4.4 The sortedness precondition

Binary search returns wrong answers, silently, on an unsorted file. The design
choice is to treat sortedness as a **documented contract** rather than verify it
per query, because verification is O(n) and would defeat the entire mechanism.

Mitigation: an opt-in `--verify` startup pass that scans each file once and reports
violations. Cost is bounded by corpus size and paid once, not per request. Files
that fail verification are excluded from the catalog with a logged reason rather
than served incorrectly.

**Rejected:** per-query sanity check (compare the located row's date against the
request). It catches only some violations, costs something on every request, and
provides false confidence. Better to be explicit about the contract.

---

## 5. Caching strategy

### 5.1 What is cached

A bounded LRU (`collections.OrderedDict`) keyed by file path, holding:

- the open file object and its `mmap`
- header column index map
- data start offset (byte after the header line)
- `(mtime, size)` fingerprint for invalidation

### 5.2 Why bounded, and why small

Holding all 10,000 files open simultaneously was measured at **211.7 MB RSS and
10,000 file descriptors** for the mappings alone, before any query. Against a 2 GB
container that is 10% of memory, and on a container with the common `ulimit -n` of
1024 it fails hard at file 1025.

**A miss is cheap but not free, and an earlier version of this document overstated
that.** Measured across a working set of 500 distinct files: 0.0508 ms per query
when the cache holds the working set, 0.0792 ms when it thrashes. A miss costs
**1.6x a hit**, so cache size does matter once the working set exceeds it, though
less than this document claimed at 2.6x. The descriptor and mapping ceilings above,
not the miss cost, are what actually bound the cache.

The earlier claim that hits and misses were identical came from a flawed benchmark:
it re-queried a single symbol with `maxsize=1`, which measures reopening one
maximally hot mapping rather than sweeping distinct files. `bench.py` now sweeps a
distinct working set.

So the bound is justified by **descriptors and memory, not by misses being free**:
10,000 simultaneous mappings cost 212 MB of RSS and 10,000 descriptors (14.3), and
a container with the common 1024 limit fails hard at file 1025. Within that ceiling,
bigger is better, which is what the thrash warning in 17.8 exists to tell you. Cache
size is configurable via `CACHE_SIZE`, defaulting to 256.

A pathology worth knowing: under a sequential sweep of a working set larger than the
cache, LRU is the worst possible policy, because every entry is evicted exactly
before it is next needed. Measured hit rate in that regime is 0.00 regardless of
cache size, which is why the warning reports the ratio rather than the raw count.

**This is the clearest example of a decision that measurement reversed.** The
intuitive design caches aggressively. The number says caching buys nothing and
costs a hard failure mode.

### 5.3 The constraint boundary

"No in-memory or filestore database" needs a line drawn explicitly, because the
cache is where a database would sneak in.

| Cached | Verdict | Reasoning |
|---|---|---|
| Byte offsets, header layout, mtime, size | **Permitted** | Access-path metadata about the *file*, not the data in it |
| Symbol to path mapping | **Permitted** | Directory metadata, rebuilt in 5 ms |
| Computed min/max/SMA per file | **Avoided** | A materialized view, which is what a database maintains |
| Any sidecar index written to disk | **Prohibited** | A filestore database under a different name |

The design stays on the first two rows. Where a derived value would be cached in
process, it is invalidated by `(mtime, size)` and never persisted.

### 5.4 Invalidation

Every cache hit re-stats the file and compares `(mtime, size)`. A change evicts and
reopens. Market data files are append-only in normal operation, but a corrected
bar or a backfill rewrites the file, and serving a stale mmap would return numbers
that no longer exist upstream. The stat call is cheap relative to the query.

---

## 6. Tool surface

```
list_symbols(prefix?, limit?)
    -> available symbols with their coverage ranges

get_ohlcv(symbol, start, end, fields?, interval?, limit?, cursor?)
    -> windowed bars, paginated

get_extrema(symbol, start, end, field, kind?)
    -> max and/or min, with the date each occurred and bars examined

get_sma(symbol, period, start?, end?, field?, limit?, cursor?)
    -> rolling average series, paginated
```

### 6.1 Why `list_symbols` exists

It is not one of the three core capabilities. Without it, the calling model *guesses* tickers, and a
guess like `APPL` produces a not-found that the model cannot distinguish from
"this asset has no data." Discovery costs 5 ms (measured, `os.scandir` over 10k
files) and removes a whole class of silent agent failure.

### 6.2 Designing for an LLM consumer

The consumer of these tools is a context window, not a program. That changes three
things relative to a conventional API:

- **Responses must be bounded.** See section 9. Unbounded output is a correctness
  problem for the caller, not merely a performance one.
- **Errors must be actionable.** `"symbol 'APPL' not found. Closest match: 'AAPL'"`
  and `"SPY has no data before 2024-07-22 (earliest available)"` let the model
  self-correct. A stack trace or a bare `KeyError` does not.
- **Semantics must be stated in the tool description.** In particular that SMA
  periods count *bars*, not calendar days (8.3).

### 6.3 Returning the extremum's date

`get_extrema` returns `{value, date, bars_examined}` rather than a bare number. An
agent asking "what was the high" nearly always needs "and when," and `bars_examined`
lets it distinguish a maximum over 3 bars from one over 250. Both are free during
the single pass.

---

## 7. Capability design

### 7.1 Search

```
resolve -> seek_ge(start) -> iterate until date > end -> project fields
```

Cost `O(log n + w)` where `w` is the window size. No full-file materialization at
any point. Gap-agnostic by construction: the search operates on byte positions, so
dates that do not exist simply are not encountered.

### 7.2 Extrema

Identical seek, then a single pass tracking running max and min plus the date of
each. No sort, no intermediate list, `O(w)` time and `O(1)` space.

Both max and min are computed in the same pass regardless of which was requested,
because the second one is free once the rows are in hand.

### 7.3 SMA

The subtle capability, for two reasons.

**Lookback crosses the window boundary.** SMA(20) for a window starting 2025-01-01
requires the 20 bars *ending* at that date, which includes 19 bars from *before*
the requested window. The naive implementation averages only bars inside the
window and is wrong for the first `period - 1` outputs.

**The lookback start date cannot be computed arithmetically.** Trading days are not
calendar days: weekends, holidays and the occasional one-off closure (2.4) mean
"20 bars back" has no fixed calendar offset.

Algorithm:

1. `seek_ge(start)` to find the window start offset.
2. Estimate `back_bytes = period * avg_row_width * 1.5` and seek to
   `max(data_start, start_offset - back_bytes)`.
3. Snap forward to the next line boundary.
4. Read forward, buffering, discarding until exactly `period - 1` bars remain
   before the window start.
5. If the estimate fell short, widen it and retry. If the file start is reached
   first, history is genuinely insufficient.
6. Roll a `deque` plus running sum forward through the window.

Cost `O(log n + period + w)`. The rolling sum makes the series `O(w)` rather than
`O(w * period)`.

**Insufficient history returns `null`, not a short average.** For the first 19 bars
of a file, SMA(20) is undefined. Emitting a 6-bar mean labelled as SMA(20) is a
wrong number that propagates silently into whatever the agent does next. An
explicit null is recoverable; a plausible wrong number is not.

**Float drift.** A rolling sum that adds and subtracts accumulates error over long
series. At 499 rows this is irrelevant. At 2M rows it is not. Mitigation is to
recompute the sum from scratch every `period * 100` iterations, bounding drift at
negligible cost. Documented rather than silently accepted.

---

## 8. Gap handling

### 8.1 Two kinds of gap

| Kind | Cause | Correct response |
|---|---|---|
| **Structural absence** | Weekend, holiday, market closed | Not missing data. Nothing to do. |
| **True gap** | Halt, IPO/delisting boundary, feed outage, different exchange calendar | Real absence. Surface it. |

All 111 gaps in the current data are structural. At 1e4 files, true gaps will exist.

### 8.2 Governing policy: never synthesize

**The file is the source of truth for which sessions exist. Rows are never
invented, and forward-fill is never applied by default.**

An MCP server that fabricates a bar for 2025-07-04 gives a trading agent a price
that never traded, with full confidence and no signal that it was manufactured.
Returning fewer rows than requested is a correct answer. Returning invented rows
is not.

### 8.3 Impact per capability

**Search and extrema** are unaffected. Byte-offset seeking does not care that some
dates are absent. A request covering only a holiday returns an empty result set
with a stated reason, which is a valid answer and not an error.

**SMA** is made gap-immune by a definitional choice that must be stated explicitly:

> **SMA(N) means N bars, not N calendar days.**

This matches standard financial convention and makes the calculation correct across
any gap pattern, because the algorithm in 7.3 walks back N *rows*. The requirement
is documenting it in the tool description, since a model requesting a "20-day SMA"
receives 20 trading sessions, spanning roughly 28 calendar days.

### 8.4 Surfacing, not filling

Where a returned window contains a discontinuity larger than a long weekend, the
response carries it as metadata:

```json
"gaps": [{"after": "2025-03-14", "before": "2025-04-21", "missing_sessions": 26}]
```

The agent can then tell that its 20-bar average spans a five-week hole and decide
what that means. The server does not decide for it.

### 8.5 Why a threshold, not a holiday calendar

Detection flags gaps exceeding a configurable threshold (default 5 calendar days,
which clears any long weekend). It deliberately does **not** use a holiday calendar.

The justification is in the data. `2025-01-09` was an unscheduled closure that no
static NYSE calendar contains. More importantly, at 1e4 files the corpus will hold
symbols on LSE, TSE, Euronext and possibly 24/7 crypto, each with a different
closure pattern and some with none. A calendar that assumes NYSE is wrong for most
of a large corpus. A threshold is occasionally imprecise but never structurally
wrong, and it needs no external dependency or annual maintenance.

### 8.6 Other data-quality cases

None of these occur in the current six files. All will occur at 1e4.

| Case | Handling |
|---|---|
| Duplicate dates | `seek_ge` still correct. Define last-wins, document it, flag in response metadata |
| Empty or `NaN` fields | Parse defensively. A bare `float("")` raises and kills the query. Emit null for that field, flag the row |
| Symbol coverage mismatch | `list_symbols` returns per-symbol coverage. Cross-symbol comparison over unaligned windows is misleading, so coverage is surfaced rather than assumed |
| Zero-volume rows | Valid data (illiquid session), not an error. Pass through |
| Unsorted file | Excluded at `--verify` time (4.4) |

---

## 9. Paging and response size

### 9.1 The measurement that forces this

Measured on `data/SPY.csv`:

| Payload | Bytes | Approx tokens |
|---|---|---|
| 499 rows, verbose JSON objects | 79,371 | **~19,800** |
| 499 rows, columnar + rounded | 28,842 | ~7,200 |
| 5,000 rows (20y daily), verbose | ~794,000 | **~198,000** |

One symbol, two years, naively encoded, costs roughly 20k tokens. A 20-year daily
request exceeds most context windows outright. For an MCP server, unbounded
response size is a **correctness problem for the consumer**, not a performance
concern.

### 9.2 Cursor-based, not offset-based

Paging is by opaque cursor, never `offset`/`skip`.

**Rationale.** Offset paging requires re-walking from the file start on every page,
making page `k` cost `O(k * page_size)`. It also shifts silently if rows are
appended between requests. A cursor carries the last date returned, so the next
page is `seek_gt(cursor_date)`, which is `O(log n)` **regardless of page depth**.

This falls directly out of the binary search design: resuming pagination is
literally the same operation as starting a query. Cursor paging is free here in a
way it would not be in a scan-based implementation.

Cursor payload (base64-encoded JSON, opaque to the caller):

```json
{"sym": "SPY", "after": "2025-03-14", "end": "2026-01-01",
 "fields": ["c"], "fp": "1755631234:44473"}
```

The `fp` fingerprint is `mtime:size`. Because CSVs are append-only in normal
operation, an append after the cursor position is safe to continue through, but
detecting it lets the response say so rather than paper over it.

### 9.3 Response envelope

```json
{
  "symbol": "SPY",
  "columns": ["d", "o", "h", "l", "c", "v"],
  "rows": [["2025-01-02", 584.64, 588.2, 580.9, 584.64, 45123400], ...],
  "total": 2517,
  "returned": 500,
  "truncated": true,
  "next_cursor": "eyJzeW0iOiJTUFkiLC4uLg==",
  "gaps": [],
  "coverage": {"first": "2024-07-22", "last": "2026-07-17"}
}
```

`total` is effectively free. Counting `\n` bytes in the window's byte range requires
no parsing: **0.02 ms for a 45 KB window, 2.0 ms for a 4 MB window** (measured).
Giving the caller an exact count up front lets it decide whether to page or narrow
its request, instead of discovering the size by exhausting it.

Default `limit` 500 rows, hard maximum 5,000, both configurable.

### 9.4 Two complements to paging

**`interval` aggregation (daily / weekly / monthly).** When an agent requests ten
years, the useful answer is usually 120 monthly bars, not 2,500 daily bars across
five round trips. Aggregation is a single pass over the same seek: open of the
first bar, max of highs, min of lows, close of the last, sum of volumes. For an LLM
consumer this is a better default than pagination, and paging becomes the fallback
for when every row genuinely is wanted.

**Columnar encoding with rounding**, measured at 64% smaller. Rounding is lossless
here for the reason in 2.4: the source values are widened float32, so digits beyond
~7 significant figures are storage artifacts and carry no information. This is
worth stating explicitly, because rounding financial data is normally a bad idea
and the justification is specific to this feed. The 64% is a comparison between
encodings and not a claim about what a client receives: transport framing roughly
triples whatever it is handed, for reasons measured in 14.5.

### 9.5 What does not need paging

`get_extrema` is a reduction returning one value per window regardless of window
size, so it is never paginated. `get_sma` returns a series and uses the identical
cursor mechanism as `get_ohlcv`.

---

## 10. Security

Every tool argument arrives from a language model and is therefore reachable by
prompt injection against whatever content that model has read. Arguments are
untrusted input.

| Risk | Mitigation |
|---|---|
| Path traversal (`../../etc/passwd` as a symbol) | Symbols are **resolved through the scanned catalog**, never string-concatenated into a path. An unknown symbol is a not-found, not a filesystem access |
| Symlink escape from `data/` | Resolve real paths at catalog build; reject entries outside the configured root |
| Resource exhaustion via huge `limit` | Hard maximum on `limit`, independent of the requested value |
| Resource exhaustion via huge `period` | `period` bounded; the SMA lookback is capped at file size |
| Descriptor exhaustion | Bounded LRU (5.2) |

The first row is the one that matters. `os.path.join(DATA_DIR, symbol + ".csv")` is
the obvious implementation and it is an arbitrary-file-read primitive.

---

## 11. Concurrency

MCP servers run on an asyncio event loop. **The SDK invokes tool callables directly
on that loop and does not thread them**, verified by inspecting the tool manager for
`to_thread` and `run_sync` and finding neither. A synchronous handler therefore
serialises every in-flight request.

So every tool handler is `async def` and hands its work to
`anyio.to_thread.run_sync`. `test_concurrent_tool_calls_do_not_block_each_other`
pins it: three 0.3 s calls complete in roughly 0.3 s rather than 0.9 s.

**The non-obvious reason it matters here:** `mmap` page faults are *invisible*
blocking. There is no syscall for the event loop to yield on, so a cold page fault
stalls every concurrent request with nothing in the code to point at. At a warm
0.05 ms this is immaterial; on cold cache or network-backed storage it is not.

Two consequences of running handlers off the loop:

- The LRU is guarded by a lock, since eviction closing an mmap that another thread
  is reading would segfault rather than raise.
- The catalog's lazy build is guarded too, since two requests can now arrive at an
  unbuilt catalog simultaneously.

An earlier revision of this document claimed the offload was in place when the code
was still synchronous. It was caught by checking the doc against the code rather
than by any test, which is an argument for the kind of structural assertions in
16.10 and 16.11 over prose.

---

## 12. Decision log

| # | Decision | Rationale | Evidence |
|---|---|---|---|
| 1 | mmap + byte-level binary search | Random access into flat text without an index | 0.039 ms vs 873 ms for full parse (14.1) |
| 2 | Compare raw bytes, do not parse dates | ISO-8601 sorts lexicographically | Avoids 2M `strptime` calls on the deep file |
| 3 | Snap probes to `\n` | Rows measured 65 to 94 bytes; record arithmetic is invalid | 2.3 |
| 4 | `seek_gt(end)` for inclusive upper bound | `seek_ge` silently drops the final bar | Actual prototype bug, now a test (16.2) |
| 5 | Bounded LRU, default 256 | Bounded by the 1024-FD wall and 212 MB of mappings, not by misses being cheap: a miss costs 1.6x a hit | 5.2, 14.2, 14.3 |
| 6 | Invalidate on `(mtime, size)` | Backfills and corrections rewrite files | 5.4 |
| 7 | Lazy catalog, no eager metadata scan | Coverage across 1e4 files is 318 ms even after optimisation, and ~32 s at 1e6 | 14.2 |
| 8 | Cache file metadata only, never aggregates | Keeps a defensible line against "you built a database" | 5.3 |
| 9 | Sortedness is a contract, verified opt-in | Per-query verification is O(n) and defeats the mechanism | 4.4 |
| 10 | `anyio.to_thread.run_sync` for all handler work | The SDK does not thread sync handlers, so they serialise every request; mmap faults block invisibly | 11 |
| 11 | Symbols resolved via catalog, never concatenated | Tool arguments are attacker-reachable | 10 |
| 12 | Never synthesize or forward-fill rows | A fabricated bar is an undetectable wrong answer | 8.2 |
| 13 | SMA counts bars, not calendar days | Standard convention; makes the calc gap-immune | 8.3 |
| 14 | Insufficient SMA history returns null | A short average labelled SMA(20) is silently wrong | 7.3 |
| 15 | Gap threshold, not a holiday calendar | 2025-01-09 is in no calendar; 1e4 files span many exchanges | 8.5 |
| 16 | Cursor paging, not offset | O(log n) per page at any depth; append-safe | 9.2 |
| 17 | `total` via newline count | Exact count with zero parsing, 0.02 ms per window | 14.4 |
| 18 | Columnar encoding + rounding | 64% payload reduction, lossless given float32 origin | 9.4, 2.4 |
| 19 | `interval` aggregation offered | 120 monthly bars beats 2,500 daily across 5 round trips | 9.4 |
| 20 | `list_symbols` added beyond the core three tools | Prevents silent ticker-guessing failures, costs 5 ms | 6.1 |
| 21 | **All logging to stderr, `print()` banned** | stdout is the MCP protocol channel. Verified: printed bytes land on the wire; some clients skip them, others fail the session, so corruption is intermittent | 17.1 |
| 22 | Dev mode via env vars, not code changes | Togglable against a running client without an edit-restart cycle | 17.2 |
| 23 | Log `probes` and `rows_scanned` per seek | Makes the core performance claim observable per request rather than asserted | 17.4 |
| 24 | `VERIFY_QUERIES` reuses the test oracle | A separate verification implementation would itself need verifying | 17.5 |
| 25 | `server_stats` tool gated behind dev mode | You interact with an MCP server through an agent; internal state should be askable | 17.6 |
| 26 | Offline CLI harness for every capability | Debugging through a language model is slow, lossy and nondeterministic | 17.7 |
| 27 | Log sizes and counts, never response bodies | An 80 KB body per request makes stderr useless | 17.10 |
| 28 | Tools annotated `read_only_hint=True` | Nothing here mutates; saying so lets clients skip confirmation prompts | 16.11 |
| 29 | Test both in-process and real-subprocess transports | Framing and stdout purity are invisible to an in-process client | 16.11 |
| 30 | Pin `mcp>=2.0,<3` | 1.x exposes FastMCP at a different path with camelCase models; a 1.x resolve fails to import | `requirements.txt` |
| 31 | `peek_coverage` uses plain I/O, not mmap | mmap takes ~2 page faults per file into a fresh address range; buffered reads take ~0. Measured 21x (0.669 ms to 0.031 ms per file) | 14.2 |
| 32 | Catalog only calls `resolve()` on symlinks | A real file scandir found inside the resolved root is inside it; resolving every file cost 250 ms at 1e4 versus 32 ms | 14.2 |
| 33 | Thrash warning backs off exponentially | A fixed interval emitted 3,200 identical lines in one benchmark run, which trains you to ignore the warning | 17.8 |
| 34 | Source values rounded, computed values not | The float32 argument (2.4) applies to feed data. An SMA is a genuine float64 result and is returned at full precision | 9.4 |
| 35 | `last_date()` searches a bounded tail window | `rfind` bounded at `data_start` touches every page of the file; a 4 KB tail window touches one or two | 14.2 |
| 36 | Data directory resolves from `__file__`, not the CWD | An MCP client launches the server from an arbitrary directory; a relative default made it unusable outside the repo root | 17.7 |
| 37 | Strip root log handlers pointed at stdio | Constructing an MCPServer installs one, duplicating every line; a root handler on stdout would corrupt the frame stream | 17.1 |

---

## 13. Rejected alternatives

| Alternative | Why rejected |
|---|---|
| SQLite / DuckDB over the CSVs | Explicitly prohibited. Also the correct answer if it were not, which is worth saying out loud |
| Persisted sidecar index (offsets, per-file min/max) | A filestore database renamed. Violates the constraint in spirit and in fact |
| Load all files into memory at startup | Measured 720 MB for 462 MB of CSV. At realistic depth (1e4 x 1M rows) it is ~900 GB. Prohibited anyway |
| pandas per request | 907 ms per query, 43,000x slower than the seek. Parses every column to return six values |
| Linear scan with early exit | 589 ms vs 0.039 ms on the deep file (14.1). Simple and correct, but 15,000x slower and scales with file depth |
| Fixed-width record arithmetic | Rows are 65 to 94 bytes. Would be fast and wrong |
| Hold all files open and mmap'd | 212 MB RSS and 10k FDs for zero measured benefit over a 256-entry LRU |
| Offset-based paging | O(k * page_size) for page k, and shifts under concurrent appends |
| Hardcoded exchange holiday calendar | Wrong for 2025-01-09, and wrong for most symbols in a multi-exchange corpus |
| Forward-fill gaps to a regular grid | Fabricates prices that never traded |
| Logging to stdout, or any `print()` | Verified to inject non-protocol bytes into the JSON-RPC stream. Tolerated by some clients, fatal in others (17.1) |
| Writing logs to a file | Adds rotation, permissions and disk-full failure modes. stderr redirects fine |
| A separate verification implementation for dev mode | Would need its own verification. Reusing the test oracle does not |
| Leaving `VERIFY_QUERIES` available in production | 7.2x cost on a small window (17.2), and a server that disagrees with itself has no defined behaviour |
| Full request/response body logging | 80 KB per response makes the log unreadable at any useful verbosity |

---

## 14. Benchmarks

**Method.** Measured against the implementation in `src/`, single-threaded, warm
page cache, CPython 3.13.7 on macOS (Darwin 25.5.0). Reproduce with `python bench.py`
(`--quick` for a tenth-scale run, `--memory` to add the 14.3 rejected-alternative
rows, which each run in a fresh process because `ru_maxrss` is a high-water mark,
`--wire` to add 14.5, which needs a live MCP session rather than a function call).
Synthetic corpora mirror the shape of `data/`: 10,000 files x 500 rows (462.8 MB)
and one deep file of 2,000,000 rows (176.3 MB). Figures are best-of-N and every
number below comes from one clean run, so the table is internally consistent.
Nothing else may be running: the fan-out row roughly doubles under a concurrent
test suite.

The host is not the 2 GB target container, and every figure is warm-cache. See 15.3.

### 14.1 Window query inside a 2M-row / 176 MB file

A 30-row window taken from the **middle** of the file, so the linear scan has to
work for it. An earlier prototype measured a window near the start, which flattered
the scan considerably.

| Approach | Best | Relative |
|---|---|---|
| **CsvReader binary search** | **0.039 ms** | 1x |
| csv linear scan, early exit | 589 ms | **15,111x slower** |
| `pandas.read_csv` full parse | 873 ms | **22,382x slower** |

Probes to locate the window: **42 line reads**, against 2,000,000 rows in the file.

### 14.2 10,000-file corpus (462.8 MB)

| Operation | Time |
|---|---|
| Catalog build (`os.scandir`, filenames only) | 31.7 ms |
| Coverage (first and last date) for all 10,000 symbols | 318 ms |
| Point query, cache holds the working set | 0.0508 ms |
| Point query, cache thrashing (all misses) | 0.0792 ms (**1.6x**) |
| Fan-out: max Close across all 10,000 files | 6.7 s |

The two point-query rows are measured by sweeping 500 distinct files, not by
re-querying one. See 5.2 for why that distinction matters and what it corrected.

The thrash penalty is 1.6x, not the 2.6x claimed here previously, and the fan-out
is 6.7 s rather than the 25 to 34 s claimed. Both older figures predated
`peek_coverage` and neither was reproducible with the harness this section names.
The fan-out is also the one row sensitive to machine load: it measured 13.7 s with
a test suite running alongside, so treat it as an order of magnitude, not a
constant.

**Why coverage was 12 s before `peek_coverage`.** Not mmap construction, which
measures 0.07 ms per file. Two things: `last_date()` used `rfind` bounded at
`data_start`, touching every page of the file (decision 35), and mmap faults pages
into a fresh address range per file where a buffered read does not. Measured with
`ru_minflt`: the mmap path takes **2.0 minor faults per file at 0.669 ms**, the
buffered path **~0 faults at 0.031 ms**. mmap earns its cost through repeated random
access inside one file; it is the wrong tool for reading two lines once.

### 14.3 Memory and descriptors

| State | RSS | FDs |
|---|---|---|
| Bounded LRU(64), 3,334 distinct files touched | **+0.0 MB** | 64 |
| 10k files held open and mmap'd, headers touched | 211.7 MB | 10,000 |
| Same, all pages faulted in | 539.4 MB | 10,000 |
| pandas holding all 10k parsed (prohibited design) | 680.9 MB | - |

The first row is the implemented design; the rest measure what the rejected
alternatives would have cost, and need `--memory` plus a soft descriptor limit
the harness raises for itself. The descriptor column is the point: the bounded
cache holds exactly its 64, whatever the corpus size.

### 14.4 Payload and counting

| Operation | Result |
|---|---|
| Exact row count, one 30-row window (newline count) | 0.0037 ms |
| Exact row count, whole 176 MB / 2M-row file | 231.6 ms |
| 499 rows as verbose JSON objects | 79,371 bytes, ~19,842 tokens |
| 499 rows columnar + rounded, **as encoded** | 28,789 bytes, ~7,197 tokens |
| Reduction | **64% smaller** |

### 14.5 What the client actually receives

The row above says "as encoded" rather than "as served", because those two are not
the same number and an earlier version of this table conflated them. Encoding is
what 9.4 controls; framing is what the transport does to it afterwards, and framing
is larger. Measured over a real MCP stdio session with `python bench.py --wire`:

| Component | Bytes | Tokens |
|---|---|---|
| Whole payload compacted once (the floor) | 25,984 | ~6,496 |
| `content` text block, as the SDK indents it | 52,020 | ~13,005 |
| `structuredContent` copy of the same object | 25,984 | ~6,496 |
| **Whole `CallToolResult` on the wire** | **83,158** | **~20,789** |

That is **3.20x** the floor, and it lands slightly above the 79,371-byte verbose
form that 14.4 exists to beat. Both multipliers are the framing, not the encoding,
and neither is a defect:

- **The duplicate copy is required behaviour.** A tool with an output schema returns
  `structuredContent`, and the spec says a tool that does so SHOULD *also* return
  the serialized JSON in a TextContent block, for clients that predate structured
  output. Suppressing it would make the server non-conformant to save tokens.
- **The indentation is the SDK's default**, applied at `func_metadata.py` when a
  handler returns anything other than a `str`. The spec is silent on formatting and
  its own worked example shows the text block compact, so this is a choice rather
  than a requirement, but it is not a violation.

Getting to the floor means returning pre-serialized compact strings with
`structured_output=False`, measured at 27,103 bytes: a 3.07x reduction bought by
giving up structured output entirely. That is a protocol-level trade, not a tuning
knob, and it is deliberately not taken here.

The honest reading of 9.4 is therefore narrower than it first appears. Columnar
encoding does cut the payload by 64% **against the alternative encoding**, and that
comparison is like-for-like: both forms are the same rows, compacted the same way.
It does not mean a client receives 7,197 tokens. It receives roughly 20,789, and
would have received roughly three times that again without the columnar form, since
framing multiplies whatever it is given. The optimisation is real and it compounds;
it is just not the last word on what crosses the wire.

## 15. Scaling analysis and known limits

### 15.1 What scales

**Single-symbol queries are corpus-independent.** Cost is `O(log rows)` for the seek
plus `O(window)` for the payload, and the query touches exactly one file. Going from
1e4 to 1e6 files changes single-query latency by nothing: a point query against the
10,000-file corpus is 0.051 ms, the same as against the six-file corpus. This is
the central claim of the design, and `test_query_latency_is_independent_of_corpus_size`
asserts it directly.

**Catalog build scales acceptably if it stays lazy.** `os.scandir` at 1e4 is 32 ms,
extrapolating to roughly 3 s at 1e6. Coverage across all 1e4 symbols is 318 ms, so
roughly 32 s at 1e6, which is why it is derived per symbol on demand and memoised
rather than built eagerly at startup.

### 15.2 What does not scale

**Cross-sectional fan-out is the real ceiling.** Running `get_extrema` across all
10,000 symbols takes **6.7 s** single-threaded, and it is load-sensitive: the same
sweep measured 13.7 s with a test suite running alongside. Unlike point queries it
scales linearly in both file count and file depth:

| Corpus | Point query | Full fan-out |
|---|---|---|
| 1e4 x 500 rows (current shape, 460 MB) | 0.051 ms | 6.7 s |
| 1e4 x 5,000 rows (20y daily, 4.5 GB) | 0.051 ms | ~1 min |
| 1e4 x 1,000,000 rows (10y minute, 900 GB) | 0.051 ms | ~4 h |

Two honest qualifications. First, 6.7 s is the cost *through the query API*, which
decodes every field into Python floats and builds a result object per symbol; a
purpose-built raw-byte scan is several times faster, and that is what a real
cross-sectional tool would use. Second, the numbers scale from a measurement, not
from a run at that size.

The framing stands regardless: this architecture makes *per-asset* queries
indifferent to scale and does nothing for *cross-asset* ones. No cross-sectional
tool is exposed, which is a deliberate scope decision rather than an oversight. If
one is required, the mitigations are a raw-scan path, process-level parallelism over
file shards, and early termination. At the top of that table the constraint itself
would need revisiting.

### 15.3 Known limits and unmeasured risks

- **Cold page cache is unmeasured.** All figures are warm. Binary search touches
  roughly 27 pages against a full scan's 43,000, so the ratio should hold or improve
  when cold, but this is reasoning, not measurement, and is not claimed as a result.
- **Network-backed storage is unmeasured** and would change the picture
  substantially, particularly for the invisible-blocking issue in section 11.
- **The target container is 2 GB** and is not the benchmark host. The 212 MB
  mapping overhead figure is what makes the bounded LRU non-optional there.
- **Single deep file limit.** A file exceeding available address space cannot be
  mmap'd whole and would need windowed mapping. Not reached at any realistic size on
  64-bit.

---

## 16. Test strategy

Run via the `.cpad` `test` target: `python src/tests.py`. Add `--slow` to include
the scale suite, which generates roughly 460 MB.

410 tests across 12 modules:

| Module | Tests | Covers |
|---|---|---|
| `tests/reference.py` | (oracle) | Naive implementations used as the test oracle |
| `test_reference.py` | 60 | The oracle itself, plus corpus preconditions. **Runs without `src/`** |
| `test_reader.py` | 51 | Seek primitives, boundary snapping, the property test (16.2) |
| `test_search.py` | 50 | `get_ohlcv`, window boundaries, validation, aggregation |
| `test_protocol.py` | 47 | The MCP boundary: schemas, error mapping, serialization, stdio framing (16.11) |
| `test_sma.py` | 37 | Lookback across the window start, bar counting, numerics |
| `test_catalog.py` | 38 | Symbol resolution, coverage, path safety (16.8) |
| `test_paging.py` | 35 | Cursor invariants, envelope, payload size |
| `test_observability.py` | 28 | Dev mode, stdout purity, self-verification (16.10) |
| `test_extrema.py` | 24 | Max/min, ties, empty windows |
| `test_gaps.py` | 22 | Structural vs true gaps, malformed data |
| `test_cache.py` | 13 | LRU bounds, invalidation, descriptor discipline |
| `test_scale.py` | 5 | 1e4-file corpus, marked `slow`, opt-in |

The suite was written against the API specified in this document before `src/`
existed, so the specification is what the tests pin rather than the other way round.
`src/tests.py` still exits non-zero if the implementation is missing and everything
skips, because a fully-skipped run is not a passing run.

### 16.1 Golden tests against the real data

Fixed windows over the six provided files with hand-verified expected values.
Cheap, and they catch schema and parsing regressions immediately.

### 16.2 Property test: binary search equals linear scan

**The highest-value test in the suite.** Over randomized `(symbol, start, end)`
triples, the binary search result must be byte-identical to a naive linear scan of
the same file.

Rationale: the entire design rests on one clever mechanism, and clever code needs
an oracle. The linear scan is obviously correct and unbearably slow, which makes it
a perfect reference implementation. This test is what caught decision 4 in the
prototype.

Randomized inputs deliberately include dates that fall on weekends, on holidays,
before the first row, after the last row, and exactly on row boundaries.

### 16.3 Boundary cases

| Case | Expected |
|---|---|
| Window entirely before file start | Empty result, coverage stated |
| Window entirely after file end | Empty result, coverage stated |
| Window covering exactly one row | One row |
| `start == end` on a trading day | One row |
| `start == end` on a holiday | Empty, not an error |
| Window edges landing exactly on row starts | Both endpoints inclusive |
| `start > end` | Validation error with a clear message |
| First and last row of the file | Present, not truncated |

### 16.4 SMA correctness

| Case | Expected |
|---|---|
| Lookback crossing the window start | Uses bars before the window (7.3) |
| Lookback crossing a holiday gap | Counts bars, not days (8.3) |
| First `period - 1` bars of a file | `null`, not a short average |
| `period` = 1 | Equals the raw field |
| `period` > file length | All null, with a stated reason |
| Rolling sum vs recomputed mean | Agree within tolerance over a long series (7.3) |

### 16.5 Paging

| Case | Expected |
|---|---|
| Full traversal by cursor | Concatenated pages equal the unpaged result exactly |
| No duplicated or skipped rows at page boundaries | Verified by set comparison |
| Final page | `next_cursor` is null, `truncated` false |
| `total` from newline count | Equals actual row count |
| Cursor after file append | Detected via fingerprint, continues correctly |
| Malformed or truncated cursor | Clear error, no crash |

### 16.6 Gaps and data quality

Fixture files constructed for cases absent from the real data: a duplicated date, an
empty `Close`, a `NaN` volume, a multi-week gap, a single-row file, a header-only
file, a file with CRLF line endings, and an unsorted file (which must be rejected by
`--verify`, not served).

### 16.7 Cache behaviour

| Case | Expected |
|---|---|
| Eviction under a cache smaller than the working set | Correct results, no descriptor leak |
| Descriptor count stays bounded across many symbols | Verified by counting open FDs |
| File modified between queries | Fresh data served, old mmap closed |
| Concurrent access during eviction | No use-after-close |

### 16.8 Security

Symbol arguments containing `../`, absolute paths, null bytes, and symlinks pointing
outside `data/` must all resolve to a not-found, and must never touch the
filesystem outside the configured root.

### 16.9 Scale

Against the generated 10,000-file corpus: descriptor ceiling holds, latency does not
degrade with corpus size, catalog build stays within budget. Not run by default,
since it generates roughly 460 MB.

### 16.10 Observability

| Case | Expected |
|---|---|
| **stdout is byte-empty after a full query battery** | Nothing but JSON-RPC ever reaches stdout (17.1) |
| Dev mode off | No DEBUG or INFO records emitted |
| Dev mode on | Per-request trace contains probes, rows scanned, rows returned, duration |
| `probes` stays logarithmic as file depth grows | Proves the seek did not degrade to a scan (17.4) |
| Cache hit and miss both logged distinguishably | Hit rate is derivable from logs alone |
| `VERIFY_QUERIES=1` on a correct query | No discrepancy record |
| `VERIFY_QUERIES=1` against a deliberately broken seek | CRITICAL discrepancy record emitted |
| Correlation id present on every record of a request | Interleaved concurrent requests remain separable |
| Slow-query threshold exceeded | WARNING emitted with the duration |
| Oversized payload | WARNING emitted with the token estimate |
| `LOG_FORMAT=json` | Every line parses as JSON |
| Logging raises (closed stderr) | Query still returns; observability never breaks the server |

### 16.11 Protocol boundary

Every other module constructs `QueryEngine` and friends as plain Python objects,
which leaves the entire top layer of 3.1 untested. Failures that only appear at the
protocol boundary:

| Case | Why it is invisible below the boundary |
|---|---|
| Tool schema wrong or absent | A model can only call what the schema describes. Nothing in-process reads it |
| Error becomes an unhandled exception | In-process tests assert `pytest.raises`. Over the wire that may kill the session instead of returning `is_error` |
| Response is not JSON serializable | A `date` or non-finite float passes every in-process assertion, then fails at the wire |
| `NaN` / `Infinity` in the payload | `json.dumps` emits them bare, which is not valid JSON. Strict parsers reject the whole message |
| Cursor mangled by JSON round trip | Opaque strings are exactly where encoding bugs hide |
| Non-protocol bytes on stdout | Only observable by inspecting the real subprocess pipe |

Covered by two transports: `Client(server)` in-process for schema and behaviour, and
a real subprocess driven over pipes for framing. The stdio tests assert that every
stdout line parses as JSON after a battery including a path-traversal attempt and a
dev-mode run at DEBUG.

Two assertions worth singling out. `test_sma_description_states_that_period_counts_bars`
checks that the bar-versus-calendar-day semantics of 8.3 are actually discoverable by
the caller, because semantics documented only here are semantics the model never sees.
And `test_session_survives_a_tool_error` pins the difference between a tool failing
and a server failing.


---

## 17. Development mode and observability

### 17.1 The constraint that governs all logging

MCP over stdio uses **stdout as the protocol channel**. A stray `print()` injects
non-JSON-RPC bytes directly into the frame stream. Verified against `mcp` 2.0.0 by
inspecting the raw subprocess pipes: `sys.stdout` inside a tool handler is the real
stdout, the SDK does not shield it, and printed bytes appear on the wire interleaved
with JSON-RPC frames.

What happens next is **client-dependent**. The SDK's own `ClientSession` skips the
unparseable line and returns a valid result; a stricter client fails the session with
an opaque parse error and nothing useful logged server-side. That makes the failure
mode intermittent and dependent on who is calling, which is worse than a clean break:
it survives local testing and fails in someone else's client.

Therefore: **all diagnostic output goes to stderr, without exception.** Logging is
configured with an explicit `StreamHandler(sys.stderr)` and the root logger is never
left to default. A test asserts that stdout remains byte-empty across a full query
battery (16.10) and that real subprocess stdout parses as JSON line by line (16.11).
Both are needed: the in-process check cannot see framing, and the subprocess check is
the only one that observes what actually goes on the wire.

One further hazard found while wiring the server into a client: **constructing an
`MCPServer` installs a handler on the root logger.** Because this module's logger
propagates, that duplicated every line the server emitted. The deeper problem is
that a root handler is shared state any library in the process can point wherever
it likes, so `sanitize_root_logging()` removes root handlers bound to stdio after
the server is built, and a test asserts none survive.

This is also why `print()` debugging is banned here rather than merely discouraged.
The habit is harmless in most Python projects. Here it produces corruption that a
tolerant client hides from you during development and a strict client surfaces in
production, which is the worst available failure mode.

### 17.2 Modes

Controlled by environment variables so they can be toggled without code changes:

| Variable | Default | Effect |
|---|---|---|
| `DEV_MODE` | `0` | `1` enables per-request tracing, counters, and the `server_stats` tool |
| `LOG_LEVEL` | `WARNING` | Standard levels. `DEV_MODE=1` implies `DEBUG` unless overridden |
| `LOG_FORMAT` | `text` | `json` emits one JSON object per line for machine consumption |
| `VERIFY_QUERIES` | `0` | `1` runs the linear-scan oracle beside every query and logs mismatches |
| `SLOW_QUERY_MS` | `50` | Queries exceeding this emit a WARNING |
| `MAX_PAYLOAD_WARN_TOKENS` | `10000` | Responses exceeding this estimate emit a WARNING |

Three practical configurations:

- **Production**: defaults. WARNING and above only, no per-request output.
- **Development**: `DEV_MODE=1`. Full trace of every request through every layer.
- **Paranoid**: `DEV_MODE=1 VERIFY_QUERIES=1`. Every result cross-checked against a
  naive implementation. Against `data/`, that is 7.2x slower on a 20-row window
  (0.101 ms to 0.726 ms) and 1.4x on a 499-row one (1.888 ms to 2.585 ms): the
  oracle reloads the whole file either way, so the overhead is close to fixed and
  amortises as the window grows. Both are irrelevant at development volumes. An
  earlier claim of 240x here cited 14.1, which measures a different comparison
  entirely and does not support it.

### 17.3 What each layer reports

| Layer | Event | Fields |
|---|---|---|
| `server` | tool call received | correlation id, tool, arguments |
| `server` | response sent | payload bytes, estimated tokens, duration |
| `catalog` | index built | file count, duration, skipped files and why |
| `catalog` | symbol resolved | symbol, path, or rejection reason |
| `cache` | hit / miss / evict | path, cache size, open descriptor count |
| `cache` | invalidated | path, old and new `(mtime, size)` |
| `reader` | seek | target date, probes used, byte offset located |
| `reader` | iterate | rows yielded, bytes read |
| `queries` | completed | rows returned, truncated, gaps found, duration |

Every record carries the correlation id from 17.9.

### 17.4 The trace that proves the mechanism works

The most valuable single line of output is the reader's per-seek record:

```
DEBUG [q7f3a] reader.seek  target=2025-01-02 probes=9   offset=21518  file=SPY.csv
DEBUG [q7f3a] reader.iter  rows=21 bytes=1848
DEBUG [q7f3a] query.done   tool=get_ohlcv rows=21 gaps=0 dur=0.31ms
```

`probes` and `rows` together are the health signal for the entire design. If the
binary search silently degrades into a linear scan, whether through a boundary
snapping bug, an unsorted file, or a cache returning the wrong reader, `probes` stays
small while `rows` scanned explodes. That ratio is directly observable per request,
which turns the central performance claim of this architecture into something you
can watch rather than something you assert.

A production system would export the same ratio as a metric. Here it is a log line,
which is the appropriate weight for the scope.

### 17.5 Self-verification mode

`VERIFY_QUERIES=1` runs every query twice: once through the real path, once through
the naive linear-scan oracle in `tests/reference.py`, then compares. Mismatches are
logged at CRITICAL with both results and the inputs that produced them.

**Rationale.** The property test (16.2) checks the mechanism against the oracle over
randomized inputs at test time. This extends the same check to real traffic during
development, which catches the cases randomized testing did not think to generate.
It reuses the test oracle deliberately: a second implementation written for
verification would need verifying itself.

It is never enabled in production, both for the cost measured in 17.2 and because a
server that computes every answer twice has an unclear failure story when the two
disagree.

### 17.6 Statistics tool

Registered only when `DEV_MODE=1`:

```
server_stats() -> {
  "uptime_s": 412.3,
  "queries": {"get_ohlcv": 27, "get_sma": 9, "get_extrema": 4, "list_symbols": 2},
  "cache": {"size": 6, "max": 256, "hits": 38, "misses": 6, "evictions": 0,
            "hit_rate": 0.864, "open_fds": 6},
  "catalog": {"symbols": 6, "built_ms": 1.2, "skipped": []},
  "latency_ms": {"p50": 0.29, "p95": 1.7, "p99": 4.1},
  "errors": {"SymbolNotFound": 3, "InvalidDateRange": 1}
}
```

**Rationale.** The developer of an MCP server usually interacts with it through an
agent, not a terminal. Exposing internal state as a tool means you can ask the agent
"what does the server think its cache hit rate is" and get a real answer, rather than
reconstructing it from scrollback. It is gated behind dev mode because it leaks
internal detail and gives a production model one more tool to be confused by.

### 17.7 Offline development harness

`main.py` accepts direct invocation so the engine can be exercised without an MCP
client attached:

```
python src/main.py --query SPY 2025-01-01 2025-01-31
python src/main.py --sma SPY 20 --start 2025-01-01 --end 2025-03-01
python src/main.py --extrema SPY 2025-01-01 2025-12-31 --field High
python src/main.py --symbols
python src/main.py --verify              # sortedness pass over the corpus (4.4)
python bench.py                          # regenerate the section 14 numbers
```

**Rationale.** Debugging through a language model is slow, lossy, and adds a
nondeterministic layer between you and the bug. Every capability must be reachable
from a shell in one command. This also makes the benchmarks in section 14
reproducible by anyone reviewing the design, which matters given that the whole
argument rests on them.

### 17.8 Warnings that catch real mistakes

| Trigger | Level | Why it matters |
|---|---|---|
| Query exceeds `SLOW_QUERY_MS` | WARNING | The seek degraded, or the window is far larger than intended |
| Response exceeds `MAX_PAYLOAD_WARN_TOKENS` | WARNING | The caller is about to lose a large fraction of its context (9.1) |
| Cache eviction rate high relative to hits | WARNING | Working set exceeds `CACHE_SIZE`, thrashing |
| Open descriptors approaching `ulimit -n` | WARNING | The failure mode described in 5.2, before it happens |
| Gap detected inside a returned window | INFO | Surfaces 8.4 in the logs, not only in the response |
| File invalidated mid-session | INFO | A backfill or correction landed underneath a live session |

The payload warning includes the suggested remedy, for example
`response ~19,800 tokens; consider interval='weekly' or a narrower window`, because
the person reading it is usually about to make exactly that fix.

### 17.9 Correlation ids

Each inbound tool call is assigned a short random id, propagated through every layer
and attached to every log record. Concurrent requests interleave on a single stderr
stream (section 11), and without an id the traces are unreadable in exactly the
situation where you most need them.

### 17.10 What development mode deliberately does not do

- **No logging of full response bodies.** A single response can be 80 KB (9.1), so
  logging bodies makes stderr unusable. Sizes and row counts are logged instead.
- **No timing instrumentation left in the hot path when disabled.** Trace calls are
  guarded by a level check so production pays a boolean, not a formatted string.
- **No log files.** Output goes to stderr and is redirected by whoever runs the
  process. Managing rotation is out of scope and adds a failure mode.

---

## 18. Open questions

1. **Cross-sectional queries.** Not exposed today (15.2). Whether users need
   "which asset had the highest volume last week" changes the architecture
   materially, and it is the first thing worth asking them.
2. **Interval aggregation semantics.** Weekly and monthly bars need a defined
   convention for partial periods at window edges. Currently proposed as
   partial-periods-included-and-flagged.
3. **Multi-exchange calendars.** The threshold heuristic (8.5) is deliberately
   crude. If the corpus is known to be single-exchange, a calendar would be more
   precise, at the cost of annual maintenance and the 2025-01-09 class of miss.
4. **Cold-cache and network-storage behaviour.** Unmeasured (15.3). Worth measuring
   before deploying against anything other than local disk.
5. **Corrections and restatements.** `(mtime, size)` invalidation handles rewrites,
   but if the feed restates history frequently, callers may need to know *that* a
   correction occurred, which is a versioning question this design does not address.
