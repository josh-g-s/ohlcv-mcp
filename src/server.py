"""MCP tool surface (ARCHITECTURE.md 6).

Thin by design: every tool validates nothing itself and delegates to QueryEngine.
Exceptions raised below propagate to the SDK, which turns them into a tool result
with `is_error` set. That is the correct shape: a tool failing must not be a server
failing (16.11).

Tool descriptions are part of the contract, not documentation. They are the only
thing the calling model sees, so semantics that live only in ARCHITECTURE.md are
semantics the model will get wrong.
"""

from __future__ import annotations

import functools
import os
from pathlib import Path
from typing import Any

import anyio.to_thread
from mcp.server import MCPServer
from mcp.types import ToolAnnotations

import obs
from cache import ReaderCache
from catalog import Catalog
from queries import QueryEngine

_log = obs.get_logger("server")

PRODUCTION_TOOLS = ("list_symbols", "get_ohlcv", "get_extrema", "get_sma")
DEV_TOOLS = ("server_stats",)

INSTRUCTIONS = """\
Read-only access to OHLCV market data held as CSV files, one file per asset.

Call list_symbols first to discover what is available and over what date range;
guessing a ticker produces a not-found rather than an empty result.

All dates are ISO-8601 (YYYY-MM-DD) and all windows are inclusive at both ends.
Only sessions that actually traded are returned: weekends, market holidays and
halts are absent from the data and are never filled in or invented.

Row-returning tools are paginated. Follow next_cursor until it is null, or reduce
the payload with a narrower window, a fields projection, or interval aggregation.
"""

READ_ONLY = ToolAnnotations(
    read_only_hint=True, destructive_hint=False,
    idempotent_hint=True, open_world_hint=False,
)


async def _offload(fn, /, **kwargs):
    """Run blocking file work in a worker thread (ARCHITECTURE.md 11).

    The SDK invokes tool callables directly on the event loop and does not thread
    them, so a synchronous handler blocks every other in-flight request. That
    matters more here than it looks: mmap page faults are invisible blocking with
    no syscall for the loop to yield on, so a cold fault stalls the whole server
    with nothing in the code to point at.
    """
    return await anyio.to_thread.run_sync(functools.partial(fn, **kwargs))


def build_engine(data_dir: str | os.PathLike[str] | None = None, *,
                 cache_size: int | None = None, verify: bool = False) -> QueryEngine:
    root = Path(data_dir or os.environ.get("DATA_DIR") or "data")
    size = cache_size or int(os.environ.get("CACHE_SIZE", "256"))
    return QueryEngine(Catalog(root, verify=verify), ReaderCache(maxsize=size))


def tool_names(dev_mode: bool = False) -> list[str]:
    """Tools this server exposes, without having to construct one."""
    return list(PRODUCTION_TOOLS) + (list(DEV_TOOLS) if dev_mode else [])


def build_server(data_dir: str | os.PathLike[str] | None = None, *,
                 dev_mode: bool | None = None, engine: QueryEngine | None = None,
                 verify: bool = False) -> MCPServer:
    """Construct the server and register its tools."""
    settings = obs.settings()
    dev = settings.dev_mode if dev_mode is None else dev_mode
    engine = engine or build_engine(data_dir, verify=verify)

    server = MCPServer(
        "ohlcv",
        title="OHLCV Market Data",
        version="1.0.0",
        instructions=INSTRUCTIONS,
    )

    @server.tool(annotations=READ_ONLY)
    async def list_symbols(prefix: str | None = None, limit: int | None = None) -> dict[str, Any]:
        """List available assets and the date range each one covers.

        Call this before any other tool. It is the only way to learn which symbols
        exist, and comparing two assets is only meaningful over dates both cover.
        Optionally filter by a case-insensitive symbol prefix.
        """
        return await _offload(engine.list_symbols, prefix=prefix, limit=limit)

    @server.tool(annotations=READ_ONLY)
    async def get_ohlcv(symbol: str, start: str, end: str, fields: list[str] | None = None,
                  interval: str | None = None, limit: int | None = None,
                  cursor: str | None = None) -> dict[str, Any]:
        """Open, high, low, close and volume bars for one asset over a date window.

        Dates are ISO-8601 and both ends are inclusive. Only sessions that traded
        are returned, so a window covering a weekend or market holiday correctly
        yields fewer rows than calendar days, and an empty result is a valid answer
        rather than an error.

        Restrict the payload with fields (any of Open, High, Low, Close, Volume),
        or with interval set to weekly or monthly to aggregate bars into periods
        (daily is accepted and means no aggregation). An aggregated period that the
        window cuts short is still returned, and is named in partial_periods so a
        half week is not mistaken for a full one.

        Responses are paginated, aggregated ones included: when truncated is true,
        pass next_cursor back to continue. A cursor is bound to the symbol, window
        and interval it was issued for and is rejected by any other query. If the
        underlying file changed during a pagination, source_changed is set.

        Any discontinuity larger than a long weekend is reported in gaps, always
        measured across trading sessions: consecutive weekly bars sit seven days
        apart by construction and are not a discontinuity.
        """
        return await _offload(engine.get_ohlcv, symbol=symbol, start=start, end=end,
                              fields=fields, interval=interval, limit=limit, cursor=cursor)

    @server.tool(annotations=READ_ONLY)
    async def get_extrema(symbol: str, start: str, end: str, field: str = "Close",
                    kind: str | None = None) -> dict[str, Any]:
        """Highest and lowest value of one OHLCV field over a date window.

        field is one of Open, High, Low, Close, Volume, defaulting to Close.

        Returns both extremes with the date each occurred, plus bars_examined so a
        maximum over three sessions is distinguishable from one over two hundred.
        kind may be max, min or both, but both extremes come back either way: the
        second one is free once the rows are in hand, so asking for one does not
        make the call cheaper.

        Both ends of the window are inclusive. A window containing no sessions
        returns nulls rather than failing. Never paginated: this is a reduction
        that returns one value per window however large the window is.
        """
        return await _offload(engine.get_extrema, symbol=symbol, start=start, end=end,
                              field=field, kind=kind)

    @server.tool(annotations=READ_ONLY)
    async def get_sma(symbol: str, period: int, start: str | None = None,
                end: str | None = None, field: str = "Close",
                limit: int | None = None, cursor: str | None = None) -> dict[str, Any]:
        """Simple moving average over a variable lookback period.

        IMPORTANT: period counts BARS (trading sessions), not calendar days. An
        SMA with period 20 averages the last 20 sessions, which spans roughly 28
        calendar days once weekends and holidays are excluded. This makes the
        result unaffected by gaps in the data.

        The lookback reaches back before the requested window start, so asking for
        a single day still averages the full period behind it. Where a bar has
        fewer than period bars of history behind it, the value is null rather than
        a shorter average, because a 6-bar mean labelled as a 20-bar average is
        silently wrong. Omit start and end to cover the asset's full history.

        field is one of Open, High, Low, Close, Volume, defaulting to Close. The
        series is paginated exactly as get_ohlcv is: follow next_cursor while
        truncated is true. Averages are computed values and are returned at full
        float precision, unlike the stored prices the other tools round.
        """
        return await _offload(engine.get_sma, symbol=symbol, period=period, start=start,
                              end=end, field=field, limit=limit, cursor=cursor)

    if dev:
        @server.tool(annotations=READ_ONLY)
        async def server_stats() -> dict[str, Any]:
            """Development diagnostics: query counts, cache hit rate and latency.

            Registered only when DEV_MODE is enabled, because it exposes internal
            state that a production model has no use for.
            """
            return await _offload(engine.server_stats)

    # Constructing the server installs a root stderr handler, which duplicates
    # everything this process logs and is one misconfiguration away from stdout.
    stripped = obs.sanitize_root_logging()
    obs.trace(_log, "server.built", tools=len(tool_names(dev)), dev_mode=dev,
              root_handlers_stripped=len(stripped))
    return server
