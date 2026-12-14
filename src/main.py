#!/usr/bin/env python3
"""Entrypoint: MCP server over stdio, plus an offline CLI harness.

With no arguments this speaks MCP on stdin/stdout. Every other mode exists because
debugging a tool through a language model is slow, lossy and nondeterministic, so
each capability is reachable from a shell in one command (ARCHITECTURE.md 17.7).

This is the one module permitted to write to stdout, and only in CLI mode. When
serving MCP, stdout belongs to the protocol (17.1).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

# An MCP client launches this server from an arbitrary working directory, so the
# data directory must never be resolved relative to the CWD.
DEFAULT_DATA_DIR = Path(__file__).resolve().parent.parent / "data"

import obs  # noqa: E402
from catalog import Catalog  # noqa: E402
from models import OhlcvError  # noqa: E402
from reader import CsvReader  # noqa: E402
from server import build_engine, build_server  # noqa: E402


def _emit(payload: object) -> None:
    """CLI-only output. Never reached while serving MCP."""
    print(json.dumps(payload, indent=2, default=str))


def _verify_corpus(data_dir: str) -> int:
    """Opt-in sortedness pass over the corpus (ARCHITECTURE.md 4.4)."""
    root = Path(data_dir)
    failures = []
    checked = 0
    for path in sorted(root.glob("*.csv")):
        reader = None
        try:
            reader = CsvReader(path)
            checked += 1
            if not reader.verify_sorted():
                failures.append(f"{path.name}: rows are not date-ascending")
            elif reader.total_rows() == 0:
                failures.append(f"{path.name}: header only, no data rows")
        except OhlcvError as exc:
            failures.append(f"{path.name}: {exc}")
        finally:
            if reader is not None:
                reader.close()

    _emit({"checked": checked, "ok": checked - len(failures), "failures": failures})
    return 1 if failures else 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="main.py",
        description="OHLCV MCP server. With no arguments, serves MCP over stdio.",
    )
    parser.add_argument("--data-dir", default=None,
                        help=f"directory of CSVs (default: $DATA_DIR, else {DEFAULT_DATA_DIR})")
    parser.add_argument("--dev", action="store_true", help="force development mode on")

    parser.add_argument("--query", nargs=3, metavar=("SYMBOL", "START", "END"),
                        help="windowed OHLCV bars")
    parser.add_argument("--extrema", nargs=3, metavar=("SYMBOL", "START", "END"),
                        help="max and min over a window")
    parser.add_argument("--sma", nargs=2, metavar=("SYMBOL", "PERIOD"),
                        help="simple moving average over a bar-counted lookback")
    parser.add_argument("--symbols", action="store_true", help="list available symbols")
    parser.add_argument("--verify", action="store_true",
                        help="check every file is date-ascending, then exit")
    parser.add_argument("--stats", action="store_true", help="print server stats and exit")

    parser.add_argument("--start", default=None)
    parser.add_argument("--end", default=None)
    parser.add_argument("--field", default="Close")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--interval", default=None)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.dev:
        os.environ["DEV_MODE"] = "1"
    obs.configure()

    data_dir = Path(args.data_dir or os.environ.get("DATA_DIR") or DEFAULT_DATA_DIR)
    if not data_dir.is_dir():
        print(f"error: data directory not found: {data_dir}\n"
              f"       pass --data-dir or set DATA_DIR", file=sys.stderr)
        return 2

    if args.verify:
        return _verify_corpus(data_dir)

    cli_mode = any([args.query, args.extrema, args.sma, args.symbols, args.stats])
    if not cli_mode:
        # Serving MCP: stdout is the protocol channel from here on.
        build_server(data_dir).run()
        return 0

    engine = build_engine(data_dir)
    try:
        if args.symbols:
            _emit(engine.list_symbols(limit=args.limit))
        if args.query:
            symbol, start, end = args.query
            _emit(engine.get_ohlcv(symbol, start, end, interval=args.interval,
                                   limit=args.limit))
        if args.extrema:
            symbol, start, end = args.extrema
            _emit(engine.get_extrema(symbol, start, end, field=args.field))
        if args.sma:
            symbol, period = args.sma
            _emit(engine.get_sma(symbol, int(period), start=args.start, end=args.end,
                                 field=args.field, limit=args.limit))
        if args.stats:
            _emit(engine.server_stats())
    except (OhlcvError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
