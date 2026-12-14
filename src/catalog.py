"""Symbol discovery and path resolution (ARCHITECTURE.md 5, 10).

Symbols arrive as tool arguments from a language model, which makes them reachable
by prompt injection against whatever that model has read. They are treated as
hostile input throughout: resolution is a lookup in a scanned index, never string
concatenation into a path.

`os.path.join(DATA_DIR, symbol + ".csv")` is the obvious implementation of this
module and it is an arbitrary-file-read primitive.
"""

from __future__ import annotations

import difflib
import os
import threading
import time
from pathlib import Path

import obs
from models import SymbolNotFound
from reader import CsvReader, peek_coverage

_log = obs.get_logger("catalog")


class Catalog:
    """Lazily-built index of the CSVs under one directory.

    The index is filenames only. Per-symbol coverage is derived on demand and
    memoised against `(mtime, size)`, because scanning first and last dates across
    every file costs 280 ms at 1e4 files and roughly 28 s at 1e6
    (ARCHITECTURE.md 14.2), which is not a startup cost worth paying.
    """

    def __init__(self, root: str | os.PathLike[str], *, verify: bool = False) -> None:
        self.root = Path(root)
        self.verify = verify
        self.skipped: list[str] = []
        self.is_built = False
        self._index: dict[str, Path] = {}
        self._coverage: dict[str, tuple[tuple[int, int], tuple[str, str]]] = {}
        self._built_ms = 0.0
        self._lock = threading.RLock()

    # -- index -------------------------------------------------------------

    def _build(self) -> None:
        started = time.perf_counter()
        root = self.root.resolve(strict=True)
        if not root.is_dir():
            raise NotADirectoryError(f"{root} is not a directory")

        index: dict[str, Path] = {}
        skipped: list[str] = []

        with os.scandir(root) as entries:
            for entry in entries:
                if not entry.name.lower().endswith(".csv"):
                    continue
                path = Path(entry.path)

                # A symlink out of the data directory must not become servable.
                # Only symlinks need resolving: a real file that scandir found
                # inside the resolved root is inside it by construction, and
                # resolve() is a syscall per file (250 ms vs 5 ms at 1e4 files).
                if entry.is_symlink():
                    try:
                        real = path.resolve(strict=True)
                    except OSError as exc:
                        skipped.append(f"{entry.name}: unreadable ({exc})")
                        continue
                    if not real.is_relative_to(root):
                        skipped.append(f"{entry.name}: resolves outside {root}")
                        continue

                symbol = path.stem
                if not symbol:
                    skipped.append(f"{entry.name}: empty symbol")
                    continue

                if self.verify and not self._is_sorted(path):
                    skipped.append(f"{entry.name}: rows are not date-ascending")
                    continue

                index[symbol.upper()] = path

        self._index = index
        self.skipped = skipped
        self.is_built = True
        self._built_ms = round((time.perf_counter() - started) * 1000, 2)
        obs.trace(_log, "catalog.built", root=str(root), files=len(index),
                  skipped=len(skipped), ms=self._built_ms)
        if skipped:
            obs.info(_log, "catalog.skipped",
                     f"excluded {len(skipped)} file(s) from the catalog: {skipped}",
                     count=len(skipped))

    @staticmethod
    def _is_sorted(path: Path) -> bool:
        reader = None
        try:
            reader = CsvReader(path)
            return reader.verify_sorted()
        except Exception:  # noqa: BLE001 - an unreadable file is not servable
            return False
        finally:
            if reader is not None:
                reader.close()

    def _ensure(self) -> None:
        # Handlers run on a thread pool (ARCHITECTURE.md 11), so two requests can
        # arrive at an unbuilt catalog at once.
        if self.is_built:
            return
        with self._lock:
            if not self.is_built:
                self._build()

    def refresh(self) -> None:
        """Rebuild the index. Cheap: 32 ms at 1e4 files (ARCHITECTURE.md 14.2)."""
        with self._lock:
            self._coverage.clear()
            self._build()

    # -- lookup ------------------------------------------------------------

    def symbols(self) -> list[str]:
        self._ensure()
        return sorted(self._index)

    def resolve(self, symbol: object) -> Path:
        """Map a symbol to its file, or raise with a usable message.

        Anything not present as a key is a miss, which is what makes traversal
        attempts, absolute paths and null bytes inert rather than dangerous.
        """
        self._ensure()
        if not isinstance(symbol, str) or not symbol:
            raise SymbolNotFound("symbol must be a non-empty string")

        path = self._index.get(symbol.upper())
        if path is not None:
            obs.trace(_log, "catalog.resolve", symbol=symbol.upper(), file=path.name)
            return path

        # Keep the rejected value out of the log message body: it is attacker
        # controlled and may contain newlines (ARCHITECTURE.md 10).
        obs.trace(_log, "catalog.reject", symbol=repr(symbol)[:64])
        raise SymbolNotFound(self._not_found_message(symbol))

    def _not_found_message(self, symbol: str) -> str:
        shown = symbol if len(symbol) <= 32 else symbol[:32] + "..."
        shown = shown.replace("\n", "\\n").replace("\r", "\\r")
        close = difflib.get_close_matches(symbol.upper(), self._index, n=3, cutoff=0.5)
        if close:
            return f"symbol {shown!r} not found. Closest match: {', '.join(close)}"
        available = ", ".join(sorted(self._index)[:10]) or "none"
        return f"symbol {shown!r} not found. Available symbols include: {available}"

    def coverage(self, symbol: str) -> tuple[str, str]:
        """First and last date present for a symbol, memoised per file version."""
        path = self.resolve(symbol)
        stat = path.stat()
        stamp = (stat.st_mtime_ns, stat.st_size)

        cached = self._coverage.get(symbol.upper())
        if cached is not None and cached[0] == stamp:
            return cached[1]

        span = peek_coverage(path) or ("", "")
        self._coverage[symbol.upper()] = (stamp, span)
        return span

    def stats(self) -> dict[str, object]:
        return {
            "symbols": len(self._index) if self.is_built else 0,
            "built_ms": self._built_ms,
            "skipped": list(self.skipped),
        }
