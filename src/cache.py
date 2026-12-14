"""Bounded LRU of open readers (ARCHITECTURE.md 5).

This cache exists to stop descriptor exhaustion, not to make queries fast. A miss
costs about 22 microseconds (14.2), so a 256-entry cache and a 10,000-entry cache
perform within noise, while only the bounded one survives a 1024-descriptor limit.

Eviction drops the reference rather than closing the mapping. A reader another
thread is still iterating must stay alive; refcounting releases it the moment the
last holder lets go, which keeps descriptors bounded without risking a
use-after-close on a live mmap.
"""

from __future__ import annotations

import os
import threading
from collections import OrderedDict
from pathlib import Path

import obs
from reader import CsvReader

_log = obs.get_logger("cache")

_THRASH_WARN_FIRST = 8
_THRASH_WARN_FACTOR = 4


class ReaderCache:
    """LRU keyed by resolved path, invalidated on `(mtime, size)`."""

    def __init__(self, maxsize: int = 256) -> None:
        if not isinstance(maxsize, int) or maxsize < 1:
            raise ValueError(f"maxsize must be a positive integer, got {maxsize!r}")
        self.maxsize = maxsize
        self.hits = 0
        self.misses = 0
        self.evictions = 0
        self._entries: OrderedDict[Path, tuple[CsvReader, tuple[int, int]]] = OrderedDict()
        self._lock = threading.RLock()
        self._thrash_threshold = _THRASH_WARN_FIRST

    def __len__(self) -> int:
        with self._lock:
            return len(self._entries)

    def get(self, path: str | os.PathLike[str]) -> CsvReader:
        """Return a reader for `path`, opening or reopening it when necessary.

        Raises FileNotFoundError if the file has gone: serving a cached mapping of
        a deleted file would return data that no longer exists upstream.
        """
        key = Path(path)
        stat = key.stat()  # propagates FileNotFoundError by design
        stamp = (stat.st_mtime_ns, stat.st_size)

        with self._lock:
            entry = self._entries.get(key)
            if entry is not None:
                reader, cached_stamp = entry
                if cached_stamp == stamp:
                    self._entries.move_to_end(key)
                    self.hits += 1
                    obs.trace(_log, "cache.hit", file=key.name, size=len(self._entries))
                    return reader
                # A backfill or correction rewrote the file underneath us.
                del self._entries[key]
                obs.info(_log, "cache.invalidated",
                         f"{key.name} changed on disk, reopening",
                         file=key.name, old=str(cached_stamp), new=str(stamp))

            self.misses += 1
            reader = CsvReader(key)
            self._entries[key] = (reader, stamp)
            self._entries.move_to_end(key)
            obs.trace(_log, "cache.miss", file=key.name, size=len(self._entries))
            self._evict_if_needed()
            return reader

    def _evict_if_needed(self) -> None:
        while len(self._entries) > self.maxsize:
            evicted_key, _ = self._entries.popitem(last=False)
            self.evictions += 1
            obs.trace(_log, "cache.evict", file=evicted_key.name, evictions=self.evictions)

        # Thrashing means the working set exceeds CACHE_SIZE, which shows up as
        # latency long before anyone thinks to look at the cache.
        if self.evictions >= self._thrash_threshold and self.evictions >= self.hits:
            self._thrash_threshold *= _THRASH_WARN_FACTOR
            obs.warn(_log, "cache.thrash",
                     f"cache thrashing: {self.evictions} evictions vs {self.hits} hits "
                     f"at maxsize={self.maxsize}; consider raising CACHE_SIZE",
                     evictions=self.evictions, hits=self.hits, maxsize=self.maxsize)

    def stats(self) -> dict[str, object]:
        with self._lock:
            total = self.hits + self.misses
            return {
                "size": len(self._entries),
                "max": self.maxsize,
                "hits": self.hits,
                "misses": self.misses,
                "evictions": self.evictions,
                "hit_rate": round(self.hits / total, 3) if total else 0.0,
                "open_fds": len(self._entries),
            }

    def close_all(self) -> None:
        """Explicitly release everything. Callers must be quiescent."""
        with self._lock:
            for reader, _ in self._entries.values():
                reader.close()
            self._entries.clear()
