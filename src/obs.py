"""Logging, tracing and counters (ARCHITECTURE.md 17).

One rule dominates this module: MCP over stdio uses stdout as the protocol
channel, so every byte of diagnostic output goes to stderr. Nothing here may
write to stdout, and `print()` is banned across `src/` for the same reason.

Observability is never load-bearing. Every emit is wrapped so that a broken or
closed stream degrades to silence rather than failing the query that triggered it.
"""

from __future__ import annotations

import contextvars
import json
import logging
import os
import secrets
import sys
import time
from dataclasses import dataclass, field
from typing import Any

LOGGER_NAME = "ohlcv"

_current_cid: contextvars.ContextVar[str | None] = contextvars.ContextVar("cid", default=None)
_settings: Settings | None = None
_handler: logging.Handler | None = None


def _env_flag(name: str, default: bool = False) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, default))
    except (TypeError, ValueError):
        return default


@dataclass(frozen=True)
class Settings:
    dev_mode: bool = False
    log_level: str = "WARNING"
    log_format: str = "text"
    verify_queries: bool = False
    slow_query_ms: float = 50.0
    max_payload_warn_tokens: int = 10_000

    @classmethod
    def from_env(cls) -> Settings:
        dev = _env_flag("DEV_MODE")
        # Dev mode implies DEBUG, but an explicit LOG_LEVEL always wins so a noisy
        # session can be quietened without turning tracing off entirely.
        level = os.environ.get("LOG_LEVEL") or ("DEBUG" if dev else "WARNING")
        return cls(
            dev_mode=dev,
            log_level=level.upper(),
            log_format=(os.environ.get("LOG_FORMAT") or "text").lower(),
            verify_queries=_env_flag("VERIFY_QUERIES"),
            slow_query_ms=float(_env_int("SLOW_QUERY_MS", 50)),
            max_payload_warn_tokens=_env_int("MAX_PAYLOAD_WARN_TOKENS", 10_000),
        )


class _JsonFormatter(logging.Formatter):
    """One JSON object per line, for machine consumption (LOG_FORMAT=json)."""

    _SKIP = frozenset(logging.LogRecord("", 0, "", 0, "", (), None).__dict__) | {
        "message", "asctime", "taskName",
    }

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        for key, value in record.__dict__.items():
            if key not in self._SKIP:
                payload[key] = value
        try:
            return json.dumps(payload, default=str)
        except (TypeError, ValueError):
            return json.dumps({"level": record.levelname, "message": record.getMessage()})


def configure(stream: Any = None) -> Settings:
    """(Re)read the environment and attach a single stderr handler.

    Called at startup and again by tests after changing the environment. The root
    logger is never left to default, because a default handler would write to
    stderr only by accident rather than by design.
    """
    global _settings, _handler

    _settings = Settings.from_env()
    logger = logging.getLogger(LOGGER_NAME)

    if _handler is not None:
        logger.removeHandler(_handler)
        _handler = None

    handler = logging.StreamHandler(stream if stream is not None else sys.stderr)
    if _settings.log_format == "json":
        handler.setFormatter(_JsonFormatter())
    else:
        handler.setFormatter(logging.Formatter(
            "%(levelname)-8s [%(cid)s] %(message)s", defaults={"cid": "-"}
        ))
    logger.addHandler(handler)
    logger.setLevel(getattr(logging, _settings.log_level, logging.WARNING))
    # Propagate so pytest's caplog and any host logging config still see records.
    logger.propagate = True
    _handler = handler
    return _settings


def settings() -> Settings:
    """Current settings, configuring from the environment on first use."""
    if _settings is None:
        return configure()
    return _settings


def sanitize_root_logging() -> list[str]:
    """Strip root handlers that write to stdio, returning what was removed.

    Constructing an MCPServer installs a root StreamHandler on stderr. Because this
    module's logger propagates (so pytest's caplog and any host config still see
    records), that duplicates every line we emit.

    The stronger reason is safety: a root handler pointed at stdout would inject
    log text into the JSON-RPC frame stream (17.1), and leaving that to the good
    behaviour of every library in the process is not a risk worth taking. Handlers
    on other streams, such as pytest's capture handler, are left alone.
    """
    removed: list[str] = []
    root = logging.getLogger()
    stdio = {id(sys.stdout), id(sys.stderr), id(sys.__stdout__), id(sys.__stderr__)}
    for handler in list(root.handlers):
        stream = getattr(handler, "stream", None)
        if stream is not None and id(stream) in stdio:
            root.removeHandler(handler)
            removed.append(f"{type(handler).__name__} -> {getattr(stream, 'name', '?')}")
    return removed


def get_logger(name: str = LOGGER_NAME) -> logging.Logger:
    return logging.getLogger(name if name.startswith(LOGGER_NAME) else f"{LOGGER_NAME}.{name}")


# ---------------------------------------------------------------------------
# Correlation ids (ARCHITECTURE.md 17.9)
# ---------------------------------------------------------------------------


def new_correlation_id() -> str:
    return secrets.token_hex(3)


def set_correlation_id(cid: str | None = None) -> str:
    cid = cid or new_correlation_id()
    _current_cid.set(cid)
    return cid


def current_correlation_id() -> str:
    return _current_cid.get() or "-"


# ---------------------------------------------------------------------------
# Emission
# ---------------------------------------------------------------------------


def _format_trace(event: str, fields: dict[str, Any]) -> str:
    """Render a trace line. Never called when tracing is disabled (17.10)."""
    parts = " ".join(f"{k}={v}" for k, v in fields.items())
    return f"{event:<14} {parts}"


def _emit(logger: logging.Logger, level: int, message: str, **fields: Any) -> None:
    """Log, swallowing any failure.

    A closed or broken stderr must degrade the server to silence, not take the
    query down with it.
    """
    try:
        logger.log(level, message, extra={"cid": current_correlation_id(), **fields})
    except Exception:  # noqa: BLE001 - observability is never load-bearing
        pass


def trace(logger: logging.Logger, event: str, **fields: Any) -> None:
    """DEBUG-level structured trace. No-op unless dev mode is on."""
    if not settings().dev_mode:
        return
    _emit(logger, logging.DEBUG, _format_trace(event, fields), event=event, **fields)


def info(logger: logging.Logger, event: str, message: str, **fields: Any) -> None:
    if not settings().dev_mode:
        return
    _emit(logger, logging.INFO, message, event=event, **fields)


def warn(logger: logging.Logger, event: str, message: str, **fields: Any) -> None:
    _emit(logger, logging.WARNING, message, event=event, **fields)


def critical(logger: logging.Logger, event: str, message: str, **fields: Any) -> None:
    _emit(logger, logging.CRITICAL, message, event=event, **fields)


# ---------------------------------------------------------------------------
# Counters (ARCHITECTURE.md 17.6)
# ---------------------------------------------------------------------------


@dataclass
class Stats:
    started: float = field(default_factory=time.monotonic)
    queries: dict[str, int] = field(default_factory=dict)
    errors: dict[str, int] = field(default_factory=dict)
    latencies_ms: list[float] = field(default_factory=list)

    _MAX_SAMPLES = 2000

    def record_query(self, tool: str, duration_ms: float) -> None:
        self.queries[tool] = self.queries.get(tool, 0) + 1
        self.latencies_ms.append(duration_ms)
        if len(self.latencies_ms) > self._MAX_SAMPLES:
            # Keep the sample bounded; a long-running server must not accumulate
            # one float per request forever.
            del self.latencies_ms[: len(self.latencies_ms) // 2]

    def record_error(self, exc: BaseException) -> None:
        name = type(exc).__name__
        self.errors[name] = self.errors.get(name, 0) + 1

    def percentiles(self) -> dict[str, float]:
        if not self.latencies_ms:
            return {"p50": 0.0, "p95": 0.0, "p99": 0.0}
        ordered = sorted(self.latencies_ms)

        def pick(p: float) -> float:
            idx = min(len(ordered) - 1, int(round(p * (len(ordered) - 1))))
            return round(ordered[idx], 4)

        return {"p50": pick(0.50), "p95": pick(0.95), "p99": pick(0.99)}

    def uptime_s(self) -> float:
        return round(time.monotonic() - self.started, 1)


def estimate_tokens(payload: Any) -> int:
    """Rough token estimate for a response body.

    Four characters per token is crude but adequate for deciding whether to warn,
    and it avoids a tokeniser dependency for a diagnostic.
    """
    try:
        return len(json.dumps(payload, default=str)) // 4
    except (TypeError, ValueError):
        return 0
