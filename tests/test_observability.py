"""Development mode and logging (ARCHITECTURE.md 17).

The first test in this module is the one that matters most. MCP over stdio uses
stdout as the protocol channel, so a single stray print breaks the server in a way
that produces almost no diagnostic signal at either end.
"""

from __future__ import annotations

import json
import logging

import pytest

from conftest import requires_impl

pytestmark = requires_impl


# --------------------------------------------------------------------------
# stdout purity (ARCHITECTURE.md 17.1)
# --------------------------------------------------------------------------


def test_nothing_reaches_stdout_during_a_full_query_battery(engine, capsys, monkeypatch):
    """stdout belongs to JSON-RPC. Anything else corrupts the frame stream."""
    monkeypatch.setenv("DEV_MODE", "1")
    monkeypatch.setenv("LOG_LEVEL", "DEBUG")
    import obs

    obs.configure()

    engine.list_symbols()
    engine.get_ohlcv("SPY", "2025-01-01", "2025-03-31")
    engine.get_extrema("SPY", "2025-01-01", "2025-03-31", field="High")
    engine.get_sma("SPY", 20, start="2025-01-01", end="2025-03-31")
    for bad in ("NOPE", "../etc/passwd"):
        with pytest.raises(Exception):  # noqa: B017, PT011
            engine.get_ohlcv(bad, "2025-01-01", "2025-01-31")

    assert capsys.readouterr().out == "", "something wrote to stdout"


def test_diagnostics_go_to_stderr(engine, capsys, monkeypatch):
    monkeypatch.setenv("DEV_MODE", "1")
    import obs

    obs.configure()
    engine.get_ohlcv("SPY", "2025-01-01", "2025-01-31")
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err != ""


def test_no_module_calls_print(tmp_path):
    """Static guard. print() is banned rather than discouraged here (17.1)."""
    import ast
    import pathlib

    src = pathlib.Path(__file__).resolve().parent.parent / "src"
    offenders = []
    for path in src.glob("*.py"):
        tree = ast.parse(path.read_text())
        for node in ast.walk(tree):
            if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                    and node.func.id == "print"):
                # main.py's offline CLI harness (17.7) is the one legitimate user
                if path.name != "main.py":
                    offenders.append(f"{path.name}:{node.lineno}")
    assert not offenders, f"print() in server modules: {offenders}"


# --------------------------------------------------------------------------
# Mode switching (17.2)
# --------------------------------------------------------------------------


def test_production_default_is_quiet(engine, caplog, monkeypatch):
    import obs

    obs.configure()
    with caplog.at_level(logging.DEBUG):
        engine.get_ohlcv("SPY", "2025-01-01", "2025-01-31")
    assert not [r for r in caplog.records if r.levelno <= logging.INFO]


def test_dev_mode_emits_a_per_request_trace(engine, caplog, monkeypatch):
    monkeypatch.setenv("DEV_MODE", "1")
    import obs

    obs.configure()
    with caplog.at_level(logging.DEBUG):
        engine.get_ohlcv("SPY", "2025-01-01", "2025-01-31")
    assert [r for r in caplog.records if r.levelno == logging.DEBUG]


def test_log_level_overrides_dev_mode(engine, caplog, monkeypatch):
    monkeypatch.setenv("DEV_MODE", "1")
    monkeypatch.setenv("LOG_LEVEL", "ERROR")
    import obs

    obs.configure()
    with caplog.at_level(logging.DEBUG):
        engine.get_ohlcv("SPY", "2025-01-01", "2025-01-31")
    assert not [r for r in caplog.records if r.levelno < logging.ERROR]


def test_json_format_emits_parseable_lines(engine, capsys, monkeypatch):
    monkeypatch.setenv("DEV_MODE", "1")
    monkeypatch.setenv("LOG_FORMAT", "json")
    import obs

    obs.configure()
    engine.get_ohlcv("SPY", "2025-01-01", "2025-01-31")
    for line in capsys.readouterr().err.strip().splitlines():
        json.loads(line)


# --------------------------------------------------------------------------
# The trace that proves the mechanism (17.4)
# --------------------------------------------------------------------------


def test_seek_trace_reports_probes_and_rows(engine, caplog, monkeypatch):
    """probes vs rows is the health signal for the whole design."""
    monkeypatch.setenv("DEV_MODE", "1")
    import obs

    obs.configure()
    with caplog.at_level(logging.DEBUG):
        engine.get_ohlcv("SPY", "2025-01-01", "2025-01-31")
    seeks = [r for r in caplog.records if getattr(r, "event", None) == "reader.seek"]
    assert seeks, "no reader.seek record emitted"
    assert isinstance(seeks[0].probes, int)


def test_probe_count_stays_small_for_a_narrow_window(engine, caplog, monkeypatch):
    """A regression into linear scanning shows up here before it shows up in latency."""
    monkeypatch.setenv("DEV_MODE", "1")
    import obs

    obs.configure()
    with caplog.at_level(logging.DEBUG):
        engine.get_ohlcv("SPY", "2025-03-03", "2025-03-07")
    seeks = [r for r in caplog.records if getattr(r, "event", None) == "reader.seek"]
    assert all(r.probes < 40 for r in seeks)


def test_cache_hits_and_misses_are_distinguishable(engine, caplog, monkeypatch):
    monkeypatch.setenv("DEV_MODE", "1")
    import obs

    obs.configure()
    with caplog.at_level(logging.DEBUG):
        engine.get_ohlcv("SPY", "2025-01-01", "2025-01-31")
        engine.get_ohlcv("SPY", "2025-02-01", "2025-02-28")
    events = [getattr(r, "event", None) for r in caplog.records]
    assert "cache.miss" in events and "cache.hit" in events


def test_query_completion_reports_row_counts_and_duration(engine, caplog, monkeypatch):
    monkeypatch.setenv("DEV_MODE", "1")
    import obs

    obs.configure()
    with caplog.at_level(logging.DEBUG):
        engine.get_ohlcv("SPY", "2025-01-01", "2025-01-31")
    done = [r for r in caplog.records if getattr(r, "event", None) == "query.done"]
    assert done and done[0].rows == 20 and done[0].duration_ms >= 0


# --------------------------------------------------------------------------
# Correlation ids (17.9)
# --------------------------------------------------------------------------


def test_every_record_of_a_request_shares_one_correlation_id(engine, caplog, monkeypatch):
    monkeypatch.setenv("DEV_MODE", "1")
    import obs

    obs.configure()
    with caplog.at_level(logging.DEBUG):
        engine.get_ohlcv("SPY", "2025-01-01", "2025-01-31")
    ids = {getattr(r, "cid", None) for r in caplog.records if hasattr(r, "cid")}
    assert len(ids) == 1


def test_separate_requests_get_separate_ids(engine, caplog, monkeypatch):
    monkeypatch.setenv("DEV_MODE", "1")
    import obs

    obs.configure()
    with caplog.at_level(logging.DEBUG):
        engine.get_ohlcv("SPY", "2025-01-01", "2025-01-31")
        engine.get_ohlcv("QQQ", "2025-01-01", "2025-01-31")
    assert len({getattr(r, "cid", None) for r in caplog.records if hasattr(r, "cid")}) == 2


# --------------------------------------------------------------------------
# Self-verification (17.5)
# --------------------------------------------------------------------------


def test_verify_mode_is_silent_when_results_agree(engine, caplog, monkeypatch):
    monkeypatch.setenv("DEV_MODE", "1")
    monkeypatch.setenv("VERIFY_QUERIES", "1")
    import obs

    obs.configure()
    with caplog.at_level(logging.DEBUG):
        engine.get_ohlcv("SPY", "2025-01-01", "2025-01-31")
    assert not [r for r in caplog.records if r.levelno >= logging.CRITICAL]


def test_verify_mode_catches_a_deliberately_broken_seek(engine, caplog, monkeypatch):
    """Sabotage the seek and confirm the oracle notices (17.5)."""
    monkeypatch.setenv("DEV_MODE", "1")
    monkeypatch.setenv("VERIFY_QUERIES", "1")
    import obs
    import reader

    obs.configure()
    original = reader.CsvReader.seek_ge
    monkeypatch.setattr(
        reader.CsvReader, "seek_ge",
        lambda self, d: original(self, d) + 1 if original(self, d) < len(self) - 1 else original(self, d),
    )
    with caplog.at_level(logging.DEBUG):
        try:
            engine.get_ohlcv("SPY", "2025-01-01", "2025-01-31")
        except Exception:  # noqa: BLE001, S110
            pass
    assert [r for r in caplog.records if r.levelno >= logging.CRITICAL]


def test_verify_mode_is_off_by_default(engine, caplog):
    import obs

    obs.configure()
    assert obs.settings().verify_queries is False


# --------------------------------------------------------------------------
# Warnings (17.8)
# --------------------------------------------------------------------------


def test_slow_query_warning(engine, caplog, monkeypatch):
    monkeypatch.setenv("DEV_MODE", "1")
    monkeypatch.setenv("SLOW_QUERY_MS", "0")
    import obs

    obs.configure()
    with caplog.at_level(logging.WARNING):
        engine.get_ohlcv("SPY", "2025-01-01", "2025-01-31")
    assert any("slow" in r.getMessage().lower() for r in caplog.records)


def test_oversized_payload_warning_includes_a_remedy(engine, caplog, monkeypatch):
    """The reader of this warning is usually about to make exactly this fix (17.8)."""
    monkeypatch.setenv("DEV_MODE", "1")
    monkeypatch.setenv("MAX_PAYLOAD_WARN_TOKENS", "100")
    import obs

    obs.configure()
    with caplog.at_level(logging.WARNING):
        engine.get_ohlcv("SPY", "1900-01-01", "2100-01-01", limit=5000)
    msgs = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert any("token" in m.lower() for m in msgs)
    assert any("interval" in m.lower() or "limit" in m.lower() for m in msgs)


def test_cache_thrash_warning(make_engine, data_dir, caplog, monkeypatch):
    monkeypatch.setenv("DEV_MODE", "1")
    import obs

    obs.configure()
    eng = make_engine(data_dir, cache_size=1)
    with caplog.at_level(logging.WARNING):
        for _ in range(6):
            for s in ["SPY", "QQQ", "GLD"]:
                eng.get_ohlcv(s, "2025-01-01", "2025-01-31")
    assert any("thrash" in r.getMessage().lower() or "evict" in r.getMessage().lower()
               for r in caplog.records)


def test_gap_detection_is_logged(make_engine, big_gap_csv, caplog, monkeypatch):
    monkeypatch.setenv("DEV_MODE", "1")
    import obs

    obs.configure()
    with caplog.at_level(logging.INFO):
        make_engine(big_gap_csv.parent).get_ohlcv("GAP", "2025-01-01", "2025-12-31")
    assert any("gap" in r.getMessage().lower() for r in caplog.records)


# --------------------------------------------------------------------------
# Statistics tool (17.6)
# --------------------------------------------------------------------------


def test_server_stats_reports_useful_counters(engine, monkeypatch):
    monkeypatch.setenv("DEV_MODE", "1")
    import obs

    obs.configure()
    engine.get_ohlcv("SPY", "2025-01-01", "2025-01-31")
    engine.get_ohlcv("SPY", "2025-02-01", "2025-02-28")
    stats = engine.server_stats()
    assert stats["queries"]["get_ohlcv"] == 2
    assert stats["cache"]["hits"] >= 1
    assert 0.0 <= stats["cache"]["hit_rate"] <= 1.0
    assert "p50" in stats["latency_ms"]


def test_server_stats_counts_errors_by_type(engine, monkeypatch):
    monkeypatch.setenv("DEV_MODE", "1")
    import obs

    obs.configure()
    for _ in range(3):
        with pytest.raises(Exception):  # noqa: B017, PT011
            engine.get_ohlcv("NOPE", "2025-01-01", "2025-01-31")
    assert engine.server_stats()["errors"]["SymbolNotFound"] == 3


def test_server_stats_tool_is_absent_in_production(monkeypatch, make_engine, data_dir):
    """Gated behind dev mode: it leaks internals and confuses production models."""
    import obs
    import server

    obs.configure()
    assert "server_stats" not in server.tool_names(dev_mode=False)
    assert "server_stats" in server.tool_names(dev_mode=True)


# --------------------------------------------------------------------------
# Robustness (17.10)
# --------------------------------------------------------------------------


def test_response_bodies_are_never_logged(engine, caplog, monkeypatch):
    """An 80 KB body per request makes stderr unusable (17.10)."""
    monkeypatch.setenv("DEV_MODE", "1")
    import obs

    obs.configure()
    with caplog.at_level(logging.DEBUG):
        engine.get_ohlcv("SPY", "1900-01-01", "2100-01-01", limit=5000)
    for r in caplog.records:
        assert len(r.getMessage()) < 500


def test_a_failing_logger_does_not_break_the_query(engine, monkeypatch):
    """Observability must never be load-bearing."""
    import obs

    obs.configure()

    def explode(*_a, **_k):
        raise OSError("stderr closed")

    monkeypatch.setattr(logging.Logger, "handle", explode)
    assert engine.get_ohlcv("SPY", "2025-01-01", "2025-01-31")["returned"] == 20


def test_disabled_tracing_does_not_format_strings(engine, monkeypatch):
    """Production pays a boolean, not a formatted message (17.10)."""
    import obs

    obs.configure()
    calls = []
    monkeypatch.setattr(obs, "_format_trace", lambda *a, **k: calls.append(1))
    engine.get_ohlcv("SPY", "2025-01-01", "2025-01-31")
    assert not calls


def test_building_the_server_does_not_duplicate_log_records(capsys, monkeypatch):
    """Constructing an MCPServer installs a root stderr handler (17.1).

    Our logger propagates so caplog still works, which means an un-stripped root
    handler prints every line twice.
    """
    monkeypatch.setenv("DEV_MODE", "1")
    import obs
    import server

    obs.configure()
    server.build_server("data")
    capsys.readouterr()

    obs.warn(obs.get_logger("dup"), "probe", "single-line-marker")
    assert capsys.readouterr().err.count("single-line-marker") == 1


def test_no_root_handler_targets_stdio_after_building(monkeypatch):
    import logging
    import sys

    import obs
    import server

    obs.configure()
    server.build_server("data")
    streams = {id(sys.stdout), id(sys.stderr), id(sys.__stdout__), id(sys.__stderr__)}
    for handler in logging.getLogger().handlers:
        assert id(getattr(handler, "stream", None)) not in streams, handler
