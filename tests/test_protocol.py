"""Protocol-level tests: the MCP boundary itself (ARCHITECTURE.md 3.1, 6).

Every other module in this suite constructs QueryEngine and friends as plain Python
objects. Nothing there exercises tool schemas, error mapping, JSON serialization or
the stdio transport, which is where an MCP server actually breaks.

Two transports are covered:

* in-process, via ``Client(server)``, for schema and behaviour assertions;
* a real subprocess over stdio, for framing and stdout purity.
"""

from __future__ import annotations

import json
import math
import queue
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

from conftest import ROOT, requires_impl

anyio = pytest.importorskip("anyio")
pytest.importorskip("mcp")

from mcp.client.client import Client  # noqa: E402

pytestmark = requires_impl

TOOLS = {"list_symbols", "get_ohlcv", "get_extrema", "get_sma"}


def _server(dev_mode: bool = False, root: Path | None = None):
    import server

    return server.build_server(data_dir=root or (ROOT / "data"), dev_mode=dev_mode)


def _call(tool: str, args: dict, *, dev_mode: bool = False, root: Path | None = None):
    """One in-process tool call, returning the CallToolResult."""

    async def go():
        async with Client(_server(dev_mode, root)) as c:
            return await c.call_tool(tool, args)

    return anyio.run(go)


def _payload(result):
    """The tool's JSON payload, however the SDK chose to carry it."""
    if result.structured_content is not None:
        return result.structured_content
    return json.loads(result.content[0].text)


# --------------------------------------------------------------------------
# Discovery: what the model can see (ARCHITECTURE.md 6)
# --------------------------------------------------------------------------


def test_all_capabilities_are_exposed_as_tools():
    async def go():
        async with Client(_server()) as c:
            return {t.name for t in (await c.list_tools()).tools}

    assert TOOLS <= anyio.run(go)


def test_server_stats_is_absent_in_production_and_present_in_dev():
    async def names(dev):
        async with Client(_server(dev_mode=dev)) as c:
            return {t.name for t in (await c.list_tools()).tools}

    assert "server_stats" not in anyio.run(names, False)
    assert "server_stats" in anyio.run(names, True)


def test_every_tool_has_a_description():
    """The description is the model's only guide to when to call this (6.2)."""

    async def go():
        async with Client(_server()) as c:
            return (await c.list_tools()).tools

    for t in anyio.run(go):
        assert t.description and len(t.description.strip()) > 20, t.name


def test_every_tool_advertises_a_valid_input_schema():
    async def go():
        async with Client(_server()) as c:
            return (await c.list_tools()).tools

    for t in anyio.run(go):
        schema = t.input_schema
        assert schema["type"] == "object", t.name
        assert schema.get("properties"), t.name
        json.dumps(schema)  # must be serializable as advertised


@pytest.mark.parametrize("tool,required", [
    ("get_ohlcv", {"symbol", "start", "end"}),
    ("get_extrema", {"symbol", "start", "end"}),
    ("get_sma", {"symbol", "period"}),
])
def test_required_arguments_are_declared(tool, required):
    async def go():
        async with Client(_server()) as c:
            return {t.name: t for t in (await c.list_tools()).tools}

    assert required <= set(anyio.run(go)[tool].input_schema.get("required", []))


def test_sma_description_states_that_period_counts_bars():
    """A model asking for a '20-day SMA' gets 20 sessions (ARCHITECTURE.md 8.3).

    If that is not in the description, the semantics are undiscoverable and the
    caller will silently misinterpret every result.
    """

    async def go():
        async with Client(_server()) as c:
            return {t.name: t for t in (await c.list_tools()).tools}

    desc = anyio.run(go)["get_sma"].description.lower()
    assert "bar" in desc or "session" in desc
    assert "calendar" in desc


def test_tools_are_annotated_read_only():
    """Nothing here mutates. Saying so lets a client skip confirmation prompts."""

    async def go():
        async with Client(_server()) as c:
            return (await c.list_tools()).tools

    for t in anyio.run(go):
        assert t.annotations is not None, t.name
        assert t.annotations.read_only_hint is True, t.name


def test_server_advertises_identity_and_instructions():
    async def go():
        async with Client(_server()) as c:
            return c.server_info, c.instructions

    info, instructions = anyio.run(go)
    assert info.name and info.version
    assert instructions


# --------------------------------------------------------------------------
# Round trips
# --------------------------------------------------------------------------


def test_get_ohlcv_round_trip():
    res = _call("get_ohlcv", {"symbol": "SPY", "start": "2025-01-01", "end": "2025-01-31"})
    assert res.is_error is False
    body = _payload(res)
    assert body["returned"] == 20
    assert body["rows"][0][0] == "2025-01-02"


def test_get_extrema_round_trip():
    res = _call("get_extrema", {"symbol": "SPY", "start": "2025-01-01",
                                "end": "2025-01-31", "field": "High"})
    assert res.is_error is False
    assert _payload(res)["max_date"] == "2025-01-24"


def test_get_sma_round_trip():
    res = _call("get_sma", {"symbol": "SPY", "period": 20,
                            "start": "2025-06-02", "end": "2025-06-30"})
    assert res.is_error is False
    assert _payload(res)["rows"][0][1] is not None


def test_list_symbols_round_trip():
    body = _payload(_call("list_symbols", {}))
    assert {s["symbol"] for s in body["symbols"]} == {
        "GLD", "IWM", "QQQ", "SLV", "SPY", "USO"
    }


def test_paging_works_over_the_protocol():
    """Cursor round trips through JSON without being mangled (9.2)."""

    async def go():
        async with Client(_server()) as c:
            rows, cursor, pages = [], None, 0
            while True:
                args = {"symbol": "SPY", "start": "2025-01-01", "end": "2025-03-31",
                        "limit": 7}
                if cursor:
                    args["cursor"] = cursor
                body = _payload(await c.call_tool("get_ohlcv", args))
                rows.extend(body["rows"])
                cursor = body.get("next_cursor")
                pages += 1
                if not cursor:
                    return rows, pages

    rows, pages = anyio.run(go)
    assert pages > 1
    assert len({r[0] for r in rows}) == len(rows)


# --------------------------------------------------------------------------
# Serialization: failures that only appear at the wire
# --------------------------------------------------------------------------


def test_response_survives_a_real_json_round_trip():
    """In-process tests pass on a dict that may not be serializable."""
    body = _payload(_call("get_ohlcv", {"symbol": "SPY", "start": "2025-01-01",
                                        "end": "2025-01-31"}))
    assert json.loads(json.dumps(body)) == body


def test_dates_are_strings_not_date_objects():
    body = _payload(_call("get_ohlcv", {"symbol": "SPY", "start": "2025-01-01",
                                        "end": "2025-01-31"}))
    assert isinstance(body["rows"][0][0], str)


def test_no_nan_or_infinity_reaches_the_wire():
    """json.dumps emits bare NaN/Infinity, which is not valid JSON.

    A strict client-side parser rejects the whole message (ARCHITECTURE.md 8.6).
    """
    raw = json.dumps(_payload(_call("get_sma", {"symbol": "SPY", "period": 20})))
    assert "NaN" not in raw and "Infinity" not in raw

    def walk(v):
        if isinstance(v, float):
            assert math.isfinite(v)
        elif isinstance(v, list):
            for x in v:
                walk(x)
        elif isinstance(v, dict):
            for x in v.values():
                walk(x)

    walk(json.loads(raw))


def test_null_sma_values_serialize_as_json_null():
    body = _payload(_call("get_sma", {"symbol": "SPY", "period": 20,
                                      "start": "2024-07-22", "end": "2024-08-01"}))
    assert "null" in json.dumps(body["rows"])
    assert body["rows"][0][1] is None


def test_empty_result_serializes_cleanly():
    body = _payload(_call("get_ohlcv", {"symbol": "SPY", "start": "2025-07-04",
                                        "end": "2025-07-04"}))
    assert body["rows"] == [] and body["total"] == 0


# --------------------------------------------------------------------------
# Error mapping (ARCHITECTURE.md 6.2)
# --------------------------------------------------------------------------


@pytest.mark.parametrize("args", [
    {"symbol": "APPL", "start": "2025-01-01", "end": "2025-01-31"},
    {"symbol": "SPY", "start": "2025-06-01", "end": "2025-01-01"},
    {"symbol": "SPY", "start": "not-a-date", "end": "2025-01-31"},
    {"symbol": "SPY", "start": "2025-01-01", "end": "2025-01-31", "limit": -5},
    {"symbol": "SPY", "start": "2025-01-01", "end": "2025-01-31", "fields": ["Vwap"]},
])
def test_bad_arguments_map_to_is_error_not_a_crash(args):
    """A tool error must be a protocol-level error, never an unhandled exception."""
    res = _call("get_ohlcv", args)
    assert res.is_error is True
    assert res.content, "an error with no message is unusable to a model"


def test_missing_required_argument_is_rejected_by_the_schema():
    res = _call("get_ohlcv", {"symbol": "SPY"})
    assert res.is_error is True


def test_wrong_argument_type_is_rejected():
    res = _call("get_sma", {"symbol": "SPY", "period": "twenty"})
    assert res.is_error is True


def test_unknown_tool_is_an_error_not_a_crash():
    res = _call("get_something_else", {})
    assert res.is_error is True


def test_error_messages_are_actionable():
    """A model must be able to self-correct from the text (6.2)."""
    res = _call("get_ohlcv", {"symbol": "SPZ", "start": "2025-01-01", "end": "2025-01-31"})
    text = res.content[0].text
    assert "SPZ" in text
    assert "SPY" in text, "no near-match suggestion offered"


def test_session_survives_a_tool_error():
    """One bad call must not poison the session (the whole point of is_error)."""

    async def go():
        async with Client(_server()) as c:
            bad = await c.call_tool("get_ohlcv", {"symbol": "NOPE",
                                                  "start": "2025-01-01", "end": "2025-01-31"})
            good = await c.call_tool("get_ohlcv", {"symbol": "SPY",
                                                   "start": "2025-01-01", "end": "2025-01-31"})
            return bad, good

    bad, good = anyio.run(go)
    assert bad.is_error is True
    assert good.is_error is False


@pytest.mark.parametrize("hostile", [
    "../../../../etc/passwd", "/etc/passwd", "SPY/../../../etc/passwd",
    "..%2F..%2Fetc%2Fpasswd", "~/.ssh/id_rsa",
])
def test_path_traversal_over_the_protocol_leaks_nothing(hostile):
    """Section 10, checked at the boundary an attacker actually reaches."""
    res = _call("get_ohlcv", {"symbol": hostile, "start": "2025-01-01", "end": "2025-01-31"})
    assert res.is_error is True
    text = res.content[0].text
    assert "root:" not in text and "PRIVATE KEY" not in text


# --------------------------------------------------------------------------
# Payload size at the boundary (ARCHITECTURE.md 9.1)
# --------------------------------------------------------------------------


def test_default_response_is_bounded():
    """An unbounded window must not return the whole file to a context window."""
    body = _payload(_call("get_ohlcv", {"symbol": "SPY", "start": "1900-01-01",
                                        "end": "2100-01-01"}))
    assert body["returned"] <= 500
    # SPY holds 499 rows, so the default page happens to cover it. The flag must
    # reflect what was actually withheld rather than merely being set.
    assert body["truncated"] == (body["returned"] < body["total"])


def test_truncation_engages_once_the_window_exceeds_the_page():
    body = _payload(_call("get_ohlcv", {"symbol": "SPY", "start": "1900-01-01",
                                        "end": "2100-01-01", "limit": 100}))
    assert body["returned"] == 100
    assert body["truncated"] is True
    assert body["next_cursor"]


def test_default_response_fits_a_reasonable_token_budget():
    raw = json.dumps(_payload(_call("get_ohlcv", {"symbol": "SPY", "start": "1900-01-01",
                                                  "end": "2100-01-01"})))
    assert len(raw) / 4 < 12_000, f"~{len(raw) // 4} estimated tokens"


# --------------------------------------------------------------------------
# Real stdio transport (ARCHITECTURE.md 17.1)
#
# The in-process tests above cannot see framing. These spawn the actual server.
# --------------------------------------------------------------------------


def _stdio_exchange(messages: list[dict], *, env: dict | None = None, timeout: int = 20):
    """Drive src/main.py over real pipes, returning (stdout, stderr).

    Responses are read BEFORE stdin is closed. Closing stdin immediately, as
    subprocess.communicate() does, races the server's response pipeline: the SDK
    cancels in-flight handlers on EOF, so the last response is silently lost even
    when every request is valid. That is a property of the harness, not the server.
    """
    import os

    expected = sum(1 for m in messages if "id" in m)
    proc = subprocess.Popen(
        [sys.executable, str(ROOT / "src" / "main.py")],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        text=True, bufsize=1, cwd=ROOT, env={**os.environ, **(env or {})},
    )

    out_q: queue.Queue[str] = queue.Queue()
    err_chunks: list[str] = []
    threading.Thread(target=lambda: [out_q.put(line) for line in proc.stdout],
                     daemon=True).start()
    threading.Thread(target=lambda: err_chunks.append(proc.stderr.read()),
                     daemon=True).start()

    for message in messages:
        proc.stdin.write(json.dumps(message) + "\n")
        proc.stdin.flush()

    lines: list[str] = []
    deadline = time.monotonic() + timeout
    while len(lines) < expected and time.monotonic() < deadline:
        try:
            lines.append(out_q.get(timeout=0.25))
        except queue.Empty:
            continue

    proc.stdin.close()
    try:
        proc.wait(timeout=10)
    except subprocess.TimeoutExpired:  # pragma: no cover - defensive
        proc.kill()
        proc.wait(timeout=5)

    while True:  # drain anything written during shutdown
        try:
            lines.append(out_q.get_nowait())
        except queue.Empty:
            break

    return "".join(lines), "".join(err_chunks)


INIT = [
    {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {
        "protocolVersion": "2025-06-18", "capabilities": {},
        "clientInfo": {"name": "test", "version": "1"}}},
    {"jsonrpc": "2.0", "method": "notifications/initialized"},
]


def test_server_starts_and_completes_the_handshake_over_stdio():
    out, _ = _stdio_exchange(INIT)
    first = json.loads(out.splitlines()[0])
    assert first["id"] == 1
    assert "capabilities" in first["result"]


def test_stdout_carries_only_json_rpc_frames():
    """The purity check done properly: every stdout line must parse as JSON.

    Verified against mcp 2.0.0 that stray prints do reach this stream, and that
    some clients skip them silently, so the corruption is intermittent (17.1).
    """
    msgs = INIT + [
        {"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
        {"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {
            "name": "get_ohlcv",
            "arguments": {"symbol": "SPY", "start": "2025-01-01", "end": "2025-03-31"}}},
        {"jsonrpc": "2.0", "id": 4, "method": "tools/call", "params": {
            "name": "get_sma", "arguments": {"symbol": "SPY", "period": 20}}},
        {"jsonrpc": "2.0", "id": 5, "method": "tools/call", "params": {
            "name": "get_ohlcv",
            "arguments": {"symbol": "../../etc/passwd", "start": "2025-01-01",
                          "end": "2025-01-31"}}},
    ]
    out, _ = _stdio_exchange(msgs, env={"DEV_MODE": "1", "LOG_LEVEL": "DEBUG"})
    for i, line in enumerate(out.splitlines()):
        if not line.strip():
            continue
        try:
            json.loads(line)
        except json.JSONDecodeError:
            pytest.fail(f"non-protocol bytes on stdout at line {i}: {line[:120]!r}")


def test_dev_mode_diagnostics_appear_on_stderr_only():
    out, err = _stdio_exchange(
        INIT + [{"jsonrpc": "2.0", "id": 2, "method": "tools/list"}],
        env={"DEV_MODE": "1", "LOG_LEVEL": "DEBUG"},
    )
    assert err.strip(), "dev mode produced no diagnostics"
    for line in out.splitlines():
        if line.strip():
            json.loads(line)


def test_production_mode_is_quiet_on_stderr():
    _, err = _stdio_exchange(INIT + [{"jsonrpc": "2.0", "id": 2, "method": "tools/list"}])
    assert err.strip() == ""


def test_malformed_request_does_not_kill_the_server():
    """A garbage frame must be rejected, then normal service resumes."""
    msgs = INIT + [
        {"jsonrpc": "2.0", "id": 2, "method": "no/such/method"},
        {"jsonrpc": "2.0", "id": 3, "method": "tools/list"},
    ]
    out, _ = _stdio_exchange(msgs)
    ids = [json.loads(line).get("id") for line in out.splitlines() if line.strip()]
    assert 3 in ids, "server stopped responding after a bad request"


def test_responses_correlate_by_id_not_by_order():
    """Requests are handled concurrently, so responses may arrive out of order.

    Valid JSON-RPC, and worth pinning: a client that assumes response order would
    mismatch a slow tool call against a fast one.
    """
    msgs = INIT + [
        {"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {
            "name": "get_ohlcv",
            "arguments": {"symbol": "SPY", "start": "1900-01-01", "end": "2100-01-01"}}},
        {"jsonrpc": "2.0", "id": 3, "method": "tools/list"},
    ]
    out, _ = _stdio_exchange(msgs)
    responses = {json.loads(line)["id"]: json.loads(line)
                 for line in out.splitlines() if line.strip()}
    assert {1, 2, 3} <= responses.keys()
    assert "tools" in responses[3]["result"]


def test_concurrent_tool_calls_do_not_block_each_other():
    """Handlers offload blocking file work to a thread pool (ARCHITECTURE.md 11).

    The SDK invokes tool callables on the event loop and does not thread them, so a
    synchronous handler serialises every request. Three 0.3 s calls take ~0.3 s
    concurrently and ~0.9 s serialised.
    """
    import functools

    import server as server_mod

    engine = server_mod.build_engine(ROOT / "data")
    original = engine.get_ohlcv

    def slow(*args, **kwargs):
        time.sleep(0.3)
        return original(*args, **kwargs)

    engine.get_ohlcv = slow
    srv = server_mod.build_server(engine=engine)
    args = {"symbol": "SPY", "start": "2025-01-01", "end": "2025-01-31"}

    async def go():
        async with Client(srv) as c:
            started = time.perf_counter()
            async with anyio.create_task_group() as tg:
                for _ in range(3):
                    tg.start_soon(functools.partial(c.call_tool, "get_ohlcv", args))
            return time.perf_counter() - started

    elapsed = anyio.run(go)
    assert elapsed < 0.75, f"{elapsed:.2f}s suggests handlers serialised (~0.9s serial)"


def test_server_works_from_an_arbitrary_working_directory(tmp_path):
    """An MCP client launches the server from wherever it likes.

    Defaulting the data directory to the relative path "data" made the server
    unusable outside the repo root, which no other test noticed because they all
    run with cwd=ROOT.
    """
    import os

    proc = subprocess.run(
        [sys.executable, str(ROOT / "src" / "main.py"), "--symbols"],
        capture_output=True, text=True, cwd=tmp_path,
        env={k: v for k, v in os.environ.items() if k != "DATA_DIR"},
    )
    assert proc.returncode == 0, proc.stderr
    assert "SPY" in proc.stdout


def test_missing_data_directory_fails_with_a_usable_message(tmp_path):
    proc = subprocess.run(
        [sys.executable, str(ROOT / "src" / "main.py"), "--data-dir",
         str(tmp_path / "nope"), "--symbols"],
        capture_output=True, text=True, cwd=ROOT,
    )
    assert proc.returncode == 2
    assert "not found" in proc.stderr and "DATA_DIR" in proc.stderr
