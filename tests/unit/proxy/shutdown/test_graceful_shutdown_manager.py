"""
Tests for GracefulShutdownManager.

These verify the drain logic that lets a pod terminate as soon as its real
in-flight work is done (bounded by GRACEFUL_SHUTDOWN_TIMEOUT) rather than
sleeping for a fixed worst-case duration.
"""

import asyncio
import json
import signal
import time
from typing import Final, Literal
from unittest.mock import AsyncMock

import anyio
import pytest
from mcp.server.lowlevel import Server as MCPServer
from mcp.server.streamable_http_manager import StreamableHTTPSessionManager
from mcp.shared.message import SessionMessage
from mcp.types import CallToolResult, TextContent, jsonrpc_message_adapter
from starlette.types import Message, Scope
from uvicorn import Config
from uvicorn import Server as UvicornServer

from litellm.proxy.shutdown.graceful_shutdown_manager import (
    DEFAULT_GRACEFUL_SHUTDOWN_TIMEOUT,
    GracefulShutdownManager,
)
from litellm.proxy.shutdown.recycling_uvicorn_server import DEFAULT_RECYCLE_DRAIN_TIMEOUT, RecyclingUvicornServer


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("outcome", "signal_timeout", "recycle_timeout"),
    [
        ("finish", 0, DEFAULT_RECYCLE_DRAIN_TIMEOUT),
        ("finish", DEFAULT_RECYCLE_DRAIN_TIMEOUT, 0),
        ("signal before drain", 0, DEFAULT_RECYCLE_DRAIN_TIMEOUT),
        ("signal during drain", 0, DEFAULT_RECYCLE_DRAIN_TIMEOUT),
        ("recycle deadline", 0, 0),
    ],
)
async def test_recycling_drains_in_flight_tasks_until_the_recycle_or_signal_deadline(
    outcome: Literal["finish", "signal before drain", "signal during drain", "recycle deadline"],
    signal_timeout: int,
    recycle_timeout: int,
) -> None:
    draining: Final = asyncio.Event()
    release_request: Final = asyncio.Event()

    class ObservedServer(RecyclingUvicornServer):
        async def _wait_tasks_to_complete(self) -> None:
            draining.set()
            await super()._wait_tasks_to_complete()

    server: Final = ObservedServer(
        Config("unused:app", limit_max_requests=1, timeout_graceful_shutdown=signal_timeout),
        recycle_drain_timeout=recycle_timeout,
    )
    server.servers = []
    server.lifespan = AsyncMock()
    server.server_state.total_requests = 1

    async def respond() -> None:
        await release_request.wait()

    request: Final = asyncio.create_task(respond())
    server.server_state.tasks.add(request)
    request.add_done_callback(server.server_state.tasks.discard)

    if outcome == "signal before drain":
        server.handle_exit(signal.SIGTERM, None)
    shutdown: Final = asyncio.create_task(server.shutdown())
    drain_started: Final = asyncio.create_task(draining.wait())
    try:
        if outcome in ("finish", "signal during drain"):
            await asyncio.wait((shutdown, drain_started), timeout=5, return_when=asyncio.FIRST_COMPLETED)
            assert draining.is_set() and not request.done()
            if outcome == "finish":
                release_request.set()
            else:
                server.handle_exit(signal.SIGTERM, None)
        await asyncio.wait_for(shutdown, timeout=5)
        (result,) = await asyncio.gather(request, return_exceptions=True)
        if outcome == "finish":
            assert result is None
        else:
            assert isinstance(result, asyncio.CancelledError)
    finally:
        request.cancel()
        drain_started.cancel()
        shutdown.cancel()
        await asyncio.gather(request, drain_started, shutdown, return_exceptions=True)


@pytest.mark.asyncio
async def test_recycling_keeps_notifying_the_worker_supervisor_until_requests_finish() -> None:
    notified: Final = asyncio.Event()
    server: Final = RecyclingUvicornServer(
        Config(
            "unused:app",
            limit_max_requests=1,
            timeout_graceful_shutdown=0,
            callback_notify=AsyncMock(side_effect=notified.set),
        )
    )
    server.servers = []
    server.lifespan = AsyncMock()
    server.server_state.total_requests = 1

    async def respond() -> None:
        await notified.wait()

    request: Final = asyncio.create_task(respond())
    server.server_state.tasks.add(request)
    request.add_done_callback(server.server_state.tasks.discard)
    try:
        await asyncio.wait_for(server.shutdown(), timeout=5)
        assert await request is None
    finally:
        request.cancel()
        await asyncio.gather(request, return_exceptions=True)


@pytest.fixture(autouse=True)
def _reset():
    GracefulShutdownManager.reset()
    yield
    GracefulShutdownManager.reset()


def _counter_that_drains_after(calls_before_zero: int):
    """Return a count_fn that reports N in-flight until it has been polled
    `calls_before_zero` times, then reports 0."""
    state = {"polls": 0}

    def count_fn() -> int:
        state["polls"] += 1
        return 0 if state["polls"] > calls_before_zero else 3

    return count_fn


# ── shutdown flag ───────────────────────────────────────────────────────────


def test_not_shutting_down_by_default():
    assert GracefulShutdownManager.is_shutting_down() is False


def test_start_shutdown_sets_flag():
    GracefulShutdownManager.start_shutdown()
    assert GracefulShutdownManager.is_shutting_down() is True


def test_start_shutdown_is_idempotent_and_does_not_reset_clock():
    GracefulShutdownManager.start_shutdown()
    first = GracefulShutdownManager._shutdown_started_at
    time.sleep(0.01)
    GracefulShutdownManager.start_shutdown()
    assert GracefulShutdownManager._shutdown_started_at == first


def test_reset_clears_flag():
    GracefulShutdownManager.start_shutdown()
    GracefulShutdownManager.reset()
    assert GracefulShutdownManager.is_shutting_down() is False


# ── timeout config ────────────────────────────────────────────────────────────


def test_timeout_defaults_when_unset(monkeypatch):
    monkeypatch.delenv("GRACEFUL_SHUTDOWN_TIMEOUT", raising=False)
    assert GracefulShutdownManager.get_timeout() == DEFAULT_GRACEFUL_SHUTDOWN_TIMEOUT


def test_timeout_reads_env(monkeypatch):
    monkeypatch.setenv("GRACEFUL_SHUTDOWN_TIMEOUT", "5")
    assert GracefulShutdownManager.get_timeout() == 5.0


def test_timeout_falls_back_on_garbage(monkeypatch):
    monkeypatch.setenv("GRACEFUL_SHUTDOWN_TIMEOUT", "not-a-number")
    assert GracefulShutdownManager.get_timeout() == DEFAULT_GRACEFUL_SHUTDOWN_TIMEOUT


# ── wait_for_drain ────────────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_returns_immediately_when_already_drained():
    start = time.monotonic()
    drained = await GracefulShutdownManager.wait_for_drain(timeout=10, count_fn=lambda: 0)
    assert drained == 0
    assert time.monotonic() - start < 0.5


@pytest.mark.asyncio
async def test_waits_until_counter_reaches_zero_then_returns_drained_count():
    count_fn = _counter_that_drains_after(calls_before_zero=3)
    drained = await GracefulShutdownManager.wait_for_drain(timeout=10, count_fn=count_fn)
    assert drained == 3


@pytest.mark.asyncio
async def test_times_out_when_counter_never_drains():
    start = time.monotonic()
    drained = await GracefulShutdownManager.wait_for_drain(timeout=0.3, count_fn=lambda: 2)
    elapsed = time.monotonic() - start
    assert 0.3 <= elapsed < 2.0
    assert drained == 0


@pytest.mark.asyncio
async def test_zero_timeout_does_not_block():
    start = time.monotonic()
    drained = await GracefulShutdownManager.wait_for_drain(timeout=0, count_fn=lambda: 5)
    assert time.monotonic() - start < 0.2
    assert drained == 5


@pytest.mark.asyncio
async def test_exclude_self_treats_one_inflight_as_drained():
    """The /health/drain request counts itself, so a steady count of 1 must be
    treated as fully drained rather than timing out."""
    start = time.monotonic()
    drained = await GracefulShutdownManager.wait_for_drain(timeout=5, exclude_self=True, count_fn=lambda: 1)
    assert time.monotonic() - start < 0.5
    assert drained == 0


@pytest.mark.asyncio
async def test_without_exclude_self_one_inflight_blocks_until_timeout():
    start = time.monotonic()
    await GracefulShutdownManager.wait_for_drain(timeout=0.3, count_fn=lambda: 1)
    assert time.monotonic() - start >= 0.3


@pytest.mark.asyncio
async def test_defaults_to_get_timeout_and_live_counter(monkeypatch):
    """With no timeout/count_fn passed, it falls back to get_timeout() and the
    live InFlightRequestsMiddleware counter."""
    from litellm.proxy.middleware.in_flight_requests_middleware import (
        InFlightRequestsMiddleware,
    )

    monkeypatch.delenv("GRACEFUL_SHUTDOWN_TIMEOUT", raising=False)
    InFlightRequestsMiddleware._in_flight = 0
    drained = await GracefulShutdownManager.wait_for_drain()
    assert drained == 0


@pytest.mark.asyncio
async def test_drain_waits_for_work_an_answered_request_left_running() -> None:
    work_may_finish: Final = asyncio.Event()

    async def failure_report() -> object:
        await work_may_finish.wait()
        return None

    GracefulShutdownManager.drain_like_a_request(asyncio.ensure_future(failure_report()))
    drain: Final = asyncio.ensure_future(GracefulShutdownManager.wait_for_drain(timeout=5, poll_interval=0.01))
    await asyncio.sleep(0.1)
    drained_before_the_work_finished: Final = drain.done()
    work_may_finish.set()

    assert not drained_before_the_work_finished
    assert await asyncio.wait_for(drain, timeout=5) == 1


@pytest.mark.asyncio
async def test_second_drain_is_a_noop_so_window_is_not_doubled():
    """preStop /health/drain and the lifespan SIGTERM handler both drain; the
    second call must return immediately rather than waiting another full
    timeout (which would require doubling terminationGracePeriodSeconds)."""
    await GracefulShutdownManager.wait_for_drain(timeout=0.2, count_fn=lambda: 1)

    start = time.monotonic()
    drained = await GracefulShutdownManager.wait_for_drain(timeout=5, count_fn=lambda: 1)
    assert time.monotonic() - start < 0.1
    assert drained == 0


@pytest.mark.asyncio
async def test_emits_periodic_drain_waiting_log_while_waiting():
    """With a zero log interval, the periodic drain_waiting branch runs on each
    poll until the counter finally drains."""
    count_fn = _counter_that_drains_after(calls_before_zero=2)
    drained = await GracefulShutdownManager.wait_for_drain(
        timeout=10, count_fn=count_fn, poll_interval=0, log_interval=0
    )
    assert drained == 3


@pytest.mark.parametrize("elapsed, cap, expected", [(4, None, 26), (25, 2, 2), (29, 5, 1), (31, None, 0)])
def test_remaining_budget_includes_time_before_lifespan(
    monkeypatch: pytest.MonkeyPatch, elapsed: float, cap: float | None, expected: float
) -> None:
    monkeypatch.setenv("GRACEFUL_SHUTDOWN_TIMEOUT", "30")
    GracefulShutdownManager.start_shutdown(clock=lambda: 100.0)
    GracefulShutdownManager.start_shutdown(clock=lambda: 100.0 + elapsed)
    assert GracefulShutdownManager.remaining(cap, clock=lambda: 100.0 + elapsed) == expected


def test_remaining_budget_before_shutdown(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GRACEFUL_SHUTDOWN_TIMEOUT", "30")
    assert GracefulShutdownManager.remaining(clock=lambda: 100.0) == 30.0
    assert GracefulShutdownManager.remaining(-1, clock=lambda: 100.0) == 0.0


@pytest.mark.parametrize("prestop", [False, True])
def test_sigterm_stamps_before_chaining_and_restores_server_handler(
    monkeypatch: pytest.MonkeyPatch, prestop: bool
) -> None:
    import signal
    from queue import SimpleQueue
    from types import FrameType
    from typing import Final

    monkeypatch.setenv("GRACEFUL_SHUTDOWN_TIMEOUT", "30")
    calls: Final[SimpleQueue[float]] = SimpleQueue()

    def server_handler(signum: int, frame: FrameType | None) -> None:
        assert signum == signal.SIGTERM
        calls.put(GracefulShutdownManager.remaining(clock=lambda: 105.0))

    original: Final = signal.signal(signal.SIGTERM, server_handler)
    try:
        if prestop:
            GracefulShutdownManager.start_shutdown(clock=lambda: 95.0)
        with GracefulShutdownManager.capture_sigterm(clock=lambda: 100.0):
            installed: Final = signal.getsignal(signal.SIGTERM)
            with GracefulShutdownManager.capture_sigterm(clock=lambda: 102.0):
                assert signal.getsignal(signal.SIGTERM) is installed
                signal.raise_signal(signal.SIGTERM)
                signal.raise_signal(signal.SIGTERM)
            assert calls.get_nowait() == (20.0 if prestop else 25.0)
            assert calls.get_nowait() == (20.0 if prestop else 25.0)
            assert calls.empty()
        assert signal.getsignal(signal.SIGTERM) is server_handler
    finally:
        signal.signal(signal.SIGTERM, original)


def test_sigterm_capture_preserves_a_replacement_handler() -> None:
    import signal
    from types import FrameType
    from typing import Final

    def server_handler(signum: int, frame: FrameType | None) -> None:
        pass

    original: Final = signal.signal(signal.SIGTERM, server_handler)
    try:
        with GracefulShutdownManager.capture_sigterm():
            signal.signal(signal.SIGTERM, signal.SIG_IGN)
        assert signal.getsignal(signal.SIGTERM) is signal.SIG_IGN
    finally:
        signal.signal(signal.SIGTERM, original)


@pytest.mark.parametrize("handler", ["SIG_DFL", "SIG_IGN"])
def test_sigterm_capture_preserves_default_and_ignored_dispositions(handler: str) -> None:
    import signal
    from typing import Final

    disposition: Final = signal.SIG_DFL if handler == "SIG_DFL" else signal.SIG_IGN
    original: Final = signal.signal(signal.SIGTERM, disposition)
    try:
        with GracefulShutdownManager.capture_sigterm():
            assert signal.getsignal(signal.SIGTERM) is disposition
    finally:
        signal.signal(signal.SIGTERM, original)


def test_sigterm_capture_in_worker_thread_leaves_signal_ownership_unchanged() -> None:
    import signal
    from concurrent.futures import ThreadPoolExecutor
    from typing import Final

    original: Final = signal.getsignal(signal.SIGTERM)

    def run_lifespan() -> None:
        with GracefulShutdownManager.capture_sigterm():
            assert signal.getsignal(signal.SIGTERM) is original

    with ThreadPoolExecutor(max_workers=1) as executor:
        executor.submit(run_lifespan).result()
    assert signal.getsignal(signal.SIGTERM) is original


@pytest.mark.asyncio
async def test_lifespan_request_drain_does_not_restart_an_exhausted_budget(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GRACEFUL_SHUTDOWN_TIMEOUT", "30")
    GracefulShutdownManager.start_shutdown(clock=lambda: 100.0)
    assert await GracefulShutdownManager.wait_for_drain(count_fn=lambda: 2, clock=lambda: 130.0) == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("exit_signal", [signal.SIGTERM, signal.SIGINT])
async def test_in_flight_mcp_tool_call_still_returns_its_result_after_an_exit_signal(
    exit_signal: signal.Signals,
) -> None:
    tool_started: Final = asyncio.Event()
    release_tool: Final = asyncio.Event()

    async def call_tool(_context: object, _params: object) -> CallToolResult:
        tool_started.set()
        await release_tool.wait()
        return CallToolResult(content=[TextContent(type="text", text="tool-completed-result")])

    sessions: Final = StreamableHTTPSessionManager(app=MCPServer("slow", on_call_tool=call_tool), stateless=True)
    body: Final = json.dumps({"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": "slow"}})
    inbound: Final[asyncio.Queue[Message]] = asyncio.Queue()
    inbound.put_nowait({"type": "http.request", "body": body.encode(), "more_body": False})
    sent: Final[list[bytes]] = []

    async def send(message: Message) -> None:
        sent.append(message.get("body", b""))

    scope: Final[Scope] = {
        "type": "http",
        "method": "POST",
        "path": "/mcp",
        "query_string": b"",
        "headers": [
            (b"host", b"127.0.0.1:4000"),
            (b"content-type", b"application/json"),
            (b"accept", b"application/json, text/event-stream"),
        ],
    }
    uvicorn_server: Final = UvicornServer(Config("unused:app"))
    original_sigterm: Final = signal.signal(signal.SIGTERM, uvicorn_server.handle_exit)
    original_sigint: Final = signal.signal(signal.SIGINT, uvicorn_server.handle_exit)
    try:
        with GracefulShutdownManager.drain_sse_responses_on_exit_signal():
            async with sessions.run():
                request: Final = asyncio.create_task(sessions.handle_request(scope, inbound.get, send))
                await asyncio.wait_for(tool_started.wait(), timeout=5)
                signal.raise_signal(exit_signal)
                shutdown_started: Final = GracefulShutdownManager.is_shutting_down()
                await asyncio.wait((request,), timeout=1)
                release_tool.set()
                await asyncio.wait_for(request, timeout=5)
    finally:
        signal.signal(signal.SIGTERM, original_sigterm)
        signal.signal(signal.SIGINT, original_sigint)

    assert b"tool-completed-result" in b"".join(sent)
    assert shutdown_started


@pytest.mark.asyncio
@pytest.mark.parametrize("exit_signal", [signal.SIGTERM, signal.SIGINT])
async def test_in_flight_legacy_sse_mcp_tool_call_still_returns_its_result_after_an_exit_signal(
    exit_signal: signal.Signals,
) -> None:
    from mcp.server.runner import serve_loop

    from litellm.proxy.mcp_server.server import _serve_until_exit_signal
    from litellm.proxy.mcp_server.sse_transport import UnansweredRequests

    tool_started: Final = asyncio.Event()
    release_tool: Final = asyncio.Event()

    async def call_tool(_context: object, _params: object) -> CallToolResult:
        tool_started.set()
        await release_tool.wait()
        return CallToolResult(content=[TextContent(type="text", text="tool-completed-result")])

    server: Final = MCPServer("slow", on_call_tool=call_tool)
    to_server, server_reads = anyio.create_memory_object_stream[SessionMessage | Exception](8)
    server_writes, from_server = anyio.create_memory_object_stream[SessionMessage](8)
    unanswered: Final = UnansweredRequests()
    read_stream, write_stream = unanswered.track(server_reads, server_writes)

    async def client_sends(message: dict[str, object]) -> None:
        await to_server.send(SessionMessage(jsonrpc_message_adapter.validate_python({"jsonrpc": "2.0", **message})))

    uvicorn_server: Final = UvicornServer(Config("unused:app"))
    original_sigterm: Final = signal.signal(signal.SIGTERM, uvicorn_server.handle_exit)
    original_sigint: Final = signal.signal(signal.SIGINT, uvicorn_server.handle_exit)
    try:
        with GracefulShutdownManager.drain_sse_responses_on_exit_signal():
            serving: Final = asyncio.create_task(
                _serve_until_exit_signal(
                    serve_loop(
                        server,
                        read_stream,
                        write_stream,
                        lifespan_state=None,
                        init_options=server.create_initialization_options(),
                    ),
                    unanswered,
                )
            )
            await client_sends(
                {
                    "id": 1,
                    "method": "initialize",
                    "params": {
                        "protocolVersion": "2025-06-18",
                        "capabilities": {},
                        "clientInfo": {"name": "client", "version": "1"},
                    },
                }
            )
            await asyncio.wait_for(from_server.receive(), timeout=5)
            await client_sends({"method": "notifications/initialized"})
            await client_sends({"id": 2, "method": "tools/call", "params": {"name": "slow", "arguments": {}}})
            await asyncio.wait_for(tool_started.wait(), timeout=5)
            signal.raise_signal(exit_signal)
            await asyncio.wait((serving,), timeout=1)
            still_serving_the_call: Final = not serving.done()
            release_tool.set()
            await asyncio.wait_for(serving, timeout=5)
            answer: Final = from_server.receive_nowait() if still_serving_the_call else None
    finally:
        signal.signal(signal.SIGTERM, original_sigterm)
        signal.signal(signal.SIGINT, original_sigint)

    assert still_serving_the_call, "the exit signal ended the connection while its tool call was still running"
    assert answer is not None
    assert "tool-completed-result" in answer.message.model_dump_json()


@pytest.mark.asyncio
@pytest.mark.parametrize("exit_signal", [signal.SIGTERM, signal.SIGINT])
async def test_idle_mcp_stream_ends_on_an_exit_signal_but_not_on_a_prestop_drain(exit_signal: signal.Signals) -> None:
    from litellm.proxy.mcp_server.server import _serve_until_exit_signal

    uvicorn_server: Final = UvicornServer(Config("unused:app"))
    original_sigterm: Final = signal.signal(signal.SIGTERM, uvicorn_server.handle_exit)
    original_sigint: Final = signal.signal(signal.SIGINT, uvicorn_server.handle_exit)
    try:
        with GracefulShutdownManager.drain_sse_responses_on_exit_signal():
            serving: Final = asyncio.create_task(_serve_until_exit_signal(asyncio.Event().wait()))
            GracefulShutdownManager.start_shutdown()
            await asyncio.wait((serving,), timeout=0.3)
            still_open_during_prestop_drain: Final = not serving.done()

            signal.raise_signal(exit_signal)
            await asyncio.wait_for(serving, timeout=5)
    finally:
        signal.signal(signal.SIGTERM, original_sigterm)
        signal.signal(signal.SIGINT, original_sigint)

    assert still_open_during_prestop_drain


@pytest.mark.asyncio
async def test_mcp_stream_serving_errors_still_reach_the_caller() -> None:
    from litellm.proxy.mcp_server.server import _serve_until_exit_signal

    async def fail() -> None:
        raise RuntimeError("session broke")

    with pytest.raises(RuntimeError, match="session broke"):
        await _serve_until_exit_signal(fail())


def test_sse_responses_keep_their_own_exit_handling_when_exit_signals_cannot_be_captured() -> None:
    from sse_starlette.sse import AppStatus

    original_sigterm: Final = signal.signal(signal.SIGTERM, signal.SIG_DFL)
    try:
        before: Final = AppStatus.enable_automatic_graceful_drain
        with GracefulShutdownManager.drain_sse_responses_on_exit_signal():
            assert AppStatus.enable_automatic_graceful_drain is before
    finally:
        signal.signal(signal.SIGTERM, original_sigterm)
