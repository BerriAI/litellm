"""
Behaviour tests for the graceful-shutdown health probes.

Most tests build a minimal FastAPI app from the health router plus
InFlightRequestsMiddleware so the probe responses can be asserted without
standing up the full proxy. The connection-close tests drive the full proxy
app, in process and over a real uvicorn socket, and the queued and held request
tests drive it in process. One lifespan-drain test uses a FastAPI app with only
InFlightRequestsMiddleware, which the drain layer does not wrap.
"""

import asyncio
import os
import socket
import time
from collections.abc import AsyncIterator, Awaitable, Callable, Iterator, Mapping
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Final

import httpx
import pytest
import uvicorn
from fastapi import APIRouter, FastAPI, Request
from fastapi.responses import StreamingResponse
from fastapi.testclient import TestClient
from starlette.middleware import Middleware
from starlette.types import ASGIApp, Receive, Scope, Send

import litellm
from litellm.proxy.health_endpoints._health_endpoints import router
from litellm.proxy.middleware.in_flight_requests_middleware import (
    InFlightRequestsMiddleware,
)
from litellm.proxy.shutdown.graceful_shutdown_manager import GracefulShutdownManager
from tests._wait_helpers import await_until

_ANSWERED_BY_MIDDLEWARE_PATH: Final = "/graceful-drain-test/answered-by-middleware"
_ANSWERED_BY_MIDDLEWARE_BODY: Final = b"answered by middleware"
_FIRST_HELD_PATH: Final = "/graceful-drain-test/echo/first"
_SECOND_HELD_PATH: Final = "/graceful-drain-test/echo/second"
_ADMISSION_CONTROL_ON: Final = MappingProxyType(
    {"max_in_flight_requests_per_worker": 1, "max_queued_requests_per_worker": 1, "admission_queue_timeout_seconds": 30}
)
_DRAIN_POLL_WINDOW_S: Final = 1.0


@pytest.fixture(autouse=True)
def _reset(monkeypatch):
    monkeypatch.delenv("GRACEFUL_SHUTDOWN_MIN_SECONDS", raising=False)
    monkeypatch.delenv("DRAIN_ENDPOINT_TOKEN", raising=False)
    GracefulShutdownManager.reset()
    InFlightRequestsMiddleware._in_flight = 0
    yield
    GracefulShutdownManager.reset()
    InFlightRequestsMiddleware._in_flight = 0


@pytest.fixture
def client():
    app = FastAPI()
    app.include_router(router)
    app.add_middleware(InFlightRequestsMiddleware)
    return TestClient(app)


@pytest.fixture
def enable_drain(monkeypatch):
    from litellm.proxy import proxy_server

    monkeypatch.setattr(
        proxy_server, "general_settings", {"enable_drain_endpoint": True}
    )


@pytest.fixture
def enable_drain_with_token(monkeypatch):
    from litellm.proxy import proxy_server

    monkeypatch.setattr(
        proxy_server,
        "general_settings",
        {"enable_drain_endpoint": True, "drain_endpoint_token": "secret-123"},
    )


@pytest.fixture
def no_database(monkeypatch):
    from litellm.proxy import proxy_server

    monkeypatch.setattr(proxy_server, "prisma_client", None)


@dataclass(frozen=True)
class _Gate:
    entered: asyncio.Event = field(default_factory=asyncio.Event)
    release: asyncio.Event = field(default_factory=asyncio.Event)


async def _both_chunks() -> AsyncIterator[bytes]:
    yield b"first|"
    yield b"second|"


async def _second_chunk_after(release: asyncio.Event) -> AsyncIterator[bytes]:
    yield b"first|"
    await release.wait()
    yield b"second|"


@pytest.fixture
def gate() -> Iterator[_Gate]:
    from litellm.proxy import proxy_server

    gate = _Gate()
    test_router = APIRouter()

    @test_router.get("/graceful-drain-test/boom")
    async def boom() -> None:
        raise RuntimeError("boom")

    @test_router.get("/graceful-drain-test/stream")
    async def stream() -> StreamingResponse:
        return StreamingResponse(_both_chunks())

    @test_router.get("/graceful-drain-test/slow-stream")
    async def slow_stream() -> StreamingResponse:
        return StreamingResponse(_second_chunk_after(gate.release))

    @test_router.post("/graceful-drain-test/upload")
    async def upload(request: Request) -> dict[str, int]:
        return {"size": len(await request.body())}

    @test_router.get("/graceful-drain-test/hold")
    async def hold() -> dict[str, bool]:
        gate.entered.set()
        await gate.release.wait()
        return {"held": True}

    @test_router.get("/graceful-drain-test/echo/{name}")
    async def echo(name: str) -> Mapping[str, str]:
        return {"name": name}

    @test_router.get("/graceful-drain-test/ok")
    async def ok() -> dict[str, bool]:
        return {"ok": True}

    proxy_server.app.router.routes[:0] = test_router.routes
    yield gate
    for route in test_router.routes:
        proxy_server.app.router.routes.remove(route)


def _proxy_client() -> httpx.AsyncClient:
    from litellm.proxy import proxy_server

    transport = httpx.ASGITransport(app=proxy_server.app, raise_app_exceptions=False)
    return httpx.AsyncClient(transport=transport, base_url="http://testserver")


_ProxyCall = Callable[[httpx.AsyncClient, pytest.MonkeyPatch, _Gate], Awaitable[httpx.Response]]


async def _liveliness(client: httpx.AsyncClient, monkeypatch: pytest.MonkeyPatch, gate: _Gate) -> httpx.Response:
    return await client.get("/health/liveliness")


async def _disabled_drain_endpoint(
    client: httpx.AsyncClient, monkeypatch: pytest.MonkeyPatch, gate: _Gate
) -> httpx.Response:
    from litellm.proxy import proxy_server

    monkeypatch.setattr(proxy_server, "general_settings", {})
    return await client.get("/health/drain")


async def _route_error(client: httpx.AsyncClient, monkeypatch: pytest.MonkeyPatch, gate: _Gate) -> httpx.Response:
    return await client.get("/graceful-drain-test/boom")


async def _streaming_route(client: httpx.AsyncClient, monkeypatch: pytest.MonkeyPatch, gate: _Gate) -> httpx.Response:
    response = await client.get("/graceful-drain-test/stream")
    assert response.content == b"first|second|"
    return response


async def _oversized_request(client: httpx.AsyncClient, monkeypatch: pytest.MonkeyPatch, gate: _Gate) -> httpx.Response:
    from litellm.proxy import proxy_server

    monkeypatch.setattr(proxy_server, "premium_user", True)
    monkeypatch.setattr(proxy_server, "general_settings", {"max_request_size_mb": 0.0001})
    return await client.post("/graceful-drain-test/upload", content=b"x" * 1024)


async def _admission_rejected(
    client: httpx.AsyncClient, monkeypatch: pytest.MonkeyPatch, gate: _Gate
) -> httpx.Response:
    from litellm.proxy import proxy_server

    monkeypatch.setattr(
        proxy_server,
        "general_settings",
        {"max_in_flight_requests_per_worker": 1, "max_queued_requests_per_worker": 0},
    )
    held = asyncio.create_task(client.get("/graceful-drain-test/hold"))
    try:
        await asyncio.wait_for(gate.entered.wait(), timeout=5)
        rejected = await client.get("/graceful-drain-test/ok")
    finally:
        gate.release.set()
    admitted = await held
    assert admitted.status_code == 200, admitted.text
    return rejected


async def _metrics_without_auth(
    client: httpx.AsyncClient, monkeypatch: pytest.MonkeyPatch, gate: _Gate
) -> httpx.Response:
    from litellm.proxy import proxy_server

    monkeypatch.setattr(litellm, "require_auth_for_metrics_endpoint", True)
    monkeypatch.setattr(proxy_server, "master_key", "sk-test-metrics-master")
    return await client.get("/metrics")


async def _cors_preflight(client: httpx.AsyncClient, monkeypatch: pytest.MonkeyPatch, gate: _Gate) -> httpx.Response:
    return await client.options(
        "/health/liveliness",
        headers={"Origin": "http://example.com", "Access-Control-Request-Method": "GET"},
    )


async def _undecodable_compressed_body(
    client: httpx.AsyncClient, monkeypatch: pytest.MonkeyPatch, gate: _Gate
) -> httpx.Response:
    return await client.post(
        "/graceful-drain-test/upload",
        content=b"\x1f\x8bnot a gzip stream",
        headers={"Content-Encoding": "gzip"},
    )


async def _drain_with_token(client: httpx.AsyncClient, monkeypatch: pytest.MonkeyPatch, gate: _Gate) -> httpx.Response:
    from litellm.proxy import proxy_server

    monkeypatch.setattr(
        proxy_server, "general_settings", {"enable_drain_endpoint": True, "drain_endpoint_token": "tok"}
    )
    return await client.get("/health/drain", headers={"X-Drain-Token": "tok"})


@asynccontextmanager
async def _uvicorn_proxy() -> AsyncIterator[str]:
    from litellm.proxy import proxy_server

    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.bind(("127.0.0.1", 0))
    server = uvicorn.Server(
        uvicorn.Config(proxy_server.app, host="127.0.0.1", port=0, lifespan="off", log_level="warning")
    )
    serving = asyncio.create_task(server.serve(sockets=[sock]))
    try:
        await await_until(lambda: server.started or serving.done(), message="uvicorn did not start serving")
        assert server.started, "uvicorn exited before it started serving"
        yield f"http://127.0.0.1:{sock.getsockname()[1]}"
    finally:
        server.should_exit = True
        await serving
        sock.close()


def _socket_client(base_url: str) -> httpx.AsyncClient:
    return httpx.AsyncClient(base_url=base_url, trust_env=False)


def _client_port(response: httpx.Response) -> int:
    return response.extensions["network_stream"].get_extra_info("client_addr")[1]


async def _get_with_client_port(client: httpx.AsyncClient, path: str) -> tuple[httpx.Response, int]:
    async with client.stream("GET", path) as response:
        port = _client_port(response)
        await response.aread()
    return response, port


def test_drain_disabled_by_default_returns_404_with_no_side_effect(client, monkeypatch):
    from litellm.proxy import proxy_server

    monkeypatch.setattr(proxy_server, "general_settings", {})
    resp = client.get("/health/drain")
    assert resp.status_code == 404
    assert GracefulShutdownManager.is_shutting_down() is False


def test_drain_disabled_ignores_token_header(client, monkeypatch):
    """A token alone must not bypass the enable flag; otherwise enabling the
    token side-channel would silently enable the endpoint."""
    from litellm.proxy import proxy_server

    monkeypatch.setattr(
        proxy_server, "general_settings", {"drain_endpoint_token": "secret-123"}
    )
    resp = client.get("/health/drain", headers={"X-Drain-Token": "secret-123"})
    assert resp.status_code == 404
    assert GracefulShutdownManager.is_shutting_down() is False


@pytest.mark.parametrize(
    "headers",
    [{}, {"X-Drain-Token": ""}, {"X-Drain-Token": "x"}],
    ids=["no-header", "empty-header", "any-header"],
)
def test_drain_without_a_configured_token_is_rejected(client, enable_drain, no_database, headers):
    resp = client.get("/health/drain", headers=headers)
    assert resp.status_code == 401, resp.text
    assert GracefulShutdownManager.is_shutting_down() is False
    assert client.get("/health/readiness").status_code == 200


@pytest.mark.parametrize(
    ("general_settings", "env_token"),
    [
        pytest.param({"enable_drain_endpoint": True, "drain_endpoint_token": ""}, None, id="empty-config-token"),
        pytest.param({"enable_drain_endpoint": True}, "", id="empty-env-token"),
    ],
)
def test_drain_with_an_empty_configured_token_is_rejected(
    client, no_database, monkeypatch, general_settings, env_token
):
    from litellm.proxy import proxy_server

    monkeypatch.setattr(proxy_server, "general_settings", dict(general_settings))
    if env_token is not None:
        monkeypatch.setenv("DRAIN_ENDPOINT_TOKEN", env_token)
    resp = client.get("/health/drain", headers={"X-Drain-Token": ""})
    assert resp.status_code == 401, resp.text
    assert GracefulShutdownManager.is_shutting_down() is False
    assert client.get("/health/readiness").status_code == 200


def test_drain_with_token_configured_rejects_missing_header(
    client, enable_drain_with_token, no_database
):
    resp = client.get("/health/drain")
    assert resp.status_code == 401
    assert GracefulShutdownManager.is_shutting_down() is False
    assert client.get("/health/readiness").status_code == 200


def test_drain_with_token_configured_rejects_wrong_header(
    client, enable_drain_with_token
):
    resp = client.get("/health/drain", headers={"X-Drain-Token": "wrong-value"})
    assert resp.status_code == 401
    assert GracefulShutdownManager.is_shutting_down() is False


def test_drain_with_token_configured_rejects_a_non_ascii_header(client, enable_drain_with_token):
    resp: Final = client.get("/health/drain", headers={b"X-Drain-Token": "é".encode()})
    assert resp.status_code == 401, resp.text
    assert GracefulShutdownManager.is_shutting_down() is False


def test_drain_with_a_non_ascii_token_configured_accepts_its_utf8_bytes(client, monkeypatch):
    from litellm.proxy import proxy_server

    token: Final = "sécret"
    monkeypatch.setattr(
        proxy_server, "general_settings", {"enable_drain_endpoint": True, "drain_endpoint_token": token}
    )
    resp: Final = client.get("/health/drain", headers={b"X-Drain-Token": token.encode()})
    assert resp.status_code == 200, resp.text
    assert resp.json()["status"] == "drained"
    assert GracefulShutdownManager.is_shutting_down() is True


@pytest.mark.asyncio
async def test_drain_with_a_non_utf8_env_token_accepts_its_raw_bytes(client, enable_drain, no_database, monkeypatch):
    token: Final = b"tok\xff"
    monkeypatch.setenv("DRAIN_ENDPOINT_TOKEN", os.fsdecode(token))
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=client.app), base_url="http://testserver") as asgi:
        resp: Final = await asgi.get("/health/drain", headers={b"X-Drain-Token": token})
    assert resp.status_code == 200, resp.text
    assert resp.json()["status"] == "drained"
    assert GracefulShutdownManager.is_shutting_down() is True


def test_drain_with_token_configured_accepts_correct_header(
    client, enable_drain_with_token
):
    resp = client.get("/health/drain", headers={"X-Drain-Token": "secret-123"})
    assert resp.status_code == 200
    assert resp.json()["status"] == "drained"
    assert GracefulShutdownManager.is_shutting_down() is True


def test_drain_endpoint_holds_for_min_seconds_from_the_environment(client, enable_drain_with_token, monkeypatch):
    monkeypatch.setenv("GRACEFUL_SHUTDOWN_MIN_SECONDS", "2")
    start = time.monotonic()
    resp = client.get("/health/drain", headers={"X-Drain-Token": "secret-123"})
    assert resp.status_code == 200, resp.text
    assert time.monotonic() - start >= 2.0


@pytest.mark.asyncio
async def test_a_second_drain_call_returns_with_the_first_after_min_seconds(enable_drain_with_token, monkeypatch):
    monkeypatch.setenv("GRACEFUL_SHUTDOWN_MIN_SECONDS", "2")
    monkeypatch.setenv("GRACEFUL_SHUTDOWN_TIMEOUT", "10")
    app = FastAPI()
    app.include_router(router)
    app.add_middleware(InFlightRequestsMiddleware)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        start = time.monotonic()

        async def drain_after(delay: float) -> tuple[httpx.Response, float]:
            await asyncio.sleep(delay)
            response = await client.get("/health/drain", headers={"X-Drain-Token": "secret-123"})
            return response, time.monotonic() - start

        (first, first_at), (second, second_at) = await asyncio.gather(drain_after(0), drain_after(1))
    assert first.status_code == 200, first.text
    assert second.status_code == 200, second.text
    assert first.json() == second.json()
    assert 2.0 <= first_at < 5.0
    assert 2.0 <= second_at < 5.0


def test_drain_with_token_from_env_var(client, enable_drain, no_database, monkeypatch):
    monkeypatch.setenv("DRAIN_ENDPOINT_TOKEN", "env-token")
    resp = client.get("/health/drain")
    assert resp.status_code == 401
    assert GracefulShutdownManager.is_shutting_down() is False
    assert client.get("/health/readiness").status_code == 200
    resp = client.get("/health/drain", headers={"X-Drain-Token": "env-token"})
    assert resp.status_code == 200


def test_drain_general_settings_token_overrides_env_var(client, monkeypatch):
    from litellm.proxy import proxy_server

    monkeypatch.setattr(
        proxy_server,
        "general_settings",
        {"enable_drain_endpoint": True, "drain_endpoint_token": "config-token"},
    )
    monkeypatch.setenv("DRAIN_ENDPOINT_TOKEN", "env-token")
    resp = client.get("/health/drain", headers={"X-Drain-Token": "env-token"})
    assert resp.status_code == 401
    resp = client.get("/health/drain", headers={"X-Drain-Token": "config-token"})
    assert resp.status_code == 200


def test_readiness_returns_503_shutting_down_during_drain(client):
    GracefulShutdownManager.start_shutdown()
    resp = client.get("/health/readiness")
    assert resp.status_code == 503
    assert resp.json() == {"status": "shutting_down"}


def test_readiness_does_not_report_shutting_down_normally(client):
    resp = client.get("/health/readiness")
    assert resp.json().get("status") != "shutting_down"


def test_liveliness_returns_503_during_drain(client):
    GracefulShutdownManager.start_shutdown()
    resp = client.get("/health/liveliness")
    assert resp.status_code == 503
    assert resp.json() == {"status": "shutting_down"}


def test_liveness_alias_returns_503_during_drain(client):
    GracefulShutdownManager.start_shutdown()
    resp = client.get("/health/liveness")
    assert resp.status_code == 503


def test_liveliness_returns_alive_when_not_shutting_down(client):
    resp = client.get("/health/liveliness")
    assert resp.status_code == 200
    assert resp.json() == "I'm alive!"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("call", "start_drain", "status"),
    [
        pytest.param(_liveliness, True, 503, id="I1-liveliness"),
        pytest.param(_disabled_drain_endpoint, True, 404, id="I2-drain-disabled"),
        pytest.param(_route_error, True, 500, id="I3-route-error"),
        pytest.param(_streaming_route, True, 200, id="I4-streaming"),
        pytest.param(_oversized_request, True, 413, id="I5-request-too-large"),
        pytest.param(_admission_rejected, True, 503, id="I6-admission-rejected"),
        pytest.param(_metrics_without_auth, True, 401, id="I7-metrics-unauthorized"),
        pytest.param(_cors_preflight, True, 200, id="I8-cors-preflight"),
        pytest.param(_drain_with_token, False, 200, id="I9-drain-endpoint"),
        pytest.param(_undecodable_compressed_body, True, 400, id="I10-undecodable-compressed-body"),
    ],
)
async def test_proxy_response_during_drain_closes_the_connection(
    call: _ProxyCall, start_drain: bool, status: int, monkeypatch, gate
):
    if start_drain:
        GracefulShutdownManager.start_shutdown()
    async with _proxy_client() as proxy:
        response = await call(proxy, monkeypatch, gate)
    assert response.status_code == status, response.text
    assert response.headers.get("connection") == "close"
    assert GracefulShutdownManager.is_shutting_down() is True


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("call", "status"),
    [
        pytest.param(_liveliness, 200, id="I1-liveliness"),
        pytest.param(_disabled_drain_endpoint, 404, id="I2-drain-disabled"),
        pytest.param(_route_error, 500, id="I3-route-error"),
        pytest.param(_streaming_route, 200, id="I4-streaming"),
        pytest.param(_oversized_request, 413, id="I5-request-too-large"),
        pytest.param(_admission_rejected, 503, id="I6-admission-rejected"),
        pytest.param(_metrics_without_auth, 401, id="I7-metrics-unauthorized"),
        pytest.param(_cors_preflight, 200, id="I8-cors-preflight"),
        pytest.param(_undecodable_compressed_body, 400, id="I10-undecodable-compressed-body"),
    ],
)
async def test_proxy_response_before_drain_keeps_the_connection_open(call: _ProxyCall, status: int, monkeypatch, gate):
    async with _proxy_client() as proxy:
        response = await call(proxy, monkeypatch, gate)
    assert response.status_code == status, response.text
    assert "connection" not in response.headers
    assert GracefulShutdownManager.is_shutting_down() is False


class _AnswersOnePathMiddleware:
    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http" or scope["path"] != _ANSWERED_BY_MIDDLEWARE_PATH:
            await self.app(scope, receive, send)
            return
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": _ANSWERED_BY_MIDDLEWARE_BODY})


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("draining", "connection"),
    [pytest.param(True, "close", id="draining"), pytest.param(False, None, id="not-draining")],
)
async def test_response_from_a_middleware_added_outermost_follows_the_drain(
    draining: bool, connection: str | None, monkeypatch
):
    from litellm.proxy import proxy_server

    app: Final = proxy_server.app
    monkeypatch.setattr(app, "user_middleware", [Middleware(_AnswersOnePathMiddleware), *app.user_middleware])
    monkeypatch.setattr(app, "middleware_stack", None)
    if draining:
        GracefulShutdownManager.start_shutdown()
    async with _proxy_client() as proxy:
        response: Final = await proxy.get(_ANSWERED_BY_MIDDLEWARE_PATH)
    assert response.content == _ANSWERED_BY_MIDDLEWARE_BODY
    assert response.headers.get("connection") == connection


class _HoldsPathsMiddleware:
    def __init__(self, app: ASGIApp, gates: Mapping[str, _Gate]) -> None:
        self.app = app
        self.gates = gates

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        gate: Final = self.gates.get(scope["path"]) if scope["type"] == "http" else None
        if gate is not None:
            gate.entered.set()
            await gate.release.wait()
        await self.app(scope, receive, send)


def _enable_drain_and_hold_inside_admission_control(
    monkeypatch: pytest.MonkeyPatch, admission_settings: Mapping[str, int], gates: Mapping[str, _Gate]
) -> None:
    from litellm.proxy import proxy_server
    from litellm.proxy.middleware.admission_control_middleware import AdmissionControlMiddleware

    monkeypatch.setattr(
        proxy_server,
        "general_settings",
        {"enable_drain_endpoint": True, "drain_endpoint_token": "tok", **admission_settings},
    )
    app: Final = proxy_server.app
    stack: Final = app.user_middleware
    inside: Final = 1 + next(index for index, entry in enumerate(stack) if entry.cls is AdmissionControlMiddleware)
    monkeypatch.setattr(
        app, "user_middleware", [*stack[:inside], Middleware(_HoldsPathsMiddleware, gates=gates), *stack[inside:]]
    )
    monkeypatch.setattr(app, "middleware_stack", None)


def _start_drain(proxy: httpx.AsyncClient) -> asyncio.Task[httpx.Response]:
    return asyncio.create_task(proxy.get("/health/drain", headers={"X-Drain-Token": "tok"}))


async def _still_waiting(drain: asyncio.Task[object]) -> bool:
    await asyncio.wait((drain,), timeout=_DRAIN_POLL_WINDOW_S)
    return not drain.done()


@pytest.mark.asyncio
@pytest.mark.usefixtures("gate")
@pytest.mark.parametrize(
    "admission_settings",
    [pytest.param(_ADMISSION_CONTROL_ON, id="admission-control-on"), pytest.param({}, id="admission-control-off")],
)
async def test_drain_waits_for_a_request_held_in_a_layer_outside_the_in_flight_counter(
    admission_settings: Mapping[str, int], monkeypatch
):
    held: Final = _Gate()
    _enable_drain_and_hold_inside_admission_control(monkeypatch, admission_settings, {_FIRST_HELD_PATH: held})
    async with _proxy_client() as proxy:
        request: Final = asyncio.create_task(proxy.get(_FIRST_HELD_PATH))
        try:
            await asyncio.wait_for(held.entered.wait(), timeout=5)
            drain: Final = _start_drain(proxy)
            waiting_while_held: Final = await _still_waiting(drain)
        finally:
            held.release.set()
        response: Final = await request
        drained: Final = await asyncio.wait_for(drain, timeout=5)
    assert waiting_while_held
    assert response.json() == {"name": "first"}
    assert drained.status_code == 200, drained.text
    assert drained.json() == {"status": "drained", "drained_requests": 1}


@pytest.mark.asyncio
@pytest.mark.usefixtures("gate")
async def test_drain_waits_for_a_queued_request_until_it_is_admitted_and_answered(monkeypatch):
    from litellm.proxy.middleware.admission_control_middleware import get_admission_control_stats

    first: Final = _Gate()
    second: Final = _Gate()
    _enable_drain_and_hold_inside_admission_control(
        monkeypatch, _ADMISSION_CONTROL_ON, {_FIRST_HELD_PATH: first, _SECOND_HELD_PATH: second}
    )
    async with _proxy_client() as proxy:
        first_request: Final = asyncio.create_task(proxy.get(_FIRST_HELD_PATH))
        try:
            await asyncio.wait_for(first.entered.wait(), timeout=5)
            second_request: Final = asyncio.create_task(proxy.get(_SECOND_HELD_PATH))
            await await_until(
                lambda: get_admission_control_stats().queued == 1, message="the second request was not queued"
            )
            drain: Final = _start_drain(proxy)
            waiting_while_queued: Final = await _still_waiting(drain)
            first.release.set()
            await asyncio.wait_for(second.entered.wait(), timeout=5)
            waiting_while_admitted: Final = await _still_waiting(drain)
        finally:
            first.release.set()
            second.release.set()
        first_response: Final = await first_request
        second_response: Final = await second_request
        drained: Final = await asyncio.wait_for(drain, timeout=5)
    assert waiting_while_queued
    assert waiting_while_admitted
    assert first_response.json() == {"name": "first"}
    assert second_response.json() == {"name": "second"}
    assert drained.status_code == 200, drained.text
    assert drained.json() == {"status": "drained", "drained_requests": 2}


@pytest.mark.asyncio
async def test_lifespan_drain_waits_for_a_request_in_an_app_the_drain_layer_does_not_wrap(
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.delenv("GRACEFUL_SHUTDOWN_TIMEOUT", raising=False)
    held: Final = _Gate()
    app: Final = FastAPI()
    app.add_middleware(InFlightRequestsMiddleware)

    @app.get("/graceful-drain-test/hold")
    async def hold() -> str:
        held.entered.set()
        await held.release.wait()
        return "answered"

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://testserver") as client:
        request: Final = asyncio.create_task(client.get("/graceful-drain-test/hold"))
        try:
            await asyncio.wait_for(held.entered.wait(), timeout=5)
            drain: Final = asyncio.create_task(GracefulShutdownManager.wait_for_drain(poll_interval=0.01))
            waiting_while_held: Final = await _still_waiting(drain)
        finally:
            held.release.set()
        response: Final = await request
        drained: Final = await asyncio.wait_for(drain, timeout=5)
    assert waiting_while_held
    assert response.status_code == 200, response.text
    assert response.json() == "answered"
    assert drained == 1


@pytest.mark.asyncio
async def test_drain_closes_an_idle_keep_alive_connection_over_uvicorn(enable_drain_with_token):
    async with (
        _uvicorn_proxy() as base_url,
        _socket_client(base_url) as client1,
        _socket_client(base_url) as client2,
    ):
        first, first_port = await _get_with_client_port(client1, "/health/liveliness")
        second, second_port = await _get_with_client_port(client1, "/health/liveliness")
        drain = await client2.get("/health/drain", headers={"X-Drain-Token": "secret-123"})
        third, third_port = await _get_with_client_port(client1, "/health/liveliness")
        fourth, fourth_port = await _get_with_client_port(client1, "/health/liveliness")

    assert (first.status_code, second.status_code) == (200, 200)
    assert "connection" not in first.headers
    assert "connection" not in second.headers
    assert second_port == first_port
    assert drain.status_code == 200, drain.text
    assert third.status_code == 503
    assert third.headers.get("connection") == "close"
    assert third_port == first_port
    assert fourth.status_code == 503
    assert fourth.headers.get("connection") == "close"
    assert fourth_port != first_port


@pytest.mark.asyncio
async def test_drain_closes_a_keep_alive_connection_after_its_in_flight_stream_ends(enable_drain_with_token, gate):
    async with (
        _uvicorn_proxy() as base_url,
        _socket_client(base_url) as client1,
        _socket_client(base_url) as client2,
    ):
        try:
            async with client1.stream("GET", "/graceful-drain-test/slow-stream") as stream:
                stream_port = _client_port(stream)
                chunks = stream.aiter_bytes()
                first_chunk = await anext(chunks)
                drain_task = asyncio.create_task(client2.get("/health/drain", headers={"X-Drain-Token": "secret-123"}))
                await await_until(GracefulShutdownManager.is_shutting_down, message="the drain did not start")
                gate.release.set()
                rest = b"".join([chunk async for chunk in chunks])
        finally:
            gate.release.set()
        drain = await drain_task
        after, after_port = await _get_with_client_port(client1, "/health/liveliness")

    assert stream.status_code == 200
    assert "connection" not in stream.headers
    assert first_chunk + rest == b"first|second|"
    assert drain.status_code == 200, drain.text
    assert after.status_code == 503
    assert after_port == stream_port
    assert after.headers.get("connection") == "close"
