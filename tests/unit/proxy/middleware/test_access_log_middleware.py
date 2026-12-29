import asyncio
import functools
import gzip
import hashlib
import json
import logging
from collections.abc import AsyncIterator, Callable, Sequence
from typing import Final

import pytest
from fastapi import Depends, FastAPI, Request, WebSocket
from fastapi.responses import JSONResponse
from httpx2 import ASGITransport, AsyncClient
from opentelemetry.sdk.trace import TracerProvider
from starlette.requests import ClientDisconnect
from starlette.responses import StreamingResponse
from starlette.testclient import TestClient
from starlette.types import ASGIApp, Message, Receive, Scope, Send
from starlette.websockets import WebSocketDisconnect

from litellm._logging import AccessRecordFilter, JsonFormatter
from litellm.proxy._types import UserAPIKeyAuth
from litellm.proxy.db.db_lookup_gate import DBLookupDeadlineExceeded
from litellm.proxy.middleware.access_log_middleware import AccessLogMiddleware
from litellm.proxy.middleware.request_body_decompression_middleware import RequestBodyDecompressionMiddleware
from litellm.proxy.request_auth_context import REQUEST_AUTH, set_request_auth

_RAW_KEY: Final = "-".join(("sk", "access", "log", "test", "key"))


class _Lines(logging.Handler):
    def __init__(self) -> None:
        super().__init__()
        self.formatter = JsonFormatter()
        self.lines: list[dict[str, object]] = []
        self.texts: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        text: Final = self.formatter.format(record)
        self.texts.append(text)
        self.lines.append(json.loads(text))


def _access_logger(level: int = logging.INFO) -> tuple[logging.Logger, _Lines]:
    logger: Final = logging.Logger("LiteLLM Proxy.access", level)
    lines: Final = _Lines()
    logger.addHandler(lines)
    return logger, lines


def _virtual_key_auth() -> UserAPIKeyAuth:
    return UserAPIKeyAuth(
        api_key=_RAW_KEY,
        key_alias="ci-key",
        user_id="user-1",
        end_user_id="customer-9",
        team_id="team-1",
        team_alias="platform",
        org_id="org-1",
    ).model_copy(update={"via_virtual_key": True})


def _app(
    logger: logging.Logger,
    trusted_proxy_cidrs: Callable[[], Sequence[str]] = lambda: (),
    authenticate: Callable[[], UserAPIKeyAuth] = _virtual_key_auth,
    decompress_requests: bool = False,
) -> FastAPI:
    app: Final = FastAPI()

    async def authenticated() -> UserAPIKeyAuth:
        auth: Final = authenticate()
        set_request_auth(auth)
        return auth

    @app.post("/v1/chat/completions")
    async def chat(_: UserAPIKeyAuth = Depends(authenticated)) -> JSONResponse:
        return JSONResponse({"ok": True}, headers={"x-litellm-call-id": "call-123"})

    @app.post("/mcp")
    async def mcp() -> JSONResponse:
        async def handle_in_its_own_task() -> None:
            await authenticated()

        await asyncio.create_task(handle_in_its_own_task())
        return JSONResponse({})

    @app.websocket("/v1/realtime")
    async def realtime(websocket: WebSocket, _: UserAPIKeyAuth = Depends(authenticated)) -> None:
        await websocket.accept()
        await websocket.send_text("ready")
        await websocket.close()

    @app.websocket("/v1/realtime/refused")
    async def realtime_refused(websocket: WebSocket) -> None:
        await websocket.close(code=1008)

    @app.get("/key/{key_id}")
    async def key_info(key_id: str) -> JSONResponse:
        return JSONResponse({"key": key_id})

    @app.get("/{rest:path}")
    async def anything(rest: str) -> JSONResponse:
        return JSONResponse({"rest": rest})

    @app.get("/unavailable")
    async def unavailable() -> JSONResponse:
        return JSONResponse({}, status_code=503)

    @app.get("/boom")
    async def boom() -> JSONResponse:
        raise RuntimeError("handler failed")

    @app.get("/cancelled")
    async def cancelled() -> JSONResponse:
        raise asyncio.CancelledError

    @app.get("/db-down")
    async def db_down(request: Request) -> JSONResponse:
        request.state.litellm_call_id = "call-db"
        raise DBLookupDeadlineExceeded("key", 2.0)

    @app.exception_handler(Exception)
    async def unhandled(_: Request, exc: Exception) -> JSONResponse:
        return JSONResponse({}, status_code=503 if isinstance(exc, DBLookupDeadlineExceeded) else 500)

    app.router.routes.sort(key=lambda route: getattr(route, "path", "") == "/{rest:path}")
    if decompress_requests:
        app.add_middleware(RequestBodyDecompressionMiddleware)
    app.add_middleware(AccessLogMiddleware, logger=logger, trusted_proxy_cidrs=trusted_proxy_cidrs)
    return app


def _client(app: FastAPI, peer: str = "198.51.100.4") -> AsyncClient:
    transport: Final = ASGITransport(app=app, client=(peer, 50000), raise_app_exceptions=False)
    return AsyncClient(transport=transport, base_url="http://proxy")


def _fields(line: dict[str, object]) -> dict[str, object]:
    variable: Final = {"timestamp", "duration_ms", "logger"}
    return {key: value for key, value in line.items() if key not in variable}


@pytest.mark.asyncio
async def test_an_authenticated_llm_call_is_logged_once_with_every_caller_field():
    logger, lines = _access_logger()
    async with _client(_app(logger)) as client:
        response: Final = await client.post(
            "/v1/chat/completions?api_key=ignored", json={}, headers={"user-agent": "ci-agent/1.0"}
        )

    assert response.status_code == 200, response.text
    assert len(lines.lines) == 1, lines.lines
    line: Final = lines.lines[0]
    key_hash: Final = hashlib.sha256(_RAW_KEY.encode()).hexdigest()
    assert _fields(line) == {
        "message": f'198.51.100.4 "POST /v1/chat/completions" 200 {line["duration_ms"]}ms key_alias=ci-key '
        f"key_hash={key_hash} user_id=user-1 end_user_id=customer-9 team_id=team-1 team_alias=platform org_id=org-1",
        "level": "INFO",
        "severity": "INFO",
        "client_ip": "198.51.100.4",
        "method": "POST",
        "path": "/v1/chat/completions",
        "route": "/v1/chat/completions",
        "status": 200,
        "user_agent": "ci-agent/1.0",
        "key_alias": "ci-key",
        "key_hash": key_hash,
        "user_id": "user-1",
        "end_user_id": "customer-9",
        "team_id": "team-1",
        "team_alias": "platform",
        "org_id": "org-1",
        "call_id": "call-123",
        "facility": "access",
        "component": "LiteLLM Proxy.access",
    }
    assert isinstance(line["duration_ms"], float) and line["duration_ms"] >= 0


@pytest.mark.asyncio
async def test_the_raw_key_and_query_string_never_reach_the_log():
    logger, lines = _access_logger()
    async with _client(_app(logger)) as client:
        await client.post(f"/v1/chat/completions?key={_RAW_KEY}", json={})
        await client.get(f"/key/info?key={_RAW_KEY}")

    assert [line["path"] for line in lines.lines] == ["/v1/chat/completions", "/key/info"]
    assert all(_RAW_KEY not in text for text in lines.texts), lines.texts


@pytest.mark.asyncio
async def test_a_credential_in_any_caller_supplied_value_never_reaches_the_log():
    logger, lines = _access_logger()
    logger.addFilter(AccessRecordFilter())
    leaky: Final = _virtual_key_auth().model_copy(
        update={"key_alias": f"alias {_RAW_KEY}", "end_user_id": f"customer {_RAW_KEY}", "team_alias": _RAW_KEY}
    )
    async with _client(_app(logger, authenticate=lambda: leaky)) as client:
        await client.post("/v1/chat/completions", json={}, headers={"user-agent": f"agent/1.0 {_RAW_KEY}"})
        await client.get(f"/v1/{_RAW_KEY}")

    first, second = lines.lines
    assert (first["key_alias"], first["end_user_id"], first["team_alias"], first["user_agent"]) == (
        "alias REDACTED",
        "customer REDACTED",
        "REDACTED",
        "agent/1.0 REDACTED",
    )
    assert first["user_id"] == "user-1" and first["key_hash"] == hashlib.sha256(_RAW_KEY.encode()).hexdigest()
    assert second["path"] == "/v1/REDACTED"
    assert all(_RAW_KEY not in text for text in lines.texts), lines.texts


@pytest.mark.asyncio
async def test_a_credential_that_only_shows_once_percent_decoded_never_reaches_the_log():
    encoded: Final = _RAW_KEY.replace("-", "%2D")
    logger, lines = _access_logger()
    logger.addFilter(AccessRecordFilter())
    leaky: Final = _virtual_key_auth().model_copy(
        update={"key_alias": f"alias {encoded}", "end_user_id": "customer%20one"}
    )
    async with _client(_app(logger, authenticate=lambda: leaky)) as client:
        await client.post("/v1/chat/completions", json={}, headers={"user-agent": f"agent/1.0 {encoded}"})

    (line,) = lines.lines
    assert (line["key_alias"], line["user_agent"], line["end_user_id"]) == ("REDACTED", "REDACTED", "customer%20one")
    assert all(encoded not in text for text in lines.texts), lines.texts


async def _logged_user_agent(user_agent: str) -> tuple[object, list[str]]:
    logger, lines = _access_logger()
    logger.addFilter(AccessRecordFilter())
    async with _client(_app(logger)) as client:
        await client.post("/v1/chat/completions", json={}, headers={"user-agent": user_agent})
    return lines.lines[0]["user_agent"], lines.texts


@pytest.mark.asyncio
async def test_a_long_user_agent_is_cut_short_before_it_is_logged():
    user_agent, _ = await _logged_user_agent("a" * 1000)

    assert isinstance(user_agent, str) and user_agent.startswith("a" * 500) and len(user_agent) < 600, user_agent


@pytest.mark.asyncio
async def test_a_credential_crossing_the_length_cut_is_still_redacted():
    jwt: Final = ".".join(("eyJ" + "h" * 20, "p" * 200, "s" * 40))

    user_agent, texts = await _logged_user_agent(f"agent/1.0 {'x' * 450} {jwt}")

    assert isinstance(user_agent, str) and user_agent.startswith(f"agent/1.0 {'x' * 450} REDACTED"), user_agent
    assert all("eyJ" not in text for text in texts), texts


@pytest.mark.asyncio
async def test_a_user_agent_too_long_to_scan_is_logged_only_as_its_length():
    user_agent, texts = await _logged_user_agent("a" * 100_000)

    assert isinstance(user_agent, str) and "100000" in user_agent and len(user_agent) < 100, user_agent
    assert all("a" * 50 not in text for text in texts), texts


@pytest.mark.asyncio
async def test_identity_from_one_request_does_not_leak_into_the_next():
    logger, lines = _access_logger()
    async with _client(_app(logger)) as client:
        await client.post("/v1/chat/completions", json={})
        await client.get("/key/abc")

    assert lines.lines[0]["key_alias"] == "ci-key"
    assert "key_alias" not in lines.lines[1], lines.lines[1]
    assert lines.lines[1]["route"] == "/key/{key_id}"
    assert REQUEST_AUTH.get() is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "path",
    ["/health", "/health/test_connection", "/metrics", "/ui/assets/app.js", "/openapi.json", "/.well-known/x"],
)
async def test_probe_metrics_ui_and_docs_paths_are_logged_like_any_other_request(path: str):
    logger, lines = _access_logger()
    async with _client(_app(logger)) as client:
        await client.get(path)

    assert [line["path"] for line in lines.lines] == [path]


@pytest.mark.asyncio
async def test_paths_in_litellm_disable_access_log_paths_are_not_logged(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("LITELLM_DISABLE_ACCESS_LOG_PATHS", "/key/abc, /quiet")
    logger, lines = _access_logger()
    async with _client(_app(logger)) as client:
        await client.get("/key/abc")
        await client.get("/quiet")
        await client.get("/key/def")

    assert [line["path"] for line in lines.lines] == ["/key/def"]


@pytest.mark.asyncio
async def test_nothing_is_logged_when_the_access_facility_is_above_info():
    logger, lines = _access_logger(logging.WARNING)
    async with _client(_app(logger)) as client:
        response: Final = await client.post("/v1/chat/completions", json={})

    assert response.status_code == 200
    assert lines.lines == []


@pytest.mark.asyncio
async def test_an_escaping_exception_is_logged_as_500_with_its_class_and_still_propagates():
    logger, lines = _access_logger()
    async with _client(_app(logger)) as client:
        response: Final = await client.get("/boom")

    assert response.status_code == 500
    assert [(line["status"], line["error_type"]) for line in lines.lines] == [(500, "RuntimeError")]


@pytest.mark.asyncio
async def test_a_database_outage_the_catch_all_handler_answers_is_logged_with_its_503_and_call_id():
    logger, lines = _access_logger()
    async with _client(_app(logger)) as client:
        response: Final = await client.get("/db-down")

    assert response.status_code == 503
    assert [(line["status"], line["error_type"], line["call_id"]) for line in lines.lines] == [
        (503, "DBLookupDeadlineExceeded", "call-db")
    ]


@pytest.mark.asyncio
async def test_a_call_id_an_earlier_request_left_in_shared_connection_state_is_never_logged_for_a_later_one():
    logger, lines = _access_logger()
    connection_state: Final[dict[str, object]] = {}
    scope: Final = {**_STREAM_SCOPE, "state": connection_state}

    async def sets_a_call_id_then_fails(_: Scope, __: Receive, ___: Send) -> None:
        connection_state["litellm_call_id"] = "call-first"
        raise DBLookupDeadlineExceeded("key", 2.0)

    async def answers_without_a_call_id(_: Scope, __: Receive, send: Send) -> None:
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": b"{}"})

    async def fails_before_setting_a_call_id(_: Scope, __: Receive, ___: Send) -> None:
        raise RuntimeError("handler failed")

    def logged(app: ASGIApp) -> AccessLogMiddleware:
        return AccessLogMiddleware(app, logger=logger, trusted_proxy_cidrs=lambda: ())

    with pytest.raises(DBLookupDeadlineExceeded):
        await logged(sets_a_call_id_then_fails)(dict(scope), _hangs_up_after_the_request(), _discard)
    await logged(answers_without_a_call_id)(dict(scope), _hangs_up_after_the_request(), _discard)
    with pytest.raises(RuntimeError):
        await logged(fails_before_setting_a_call_id)(dict(scope), _hangs_up_after_the_request(), _discard)

    assert [(line["status"], line.get("call_id")) for line in lines.lines] == [
        (503, "call-first"),
        (200, None),
        (500, None),
    ]


class _Warnings(logging.Handler):
    def __init__(self) -> None:
        super().__init__(logging.WARNING)
        self.messages: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.messages.append(record.getMessage())


@pytest.mark.asyncio
async def test_an_invalid_trusted_proxy_range_is_warned_about_once_and_the_valid_ones_still_apply():
    logger, lines = _access_logger()
    invalid: Final = "not-a-cidr-in-the-access-log-test"
    warnings: Final = _Warnings()
    proxy_logger: Final = logging.getLogger("LiteLLM Proxy")
    proxy_logger.addHandler(warnings)
    try:
        async with _client(_app(logger, trusted_proxy_cidrs=lambda: (invalid, "198.51.100.0/24"))) as client:
            for _ in range(3):
                await client.get("/key/abc", headers={"x-forwarded-for": "203.0.113.9"})
    finally:
        proxy_logger.removeHandler(warnings)

    assert len([message for message in warnings.messages if invalid in message]) == 1, warnings.messages
    assert [line["client_ip"] for line in lines.lines] == ["203.0.113.9"] * 3


@pytest.mark.asyncio
async def test_a_request_cancelled_before_any_response_is_logged_as_499_and_the_cancellation_propagates():
    logger, lines = _access_logger()
    async with _client(_app(logger)) as client:
        with pytest.raises(asyncio.CancelledError):
            await client.get("/cancelled")

    assert [(line["status"], line["error_type"]) for line in lines.lines] == [(499, "CancelledError")]


_STREAM_SCOPE: Final = {
    "type": "http",
    "method": "POST",
    "path": "/v1/chat/completions",
    "headers": [],
    "query_string": b"",
    "client": ("198.51.100.4", 50000),
}


def _hangs_up_after_the_request() -> Receive:
    messages: Final = iter(({"type": "http.request", "body": b"{}", "more_body": False}, {"type": "http.disconnect"}))

    async def receive() -> Message:
        return next(messages)

    return receive


async def _discard(_: Message) -> None:
    return None


class _Clock:
    def __init__(self) -> None:
        self.ns = 0

    def __call__(self) -> int:
        return self.ns

    def advance(self, ms: int) -> None:
        self.ns += ms * 1_000_000


def _streams_on_after_the_client_left(clock: _Clock) -> ASGIApp:
    async def app(_: Scope, receive: Receive, send: Send) -> None:
        await receive()
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": b"data: 1\n\n", "more_body": True})
        clock.advance(40)
        await receive()
        clock.advance(300)
        await send({"type": "http.response.body", "body": b"data: [DONE]\n\n"})

    return app


def _keeps_working_after_the_response(clock: _Clock) -> ASGIApp:
    async def app(_: Scope, receive: Receive, send: Send) -> None:
        await receive()
        clock.advance(25)
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": b"{}"})
        clock.advance(5_000)

    return app


async def _answers_without_reading_the_body(_: Scope, __: Receive, send: Send) -> None:
    await send({"type": "http.response.start", "status": 200, "headers": []})
    await send({"type": "http.response.body", "body": b"{}"})


async def _streams_to_done_then_ends(_: Scope, __: Receive, send: Send) -> None:
    await send({"type": "http.response.start", "status": 200, "headers": []})
    await send({"type": "http.response.body", "body": b"data: [DONE]\n\n", "more_body": True})
    await send({"type": "http.response.body", "body": b""})


async def _listens_for_a_disconnect_after_the_whole_response(_: Scope, receive: Receive, send: Send) -> None:
    await receive()
    await send({"type": "http.response.start", "status": 200, "headers": []})
    await send({"type": "http.response.body", "body": b"{}"})
    await receive()


def _stays_until_the_response_is_sent() -> tuple[Receive, Send]:
    response_sent: Final = asyncio.Event()
    requests: Final = iter(({"type": "http.request", "body": b"{}", "more_body": False},))

    async def receive() -> Message:
        request: Final = next(requests, None)
        if request is not None:
            return request
        await response_sent.wait()
        return {"type": "http.disconnect"}

    async def send(message: Message) -> None:
        if message["type"] == "http.response.body" and not message.get("more_body", False):
            response_sent.set()

    return receive, send


@pytest.mark.asyncio
async def test_a_client_that_hangs_up_mid_stream_is_logged_as_499_with_the_time_until_it_left():
    logger, lines = _access_logger()
    clock: Final = _Clock()
    middleware: Final = AccessLogMiddleware(
        _streams_on_after_the_client_left(clock), logger=logger, trusted_proxy_cidrs=lambda: (), clock=clock
    )

    await middleware(dict(_STREAM_SCOPE), _hangs_up_after_the_request(), _discard)

    assert [(line["status"], line["duration_ms"]) for line in lines.lines] == [(499, 40.0)]


def _send_fails_once_the_client_left(clock: _Clock) -> Send:
    sent: Final = []

    async def send(message: Message) -> None:
        if len(sent) == 2:
            clock.advance(15)
            raise OSError("connection reset by peer")
        sent.append(message)

    return send


@pytest.mark.asyncio
async def test_a_stream_whose_send_fails_once_the_client_left_is_logged_as_499_on_asgi_2_4():
    logger, lines = _access_logger()
    clock: Final = _Clock()

    async def chunks() -> AsyncIterator[bytes]:
        yield b"data: 1\n\n"
        clock.advance(25)
        yield b"data: 2\n\n"

    middleware: Final = AccessLogMiddleware(
        StreamingResponse(chunks(), media_type="text/event-stream"),
        logger=logger,
        trusted_proxy_cidrs=lambda: (),
        clock=clock,
    )

    with pytest.raises(ClientDisconnect):
        await middleware(
            {**_STREAM_SCOPE, "asgi": {"version": "3.0", "spec_version": "2.4"}},
            _hangs_up_after_the_request(),
            _send_fails_once_the_client_left(clock),
        )

    assert [(line["status"], line["duration_ms"], line["error_type"]) for line in lines.lines] == [
        (499, 40.0, "ClientDisconnect")
    ]


@pytest.mark.asyncio
async def test_an_accepted_websocket_whose_send_fails_once_the_client_left_keeps_its_101():
    logger, lines = _access_logger()
    clock: Final = _Clock()

    async def realtime(_: Scope, receive: Receive, send: Send) -> None:
        await receive()
        await send({"type": "websocket.accept"})
        await send({"type": "websocket.send", "text": "ready"})
        await send({"type": "websocket.send", "text": "done"})

    async def connects() -> Message:
        return {"type": "websocket.connect"}

    middleware: Final = AccessLogMiddleware(realtime, logger=logger, trusted_proxy_cidrs=lambda: (), clock=clock)

    with pytest.raises(OSError, match="connection reset by peer"):
        await middleware(
            {"type": "websocket", "path": "/v1/realtime", "headers": [], "query_string": b""},
            connects,
            _send_fails_once_the_client_left(clock),
        )

    assert [line["status"] for line in lines.lines] == [101]


def _sends_until(failing_type: str) -> Send:
    async def send(message: Message) -> None:
        if message["type"] == failing_type:
            raise OSError("connection reset by peer")

    return send


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("messages", "failing_type", "expected_status"),
    [
        (({"type": "websocket.accept"},), "websocket.accept", 499),
        (({"type": "websocket.close", "code": 1008},), "websocket.close", 499),
        (({"type": "websocket.accept"}, {"type": "websocket.close", "code": 1000}), "websocket.close", 101),
    ],
)
async def test_a_failed_websocket_send_is_499_only_while_the_handshake_has_not_reached_the_client(
    messages: tuple[Message, ...], failing_type: str, expected_status: int
):
    logger, lines = _access_logger()

    async def realtime(_: Scope, receive: Receive, send: Send) -> None:
        await receive()
        for message in messages:
            await send(message)

    async def connects() -> Message:
        return {"type": "websocket.connect"}

    middleware: Final = AccessLogMiddleware(realtime, logger=logger, trusted_proxy_cidrs=lambda: ())

    with pytest.raises(OSError, match="connection reset by peer"):
        await middleware(
            {"type": "websocket", "path": "/v1/realtime", "headers": [], "query_string": b""},
            connects,
            _sends_until(failing_type),
        )

    assert [line["status"] for line in lines.lines] == [expected_status]


@pytest.mark.asyncio
async def test_work_after_the_whole_response_was_sent_is_not_counted_in_its_duration():
    logger, lines = _access_logger()
    clock: Final = _Clock()
    middleware: Final = AccessLogMiddleware(
        _keeps_working_after_the_response(clock), logger=logger, trusted_proxy_cidrs=lambda: (), clock=clock
    )

    await middleware(dict(_STREAM_SCOPE), *_stays_until_the_response_is_sent())

    assert [(line["status"], line["duration_ms"]) for line in lines.lines] == [(200, 25.0)]


@pytest.mark.asyncio
async def test_a_response_sent_at_once_goes_out_before_the_event_loop_runs_anything_else():
    logger, lines = _access_logger()
    order: Final[list[str]] = []
    receive, record_sent = _stays_until_the_response_is_sent()

    async def answers(_: Scope, receive: Receive, send: Send) -> None:
        await receive()
        await send({"type": "http.response.start", "status": 200, "headers": []})
        asyncio.get_running_loop().call_soon(order.append, "event loop turned")
        await send({"type": "http.response.body", "body": b"{}"})

    async def send(message: Message) -> None:
        if message["type"] == "http.response.body":
            order.append("response sent")
        await record_sent(message)

    await AccessLogMiddleware(answers, logger=logger, trusted_proxy_cidrs=lambda: ())(
        dict(_STREAM_SCOPE), receive, send
    )
    await asyncio.sleep(0)

    assert (order, [line["status"] for line in lines.lines]) == (["response sent", "event loop turned"], [200])


@pytest.mark.asyncio
async def test_a_client_that_hangs_up_after_the_last_stream_chunk_keeps_the_sent_status():
    logger, lines = _access_logger()
    middleware: Final = AccessLogMiddleware(_streams_to_done_then_ends, logger=logger, trusted_proxy_cidrs=lambda: ())

    await middleware(dict(_STREAM_SCOPE), _hangs_up_after_the_request(), _discard)

    assert [line["status"] for line in lines.lines] == [200]


@pytest.mark.asyncio
async def test_a_disconnect_seen_after_the_whole_response_was_sent_keeps_the_sent_status():
    logger, lines = _access_logger()
    middleware: Final = AccessLogMiddleware(
        _listens_for_a_disconnect_after_the_whole_response, logger=logger, trusted_proxy_cidrs=lambda: ()
    )

    await middleware(dict(_STREAM_SCOPE), *_stays_until_the_response_is_sent())

    assert [line["status"] for line in lines.lines] == [200]


@pytest.mark.asyncio
async def test_a_5xx_response_carries_its_status_as_the_error_type_and_a_4xx_carries_none():
    logger, lines = _access_logger()
    app: Final = _app(logger)

    @app.get("/teapot")
    async def teapot() -> JSONResponse:
        return JSONResponse({}, status_code=418)

    app.router.routes.sort(key=lambda route: getattr(route, "path", "") == "/{rest:path}")
    async with _client(app) as client:
        await client.get("/unavailable")
        await client.get("/teapot")

    assert [(line["status"], line.get("error_type")) for line in lines.lines] == [(503, "503"), (418, None)]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("peer", "expected_client_ip"),
    [("10.1.2.3", "203.0.113.7"), ("192.0.2.1", "192.0.2.1")],
    ids=["trusted proxy peer: forwarded client", "untrusted peer: forwarded header ignored"],
)
async def test_x_forwarded_for_is_honored_only_from_a_trusted_proxy(peer: str, expected_client_ip: str):
    logger, lines = _access_logger()
    async with _client(_app(logger, trusted_proxy_cidrs=lambda: ["10.0.0.0/8"]), peer=peer) as client:
        await client.get("/key/abc", headers={"x-forwarded-for": "203.0.113.7"})

    assert lines.lines[0]["client_ip"] == expected_client_ip


@pytest.mark.asyncio
async def test_a_path_shaped_like_a_dict_cannot_forge_record_fields():
    logger, lines = _access_logger()
    async with _client(_app(logger)) as client:
        await client.get("/x/{'key_alias': 'admin', 'status': 200}")

    line: Final = lines.lines[0]
    assert "key_alias" not in line, line
    assert line["status"] == 200
    assert line["path"] == "/x/{'key_alias': 'admin', 'status': 200}"


@pytest.mark.asyncio
async def test_the_otel_trace_id_of_the_active_span_is_logged():
    logger, lines = _access_logger()
    tracer: Final = TracerProvider().get_tracer("access-log-test")
    async with _client(_app(logger)) as client:
        with tracer.start_as_current_span("server") as span:
            await client.get("/key/abc")
            trace_id: Final = format(span.get_span_context().trace_id, "032x")

    assert lines.lines[0]["otel_trace_id"] == trace_id


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "credential",
    [pytest.param("c0ffee" * 10 + "c0de", id="hex secret"), pytest.param("plain-custom-secret", id="plain secret")],
)
async def test_a_custom_auth_credential_is_never_logged_raw_or_as_a_key_hash(credential: str):
    logger, lines = _access_logger()
    custom_auth: Final = functools.partial(UserAPIKeyAuth, api_key=credential, user_id="custom-user")
    async with _client(_app(logger, authenticate=custom_auth)) as client:
        await client.post("/v1/chat/completions", json={})

    assert credential not in lines.texts[0], lines.texts[0]
    assert "key_hash" not in lines.lines[0], lines.lines[0]
    assert lines.lines[0]["user_id"] == "custom-user"


@pytest.mark.asyncio
async def test_an_identity_already_in_the_callers_context_is_not_logged_for_an_unauthenticated_request():
    logger, lines = _access_logger()
    stale: Final = REQUEST_AUTH.set(UserAPIKeyAuth(api_key=_RAW_KEY, key_alias="someone-else"))
    try:
        async with _client(_app(logger)) as client:
            await client.get("/key/abc")
    finally:
        REQUEST_AUTH.reset(stale)

    assert "key_alias" not in lines.lines[0], lines.lines[0]


@pytest.mark.asyncio
async def test_an_identity_resolved_in_a_task_the_request_spawned_is_logged():
    logger, lines = _access_logger()
    async with _client(_app(logger)) as client:
        await client.post("/mcp", json={})

    assert (lines.lines[0]["path"], lines.lines[0].get("key_alias")) == ("/mcp", "ci-key")


@pytest.mark.asyncio
async def test_an_impersonated_request_names_the_admin_behind_it():
    logger, lines = _access_logger()

    def impersonated() -> UserAPIKeyAuth:
        return _virtual_key_auth().model_copy(update={"user_id": "user-7", "impersonated_by": "admin-1"})

    async with _client(_app(logger, authenticate=impersonated)) as client:
        await client.post("/v1/chat/completions", json={})

    line: Final = lines.lines[0]
    assert (line["user_id"], line["impersonated_by"]) == ("user-7", "admin-1")
    assert str(line["message"]).endswith(" impersonated_by=admin-1")


@pytest.mark.asyncio
async def test_an_identity_value_cannot_forge_another_pair_in_the_text_line():
    logger, lines = _access_logger()

    def forged_alias() -> UserAPIKeyAuth:
        return _virtual_key_auth().model_copy(update={"key_alias": "ci key_hash=forged", "user_id": None})

    async with _client(_app(logger, authenticate=forged_alias)) as client:
        await client.post("/v1/chat/completions", json={})

    assert " key_alias=ci%20key_hash%3Dforged " in str(lines.lines[0]["message"])


@pytest.mark.asyncio
async def test_the_route_template_is_logged_for_a_compressed_request_body():
    logger, lines = _access_logger()
    async with _client(_app(logger, decompress_requests=True)) as client:
        response: Final = await client.post(
            "/v1/chat/completions",
            content=gzip.compress(b"{}"),
            headers={"content-type": "application/json", "content-encoding": "gzip"},
        )

    assert response.status_code == 200, response.text
    assert [line["route"] for line in lines.lines] == ["/v1/chat/completions"]


def test_a_websocket_connection_is_logged_with_its_caller_once_it_closes():
    logger, lines = _access_logger()
    with TestClient(_app(logger), client=("198.51.100.4", 50000)) as client:
        with client.websocket_connect("/v1/realtime") as websocket:
            assert websocket.receive_text() == "ready"

    assert len(lines.lines) == 1, lines.lines
    line: Final = lines.lines[0]
    assert str(line["message"]).startswith('198.51.100.4 "GET /v1/realtime" 101 '), line["message"]
    assert (line["method"], line["path"], line["route"], line["status"]) == ("GET", "/v1/realtime", "/v1/realtime", 101)
    assert (line["key_alias"], line["team_id"]) == ("ci-key", "team-1")


def test_a_websocket_refused_before_accept_is_logged_as_403():
    logger, lines = _access_logger()
    with TestClient(_app(logger)) as client, pytest.raises(WebSocketDisconnect):
        with client.websocket_connect("/v1/realtime/refused"):
            pass

    assert [(line["path"], line["status"]) for line in lines.lines] == [("/v1/realtime/refused", 403)]


@pytest.mark.asyncio
async def test_a_forwarded_client_ip_cannot_add_fields_to_the_access_line():
    logger, lines = _access_logger()
    forged: Final = "fe80::1%{'status':200}"
    async with _client(_app(logger, trusted_proxy_cidrs=lambda: ["10.0.0.0/8"]), peer="10.1.2.3") as client:
        response: Final = await client.post("/key/abc", headers={"x-forwarded-for": forged})

    line: Final = lines.lines[0]
    assert (response.status_code, line["status"]) == (405, 405), line
    assert str(line["message"]).startswith('fe80::1%25%7B%27status%27:200%7D "POST /key/abc" 405 '), line["message"]
