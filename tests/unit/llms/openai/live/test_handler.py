import asyncio
import json
from collections.abc import Callable, Coroutine, Mapping
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Final, NoReturn, cast

import pytest
from pydantic import TypeAdapter
from starlette.websockets import WebSocketDisconnect
from websockets.datastructures import Headers
from websockets.exceptions import ConnectionClosed, ConnectionClosedError, ConnectionClosedOK, InvalidStatus
from websockets.frames import Close
from websockets.http11 import Response

import litellm
from litellm import Router
from litellm.constants import (
    OPENAI_LIVE_SESSION_CLOSE_TIMEOUT_SECONDS,
    REALTIME_SESSION_SUCCESS_LOGGED_KEY,
    REALTIME_WEBSOCKET_MAX_MESSAGE_SIZE_BYTES,
)
from litellm.cost.realtime.calculator import handle_realtime_stream_cost_calculation
from litellm.litellm_core_utils.litellm_logging import Logging
from litellm.llms.openai.live import handler as live_handler
from litellm.llms.openai.live.handler import LiveAttach, LiveSessionStart, OpenAILiveSessions, parse_live_session_start
from litellm.router_utils.router_callbacks.track_deployment_metrics import get_deployment_successes_for_current_minute
from litellm.types.utils import LiteLLMRealtimeStreamLoggingObject, Usage

_LIVE_EVENT_FRAME_ADAPTER: Final = TypeAdapter(dict[str, object])
_HANG_GUARD_SECONDS: Final = 30


def _event_type(message: str) -> str | None:
    event_type: Final = _LIVE_EVENT_FRAME_ADAPTER.validate_json(message).get("type")
    return event_type if isinstance(event_type, str) else None


class _FakeClientWebSocket:
    def __init__(
        self,
        messages: tuple[str, ...],
        *,
        disconnect_after_send_type: str | None = None,
        disconnect_after_receive_type: str | None = None,
        fail_on_send_type: str | None = None,
        block_on_send_type: str | None = None,
        receive_error_after_close: Exception | None = None,
    ) -> None:
        self._messages = iter(messages)
        self._block_on_send_type = block_on_send_type
        self._receive_error_after_close = receive_error_after_close
        self._disconnect_after_send_type = disconnect_after_send_type
        self._disconnect_after_receive_type = disconnect_after_receive_type
        self._fail_on_send_type = fail_on_send_type
        self.sent_text: asyncio.Queue[str] = asyncio.Queue()
        self.closed = asyncio.Event()
        self.close_info: tuple[int, str | None] | None = None

    async def receive_text(self) -> str:
        try:
            message: Final = next(self._messages)
            if _event_type(message) == self._disconnect_after_receive_type:
                self.closed.set()
            return message
        except StopIteration:
            await self.closed.wait()
            raise self._receive_error_after_close or WebSocketDisconnect(code=1000)

    async def send_text(self, data: str) -> None:
        event_type: Final = _event_type(data)
        if event_type == self._fail_on_send_type:
            raise RuntimeError("client is disconnected")
        if event_type == self._block_on_send_type:
            await asyncio.Event().wait()
        await self.sent_text.put(data)
        if event_type == self._disconnect_after_send_type:
            self.closed.set()

    async def close(self, code: int = 1000, reason: str | None = None) -> None:
        self.close_info = (code, reason)
        self.closed.set()


class _FakeUpstream:
    def __init__(
        self,
        client_frames: tuple[str, ...],
        upstream_frames: tuple[str, ...],
        *,
        close_response: str | None = None,
        never_respond_after_close: bool = False,
        block_session_close_send: bool = False,
        block_close: bool = False,
        fail_on_send_type: str | None = None,
        send_error: Exception | None = None,
        repeat_last_frame_forever: bool = False,
        close_error: ConnectionClosed | None = None,
    ) -> None:
        self.client_frames = client_frames
        self._close_error = close_error
        self._repeat_last_frame_forever = repeat_last_frame_forever
        self._last_frame: str | None = None
        self._fail_on_send_type = fail_on_send_type
        self._send_error = send_error
        self._upstream_frames = iter(upstream_frames)
        self._close_response = close_response
        self._close_response_sent = False
        self._never_respond_after_close = never_respond_after_close
        self._block_session_close_send = block_session_close_send
        self._block_close = block_close
        self.sent_text: asyncio.Queue[str] = asyncio.Queue()
        self.client_frames_sent = asyncio.Event()
        self.session_close_sent = asyncio.Event()
        self.closed_event = asyncio.Event()
        self.closed = False

    async def send(self, data: str) -> None:
        event_type: Final = _event_type(data)
        if event_type == self._fail_on_send_type:
            raise self._send_error or ConnectionClosedError(None, Close(code=1011, reason="upstream send failed"), None)
        if event_type == "session.close" and self._block_session_close_send:
            await asyncio.Event().wait()
        await self.sent_text.put(data)
        if event_type == "session.close":
            self.session_close_sent.set()
        if self.sent_text.qsize() == len(self.client_frames) + 1:
            self.client_frames_sent.set()

    async def recv(self) -> str:
        await self.client_frames_sent.wait()
        try:
            self._last_frame = next(self._upstream_frames)
            return self._last_frame
        except StopIteration as error:
            if self._repeat_last_frame_forever and self._last_frame is not None:
                await asyncio.sleep(0)
                return self._last_frame
            if self._close_response is not None and not self._close_response_sent:
                await self.session_close_sent.wait()
                self._close_response_sent = True
                return self._close_response
            if self._never_respond_after_close:
                await self.session_close_sent.wait()
                await self.closed_event.wait()
            raise self._close_error or ConnectionClosedOK(
                Close(code=1000, reason="upstream closed"),
                Close(code=1000, reason="upstream closed"),
                True,
            ) from error

    async def close(self) -> None:
        if self._block_close:
            await asyncio.Event().wait()
        self.closed = True
        self.closed_event.set()

    async def __aenter__(self) -> "_FakeUpstream":
        return self

    async def __aexit__(self, exc_type: object, exc: object, traceback: object) -> None:
        self.closed = True
        self.closed_event.set()


class _FailingConnection:
    def __init__(self, error: Exception) -> None:
        self.error = error

    async def __aenter__(self) -> NoReturn:
        raise self.error

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: object | None,
    ) -> None:
        return None


class _FakeLogging:
    def __init__(self, pre_call_error: Exception | None = None) -> None:
        self.model_call_details: dict[str, object] = {}
        self.pre_call_kwargs: dict[str, object] = {}
        self.dispatch_count = 0
        self.dispatched_result: object | None = None
        self.dispatched_end_time: datetime | None = None
        self.prefer_async_handlers = False
        self._pre_call_error = pre_call_error

    def pre_call(self, **kwargs: object) -> None:
        if self._pre_call_error is not None:
            raise self._pre_call_error
        self.pre_call_kwargs = kwargs

    async def dispatch_success_handlers(
        self,
        result: object,
        *,
        end_time: datetime | None = None,
        prefer_async_handlers: bool = False,
    ) -> None:
        self.dispatch_count += 1
        self.dispatched_result = result
        self.dispatched_end_time = end_time
        self.prefer_async_handlers = prefer_async_handlers


class _FakeLoggingWorker:
    def __init__(self) -> None:
        self.coroutine: Coroutine[object, object, None] | None = None

    def ensure_initialized_and_enqueue(self, async_coroutine: Coroutine[object, object, None]) -> None:
        self.coroutine = async_coroutine


class _FakeConnector:
    def __init__(self, upstream: _FakeUpstream) -> None:
        self.upstream = upstream
        self.url: str | None = None
        self.kwargs: dict[str, object] = {}

    def __call__(self, url: str, **kwargs: object) -> _FakeUpstream:
        self.url = url
        self.kwargs = kwargs
        return self.upstream


@pytest.mark.parametrize(
    ("api_base", "expected_url"),
    [
        ("https://api.openai.com/", "wss://api.openai.com/v1/live/sessions"),
        ("https://api.openai.com/v1", "wss://api.openai.com/v1/live/sessions"),
        ("http://localhost:8080", "ws://localhost:8080/v1/live/sessions"),
        ("https://api.openai.com/v1?api-version=1", "wss://api.openai.com/v1/live/sessions"),
    ],
)
def test_construct_live_url_uses_exact_path_and_drops_query(api_base: str, expected_url: str) -> None:
    assert OpenAILiveSessions._construct_live_url(api_base) == expected_url


@pytest.mark.asyncio
async def test_async_live_session_rewrites_model_and_relays_frames_without_mutating_input() -> None:
    client_frames: Final = ('{"type":"input_audio.append","audio":"client-a"}', '{"type":"session.close"}')
    upstream_frames: Final = (
        '{"type":"session.started","session":{"model":"gpt-live-1"}}',
        '{"type":"response.audio.delta","delta":"server-a"}',
        '{"type":"session.closed","usage":{"seconds":16}}',
    )
    upstream: Final = _FakeUpstream(client_frames=client_frames, upstream_frames=upstream_frames)
    connector: Final = _FakeConnector(upstream)
    client: Final = _FakeClientWebSocket(messages=client_frames)
    logger: Final = _FakeLogging()
    worker: Final = _FakeLoggingWorker()
    session_start: Final[dict[str, object]] = {
        "type": "session.start",
        "session": {
            "model": "proxy-live-alias",
            "instructions": "Be concise",
            "audio": {"input": {"format": "pcm16"}},
        },
    }
    original_session_start: Final = json.loads(json.dumps(session_start))

    await OpenAILiveSessions(logging_worker=worker, websocket_connector=connector).async_live_session(
        model="gpt-live-1",
        websocket=client,
        logging_obj=cast(Logging, logger),
        session_start=session_start,
        api_base="https://api.openai.com/",
        api_key="live-test-key",
    )

    sent_frames: Final = tuple(
        await asyncio.gather(*(upstream.sent_text.get() for _ in range(upstream.sent_text.qsize())))
    )
    forwarded_frames: Final = tuple(
        await asyncio.gather(*(client.sent_text.get() for _ in range(client.sent_text.qsize())))
    )
    rewritten_start: Final = json.loads(sent_frames[0])
    assert connector.url == "wss://api.openai.com/v1/live/sessions"
    assert connector.kwargs["additional_headers"] == {"Authorization": "Bearer live-test-key"}
    assert connector.kwargs["max_size"] == REALTIME_WEBSOCKET_MAX_MESSAGE_SIZE_BYTES
    assert "ssl" in connector.kwargs
    assert rewritten_start == {
        "type": "session.start",
        "session": {
            "model": "gpt-live-1",
            "instructions": "Be concise",
            "audio": {"input": {"format": "pcm16"}},
        },
    }
    assert sent_frames[1:] == client_frames
    assert forwarded_frames == upstream_frames
    assert session_start == original_session_start
    assert client.close_info == (1000, "upstream closed")
    assert logger.model_call_details[REALTIME_SESSION_SUCCESS_LOGGED_KEY] is True
    assert worker.coroutine is not None
    await worker.coroutine
    assert logger.dispatch_count == 1
    assert logger.prefer_async_handlers is True
    logged_result: Final = cast(LiteLLMRealtimeStreamLoggingObject, logger.dispatched_result)
    assert tuple(event["type"] for event in logged_result.results) == (
        "session.started",
        "session.closed",
    )


@pytest.mark.asyncio
async def test_async_live_session_coalesces_cumulative_usage_updates() -> None:
    client_frames: Final = ('{"type":"session.close"}',)
    upstream_frames: Final = (
        '{"type":"session.started","session":{"model":"gpt-live-1"}}',
        '{"type":"response.event","event":{"type":"response.completed","response":{"id":"resp-1"}}}',
        '{"type":"response.event","event":{"type":"response.failed","response":{"id":"resp-2"}}}',
        '{"type":"session.usage.updated","usage":{"seconds":1}}',
        '{"type":"session.usage.updated","usage":{"seconds":2}}',
        '{"type":"session.usage.updated","usage":{"seconds":3}}',
        '{"type":"session.closed","usage":{"seconds":3}}',
    )
    upstream: Final = _FakeUpstream(client_frames=client_frames, upstream_frames=upstream_frames)
    connector: Final = _FakeConnector(upstream)
    worker: Final = _FakeLoggingWorker()
    logger: Final = _FakeLogging()

    await OpenAILiveSessions(logging_worker=worker, websocket_connector=connector).async_live_session(
        model="gpt-live-1",
        websocket=_FakeClientWebSocket(messages=client_frames),
        logging_obj=cast(Logging, logger),
        session_start={"type": "session.start", "session": {"model": "gpt-live-1"}},
        api_base="https://api.openai.com/",
        api_key="live-test-key",
    )

    assert worker.coroutine is not None
    await worker.coroutine
    logged_result: Final = cast(LiteLLMRealtimeStreamLoggingObject, logger.dispatched_result)
    assert tuple((event["type"], event.get("usage")) for event in logged_result.results) == (
        ("session.started", None),
        ("response.event", None),
        ("response.event", None),
        ("session.usage.updated", {"seconds": 3}),
        ("session.closed", {"seconds": 3}),
    )
    assert tuple(logged_result.results[1:3]) == (
        {
            "type": "response.event",
            "event": {
                "type": "response.completed",
                "response": {"id": "resp-1", "model": None, "usage": None},
            },
        },
        {
            "type": "response.event",
            "event": {
                "type": "response.failed",
                "response": {"id": "resp-2", "model": None, "usage": None},
            },
        },
    )


@pytest.mark.asyncio
async def test_async_live_session_requires_api_key() -> None:
    with pytest.raises(ValueError, match="api_key"):
        await OpenAILiveSessions().async_live_session(
            model="gpt-live-1",
            websocket=_FakeClientWebSocket(messages=()),
            logging_obj=cast(Logging, _FakeLogging()),
            session_start={"type": "session.start", "session": {"model": "proxy-live-alias"}},
            api_base="https://api.openai.com/",
            api_key=None,
        )


@pytest.mark.asyncio
async def test_async_live_session_does_not_log_success_on_handshake_refusal() -> None:
    response: Final = Response(401, "Unauthorized", Headers())
    invalid_status: Final = InvalidStatus(response)

    def refuse_connection(url: str, **kwargs: object) -> _FailingConnection:
        return _FailingConnection(invalid_status)

    client: Final = _FakeClientWebSocket(messages=())
    logger: Final = _FakeLogging()
    worker: Final = _FakeLoggingWorker()

    await OpenAILiveSessions(logging_worker=worker, websocket_connector=refuse_connection).async_live_session(
        model="gpt-live-1",
        websocket=client,
        logging_obj=cast(Logging, logger),
        session_start={"type": "session.start", "session": {"model": "gpt-live-1"}},
        api_base="https://api.openai.com/",
        api_key="live-test-key",
    )

    try:
        assert worker.coroutine is None
        assert REALTIME_SESSION_SUCCESS_LOGGED_KEY not in logger.model_call_details
        assert logger.dispatch_count == 0
    finally:
        if worker.coroutine is not None:
            await worker.coroutine


@pytest.mark.asyncio
async def test_async_live_session_does_not_log_success_when_connection_fails_before_connect() -> None:
    def fail_connection(url: str, **kwargs: object) -> _FailingConnection:
        return _FailingConnection(RuntimeError("connection failed"))

    logger: Final = _FakeLogging()
    worker: Final = _FakeLoggingWorker()

    await OpenAILiveSessions(logging_worker=worker, websocket_connector=fail_connection).async_live_session(
        model="gpt-live-1",
        websocket=_FakeClientWebSocket(messages=()),
        logging_obj=cast(Logging, logger),
        session_start={"type": "session.start", "session": {"model": "gpt-live-1"}},
        api_base="https://api.openai.com/",
        api_key="live-test-key",
    )

    assert worker.coroutine is None
    assert REALTIME_SESSION_SUCCESS_LOGGED_KEY not in logger.model_call_details
    assert logger.dispatch_count == 0


class _RefusingLoggingWorker:
    def ensure_initialized_and_enqueue(self, async_coroutine: Coroutine[object, object, None]) -> None:
        async_coroutine.close()
        raise RuntimeError("logging queue unavailable")


@pytest.mark.asyncio
async def test_async_live_session_leaves_success_unmarked_when_enqueue_fails() -> None:
    upstream: Final = _FakeUpstream(
        client_frames=(),
        upstream_frames=('{"type":"session.started","session":{"model":"gpt-live-1"}}',),
    )
    client: Final = _FakeClientWebSocket(messages=())
    logger: Final = _FakeLogging()

    await OpenAILiveSessions(
        logging_worker=_RefusingLoggingWorker(), websocket_connector=_FakeConnector(upstream)
    ).async_live_session(
        model="gpt-live-1",
        websocket=client,
        logging_obj=cast(Logging, logger),
        session_start={"type": "session.start", "session": {"model": "gpt-live-1"}},
        api_base="https://api.openai.com/",
        api_key="live-test-key",
    )

    assert REALTIME_SESSION_SUCCESS_LOGGED_KEY not in logger.model_call_details
    assert client.close_info is not None
    assert client.close_info[0] == 1011


@pytest.mark.parametrize(
    "receive_error",
    [None, RuntimeError('WebSocket is not connected. Need to call "accept" first.')],
    ids=["clean-disconnect", "receive-runtime-error"],
)
@pytest.mark.asyncio
async def test_async_live_session_retains_final_usage_after_client_disconnect_and_bills_voice(
    receive_error: Exception | None,
) -> None:
    session_closed: Final = json.dumps({"type": "session.closed", "usage": {"seconds": 7}})
    upstream: Final = _FakeUpstream(
        client_frames=(),
        upstream_frames=('{"type":"session.started","session":{"model":"gpt-live-1"}}',),
        close_response=session_closed,
    )
    connector: Final = _FakeConnector(upstream)
    client: Final = _FakeClientWebSocket(
        messages=(),
        disconnect_after_send_type="session.started",
        receive_error_after_close=receive_error,
    )
    logger: Final = _FakeLogging()
    worker: Final = _FakeLoggingWorker()

    await OpenAILiveSessions(logging_worker=worker, websocket_connector=connector).async_live_session(
        model="gpt-live-1",
        websocket=client,
        logging_obj=cast(Logging, logger),
        session_start={"type": "session.start", "session": {"model": "gpt-live-1"}},
        api_base="https://api.openai.com/",
        api_key="live-test-key",
    )

    assert worker.coroutine is not None
    await worker.coroutine
    logged_result: Final = cast(LiteLLMRealtimeStreamLoggingObject, logger.dispatched_result)
    assert logged_result.results == [
        {"type": "session.started", "session": {"model": "gpt-live-1"}},
        {"type": "session.closed", "usage": {"seconds": 7}},
    ], client.sent_text.qsize()
    sent_frames: Final = tuple(
        await asyncio.gather(*(upstream.sent_text.get() for _ in range(upstream.sent_text.qsize())))
    )
    session_close: Final = json.dumps({"type": "session.close"})
    assert tuple(frame for frame in sent_frames if _event_type(frame) == "session.close") == (session_close,)

    rate: Final = cast(float, litellm.model_cost["gpt-live-1"]["input_cost_per_second"])
    cost: Final = handle_realtime_stream_cost_calculation(
        results=logged_result.results,
        combined_usage_object=Usage(),
        custom_llm_provider="openai",
        litellm_model_name="gpt-live-1",
    )
    assert cost == pytest.approx(7 * rate)


@pytest.mark.asyncio
async def test_async_live_session_drains_session_closed_after_upstream_send_failure() -> None:
    session_closed: Final = json.dumps({"type": "session.closed", "usage": {"seconds": 4}})
    upstream: Final = _FakeUpstream(
        client_frames=(),
        upstream_frames=('{"type":"session.started","session":{"model":"gpt-live-1"}}',),
        close_response=session_closed,
        fail_on_send_type="conversation.item.create",
    )
    connector: Final = _FakeConnector(upstream)
    client: Final = _FakeClientWebSocket(messages=('{"type":"conversation.item.create"}',))
    logger: Final = _FakeLogging()
    worker: Final = _FakeLoggingWorker()

    await OpenAILiveSessions(logging_worker=worker, websocket_connector=connector).async_live_session(
        model="gpt-live-1",
        websocket=client,
        logging_obj=cast(Logging, logger),
        session_start={"type": "session.start", "session": {"model": "gpt-live-1"}},
        api_base="https://api.openai.com/",
        api_key="live-test-key",
    )

    assert worker.coroutine is not None
    await worker.coroutine
    logged_result: Final = cast(LiteLLMRealtimeStreamLoggingObject, logger.dispatched_result)
    assert logged_result.results == [
        {"type": "session.started", "session": {"model": "gpt-live-1"}},
        {"type": "session.closed", "usage": {"seconds": 4}},
    ]
    assert client.close_info is not None
    assert client.close_info[0] == 1000
    assert upstream.session_close_sent.is_set()


@pytest.mark.asyncio
async def test_async_live_session_raises_after_draining_usage_when_upstream_send_fails_without_close() -> None:
    session_closed: Final = json.dumps({"type": "session.closed", "usage": {"seconds": 4}})
    upstream: Final = _FakeUpstream(
        client_frames=(),
        upstream_frames=('{"type":"session.started","session":{"model":"gpt-live-1"}}',),
        close_response=session_closed,
        fail_on_send_type="conversation.item.create",
        send_error=OSError("upstream socket write failed"),
    )
    connector: Final = _FakeConnector(upstream)
    client: Final = _FakeClientWebSocket(messages=('{"type":"conversation.item.create"}',))
    logger: Final = _FakeLogging()
    worker: Final = _FakeLoggingWorker()

    await OpenAILiveSessions(logging_worker=worker, websocket_connector=connector).async_live_session(
        model="gpt-live-1",
        websocket=client,
        logging_obj=cast(Logging, logger),
        session_start={"type": "session.start", "session": {"model": "gpt-live-1"}},
        api_base="https://api.openai.com/",
        api_key="live-test-key",
    )

    assert worker.coroutine is not None
    await worker.coroutine
    logged_result: Final = cast(LiteLLMRealtimeStreamLoggingObject, logger.dispatched_result)
    assert logged_result.results[-1] == {"type": "session.closed", "usage": {"seconds": 4}}
    client_frames: Final = tuple(
        await asyncio.gather(*(client.sent_text.get() for _ in range(client.sent_text.qsize())))
    )
    assert tuple(_event_type(frame) for frame in client_frames) == ("session.started", "session.closed", "error")
    assert client.close_info is not None
    assert client.close_info[0] == 1011


@pytest.mark.asyncio
async def test_async_live_session_does_not_log_success_when_session_start_send_fails() -> None:
    upstream: Final = _FakeUpstream(client_frames=(), upstream_frames=(), fail_on_send_type="session.start")
    connector: Final = _FakeConnector(upstream)
    client: Final = _FakeClientWebSocket(messages=())
    logger: Final = _FakeLogging()
    worker: Final = _FakeLoggingWorker()

    await OpenAILiveSessions(logging_worker=worker, websocket_connector=connector).async_live_session(
        model="gpt-live-1",
        websocket=client,
        logging_obj=cast(Logging, logger),
        session_start={"type": "session.start", "session": {"model": "gpt-live-1"}},
        api_base="https://api.openai.com/",
        api_key="live-test-key",
    )

    assert worker.coroutine is None
    assert REALTIME_SESSION_SUCCESS_LOGGED_KEY not in logger.model_call_details
    assert client.close_info is not None
    assert client.close_info[0] == 1011


@pytest.mark.asyncio
async def test_async_live_session_ends_when_upstream_keeps_socket_open_after_session_closed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(live_handler, "OPENAI_LIVE_SESSION_CLOSE_TIMEOUT_SECONDS", 0.01)
    upstream: Final = _FakeUpstream(
        client_frames=(),
        upstream_frames=(
            '{"type":"session.started","session":{"model":"gpt-live-1"}}',
            json.dumps({"type": "session.closed", "usage": {"seconds": 3}}),
        ),
        never_respond_after_close=True,
    )
    connector: Final = _FakeConnector(upstream)
    client: Final = _FakeClientWebSocket(messages=())
    logger: Final = _FakeLogging()
    worker: Final = _FakeLoggingWorker()

    await asyncio.wait_for(
        OpenAILiveSessions(logging_worker=worker, websocket_connector=connector).async_live_session(
            model="gpt-live-1",
            websocket=client,
            logging_obj=cast(Logging, logger),
            session_start={"type": "session.start", "session": {"model": "gpt-live-1"}},
            api_base="https://api.openai.com/",
            api_key="live-test-key",
        ),
        timeout=_HANG_GUARD_SECONDS,
    )

    assert worker.coroutine is not None
    await worker.coroutine
    logged_result: Final = cast(LiteLLMRealtimeStreamLoggingObject, logger.dispatched_result)
    assert logged_result.results[-1] == {"type": "session.closed", "usage": {"seconds": 3}}
    assert client.close_info is not None
    assert client.close_info[0] == 1000
    assert upstream.closed


@pytest.mark.asyncio
async def test_async_live_session_closes_client_normally_when_upstream_drops_after_session_closed() -> None:
    upstream: Final = _FakeUpstream(
        client_frames=(),
        upstream_frames=(
            '{"type":"session.started","session":{"model":"gpt-live-1"}}',
            json.dumps({"type": "session.closed", "usage": {"seconds": 3}}),
        ),
        close_error=ConnectionClosedError(None, None),
    )
    client: Final = _FakeClientWebSocket(messages=())
    logger: Final = _FakeLogging()
    worker: Final = _FakeLoggingWorker()

    await asyncio.wait_for(
        OpenAILiveSessions(logging_worker=worker, websocket_connector=_FakeConnector(upstream)).async_live_session(
            model="gpt-live-1",
            websocket=client,
            logging_obj=cast(Logging, logger),
            session_start={"type": "session.start", "session": {"model": "gpt-live-1"}},
            api_base="https://api.openai.com/",
            api_key="live-test-key",
        ),
        timeout=_HANG_GUARD_SECONDS,
    )

    assert client.close_info == (1000, None)
    assert worker.coroutine is not None
    await worker.coroutine
    logged_result: Final = cast(LiteLLMRealtimeStreamLoggingObject, logger.dispatched_result)
    assert logged_result.results[-1] == {"type": "session.closed", "usage": {"seconds": 3}}


@pytest.mark.asyncio
async def test_async_live_session_forwards_upstream_close_code_before_session_closed() -> None:
    upstream: Final = _FakeUpstream(
        client_frames=(),
        upstream_frames=('{"type":"session.started","session":{"model":"gpt-live-1"}}',),
        close_error=ConnectionClosedError(Close(code=4000, reason="invalid_request_error"), None),
    )
    client: Final = _FakeClientWebSocket(messages=())

    await asyncio.wait_for(
        OpenAILiveSessions(
            logging_worker=_FakeLoggingWorker(), websocket_connector=_FakeConnector(upstream)
        ).async_live_session(
            model="gpt-live-1",
            websocket=client,
            logging_obj=cast(Logging, _FakeLogging()),
            session_start={"type": "session.start", "session": {"model": "gpt-live-1"}},
            api_base="https://api.openai.com/",
            api_key="live-test-key",
        ),
        timeout=_HANG_GUARD_SECONDS,
    )

    assert client.close_info == (4000, "invalid_request_error")


@pytest.mark.parametrize(
    ("first_message", "expected"),
    [
        (
            '{"type":"session.start","session":{"model":"gpt-live-1","voice":"alloy"}}',
            LiveSessionStart(
                frame={"type": "session.start", "session": {"model": "gpt-live-1", "voice": "alloy"}},
                model="gpt-live-1",
            ),
        ),
        ('{"type":"session.update","session":{"model":"gpt-live-1"}}', None),
        ('{"type":"session.start","session":{"model":"  "}}', None),
        ('{"type":"session.start","session":"gpt-live-1"}', None),
        ('{"type":"session.start"}', None),
        ("not json", None),
    ],
)
def test_parse_live_session_start(first_message: str, expected: LiveSessionStart | None) -> None:
    parsed: Final = parse_live_session_start(first_message)
    if expected is None:
        assert parsed is None
        return
    assert parsed is not None
    assert parsed.model == expected.model
    assert dict(parsed.frame) == dict(expected.frame)


@pytest.mark.asyncio
async def test_async_live_session_bounds_total_time_when_upstream_keeps_streaming_after_session_closed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(live_handler, "OPENAI_LIVE_SESSION_CLOSE_TIMEOUT_SECONDS", 0.05)
    upstream: Final = _FakeUpstream(
        client_frames=(),
        upstream_frames=(
            '{"type":"session.started","session":{"model":"gpt-live-1"}}',
            json.dumps({"type": "session.closed", "usage": {"seconds": 3}}),
            json.dumps({"type": "session.usage.updated", "usage": {"seconds": 3}}),
        ),
        repeat_last_frame_forever=True,
    )
    connector: Final = _FakeConnector(upstream)
    client: Final = _FakeClientWebSocket(messages=())
    logger: Final = _FakeLogging()
    worker: Final = _FakeLoggingWorker()

    await asyncio.wait_for(
        OpenAILiveSessions(logging_worker=worker, websocket_connector=connector).async_live_session(
            model="gpt-live-1",
            websocket=client,
            logging_obj=cast(Logging, logger),
            session_start={"type": "session.start", "session": {"model": "gpt-live-1"}},
            api_base="https://api.openai.com/",
            api_key="live-test-key",
        ),
        timeout=OPENAI_LIVE_SESSION_CLOSE_TIMEOUT_SECONDS / 2,
    )

    assert worker.coroutine is not None
    await worker.coroutine
    logged_result: Final = cast(LiteLLMRealtimeStreamLoggingObject, logger.dispatched_result)
    assert {"type": "session.closed", "usage": {"seconds": 3}} in logged_result.results
    assert client.close_info is not None
    assert client.close_info[0] == 1000
    assert upstream.closed


@pytest.mark.asyncio
async def test_async_live_session_ends_when_client_stops_reading_after_session_closed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(live_handler, "OPENAI_LIVE_SESSION_CLOSE_TIMEOUT_SECONDS", 0.05)
    upstream: Final = _FakeUpstream(
        client_frames=(),
        upstream_frames=(
            '{"type":"session.started","session":{"model":"gpt-live-1"}}',
            json.dumps({"type": "session.closed", "usage": {"seconds": 3}}),
        ),
        repeat_last_frame_forever=True,
    )
    connector: Final = _FakeConnector(upstream)
    client: Final = _FakeClientWebSocket(messages=(), block_on_send_type="session.closed")
    logger: Final = _FakeLogging()
    worker: Final = _FakeLoggingWorker()

    await asyncio.wait_for(
        OpenAILiveSessions(logging_worker=worker, websocket_connector=connector).async_live_session(
            model="gpt-live-1",
            websocket=client,
            logging_obj=cast(Logging, logger),
            session_start={"type": "session.start", "session": {"model": "gpt-live-1"}},
            api_base="https://api.openai.com/",
            api_key="live-test-key",
        ),
        timeout=_HANG_GUARD_SECONDS,
    )

    assert worker.coroutine is not None
    await worker.coroutine
    logged_result: Final = cast(LiteLLMRealtimeStreamLoggingObject, logger.dispatched_result)
    assert {"type": "session.closed", "usage": {"seconds": 3}} in logged_result.results
    assert client.close_info is not None
    assert client.close_info[0] == 1000
    assert upstream.closed


@pytest.mark.asyncio
async def test_async_live_session_keeps_finite_usage_after_invalid_snapshot() -> None:
    upstream: Final = _FakeUpstream(
        client_frames=(),
        upstream_frames=(
            '{"type":"session.started","session":{"model":"gpt-live-1"}}',
            '{"type":"session.usage.updated","usage":{"seconds":7}}',
            '{"type":"session.usage.updated","usage":{"seconds":"nan"}}',
        ),
        never_respond_after_close=True,
    )
    connector: Final = _FakeConnector(upstream)
    client: Final = _FakeClientWebSocket(messages=(), disconnect_after_send_type="session.started")
    logger: Final = _FakeLogging()
    worker: Final = _FakeLoggingWorker()

    await OpenAILiveSessions(logging_worker=worker, websocket_connector=connector).async_live_session(
        model="gpt-live-1",
        websocket=client,
        logging_obj=cast(Logging, logger),
        session_start={"type": "session.start", "session": {"model": "gpt-live-1"}},
        api_base="https://api.openai.com/",
        api_key="live-test-key",
    )

    assert worker.coroutine is not None
    await worker.coroutine
    logged_result: Final = cast(LiteLLMRealtimeStreamLoggingObject, logger.dispatched_result)
    assert logged_result.results == [
        {"type": "session.started", "session": {"model": "gpt-live-1"}},
        {"type": "session.usage.updated", "usage": {"seconds": 7}},
    ]
    rate: Final = cast(float, litellm.model_cost["gpt-live-1"]["input_cost_per_second"])
    cost: Final = handle_realtime_stream_cost_calculation(
        results=logged_result.results,
        combined_usage_object=Usage(),
        custom_llm_provider="openai",
        litellm_model_name="gpt-live-1",
    )
    assert cost == pytest.approx(7 * rate)


@pytest.mark.asyncio
async def test_async_live_session_does_not_send_a_second_close_after_client_close(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(live_handler, "OPENAI_LIVE_SESSION_CLOSE_TIMEOUT_SECONDS", 0.01)
    client_frames: Final = (json.dumps({"type": "session.close"}),)
    upstream: Final = _FakeUpstream(
        client_frames=client_frames,
        upstream_frames=(),
        never_respond_after_close=True,
    )
    connector: Final = _FakeConnector(upstream)
    worker: Final = _FakeLoggingWorker()
    logger: Final = _FakeLogging()

    await OpenAILiveSessions(logging_worker=worker, websocket_connector=connector).async_live_session(
        model="gpt-live-1",
        websocket=_FakeClientWebSocket(
            messages=client_frames,
            disconnect_after_receive_type="session.close",
        ),
        logging_obj=cast(Logging, logger),
        session_start={"type": "session.start", "session": {"model": "gpt-live-1"}},
        api_base="https://api.openai.com/",
        api_key="live-test-key",
    )

    sent_frames: Final = tuple(
        await asyncio.gather(*(upstream.sent_text.get() for _ in range(upstream.sent_text.qsize())))
    )
    assert tuple(frame for frame in sent_frames if _event_type(frame) == "session.close") == client_frames
    assert worker.coroutine is not None
    await worker.coroutine


@pytest.mark.asyncio
async def test_async_live_session_bounds_a_blocking_upstream_close_send(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(live_handler, "OPENAI_LIVE_SESSION_CLOSE_TIMEOUT_SECONDS", 0.05)
    upstream: Final = _FakeUpstream(
        client_frames=(),
        upstream_frames=('{"type":"session.started","session":{"model":"gpt-live-1"}}',),
        never_respond_after_close=True,
        block_session_close_send=True,
    )
    connector: Final = _FakeConnector(upstream)
    client: Final = _FakeClientWebSocket(messages=(), disconnect_after_send_type="session.started")
    logger: Final = _FakeLogging()
    worker: Final = _FakeLoggingWorker()

    await asyncio.wait_for(
        OpenAILiveSessions(logging_worker=worker, websocket_connector=connector).async_live_session(
            model="gpt-live-1",
            websocket=client,
            logging_obj=cast(Logging, logger),
            session_start={"type": "session.start", "session": {"model": "gpt-live-1"}},
            api_base="https://api.openai.com/",
            api_key="live-test-key",
        ),
        timeout=_HANG_GUARD_SECONDS,
    )

    assert worker.coroutine is not None
    await worker.coroutine
    assert logger.dispatch_count == 1


@pytest.mark.asyncio
async def test_async_live_session_bounds_a_blocking_upstream_close(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(live_handler, "OPENAI_LIVE_SESSION_CLOSE_TIMEOUT_SECONDS", 0.05)
    upstream: Final = _FakeUpstream(
        client_frames=(),
        upstream_frames=('{"type":"session.started","session":{"model":"gpt-live-1"}}',),
        close_response='{"type":"session.closed","usage":{"seconds":7}}',
        block_close=True,
    )
    connector: Final = _FakeConnector(upstream)
    client: Final = _FakeClientWebSocket(messages=(), disconnect_after_send_type="session.started")
    logger: Final = _FakeLogging()
    worker: Final = _FakeLoggingWorker()

    await asyncio.wait_for(
        OpenAILiveSessions(logging_worker=worker, websocket_connector=connector).async_live_session(
            model="gpt-live-1",
            websocket=client,
            logging_obj=cast(Logging, logger),
            session_start={"type": "session.start", "session": {"model": "gpt-live-1"}},
            api_base="https://api.openai.com/",
            api_key="live-test-key",
        ),
        timeout=_HANG_GUARD_SECONDS,
    )

    assert worker.coroutine is not None
    await worker.coroutine
    assert logger.dispatch_count == 1


@pytest.mark.asyncio
async def test_async_live_session_retains_closed_event_when_client_send_fails() -> None:
    upstream: Final = _FakeUpstream(
        client_frames=(),
        upstream_frames=(
            '{"type":"session.started","session":{"model":"gpt-live-1"}}',
            '{"type":"session.closed","usage":{"seconds":7}}',
        ),
    )
    connector: Final = _FakeConnector(upstream)
    client: Final = _FakeClientWebSocket(messages=(), fail_on_send_type="session.closed")
    logger: Final = _FakeLogging()
    worker: Final = _FakeLoggingWorker()

    await OpenAILiveSessions(logging_worker=worker, websocket_connector=connector).async_live_session(
        model="gpt-live-1",
        websocket=client,
        logging_obj=cast(Logging, logger),
        session_start={"type": "session.start", "session": {"model": "gpt-live-1"}},
        api_base="https://api.openai.com/",
        api_key="live-test-key",
    )

    assert worker.coroutine is not None
    await worker.coroutine
    logged_result: Final = cast(LiteLLMRealtimeStreamLoggingObject, logger.dispatched_result)
    assert {"type": "session.closed", "usage": {"seconds": 7}} in logged_result.results


@pytest.mark.asyncio
async def test_async_live_session_bounds_wait_for_usage_after_client_disconnect(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(live_handler, "OPENAI_LIVE_SESSION_CLOSE_TIMEOUT_SECONDS", 0.01)
    upstream: Final = _FakeUpstream(
        client_frames=(),
        upstream_frames=('{"type":"session.started","session":{"model":"gpt-live-1"}}',),
        never_respond_after_close=True,
    )
    connector: Final = _FakeConnector(upstream)
    client: Final = _FakeClientWebSocket(messages=(), disconnect_after_send_type="session.started")
    logger: Final = _FakeLogging()
    worker: Final = _FakeLoggingWorker()

    await asyncio.wait_for(
        OpenAILiveSessions(logging_worker=worker, websocket_connector=connector).async_live_session(
            model="gpt-live-1",
            websocket=client,
            logging_obj=cast(Logging, logger),
            session_start={"type": "session.start", "session": {"model": "gpt-live-1"}},
            api_base="https://api.openai.com/",
            api_key="live-test-key",
        ),
        timeout=_HANG_GUARD_SECONDS,
    )

    assert upstream.closed
    assert worker.coroutine is not None
    await worker.coroutine
    logged_result: Final = cast(LiteLLMRealtimeStreamLoggingObject, logger.dispatched_result)
    assert all(event["type"] != "session.closed" for event in logged_result.results)


@pytest.mark.asyncio
async def test_async_live_session_compacts_and_deduplicates_terminal_response_events() -> None:
    large_output: Final = "x" * 4096
    large_instructions: Final = "y" * 4096
    response_usage: Final[dict[str, object]] = {"input_tokens": 10, "output_tokens": 5}
    duplicate_response_usage: Final[dict[str, object]] = {"input_tokens": 100, "output_tokens": 50}
    first_response: Final = json.dumps(
        {
            "type": "response.event",
            "event": {
                "type": "response.completed",
                "response": {
                    "id": "resp-1",
                    "model": "gpt-live-1",
                    "usage": response_usage,
                    "output": large_output,
                    "instructions": large_instructions,
                },
            },
        }
    )
    duplicate_response: Final = json.dumps(
        {
            "type": "response.event",
            "event": {
                "type": "response.completed",
                "response": {
                    "id": "resp-1",
                    "model": "duplicate-model",
                    "usage": duplicate_response_usage,
                    "output": large_output,
                    "instructions": large_instructions,
                },
            },
        }
    )
    response_without_id: Final = json.dumps(
        {
            "type": "response.event",
            "event": {
                "type": "response.completed",
                "response": {"model": "gpt-live-1", "usage": response_usage},
            },
        }
    )
    upstream: Final = _FakeUpstream(
        client_frames=(),
        upstream_frames=(
            '{"type":"session.started","session":{"model":"gpt-live-1"}}',
            first_response,
            duplicate_response,
            response_without_id,
        ),
    )
    connector: Final = _FakeConnector(upstream)
    logger: Final = _FakeLogging()
    worker: Final = _FakeLoggingWorker()

    await OpenAILiveSessions(logging_worker=worker, websocket_connector=connector).async_live_session(
        model="gpt-live-1",
        websocket=_FakeClientWebSocket(messages=()),
        logging_obj=cast(Logging, logger),
        session_start={"type": "session.start", "session": {"model": "gpt-live-1"}},
        api_base="https://api.openai.com/",
        api_key="live-test-key",
    )

    assert worker.coroutine is not None
    await worker.coroutine
    logged_result: Final = cast(LiteLLMRealtimeStreamLoggingObject, logger.dispatched_result)
    response_events: Final = tuple(event for event in logged_result.results if event["type"] == "response.event")
    assert response_events == (
        {
            "type": "response.event",
            "event": {
                "type": "response.completed",
                "response": {
                    "id": "resp-1",
                    "model": "gpt-live-1",
                    "usage": response_usage,
                },
            },
        },
    )


@pytest.mark.asyncio
async def test_async_live_session_bills_a_later_response_event_with_usage_over_an_earlier_one_without() -> None:
    response_usage: Final[dict[str, object]] = {"input_tokens": 10, "output_tokens": 5}
    incomplete_without_usage: Final = json.dumps(
        {
            "type": "response.event",
            "event": {"type": "response.incomplete", "response": {"id": "resp-1", "model": "gpt-live-1"}},
        }
    )
    completed_with_usage: Final = json.dumps(
        {
            "type": "response.event",
            "event": {
                "type": "response.completed",
                "response": {"id": "resp-1", "model": "gpt-live-1", "usage": response_usage},
            },
        }
    )
    upstream: Final = _FakeUpstream(
        client_frames=(),
        upstream_frames=(
            '{"type":"session.started","session":{"model":"gpt-live-1"}}',
            incomplete_without_usage,
            completed_with_usage,
        ),
    )
    logger: Final = _FakeLogging()
    worker: Final = _FakeLoggingWorker()

    await OpenAILiveSessions(logging_worker=worker, websocket_connector=_FakeConnector(upstream)).async_live_session(
        model="gpt-live-1",
        websocket=_FakeClientWebSocket(messages=()),
        logging_obj=cast(Logging, logger),
        session_start={"type": "session.start", "session": {"model": "gpt-live-1"}},
        api_base="https://api.openai.com/",
        api_key="live-test-key",
    )

    assert worker.coroutine is not None
    await worker.coroutine
    logged_result: Final = cast(LiteLLMRealtimeStreamLoggingObject, logger.dispatched_result)
    response_events: Final = tuple(event for event in logged_result.results if event["type"] == "response.event")
    assert response_events == (
        {
            "type": "response.event",
            "event": {
                "type": "response.completed",
                "response": {"id": "resp-1", "model": "gpt-live-1", "usage": response_usage},
            },
        },
    ), logged_result.results


@pytest.mark.asyncio
async def test_async_live_session_logs_the_relay_end_time_instead_of_the_logging_worker_time() -> None:
    relay_end_time: Final = datetime(2026, 1, 1, 12, 0, 5)
    upstream: Final = _FakeUpstream(
        client_frames=(),
        upstream_frames=('{"type":"session.started","session":{"model":"gpt-live-1"}}',),
    )
    logger: Final = _FakeLogging()
    worker: Final = _FakeLoggingWorker()

    await OpenAILiveSessions(
        logging_worker=worker,
        websocket_connector=_FakeConnector(upstream),
        clock=lambda: relay_end_time,
    ).async_live_session(
        model="gpt-live-1",
        websocket=_FakeClientWebSocket(messages=()),
        logging_obj=cast(Logging, logger),
        session_start={"type": "session.start", "session": {"model": "gpt-live-1"}},
        api_base="https://api.openai.com/",
        api_key="live-test-key",
    )

    assert worker.coroutine is not None
    await worker.coroutine
    assert logger.dispatched_end_time == relay_end_time


@pytest.mark.asyncio
async def test_async_live_session_reports_redacted_server_error_and_bounds_close_reason() -> None:
    error_message: Final = "x" * 300
    client: Final = _FakeClientWebSocket(messages=())
    logger: Final = _FakeLogging(pre_call_error=RuntimeError(error_message))
    worker: Final = _FakeLoggingWorker()

    await OpenAILiveSessions(logging_worker=worker).async_live_session(
        model="gpt-live-1",
        websocket=client,
        logging_obj=cast(Logging, logger),
        session_start={"type": "session.start", "session": {"model": "proxy-live-alias"}},
        api_base="https://api.openai.com/",
        api_key="live-test-key",
    )

    error_event: Final = json.loads(client.sent_text.get_nowait())
    assert error_event == {"type": "error", "error": {"type": "server_error", "message": error_message}}
    assert client.close_info is not None
    assert client.close_info[0] == 1011
    assert client.close_info[1] is not None
    assert len(client.close_info[1].encode("utf-8")) <= 123
    assert client.close_info[1] == "x" * 123
    try:
        assert worker.coroutine is None
        assert REALTIME_SESSION_SUCCESS_LOGGED_KEY not in logger.model_call_details
        assert logger.dispatch_count == 0
    finally:
        if worker.coroutine is not None:
            await worker.coroutine


_LIVE_SESSION_STARTED: Final = '{"type":"session.started","session":{"model":"gpt-live-1"}}'
_LIVE_SESSION_CLOSED: Final = '{"type":"session.closed","usage":{"seconds":4}}'


def _upstream_closing_the_session() -> _FakeUpstream:
    return _FakeUpstream(client_frames=(), upstream_frames=(_LIVE_SESSION_STARTED, _LIVE_SESSION_CLOSED))


def _upstream_failing_after_a_frame() -> _FakeUpstream:
    return _FakeUpstream(
        client_frames=(),
        upstream_frames=(_LIVE_SESSION_STARTED,),
        close_error=ConnectionClosedError(Close(code=1011, reason="upstream failed"), None),
    )


def _upstream_dropping_after_a_frame() -> _FakeUpstream:
    return _FakeUpstream(
        client_frames=(), upstream_frames=(_LIVE_SESSION_STARTED,), close_error=ConnectionClosedError(None, None)
    )


def _upstream_failing_a_client_send() -> _FakeUpstream:
    return _FakeUpstream(
        client_frames=(),
        upstream_frames=(_LIVE_SESSION_STARTED,),
        close_response=_LIVE_SESSION_CLOSED,
        fail_on_send_type="conversation.item.create",
        send_error=OSError("upstream socket write failed"),
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("upstream_factory", "counted_successes"),
    [
        (_upstream_closing_the_session, 1),
        (_upstream_failing_after_a_frame, 0),
        (_upstream_dropping_after_a_frame, 0),
        (_upstream_failing_a_client_send, 0),
    ],
    ids=["session-closed", "upstream-1011-after-a-frame", "upstream-1006-after-a-frame", "upstream-send-failed"],
)
async def test_live_session_counts_a_router_success_only_when_it_ended_cleanly(
    upstream_factory: Callable[[], _FakeUpstream], counted_successes: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    router: Final = Router(
        model_list=[
            {
                "model_name": "live-voice",
                "litellm_params": {"model": "openai/gpt-live-1"},
                "model_info": {"id": "live-a"},
            }
        ],
        num_retries=0,
    )
    worker: Final = _FakeLoggingWorker()

    async def _arealtime(litellm_logging_obj: Logging, **kwargs: object) -> None:
        await OpenAILiveSessions(
            logging_worker=worker, websocket_connector=_FakeConnector(upstream_factory())
        ).async_live_session(
            model="gpt-live-1",
            websocket=_FakeClientWebSocket(messages=('{"type":"conversation.item.create"}',)),
            logging_obj=litellm_logging_obj,
            session_start={"type": "session.start", "session": {"model": "gpt-live-1"}},
            api_base="https://api.openai.com/",
            api_key="live-test-key",
        )

    monkeypatch.setattr(litellm, "_arealtime", _arealtime)
    await asyncio.wait_for(
        router._arealtime(  # the routed realtime endpoint the proxy's websocket route calls
            model="live-voice",
            litellm_logging_obj=Logging(
                model="gpt-live-1",
                messages=[],
                stream=False,
                call_type="_arealtime",
                start_time=datetime.now(),
                litellm_call_id="live-session",
                function_id="live-session",
            ),
        ),
        timeout=5,
    )

    if worker.coroutine is not None:
        worker.coroutine.close()
    assert get_deployment_successes_for_current_minute(router, "live-a") == counted_successes


@pytest.mark.asyncio
async def test_a_sideband_joins_on_the_deployment_that_created_the_session(monkeypatch: pytest.MonkeyPatch) -> None:
    router: Final = Router(
        model_list=[
            {
                "model_name": "live-voice",
                "litellm_params": {"model": "openai/gpt-live-1", "api_key": f"key-{name}"},
                "model_info": {"id": f"live-{name}"},
            }
            for name in ("a", "b", "c")
        ],
        num_retries=0,
    )
    reached: Final[list[Mapping[str, object]]] = []  # mutable-ok: collects what each attempt was called with

    async def _arealtime(**kwargs: object) -> None:
        reached.append(kwargs)

    monkeypatch.setattr(litellm, "_arealtime", _arealtime)
    for attempt in range(12):
        await router._arealtime(  # the routed realtime endpoint the proxy's sideband calls
            model="live-voice",
            _pinned_deployment_id="live-c",
            litellm_logging_obj=Logging(
                model="gpt-live-1",
                messages=[],
                stream=False,
                call_type="_arealtime",
                start_time=datetime.now(),
                litellm_call_id=f"sideband-{attempt}",
                function_id=f"sideband-{attempt}",
            ),
        )

    assert [call["api_key"] for call in reached] == ["key-c"] * 12, "only that deployment's account has the session"
    assert all("_pinned_deployment_id" not in call for call in reached)


def _attached_upstream() -> _FakeUpstream:
    """An upstream for a session that already runs: it speaks without waiting for a `session.start`."""
    upstream: Final = _FakeUpstream(
        client_frames=(),
        upstream_frames=(
            '{"type":"session.started","session":{"model":"gpt-live-1"}}',
            '{"type":"session.closed","usage":{"seconds":7}}',
        ),
    )
    upstream.client_frames_sent.set()
    return upstream


@pytest.mark.asyncio
async def test_a_forked_live_session_opens_the_source_fork_path_and_starts_without_a_model() -> None:
    upstream: Final = _FakeUpstream(
        client_frames=(),
        upstream_frames=(
            '{"type":"session.started","session":{"id":"live_forked","model":"gpt-live-1"}}',
            '{"type":"session.closed","usage":{"seconds":7}}',
        ),
    )
    connector: Final = _FakeConnector(upstream)
    client: Final = _FakeClientWebSocket(messages=(), disconnect_after_send_type="session.closed")
    logger: Final = _FakeLogging()
    worker: Final = _FakeLoggingWorker()

    await OpenAILiveSessions(logging_worker=worker, websocket_connector=connector).async_live_session(
        model="gpt-live-1",
        websocket=client,
        logging_obj=cast(Logging, logger),
        session_start={"type": "session.start", "session": {"model": "live-group", "instructions": "Continue"}},
        api_base="https://api.openai.com/",
        api_key="live-test-key",
        fork_of="live/source",
    )
    if worker.coroutine is not None:
        await worker.coroutine

    assert connector.url == "wss://api.openai.com/v1/live/sessions/live%2Fsource/fork"
    assert json.loads(upstream.sent_text.get_nowait()) == {
        "type": "session.start",
        "session": {"instructions": "Continue"},
    }
    assert logger.dispatch_count == 1, "a fork is a new billed session"


@pytest.mark.parametrize(("metered", "expected_dispatches"), [(True, 1), (False, 0)], ids=["proxy-meter", "caller"])
@pytest.mark.asyncio
async def test_attached_live_session_joins_without_starting_or_closing_it_and_bills_only_when_metered(
    metered: bool, expected_dispatches: int
) -> None:
    upstream: Final = _attached_upstream()
    connector: Final = _FakeConnector(upstream)
    client: Final = _FakeClientWebSocket(messages=(), disconnect_after_send_type="session.started")
    logger: Final = _FakeLogging()
    worker: Final = _FakeLoggingWorker()

    await OpenAILiveSessions(logging_worker=worker, websocket_connector=connector).async_live_session(
        model="gpt-live-1",
        websocket=client,
        logging_obj=cast(Logging, logger),
        session_start={"type": "session.start", "session": {"model": "gpt-live-1"}},
        api_base="https://api.openai.com/",
        api_key="live-test-key",
        attach=LiveAttach(session_id="live_abc", metered=metered),
    )
    if worker.coroutine is not None:
        await worker.coroutine

    assert connector.url == "wss://api.openai.com/v1/live/sessions/live_abc/attach"
    assert upstream.sent_text.qsize() == 0, "an attached socket must not start or close the caller's session"
    assert logger.dispatch_count == expected_dispatches
    assert (REALTIME_SESSION_SUCCESS_LOGGED_KEY in logger.model_call_details) is metered, (
        "a caller's attach logs nothing, so the proxy must still release the budget hold and slot it took"
    )


_STARTED: Final = '{"type":"session.started","session":{"model":"gpt-live-1"}}'


@pytest.mark.parametrize(
    ("upstream_frames", "metered_seconds", "billed_event"),
    [
        ((_STARTED, '{"type":"session.closed","usage":{"seconds":7}}'), 0.0, ("session.closed", 7.0)),
        ((_STARTED, '{"type":"session.closed","usage":{"seconds":7}}'), 3.0, ("session.closed", 4.0)),
        ((_STARTED, '{"type":"session.closed","usage":{"seconds":7}}'), 9.0, ("session.closed", 0.0)),
        ((_STARTED, '{"type":"session.usage.updated","usage":{"seconds":12}}'), 3.0, ("session.usage.updated", 9.0)),
        ((_STARTED,), 3.0, ("session.usage.updated", 5.0)),
    ],
    ids=[
        "first-sideband",
        "rejoined-sideband",
        "earlier-sidebands-billed-more-than-the-total",
        "dropped-after-the-provider-reported-a-total",
        "dropped-before-the-provider-reported-a-total",
    ],
)
@pytest.mark.asyncio
async def test_a_metering_sideband_bills_the_session_total_less_what_earlier_sidebands_billed(
    upstream_frames: tuple[str, ...], metered_seconds: float, billed_event: tuple[str, float]
) -> None:
    logger: Final = _FakeLogging()
    worker: Final = _FakeLoggingWorker()
    upstream: Final = _FakeUpstream(client_frames=(), upstream_frames=upstream_frames)
    upstream.client_frames_sent.set()
    reported: Final[list[float]] = []
    connected_for_five_seconds: Final = iter(
        (datetime(2026, 1, 1, 12, 0, 0, tzinfo=timezone.utc), datetime(2026, 1, 1, 12, 0, 5, tzinfo=timezone.utc))
    )

    await OpenAILiveSessions(
        logging_worker=worker,
        websocket_connector=_FakeConnector(upstream),
        clock=lambda: next(connected_for_five_seconds),
    ).async_live_session(
        model="gpt-live-1",
        websocket=_FakeClientWebSocket(messages=(), disconnect_after_send_type="session.started"),
        logging_obj=cast(Logging, logger),
        session_start={"type": "session.start", "session": {"model": "gpt-live-1"}},
        api_base="https://api.openai.com/",
        api_key="live-test-key",
        attach=LiveAttach(
            session_id="live_abc", metered=True, metered_seconds=metered_seconds, on_metered=reported.append
        ),
    )
    assert worker.coroutine is not None
    await worker.coroutine

    logged: Final = cast(LiteLLMRealtimeStreamLoggingObject, logger.dispatched_result)
    assert [
        (event["type"], event["usage"]["seconds"])
        for event in logged.results
        if event["type"] in ("session.closed", "session.usage.updated")
    ] == [billed_event], "the logged events must bill what the sideband reports it billed, once"
    assert reported == [billed_event[1]]


@pytest.mark.asyncio
async def test_a_closing_sideband_ends_the_session_and_bills_what_the_provider_reports_for_it() -> None:
    logger: Final = _FakeLogging()
    worker: Final = _FakeLoggingWorker()
    upstream: Final = _FakeUpstream(
        client_frames=(),
        upstream_frames=(),
        close_response='{"type":"session.closed","reason":"close_requested","usage":{"seconds":15}}',
    )
    upstream.client_frames_sent.set()

    await asyncio.wait_for(
        OpenAILiveSessions(logging_worker=worker, websocket_connector=_FakeConnector(upstream)).async_live_session(
            model="gpt-live-1",
            websocket=_FakeClientWebSocket(messages=()),
            logging_obj=cast(Logging, logger),
            session_start={"type": "session.start", "session": {"model": "gpt-live-1"}},
            api_base="https://api.openai.com/",
            api_key="live-test-key",
            attach=LiveAttach(session_id="live_abc", metered=True, closes_session=True),
        ),
        _HANG_GUARD_SECONDS,
    )
    assert worker.coroutine is not None
    await worker.coroutine

    assert [_event_type(upstream.sent_text.get_nowait()) for _ in range(upstream.sent_text.qsize())] == [
        "session.close"
    ], "the sideband must end the session and send nothing else"
    logged: Final = cast(LiteLLMRealtimeStreamLoggingObject, logger.dispatched_result)
    assert [(event["type"], event["usage"]["seconds"]) for event in logged.results if "usage" in event] == [
        ("session.closed", 15.0)
    ]


@pytest.mark.asyncio
async def test_a_closing_sideband_is_done_once_the_provider_says_the_session_closed() -> None:
    upstream: Final = _FakeUpstream(
        client_frames=(),
        upstream_frames=(),
        close_response='{"type":"session.closed","reason":"close_requested","usage":{"seconds":15}}',
        never_respond_after_close=True,
    )
    upstream.client_frames_sent.set()

    await asyncio.wait_for(
        OpenAILiveSessions(logging_worker=_FakeLoggingWorker(), websocket_connector=_FakeConnector(upstream)).async_live_session(
            model="gpt-live-1",
            websocket=_FakeClientWebSocket(messages=()),
            logging_obj=cast(Logging, _FakeLogging()),
            session_start={"type": "session.start", "session": {"model": "gpt-live-1"}},
            api_base="https://api.openai.com/",
            api_key="live-test-key",
            attach=LiveAttach(session_id="live_abc", metered=True, closes_session=True),
        ),
        OPENAI_LIVE_SESSION_CLOSE_TIMEOUT_SECONDS / 2,
    )

    assert upstream.closed, "the sideband must let go of the provider connection, and the deployment slot it holds"


@dataclass(frozen=True)
class _GatedFrame:
    frame: str
    denial: str | None


@pytest.mark.asyncio
async def test_a_denied_client_frame_gets_an_error_and_the_rest_reach_the_provider_as_the_proxy_rewrote_them() -> None:
    denied_frame: Final = '{"type":"session.update","session":{"delegation":{"responses":{"model":"other"}}}}'
    client_frames: Final = (
        '{"type":"input_audio.append","audio":"client-a"}',
        denied_frame,
        '{"type":"session.close"}',
    )
    upstream_frames: Final = (
        '{"type":"session.started","session":{"model":"gpt-live-1"}}',
        '{"type":"session.closed","usage":{"seconds":4}}',
    )
    upstream: Final = _FakeUpstream(client_frames=(client_frames[0], client_frames[2]), upstream_frames=upstream_frames)
    client: Final = _FakeClientWebSocket(messages=client_frames)

    async def _gate(client_frame: str) -> _GatedFrame:
        return _GatedFrame(
            frame=client_frame.replace("client-a", "rewritten-a"),
            denial="key not allowed to access model" if client_frame == denied_frame else None,
        )

    await OpenAILiveSessions(
        logging_worker=_FakeLoggingWorker(), websocket_connector=_FakeConnector(upstream)
    ).async_live_session(
        model="gpt-live-1",
        websocket=client,
        logging_obj=cast(Logging, _FakeLogging()),
        session_start={"type": "session.start", "session": {"model": "gpt-live-1"}},
        api_base="https://api.openai.com/",
        api_key="live-test-key",
        client_frame_gate=_gate,
    )

    sent_upstream: Final = tuple(upstream.sent_text.get_nowait() for _ in range(upstream.sent_text.qsize()))
    sent_to_client: Final = tuple(json.loads(client.sent_text.get_nowait()) for _ in range(client.sent_text.qsize()))
    assert sent_upstream[1:] == ('{"type":"input_audio.append","audio":"rewritten-a"}', client_frames[2])
    errors: Final = tuple(event["error"] for event in sent_to_client if event["type"] == "error")
    assert tuple(error["message"] for error in errors) == ("key not allowed to access model",)
