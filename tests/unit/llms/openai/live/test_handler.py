import asyncio
import json
from collections.abc import AsyncIterator, Awaitable, Callable, Coroutine
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import datetime, timedelta
from http import HTTPStatus
from typing import Final, cast

import pytest
from starlette.websockets import WebSocketDisconnect
from websockets.asyncio.server import ServerConnection, serve
from websockets.http11 import Request, Response

import litellm
from litellm import Router
from litellm.constants import REALTIME_SESSION_ENDED_ABNORMALLY_KEY, REALTIME_SESSION_SUCCESS_LOGGED_KEY
from litellm.litellm_core_utils.litellm_logging import Logging
from litellm.llms.openai.live.handler import (
    LiveAttach,
    LiveSessionStart,
    OpenAILiveSessions,
    parse_live_session_start,
)
from litellm.router_utils.router_callbacks.track_deployment_metrics import get_deployment_successes_for_current_minute
from litellm.types.utils import LiteLLMRealtimeStreamLoggingObject

_START_TEXT: Final = '{"type": "session.start", "session": {"model": "live-voice", "voice": "marin"}}'
_PARSED_START: Final = parse_live_session_start(_START_TEXT)
assert _PARSED_START is not None
_START: Final = _PARSED_START.frame
_STARTED: Final = '{"type":"session.started","session":{"model":"gpt-live-1"}}'
_SESSION_CLOSE: Final = '{"type": "session.close"}'


@dataclass(frozen=True)
class _Disconnect:
    pass


@dataclass(frozen=True)
class _AfterReceiving:
    count: int


_Step = str | _Disconnect | _AfterReceiving


class _ClientWebSocket:
    def __init__(self, steps: tuple[_Step, ...]) -> None:
        self._steps = iter(steps)
        self.received: list[str] = []  # mutable-ok: records what the relay delivered, in order
        self._delivered = asyncio.Condition()
        self._never = asyncio.Event()
        self.close_info: tuple[int, str | None] | None = None

    async def receive_text(self) -> str:
        for step in self._steps:
            match step:
                case str():
                    return step
                case _Disconnect():
                    raise WebSocketDisconnect(code=1001)
                case _AfterReceiving(count=count):
                    async with self._delivered:
                        await self._delivered.wait_for(lambda: len(self.received) >= count)
        await self._never.wait()
        raise AssertionError("unreachable")

    async def send_text(self, data: str) -> None:
        async with self._delivered:
            self.received.append(data)
            self._delivered.notify_all()

    async def close(self, code: int = 1000, reason: str | None = None) -> None:
        self.close_info = (code, reason)


class _FakeLogging:
    def __init__(self, start_time: datetime | None = None) -> None:
        self.model_call_details: dict[str, object] = {} if start_time is None else {"start_time": start_time}
        self.dispatched: list[LiteLLMRealtimeStreamLoggingObject] = []  # mutable-ok: one entry per dispatch

    def pre_call(self, **kwargs: object) -> None:
        pass

    async def dispatch_success_handlers(
        self, result: object, *, end_time: datetime | None = None, prefer_async_handlers: bool = False
    ) -> None:
        self.dispatched.append(cast(LiteLLMRealtimeStreamLoggingObject, result))


class _LoggingWorker:
    def __init__(self) -> None:
        self.coroutines: list[Coroutine[object, object, None]] = []  # mutable-ok: collects enqueued dispatches

    def ensure_initialized_and_enqueue(self, async_coroutine: Coroutine[object, object, None]) -> None:
        self.coroutines.append(async_coroutine)

    async def drain(self) -> None:
        await asyncio.gather(*self.coroutines)


@dataclass
class _Provider:
    path: str = ""
    received: tuple[str, ...] = ()


_Script = Callable[[ServerConnection, _Provider], Awaitable[None]]


@asynccontextmanager
async def _provider(script: _Script, refuse: HTTPStatus | None = None) -> AsyncIterator[tuple[str, _Provider]]:
    seen: Final = _Provider()

    def process_request(connection: ServerConnection, request: Request) -> Response | None:
        seen.path = request.path
        return None if refuse is None else connection.respond(refuse, "refused\n")

    async def handler(connection: ServerConnection) -> None:
        await script(connection, seen)

    async with serve(handler, "127.0.0.1", 0, process_request=process_request) as server:
        port: Final = next(iter(server.sockets)).getsockname()[1]
        yield f"http://127.0.0.1:{port}", seen


async def _receive(connection: ServerConnection, seen: _Provider) -> str:
    frame: Final = str(await connection.recv())
    seen.received = (*seen.received, frame)
    return frame


async def _run(
    api_base: str,
    client: _ClientWebSocket,
    logging_obj: _FakeLogging,
    worker: _LoggingWorker,
    **kwargs: object,
) -> None:
    session: Final = OpenAILiveSessions(logging_worker=worker)
    await asyncio.wait_for(
        session.async_live_session(
            model="gpt-live-1",
            websocket=client,
            logging_obj=cast(Logging, logging_obj),
            session_start=_START,
            api_base=api_base,
            api_key="live-test-key",
            **kwargs,  # pyright: ignore[reportArgumentType]  # optional keywords each test passes through
        ),
        timeout=10,
    )
    await worker.drain()


def _logged_types(logging_obj: _FakeLogging) -> list[list[str]]:
    return [[str(event["type"]) for event in result.results] for result in logging_obj.dispatched]


@pytest.mark.asyncio
async def test_a_session_relays_frames_both_ways_under_the_deployment_model_and_logs_what_it_metered() -> None:
    async def script(connection: ServerConnection, seen: _Provider) -> None:
        await _receive(connection, seen)
        await connection.send(_STARTED)
        await _receive(connection, seen)
        await connection.send('{"type":"output_audio.delta","delta":"BBBB"}')
        await _receive(connection, seen)
        await connection.send('{"type":"session.closed","usage":{"seconds":7}}')
        await connection.close()

    client: Final = _ClientWebSocket(
        ('{"type":"input_audio.append","audio":"AAAA"}', _AfterReceiving(2), '{"type":"session.close"}')
    )
    logging_obj: Final = _FakeLogging()
    async with _provider(script) as (api_base, seen):
        await _run(api_base, client, logging_obj, _LoggingWorker())

    assert json.loads(seen.received[0]) == {
        "type": "session.start",
        "session": {"model": "gpt-live-1", "voice": "marin"},
    }
    assert seen.received[1:] == ('{"type":"input_audio.append","audio":"AAAA"}', '{"type":"session.close"}')
    assert client.received == [
        _STARTED,
        '{"type":"output_audio.delta","delta":"BBBB"}',
        '{"type":"session.closed","usage":{"seconds":7}}',
    ]
    assert client.close_info is not None and client.close_info[0] == 1000
    assert _logged_types(logging_obj) == [["session.started", "session.closed"]]
    assert logging_obj.model_call_details[REALTIME_SESSION_SUCCESS_LOGGED_KEY] is True
    assert REALTIME_SESSION_ENDED_ABNORMALLY_KEY not in logging_obj.model_call_details


@pytest.mark.asyncio
async def test_a_client_that_disconnects_ends_the_session_upstream_and_still_logs_the_final_usage() -> None:
    async def script(connection: ServerConnection, seen: _Provider) -> None:
        await _receive(connection, seen)
        await connection.send(_STARTED)
        await _receive(connection, seen)
        await connection.send('{"type":"session.closed","usage":{"seconds":3}}')
        await connection.close()

    logging_obj: Final = _FakeLogging()
    async with _provider(script) as (api_base, seen):
        await _run(api_base, _ClientWebSocket((_AfterReceiving(1), _Disconnect())), logging_obj, _LoggingWorker())

    assert seen.received[1:] == (_SESSION_CLOSE,)
    assert [event for event in logging_obj.dispatched[0].results if event["type"] == "session.closed"] == [
        {"type": "session.closed", "usage": {"seconds": 3.0}}
    ]


@pytest.mark.parametrize(
    ("status", "close_code"), [(HTTPStatus.UNAUTHORIZED, 1008), (HTTPStatus.TOO_MANY_REQUESTS, 1013)]
)
@pytest.mark.asyncio
async def test_a_refused_handshake_tells_the_client_its_status_and_logs_nothing(
    status: HTTPStatus, close_code: int
) -> None:
    async def script(connection: ServerConnection, seen: _Provider) -> None:
        raise AssertionError("a refused handshake never opens a session")

    client: Final = _ClientWebSocket(())
    logging_obj: Final = _FakeLogging()
    async with _provider(script, refuse=status) as (api_base, _):
        await _run(api_base, client, logging_obj, _LoggingWorker())

    message: Final = f"Upstream realtime handshake rejected with HTTP {status.value}"
    assert [json.loads(frame) for frame in client.received] == [
        {"type": "error", "error": {"type": "server_error", "message": message}}
    ]
    assert client.close_info == (close_code, message)
    assert logging_obj.dispatched == []
    assert REALTIME_SESSION_SUCCESS_LOGGED_KEY not in logging_obj.model_call_details


@pytest.mark.asyncio
async def test_a_provider_that_drops_the_session_marks_it_ended_abnormally() -> None:
    async def script(connection: ServerConnection, seen: _Provider) -> None:
        await _receive(connection, seen)
        await connection.send(_STARTED)
        await connection.close(code=1011, reason="upstream failed")

    client: Final = _ClientWebSocket(())
    logging_obj: Final = _FakeLogging()
    async with _provider(script) as (api_base, _):
        await _run(api_base, client, logging_obj, _LoggingWorker())

    assert client.close_info == (1011, "upstream failed")
    assert logging_obj.model_call_details[REALTIME_SESSION_ENDED_ABNORMALLY_KEY] is True


@dataclass(frozen=True)
class _GatedFrame:
    frame: str
    denial: str | None


@pytest.mark.asyncio
async def test_the_gate_rewrites_relayed_frames_and_answers_denied_ones_with_an_error() -> None:
    denied: Final = '{"type":"session.update","session":{"delegation":{"responses":{"model":"other"}}}}'

    async def gate(frame: str) -> _GatedFrame:
        return _GatedFrame(
            frame=frame.replace("client-a", "rewritten-a"),
            denial="key not allowed to access model" if frame == denied else None,
        )

    async def script(connection: ServerConnection, seen: _Provider) -> None:
        await _receive(connection, seen)
        await _receive(connection, seen)
        await _receive(connection, seen)
        await connection.send('{"type":"session.closed","usage":{"seconds":4}}')
        await connection.close()

    client: Final = _ClientWebSocket(
        ('{"type":"input_audio.append","audio":"client-a"}', denied, '{"type":"session.close"}')
    )
    async with _provider(script) as (api_base, seen):
        await _run(api_base, client, _FakeLogging(), _LoggingWorker(), client_frame_gate=gate)

    assert seen.received[1:] == ('{"type":"input_audio.append","audio":"rewritten-a"}', '{"type":"session.close"}')
    assert json.loads(client.received[0]) == {
        "type": "error",
        "error": {"type": "invalid_request_error", "message": "key not allowed to access model"},
    }


@pytest.mark.parametrize(("metered", "dispatches"), [(True, 1), (False, 0)], ids=["proxy-meters", "caller-meters"])
@pytest.mark.asyncio
async def test_an_attached_session_joins_without_starting_or_closing_it_and_logs_only_when_it_meters(
    metered: bool, dispatches: int
) -> None:
    async def script(connection: ServerConnection, seen: _Provider) -> None:
        await connection.send(_STARTED)
        await connection.send('{"type":"session.closed","usage":{"seconds":7}}')
        await connection.close()

    reported: Final[list[float]] = []  # mutable-ok: collects what the join reports it billed
    logging_obj: Final = _FakeLogging()
    async with _provider(script) as (api_base, seen):
        await _run(
            api_base,
            _ClientWebSocket((_AfterReceiving(2), _Disconnect())),
            logging_obj,
            _LoggingWorker(),
            attach=LiveAttach(session_id="live_abc", metered=metered, on_metered=reported.append),
        )

    assert seen.path == "/v1/live/sessions/live_abc/attach"
    assert seen.received == (), "a join must neither start nor close the caller's session"
    assert len(logging_obj.dispatched) == dispatches
    assert (REALTIME_SESSION_SUCCESS_LOGGED_KEY in logging_obj.model_call_details) is metered
    assert reported == [7.0 if metered else 0.0]


@pytest.mark.asyncio
async def test_a_metering_join_dropped_before_any_total_bills_its_wall_clock_from_the_logged_start() -> None:
    async def script(connection: ServerConnection, seen: _Provider) -> None:
        await connection.send(_STARTED)
        await connection.close()

    reported: Final[list[float]] = []  # mutable-ok: collects what the join reports it billed
    logging_obj: Final = _FakeLogging(start_time=datetime.now() - timedelta(seconds=5))
    async with _provider(script) as (api_base, _):
        await _run(
            api_base,
            _ClientWebSocket(()),
            logging_obj,
            _LoggingWorker(),
            attach=LiveAttach(session_id="live_abc", metered=True, metered_seconds=3.0, on_metered=reported.append),
        )

    assert len(reported) == 1 and 5.0 <= reported[0] < 6.0, reported
    assert [event for event in logging_obj.dispatched[0].results if event["type"] == "session.usage.updated"] == [
        {"type": "session.usage.updated", "usage": {"seconds": reported[0]}}
    ]


@pytest.mark.asyncio
async def test_a_relay_that_fails_to_start_closes_the_client_with_a_redacted_reason() -> None:
    secret: Final = "-".join(("sk", "proj", "a" * 32))

    async def relay(**kwargs: object) -> None:
        raise ValueError(f"cannot start with {secret}")

    client: Final = _ClientWebSocket(())
    await OpenAILiveSessions(logging_worker=_LoggingWorker(), relay=relay).async_live_session(
        model="gpt-live-1",
        websocket=client,
        logging_obj=cast(Logging, _FakeLogging()),
        session_start=_START,
        api_base="https://api.openai.com/",
        api_key="live-test-key",
    )

    assert client.close_info is not None and client.close_info[0] == 1011
    assert secret not in "".join((*client.received, client.close_info[1] or ""))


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
        ("not json", None),
    ],
)
def test_parse_live_session_start(first_message: str, expected: LiveSessionStart | None) -> None:
    parsed: Final = parse_live_session_start(first_message)
    assert (parsed is None) == (expected is None)
    if parsed is not None and expected is not None:
        assert (parsed.model, dict(parsed.frame)) == (expected.model, dict(expected.frame))


@pytest.mark.parametrize(
    ("api_base", "expected_url"),
    [
        ("https://api.openai.com/", "wss://api.openai.com/v1/live/sessions"),
        ("http://localhost:8080/v1?api-version=1", "ws://localhost:8080/v1/live/sessions"),
    ],
)
def test_the_openai_upstream_is_the_live_websocket_with_a_bearer_key(api_base: str, expected_url: str) -> None:
    upstream: Final = OpenAILiveSessions().openai_upstream(api_base, "live-test-key")
    assert upstream.url == expected_url
    assert dict(upstream.headers) == {"Authorization": " ".join(("Bearer", "live-test-key"))}


@pytest.mark.parametrize(("close_code", "counted_successes"), [(1000, 1), (1011, 0)], ids=["clean", "dropped"])
@pytest.mark.asyncio
async def test_live_session_counts_a_router_success_only_when_it_ended_cleanly(
    close_code: int, counted_successes: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def script(connection: ServerConnection, seen: _Provider) -> None:
        await _receive(connection, seen)
        if close_code == 1000:
            await connection.send('{"type":"session.closed","usage":{"seconds":1}}')
        await connection.close(code=close_code)

    async with _provider(script) as (api_base, _):
        router: Final = Router(
            model_list=[
                {
                    "model_name": "live-voice",
                    "litellm_params": {"model": "openai/gpt-live-1", "api_base": api_base},
                    "model_info": {"id": "live-a"},
                }
            ],
            num_retries=0,
        )
        worker: Final = _LoggingWorker()

        async def _arealtime(litellm_logging_obj: Logging, **kwargs: object) -> None:
            await OpenAILiveSessions(logging_worker=worker).async_live_session(
                model="gpt-live-1",
                websocket=_ClientWebSocket(()),
                logging_obj=litellm_logging_obj,
                session_start=_START,
                api_base=api_base,
                api_key="live-test-key",
            )

        monkeypatch.setattr(litellm, "_arealtime", _arealtime)
        await asyncio.wait_for(
            router._arealtime(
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
            timeout=10,
        )
        for coroutine in worker.coroutines:
            coroutine.close()

    assert get_deployment_successes_for_current_minute(router, "live-a") == counted_successes
