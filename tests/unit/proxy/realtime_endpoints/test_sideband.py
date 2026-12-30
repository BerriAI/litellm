import asyncio
import contextlib
import functools
import json
import logging
import selectors
from collections.abc import AsyncIterator, Awaitable, Callable, Coroutine, Mapping, Sequence
from typing import Final, ParamSpec

import pytest
from starlette.websockets import WebSocketDisconnect

from litellm._logging import verbose_proxy_logger
from litellm._service_logger import ServiceLogging
from litellm.caching.redis_cache import RedisHealth, _run_under_circuit_breaker
from litellm.exceptions import BadRequestError
from litellm.litellm_core_utils.realtime_errors import close_after_upstream_handshake_refusal
from litellm.proxy.realtime_endpoints.sideband import (
    ExpectedCallModel,
    RedisScript,
    RedisSidebandClaimStore,
    SidebandCallGone,
    SidebandClaim,
    SidebandClaimHolder,
    SidebandClaims,
    SidebandClaimsUnreachable,
    SidebandClientWebSocket,
    SidebandJoin,
    SidebandJoined,
    SidebandNotJoined,
    SidebandRefusedByProxy,
    SidebandRunsOtherKind,
    SidebandRunsOtherModel,
    SidebandSession,
    end_call,
    join_sideband,
    realtime_call_id,
)
from litellm.redis.store_settings import RedisBreakerSettings
from litellm.rust_bridge._rust import RedisBreaker

_P = ParamSpec("_P")


class _VirtualClock:
    def __init__(self) -> None:
        self.now = 0.0

    def advance(self, seconds: float) -> None:
        self.now += seconds


class _VirtualTimeSelector(selectors.DefaultSelector):
    def __init__(self, clock: _VirtualClock) -> None:
        super().__init__()
        self._clock: Final = clock

    def select(self, timeout: float | None = None) -> list[tuple[selectors.SelectorKey, int]]:
        if timeout is None:
            return super().select(None)
        ready: Final = super().select(0)
        if not ready:
            self._clock.advance(timeout)
        return ready


class _VirtualTimeLoop(asyncio.SelectorEventLoop):
    def __init__(self) -> None:
        self._virtual_clock: Final = _VirtualClock()
        super().__init__(_VirtualTimeSelector(self._virtual_clock))

    def time(self) -> float:
        return self._virtual_clock.now


def _in_virtual_time(test: Callable[_P, Coroutine[object, object, None]]) -> Callable[_P, None]:
    @functools.wraps(test)
    def _run(*args: _P.args, **kwargs: _P.kwargs) -> None:
        loop: Final = _VirtualTimeLoop()
        try:
            loop.run_until_complete(test(*args, **kwargs))
        finally:
            loop.close()

    return _run


@pytest.mark.parametrize(
    ("location", "expected"),
    [
        ("/v1/realtime/calls/rtc_abc123", "rtc_abc123"),
        ("https://api.openai.com/v1/realtime/calls/rtc_abc123/", "rtc_abc123"),
        ("/v1/realtime/calls/other_abc123", None),
        ("", None),
        (None, None),
    ],
)
def test_realtime_call_id_reads_only_a_call_id_from_the_location_header(
    location: str | None, expected: str | None
) -> None:
    assert realtime_call_id(location) == expected


@pytest.mark.asyncio
async def test_sideband_client_never_speaks_and_disconnects_once_the_session_closes_it() -> None:
    client: Final = SidebandClientWebSocket("/v1/realtime")
    pending_receive: Final = asyncio.create_task(client.receive_text())
    await client.send_text('{"type":"response.done"}')
    await asyncio.sleep(0)
    assert not pending_receive.done(), "the proxy's sideband must stay silent while the call runs"

    await client.close()

    with pytest.raises(WebSocketDisconnect):
        await pending_receive


_NEVER: Final = 3600.0


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("first_frame", "reads_its_client", "joined"),
    [
        (None, True, SidebandJoined()),
        ('{"type":"session.created"}', False, SidebandJoined()),
        ('{"type":"error","error":{"message":"rate limited"}}', False, SidebandNotJoined()),
        (None, False, SidebandNotJoined()),
        (
            '{"type":"error","error":{"message":"Upstream realtime handshake rejected with HTTP 404"}}',
            False,
            SidebandCallGone(),
        ),
        (
            '{"type":"error","error":{"message":"Upstream realtime handshake rejected with HTTP 429"}}',
            False,
            SidebandNotJoined(),
        ),
        (
            '{"type":"error","error":{"message":"Rate limit exceeded","code":"session_not_admitted"}}',
            False,
            SidebandRefusedByProxy(reason="Rate limit exceeded"),
        ),
    ],
    ids=[
        "relay-started",
        "first-session-event",
        "route-refused-the-session",
        "ended-before-the-relay",
        "provider-no-longer-has-the-call",
        "provider-rate-limited-the-join",
        "proxy-turned-the-session-away",
    ],
)
async def test_a_sideband_has_joined_once_the_relay_to_the_provider_runs(
    first_frame: str | None, reads_its_client: bool, joined: SidebandJoin
) -> None:
    async def _session(client: SidebandClientWebSocket, _metered_seconds: float) -> None:
        if first_frame is not None:
            await client.send_text(first_frame)
        if reads_its_client:
            with pytest.raises(WebSocketDisconnect):
                await client.receive_text()

    assert await join_sideband("/v1/realtime", "rtc_test", _session, rejoin_delays=(_NEVER,)) == joined


@pytest.mark.asyncio
async def test_a_sideband_that_never_reaches_the_provider_is_given_up_on_and_stopped() -> None:
    outcome: Final[asyncio.Future[str]] = asyncio.get_running_loop().create_future()

    async def _session(_client: SidebandClientWebSocket, _metered_seconds: float) -> None:
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            outcome.set_result("stopped")
            raise

    assert await join_sideband("/v1/realtime", "rtc_test", _session, timeout=0, wind_down=0) == SidebandNotJoined()
    assert await asyncio.wait_for(outcome, 1) == "stopped"


@_in_virtual_time
async def test_a_refused_sideband_finishes_releasing_its_holds_before_it_is_stopped() -> None:
    outcome: Final[asyncio.Future[str]] = asyncio.get_running_loop().create_future()

    async def _session(client: SidebandClientWebSocket, _metered_seconds: float) -> None:
        try:
            await client.send_text(json.dumps({"type": "error", "error": {"message": "rate limited"}}))
            await asyncio.sleep(0.05)
            outcome.set_result("released")
        except asyncio.CancelledError:
            outcome.set_result("stopped")
            raise

    assert await join_sideband("/v1/realtime", "rtc_test", _session) == SidebandNotJoined()
    assert await asyncio.wait_for(outcome, 1) == "released"


@pytest.mark.asyncio
async def test_a_sideband_leaves_a_call_that_does_not_name_its_model_in_time() -> None:
    asked: Final[list[str]] = []
    left: Final = asyncio.Event()

    async def _session(client: SidebandClientWebSocket, _metered_seconds: float) -> None:
        asked.append(await client.receive_text())
        with contextlib.suppress(WebSocketDisconnect):
            _ = await client.receive_text()
        left.set()

    joined: Final = await join_sideband(
        "/v1/realtime", "rtc_test", _session, timeout=0.05, expected_model=ExpectedCallModel(name="gpt-realtime", is_translation=False)
    )

    assert joined == SidebandRunsOtherModel(model=None)
    assert [json.loads(question) for question in asked] == [
        {"type": "session.update", "event_id": "litellm_sideband_model_question", "session": {"type": "realtime"}}
    ]
    await asyncio.wait_for(left.wait(), 1)


_UPDATED_TO_GPT_REALTIME: Final = {"type": "session.updated", "session": {"model": "gpt-realtime"}}
_ERROR_OF_THE_CALLS_OWN_EVENT: Final = {
    "type": "error",
    "error": {"type": "invalid_request_error", "code": "response_cancel_not_active", "event_id": None},
}
_ERROR_OF_AN_EVENT_THE_APP_NAMED: Final = {
    "type": "error",
    "error": {"type": "invalid_request_error", "code": "response_cancel_not_active", "event_id": "app_cancel_1"},
}
_INVALID_PARAMETER_OF_THE_CALLS_OWN_EVENT: Final = {
    "type": "error",
    "error": {"type": "invalid_request_error", "code": "invalid_parameter", "param": "session.voice", "event_id": None},
}
_INVALID_PARAMETER_OF_AN_EVENT_THE_APP_NAMED: Final = {
    "type": "error",
    "error": {
        "type": "invalid_request_error",
        "code": "invalid_parameter",
        "param": "session.voice",
        "event_id": "app_update_1",
    },
}


def _call_answering(
    clients: list[SidebandClientWebSocket], *answers: Mapping[str, object], refuses_the_question: bool = False
) -> SidebandSession:
    async def _session(client: SidebandClientWebSocket, _metered_seconds: float) -> None:
        clients.append(client)
        question: Final = json.loads(await client.receive_text())
        for answer in answers:
            await client.send_text(json.dumps(answer))
        if refuses_the_question:
            await client.send_text(json.dumps({"type": "error", "error": {"event_id": question["event_id"]}}))
        await client.send_text(json.dumps({"type": "session.closed"}))

    return _session


@contextlib.asynccontextmanager
async def _sideband_tasks_finished() -> AsyncIterator[None]:
    tasks_before: Final = asyncio.all_tasks()
    yield
    _ = await asyncio.wait_for(asyncio.gather(*(asyncio.all_tasks() - tasks_before), return_exceptions=True), 1)


_GPT_REALTIME: Final = ExpectedCallModel(name="gpt-realtime", is_translation=False)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "app_error",
    [_ERROR_OF_THE_CALLS_OWN_EVENT, _ERROR_OF_AN_EVENT_THE_APP_NAMED],
    ids=["event-without-id", "event-the-app-named"],
)
async def test_errors_of_the_calls_own_events_while_its_model_is_asked_do_not_refuse_the_call(
    app_error: Mapping[str, object],
) -> None:
    clients: Final[list[SidebandClientWebSocket]] = []
    session: Final = _call_answering(clients, app_error, app_error, _UPDATED_TO_GPT_REALTIME)

    async with _sideband_tasks_finished():
        joined: Final = await join_sideband(
            "/v1/realtime", "rtc_test", session, timeout=1, expected_model=_GPT_REALTIME
        )

    assert joined == SidebandJoined()
    assert [client.unmetered_reason for client in clients] == [None]


_TRANSCRIPTION_CALLS_REFUSAL: Final = {
    "type": "error",
    "error": {
        "type": "invalid_request_error",
        "code": "invalid_parameter",
        "message": "Passing a realtime session update to a transcription session is not allowed.",
        "param": "",
        "event_id": None,
    },
}


def _open_call_answering(clients: list[SidebandClientWebSocket], *answers: Mapping[str, object]) -> SidebandSession:
    async def _session(client: SidebandClientWebSocket, _metered_seconds: float) -> None:
        clients.append(client)
        _ = await client.receive_text()
        for answer in answers:
            await client.send_text(json.dumps(answer))
        with contextlib.suppress(WebSocketDisconnect):
            _ = await client.receive_text()

    return _session


def _call_naming_its_model_after(
    clients: list[SidebandClientWebSocket], app_error: Mapping[str, object], delay: float
) -> SidebandSession:
    async def _session(client: SidebandClientWebSocket, _metered_seconds: float) -> None:
        clients.append(client)
        _ = await client.receive_text()
        await client.send_text(json.dumps(app_error))
        await asyncio.sleep(delay)
        await client.send_text(json.dumps(_UPDATED_TO_GPT_REALTIME))
        await client.send_text(json.dumps({"type": "session.closed"}))

    return _session


@pytest.mark.parametrize(
    ("app_error", "refusal_grace"),
    [
        (_INVALID_PARAMETER_OF_THE_CALLS_OWN_EVENT, 1.0),
        (_ERROR_OF_THE_CALLS_OWN_EVENT, 0.01),
        (_INVALID_PARAMETER_OF_AN_EVENT_THE_APP_NAMED, 0.01),
    ],
    ids=[
        "model-within-the-grace-after-an-invalid-parameter-naming-no-event",
        "model-after-the-grace-after-another-error-naming-no-event",
        "model-after-the-grace-after-an-invalid-parameter-of-an-event-the-app-named",
    ],
)
@_in_virtual_time
async def test_a_call_that_names_its_model_after_an_error_of_its_own_events_is_metered(
    app_error: Mapping[str, object], refusal_grace: float
) -> None:
    clients: Final[list[SidebandClientWebSocket]] = []
    session: Final = _call_naming_its_model_after(clients, app_error, delay=0.1)

    async with _sideband_tasks_finished():
        joined: Final = await join_sideband(
            "/v1/realtime", "rtc_test", session, timeout=1, expected_model=_GPT_REALTIME, refusal_grace=refusal_grace
        )

    assert joined == SidebandJoined()
    assert [client.unmetered_reason for client in clients] == [None]


def _call_erring_before_its_model_is_asked(clients: list[SidebandClientWebSocket]) -> SidebandSession:
    async def _session(client: SidebandClientWebSocket, _metered_seconds: float) -> None:
        clients.append(client)
        await client.send_text(json.dumps({"type": "session.created"}))
        await client.send_text(json.dumps(_INVALID_PARAMETER_OF_THE_CALLS_OWN_EVENT))
        _ = await client.receive_text()
        await asyncio.sleep(0.1)
        await client.send_text(json.dumps(_UPDATED_TO_GPT_REALTIME))
        await client.send_text(json.dumps({"type": "session.closed"}))

    return _session


def _call_whose_app_errs_before_the_relay_reads(clients: list[SidebandClientWebSocket]) -> SidebandSession:
    async def _session(client: SidebandClientWebSocket, _metered_seconds: float) -> None:
        clients.append(client)
        await client.send_text(json.dumps(_ERROR_OF_THE_CALLS_OWN_EVENT))
        _ = await client.receive_text()
        await client.send_text(json.dumps(_UPDATED_TO_GPT_REALTIME))
        await client.send_text(json.dumps({"type": "session.closed"}))

    return _session


@pytest.mark.asyncio
async def test_a_call_whose_app_errs_before_the_relay_reads_its_question_is_joined_and_metered() -> None:
    clients: Final[list[SidebandClientWebSocket]] = []
    session: Final = _call_whose_app_errs_before_the_relay_reads(clients)

    async with _sideband_tasks_finished():
        joined: Final = await join_sideband(
            "/v1/realtime", "rtc_test", session, timeout=1, expected_model=_GPT_REALTIME
        )

    assert joined == SidebandJoined()
    assert [client.unmetered_reason for client in clients] == [None]


@_in_virtual_time
async def test_an_error_naming_no_event_before_the_model_is_asked_does_not_refuse_the_call() -> None:
    clients: Final[list[SidebandClientWebSocket]] = []
    session: Final = _call_erring_before_its_model_is_asked(clients)

    async with _sideband_tasks_finished():
        joined: Final = await join_sideband(
            "/v1/realtime", "rtc_test", session, timeout=1, expected_model=_GPT_REALTIME, refusal_grace=0.01
        )

    assert joined == SidebandJoined()
    assert [client.unmetered_reason for client in clients] == [None]


@_in_virtual_time
async def test_a_call_that_answers_the_model_question_with_an_error_naming_no_event_and_no_model_runs_another_session_type() -> (
    None
):
    clients: Final[list[SidebandClientWebSocket]] = []
    session: Final = _open_call_answering(clients, _TRANSCRIPTION_CALLS_REFUSAL)

    async with _sideband_tasks_finished():
        joined: Final = await join_sideband(
            "/v1/realtime",
            "rtc_test",
            session,
            timeout=1,
            wind_down=1,
            expected_model=_GPT_REALTIME,
            refusal_grace=0.05,
        )

    assert joined == SidebandRunsOtherKind()
    assert [type(client.unmetered_reason) for client in clients] == [BadRequestError]


@pytest.mark.asyncio
async def test_a_call_that_refuses_the_model_question_runs_another_session_type_and_is_left_unmetered() -> None:
    clients: Final[list[SidebandClientWebSocket]] = []
    session: Final = _call_answering(clients, _ERROR_OF_THE_CALLS_OWN_EVENT, refuses_the_question=True)

    async with _sideband_tasks_finished():
        joined: Final = await join_sideband(
            "/v1/realtime", "rtc_test", session, timeout=1, expected_model=_GPT_REALTIME
        )

    assert joined == SidebandRunsOtherKind()
    assert [type(client.unmetered_reason) for client in clients] == [BadRequestError]


@pytest.mark.asyncio
async def test_a_call_that_ends_before_it_names_its_model_ends_its_session_unmetered() -> None:
    reasons_at_session_end: Final[list[Exception | None]] = []

    async def _session(client: SidebandClientWebSocket, _metered_seconds: float) -> None:
        _ = await client.receive_text()
        await client.send_text(json.dumps({"type": "response.done", "response": {"usage": {"total_tokens": 7}}}))
        reasons_at_session_end.append(client.unmetered_reason)

    async with _sideband_tasks_finished():
        joined: Final = await join_sideband(
            "/v1/realtime", "rtc_test", _session, timeout=1, expected_model=_GPT_REALTIME
        )

    assert joined == SidebandRunsOtherModel(model=None)
    assert [type(reason) for reason in reasons_at_session_end] == [BadRequestError]


@pytest.mark.asyncio
async def test_a_call_that_named_its_model_by_another_name_stays_metered_when_that_name_stops_counting() -> None:
    names_counted: Final = {"gpt-realtime"}
    reasons_at_session_end: Final[list[Exception | None]] = []
    expected: Final = ExpectedCallModel(
        name="gpt-realtime-2025-08-28", is_translation=False, also_named=lambda model: model in names_counted
    )

    async def _session(client: SidebandClientWebSocket, _metered_seconds: float) -> None:
        _ = await client.receive_text()
        await client.send_text(json.dumps({"type": "session.updated", "session": {"model": "gpt-realtime"}}))
        await asyncio.sleep(0.05)
        names_counted.clear()
        await client.send_text(json.dumps({"type": "session.closed"}))
        reasons_at_session_end.append(client.unmetered_reason)

    async with _sideband_tasks_finished():
        joined: Final = await join_sideband("/v1/realtime", "rtc_test", _session, timeout=1, expected_model=expected)

    assert joined == SidebandJoined()
    assert reasons_at_session_end == [None]


@_in_virtual_time
async def test_a_model_answer_after_the_sideband_gave_up_waiting_leaves_the_call_unmetered() -> None:
    reasons_at_session_end: Final[list[Exception | None]] = []

    async def _session(client: SidebandClientWebSocket, _metered_seconds: float) -> None:
        _ = await client.receive_text()
        await client.send_text(json.dumps({"type": "response.done", "response": {"usage": {"total_tokens": 7}}}))
        await asyncio.sleep(2)
        await client.send_text(json.dumps({"type": "session.updated", "session": {"model": "gpt-realtime"}}))
        reasons_at_session_end.append(client.unmetered_reason)

    async with _sideband_tasks_finished():
        joined: Final = await join_sideband(
            "/v1/realtime", "rtc_test", _session, timeout=1, wind_down=5, expected_model=_GPT_REALTIME
        )

    assert joined == SidebandRunsOtherModel(model=None)
    assert [type(reason) for reason in reasons_at_session_end] == [BadRequestError]


@pytest.mark.parametrize(
    ("expected_model", "joined"),
    [
        (ExpectedCallModel(name="gpt-realtime-2025-08-28", is_translation=False), SidebandRunsOtherModel("gpt-realtime")),
        (
            ExpectedCallModel(
                name="gpt-realtime-2025-08-28", is_translation=False, also_named=lambda model: model == "gpt-realtime"
            ),
            SidebandJoined(),
        ),
        (
            ExpectedCallModel(
                name="gpt-realtime-2025-08-28", is_translation=False, also_named=lambda model: model == "gpt-realtime-2"
            ),
            SidebandRunsOtherModel("gpt-realtime"),
        ),
    ],
    ids=["another-model", "the-same-model-by-another-name", "another-name-of-another-model"],
)
@pytest.mark.asyncio
async def test_a_call_is_metered_only_when_it_runs_the_expected_model_by_its_name_or_another_it_accepts(
    expected_model: ExpectedCallModel, joined: SidebandJoin
) -> None:
    clients: Final[list[SidebandClientWebSocket]] = []
    session: Final = _call_answering(clients, _UPDATED_TO_GPT_REALTIME)

    async with _sideband_tasks_finished():
        outcome: Final = await join_sideband(
            "/v1/realtime", "rtc_test", session, timeout=1, expected_model=expected_model
        )

    assert outcome == joined
    assert [client.unmetered_reason is None for client in clients] == [joined == SidebandJoined()]


_DROPPED: Final = ('{"type":"session.created"}',)
_REFUSED: Final = ('{"type":"error","error":{"message":"Upstream realtime handshake rejected with HTTP 404"}}',)
_RATE_LIMITED: Final = ('{"type":"error","error":{"message":"Upstream realtime handshake rejected with HTTP 429"}}',)
_UNAUTHORIZED: Final = ('{"type":"error","error":{"message":"Upstream realtime handshake rejected with HTTP 401"}}',)
_UNREACHABLE: Final = ('{"type":"error","error":{"message":"Cannot connect to host"}}',)
_NOT_ADMITTED: Final = ('{"type":"error","error":{"message":"Rate limit exceeded","code":"session_not_admitted"}}',)
_CLOSED_BY_PROVIDER: Final = ('{"type":"session.started"}', '{"type":"session.closed"}')


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("sessions", "sessions_opened"),
    [
        ((_DROPPED, _DROPPED, _CLOSED_BY_PROVIDER, _DROPPED), 3),
        ((_DROPPED, _REFUSED, _DROPPED), 2),
        ((_CLOSED_BY_PROVIDER, _DROPPED), 1),
        ((_DROPPED, _RATE_LIMITED, _UNREACHABLE, _DROPPED, _CLOSED_BY_PROVIDER), 5),
        ((_DROPPED, _UNREACHABLE, _UNREACHABLE, _UNREACHABLE, _UNREACHABLE, _UNREACHABLE, _DROPPED), 6),
        ((_DROPPED, _NOT_ADMITTED, _NOT_ADMITTED, _NOT_ADMITTED, _DROPPED), 4),
        ((_DROPPED, _NOT_ADMITTED, _UNREACHABLE, _NOT_ADMITTED, _DROPPED, _CLOSED_BY_PROVIDER), 6),
    ],
    ids=[
        "rejoined-after-each-drop-until-the-session-closes",
        "call-gone-at-the-provider-is-not-tried-again",
        "session-closed",
        "a-rejoin-that-fails-is-tried-again",
        "given-up-on-after-the-last-delay",
        "given-up-on-after-the-proxy-refused-three-rejoins",
        "a-rejoin-the-proxy-refused-twice-still-joins",
    ],
)
async def test_a_joined_sideband_is_reopened_when_it_drops_while_the_call_still_runs(
    sessions: tuple[tuple[str, ...], ...], sessions_opened: int
) -> None:
    remaining: Final = iter(sessions)
    opened: Final[list[str]] = []

    async def _session(client: SidebandClientWebSocket, _metered_seconds: float) -> None:
        frames: Final = next(remaining)
        opened.append(client.url.path)
        for frame in frames:
            await client.send_text(frame)

    tasks_before_join: Final = asyncio.all_tasks()
    assert await join_sideband("/v1/realtime", "rtc_test", _session, rejoin_delays=(0, 0, 0, 0, 0)) == SidebandJoined()
    await asyncio.gather(*(asyncio.all_tasks() - tasks_before_join))

    assert opened == ["/v1/realtime"] * sessions_opened


@pytest.mark.asyncio
async def test_a_sideband_its_holder_stops_leaves_the_call_and_does_not_rejoin_it() -> None:
    opened: Final[list[str]] = []
    left: Final = asyncio.Event()

    async def _session(client: SidebandClientWebSocket, _metered_seconds: float) -> None:
        opened.append(client.url.path)
        await client.send_text('{"type":"session.created"}')
        with contextlib.suppress(WebSocketDisconnect):
            _ = await client.receive_text()
        left.set()

    async def _stopped_at_once(supervisor: Coroutine[object, object, None], stop: Callable[[], None]) -> None:
        stop()
        await supervisor

    joined: Final = await join_sideband(
        "/v1/realtime", "rtc_test", _session, rejoin_delays=(0, 0), hold=_stopped_at_once
    )
    await asyncio.wait_for(left.wait(), 1)
    for _ in range(20):
        await asyncio.sleep(0)

    assert joined == SidebandJoined()
    assert opened == ["/v1/realtime"]


@pytest.mark.asyncio
async def test_a_sideband_its_holder_stops_while_it_waits_to_rejoin_does_not_rejoin_the_call() -> None:
    opened: Final[list[str]] = []
    dropped: Final = asyncio.Event()
    stops: Final[asyncio.Future[Callable[[], None]]] = asyncio.get_running_loop().create_future()
    supervised: Final = asyncio.Event()

    async def _session(client: SidebandClientWebSocket, _metered_seconds: float) -> None:
        opened.append(client.url.path)
        await client.send_text('{"type":"session.created"}')
        dropped.set()

    async def _held(supervisor: Coroutine[object, object, None], stop: Callable[[], None]) -> None:
        stops.set_result(stop)
        await supervisor
        supervised.set()

    joined: Final = await join_sideband("/v1/realtime", "rtc_test", _session, rejoin_delays=(60,), hold=_held)
    await asyncio.wait_for(dropped.wait(), 1)
    for _ in range(20):
        await asyncio.sleep(0)
    (await stops)()
    await asyncio.wait_for(supervised.wait(), 1)

    assert joined == SidebandJoined()
    assert opened == ["/v1/realtime"]


class _ClaimScripts:
    """Runs each claim script the way the workers' shared Redis does, keeping each claim's holder and whether
    it joined its call."""

    def __init__(self, encoded: bool) -> None:
        self._encoded: Final = encoded
        self._held: Final[dict[str, tuple[str, bool]]] = {}  # mutable-ok: the claims the fake Redis holds

    def async_register_script(self, script: str) -> RedisScript:
        async def _run(keys: Sequence[str], args: Sequence[str | int]) -> object:
            match args:
                case (claimant, _ttl_seconds, joined):
                    return self._answer(*self._hold(keys[0], str(claimant), joined == 1))
                case (claimant,):
                    return int(self._held.pop(keys[0], (None, False))[0] == claimant)
                case _:
                    raise AssertionError(f"no claim script takes {args!r}")

        return _run

    def _hold(self, key: str, claimant: str, joined: bool) -> tuple[str, bool]:
        holder: Final = self._held.get(key)
        if holder is not None and holder[0] != claimant:
            return holder
        self._held[key] = (claimant, joined or (holder is not None and holder[1]))
        return self._held[key]

    def _answer(self, claimant: str, joined: bool) -> list[object]:
        answer: Final = (claimant, "1" if joined else "0")
        return [part.encode() for part in answer] if self._encoded else list(answer)


class _SlowRedisClaimStore:
    """Answers each claim step through Redis's circuit breaker once `answer` is set."""

    def __init__(self, health: RedisHealth) -> None:
        self._health: Final = health
        self.answer: Final = asyncio.Event()
        self.answered: Final = asyncio.Event()

    async def hold(self, key: str, claimant: str, ttl_seconds: int, joined: bool) -> SidebandClaimHolder:
        _ = await _run_under_circuit_breaker(self._health, "hold", self._answered)
        return SidebandClaimHolder(claimant=claimant, joined=joined)

    async def release(self, key: str, claimant: str) -> object:
        return await _run_under_circuit_breaker(self._health, "release", self._answered)

    async def _answered(self) -> int:
        _ = await self.answer.wait()
        self.answered.set()
        return 1


async def _open_then_recovering(health: RedisHealth, recovery_timeout: float) -> None:
    from redis.exceptions import ConnectionError as RedisConnectionError

    async def refused() -> None:
        raise RedisConnectionError("refused")

    with pytest.raises(RedisConnectionError):
        await _run_under_circuit_breaker(health, "op", refused)
    assert health.breaker.state == "open"
    await asyncio.sleep(recovery_timeout * 5)


@pytest.mark.asyncio
@pytest.mark.parametrize("step", ["taking a claim", "releasing a claim"])
async def test_a_redis_that_answers_a_claim_step_after_the_claim_wait_closes_its_recovering_breaker(step: str) -> None:
    recovery_timeout: Final = 0.01
    health: Final = RedisHealth(
        RedisBreaker(
            RedisBreakerSettings(failure_threshold=1, recovery_timeout=recovery_timeout, timeout_min_duration=5.0)
        ),
        ServiceLogging(),
    )
    await _open_then_recovering(health, recovery_timeout)
    store: Final = _SlowRedisClaimStore(health)
    claims: Final = SidebandClaims(lambda: store, claim_wait=0.01)

    if step == "taking a claim":
        assert isinstance(await claims.claim("rtc_abc", fall_back_here=False), SidebandClaimsUnreachable)
    else:
        await claims.release(SidebandClaim(key="realtime_call_sideband:rtc_abc", claimant="first"))
    store.answer.set()
    await asyncio.wait_for(store.answered.wait(), 5)
    await asyncio.sleep(0)

    assert health.breaker.state == "closed"

@pytest.mark.asyncio
@pytest.mark.parametrize("encoded", [True, False], ids=["redis-answers-bytes", "redis-decodes-its-answers"])
async def test_a_free_claim_in_the_shared_redis_is_taken_whichever_way_redis_encodes_its_answer(encoded: bool) -> None:
    claims: Final = SidebandClaims(lambda: RedisSidebandClaimStore(_ClaimScripts(encoded)))

    assert isinstance(await claims.claim("rtc_abc", fall_back_here=False), SidebandClaim)


@pytest.mark.asyncio
@pytest.mark.parametrize("encoded", [True, False], ids=["redis-answers-bytes", "redis-decodes-its-answers"])
@pytest.mark.parametrize("joined", [True, False], ids=["joined", "still-joining"])
async def test_another_claimant_learns_from_the_shared_redis_whether_the_claims_holder_joined_its_call(
    encoded: bool, joined: bool
) -> None:
    store: Final = RedisSidebandClaimStore(_ClaimScripts(encoded))
    _ = await store.hold("rtc_abc", "first", 15, joined=joined)

    assert await store.hold("rtc_abc", "second", 15, joined=False) == SidebandClaimHolder(
        claimant="first", joined=joined
    )


@pytest.mark.asyncio
async def test_a_rejoined_session_is_told_the_seconds_the_sessions_before_it_billed() -> None:
    remaining: Final = iter(((_DROPPED, 6.5), (_DROPPED, 0.0), (_DROPPED, 9.25), (_CLOSED_BY_PROVIDER, 4.0)))
    told: Final[list[float]] = []

    async def _session(client: SidebandClientWebSocket, metered_seconds: float) -> None:
        frames, billed_seconds = next(remaining)
        told.append(metered_seconds)
        for frame in frames:
            await client.send_text(frame)
        client.bill_seconds(billed_seconds)

    tasks_before_join: Final = asyncio.all_tasks()
    assert await join_sideband("/v1/live/sessions", "sess_test", _session, rejoin_delays=(0, 0, 0)) == SidebandJoined()
    await asyncio.gather(*(asyncio.all_tasks() - tasks_before_join))

    assert told == [0.0, 6.5, 6.5, 15.75]


@_in_virtual_time
async def test_a_sideband_given_up_on_while_it_connects_is_stopped_before_it_can_join_and_bill() -> None:
    outcome: Final[asyncio.Future[str]] = asyncio.get_running_loop().create_future()

    async def _session(client: SidebandClientWebSocket, _metered_seconds: float) -> None:
        try:
            await asyncio.sleep(0.05)
            await client.send_text('{"type":"session.started"}')
            outcome.set_result("joined late")
        except asyncio.CancelledError:
            outcome.set_result("stopped")
            raise

    assert await join_sideband("/v1/live/sessions", "sess_test", _session, timeout=0) == SidebandNotJoined()
    assert await asyncio.wait_for(outcome, 1) == "stopped"


async def _refused_by_the_provider(client: SidebandClientWebSocket) -> None:
    await close_after_upstream_handshake_refusal(client, 404)


async def _connect_failed(client: SidebandClientWebSocket) -> None:
    await client.close(code=1011, reason="Internal server error: [Errno 111] Connect call failed ('10.0.0.9', 443)")


async def _not_admitted_by_the_proxy(client: SidebandClientWebSocket) -> None:
    await client.send_text(_NOT_ADMITTED[0])
    await client.close(code=1011, reason="Pre-call error")


async def _never_answers(_client: SidebandClientWebSocket) -> None:
    await asyncio.Event().wait()


async def _ends_without_a_word(_client: SidebandClientWebSocket) -> None:
    return None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("session", "timeout", "reason", "outcome"),
    [
        (
            _refused_by_the_provider,
            1.0,
            "Upstream realtime handshake rejected with HTTP 404",
            SidebandCallGone(),
        ),
        (
            _connect_failed,
            1.0,
            "Internal server error: [Errno 111] Connect call failed ('10.0.0.9', 443)",
            SidebandNotJoined(),
        ),
        (
            _not_admitted_by_the_proxy,
            1.0,
            "Rate limit exceeded",
            SidebandRefusedByProxy(reason="Rate limit exceeded"),
        ),
        (_never_answers, 0.0, "the session did not start within 0s", SidebandNotJoined()),
        (_ends_without_a_word, 1.0, "the session ended before it started", SidebandNotJoined()),
    ],
    ids=["provider-refused-the-handshake", "connect-failed", "proxy-did-not-admit", "no-answer", "ended-silently"],
)
async def test_a_sideband_that_does_not_join_logs_the_call_and_why(
    session: Callable[[SidebandClientWebSocket], Awaitable[None]],
    timeout: float,
    reason: str,
    outcome: SidebandCallGone | SidebandRefusedByProxy | SidebandNotJoined,
    caplog: pytest.LogCaptureFixture,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(verbose_proxy_logger, "propagate", True)

    with caplog.at_level(logging.WARNING, logger=verbose_proxy_logger.name):
        joined: Final = await join_sideband(
            "/v1/realtime", "rtc_abc123", lambda client, _metered_seconds: session(client), timeout=timeout, wind_down=0
        )

    assert joined == outcome
    assert [record.getMessage() for record in caplog.records if record.levelno >= logging.WARNING] == [
        f"The proxy's sideband could not join rtc_abc123 on /v1/realtime to meter it: {reason}"
    ]


@pytest.mark.asyncio
async def test_a_sideband_that_joins_logs_no_warning(
    caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(verbose_proxy_logger, "propagate", True)

    async def _session(client: SidebandClientWebSocket, _metered_seconds: float) -> None:
        await client.send_text('{"type":"session.created"}')
        await client.send_text('{"type":"session.closed"}')

    with caplog.at_level(logging.WARNING, logger=verbose_proxy_logger.name):
        assert await join_sideband("/v1/realtime", "rtc_abc123", _session, rejoin_delays=()) == SidebandJoined()

    assert [record for record in caplog.records if record.levelno >= logging.WARNING] == []


async def _background_work_done() -> None:
    _, pending = await asyncio.wait(asyncio.all_tasks() - {asyncio.current_task()}, timeout=1)
    assert not pending, "the sideband kept rejoining the call"


@pytest.mark.asyncio
async def test_ending_a_call_answers_once_the_provider_says_it_is_over_while_its_billing_finishes_behind_it() -> None:
    provider_closed_the_socket: Final = asyncio.Event()
    billed: Final[list[float]] = []

    async def _closing_session(client: SidebandClientWebSocket, _metered_seconds: float) -> None:
        await client.send_text('{"type":"session.closed","usage":{"seconds":15}}')
        await provider_closed_the_socket.wait()
        billed.append(15.0)

    assert await asyncio.wait_for(end_call("/v1/live/sessions", _closing_session), 1) is True
    assert billed == [], "the caller must not wait for the provider to close its socket"
    provider_closed_the_socket.set()
    await _background_work_done()
    assert billed == [15.0], "the session must still finish and bill once the caller has its answer"


async def _says_it_is_over_too_late(client: SidebandClientWebSocket) -> None:
    await asyncio.sleep(0.05)
    await client.send_text('{"type":"session.closed","usage":{"seconds":15}}')


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("session", "timeout"),
    [
        (_refused_by_the_provider, 1.0),
        (_not_admitted_by_the_proxy, 1.0),
        (_ends_without_a_word, 1.0),
        (_says_it_is_over_too_late, 0.0),
    ],
    ids=["provider-refused-the-handshake", "proxy-did-not-admit", "ended-silently", "answered-too-late"],
)
async def test_ending_a_call_reports_it_may_still_run_when_the_provider_did_not_say_it_is_over_in_time(
    session: Callable[[SidebandClientWebSocket], Awaitable[None]], timeout: float
) -> None:
    assert await end_call("/v1/live/sessions", lambda client, _metered_seconds: session(client), timeout=timeout) is False
    await _background_work_done()


_STOPPED_REJOINING: Final = (
    "The proxy's sideband stopped rejoining rtc_abc123 on /v1/realtime, so the call is not metered if it is still running: "
)


def _sideband_logs(caplog: pytest.LogCaptureFixture) -> list[tuple[int, str]]:
    return [(record.levelno, record.getMessage()) for record in caplog.records if record.module == "sideband"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("sessions", "logged"),
    [
        (
            (_DROPPED, _NOT_ADMITTED, _NOT_ADMITTED, _UNREACHABLE, _UNREACHABLE, _UNREACHABLE),
            [(logging.WARNING, _STOPPED_REJOINING + "Cannot connect to host")],
        ),
        (
            (_DROPPED, _UNREACHABLE, _NOT_ADMITTED, _NOT_ADMITTED, _NOT_ADMITTED),
            [
                (
                    logging.INFO,
                    "The proxy's own limits turned away the sideband's rejoins of rtc_abc123 on /v1/realtime, "
                    "so the call has either ended or is running unmetered: Rate limit exceeded",
                )
            ],
        ),
        (
            (_DROPPED, _UNREACHABLE, _UNAUTHORIZED),
            [(logging.WARNING, _STOPPED_REJOINING + "Upstream realtime handshake rejected with HTTP 401")],
        ),
        ((_DROPPED, _UNREACHABLE, _REFUSED), []),
        ((_DROPPED, _DROPPED, _CLOSED_BY_PROVIDER), []),
    ],
    ids=[
        "no-rejoin-joined-by-the-last-delay",
        "the-proxy-refused-three-rejoins",
        "the-provider-refused-a-rejoin-with-401",
        "call-ended-at-the-provider",
        "session-closed",
    ],
)
async def test_a_sideband_that_stops_rejoining_a_call_that_may_still_run_logs_the_call_and_why(
    sessions: tuple[tuple[str, ...], ...],
    logged: list[tuple[int, str]],
    caplog: pytest.LogCaptureFixture,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(verbose_proxy_logger, "propagate", True)
    remaining: Final = iter(sessions)

    async def _session(client: SidebandClientWebSocket, _metered_seconds: float) -> None:
        for frame in next(remaining):
            await client.send_text(frame)

    with caplog.at_level(logging.INFO, logger=verbose_proxy_logger.name):
        assert await join_sideband(
            "/v1/realtime", "rtc_abc123", _session, rejoin_delays=(0, 0, 0, 0, 0)) == SidebandJoined(
        )
        await _background_work_done()

    assert next(remaining, None) is None
    assert _sideband_logs(caplog) == logged


@pytest.mark.asyncio
async def test_a_sideband_that_keeps_dropping_stops_rejoining_and_notes_how_often_it_rejoined_below_warning(
    caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(verbose_proxy_logger, "propagate", True)
    opened: Final[list[str]] = []

    async def _session(client: SidebandClientWebSocket, _metered_seconds: float) -> None:
        opened.append(client.url.path)
        await client.send_text(_DROPPED[0])

    with caplog.at_level(logging.INFO, logger=verbose_proxy_logger.name):
        assert await join_sideband("/v1/live/sessions", "sess_test", _session, rejoin_delays=(0,)) == SidebandJoined()
        await _background_work_done()

    assert _sideband_logs(caplog) == [
        (
            logging.INFO,
            "The proxy's sideband stopped rejoining sess_test on /v1/live/sessions, "
            f"so the call is not metered if it is still running: it dropped again after {len(opened) - 1} rejoins",
        )
    ]
