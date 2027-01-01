import asyncio
import json
import logging
from collections.abc import Awaitable, Callable
from typing import Final

import pytest
from starlette.websockets import WebSocketDisconnect

from litellm._logging import verbose_proxy_logger
from litellm.litellm_core_utils.realtime_errors import close_after_upstream_handshake_refusal
from litellm.proxy.realtime_endpoints.sideband import (
    SidebandClientWebSocket,
    end_call,
    join_sideband,
    realtime_call_id,
)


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
        (None, True, True),
        ('{"type":"session.created"}', False, True),
        ('{"type":"error","error":{"message":"rate limited"}}', True, False),
        (None, False, False),
    ],
    ids=["relay-started", "first-session-event", "route-refused-the-session", "ended-before-the-relay"],
)
async def test_a_sideband_has_joined_once_the_relay_to_the_provider_runs(
    first_frame: str | None, reads_its_client: bool, joined: bool
) -> None:
    async def _session(client: SidebandClientWebSocket, _metered_seconds: float) -> None:
        if first_frame is not None:
            await client.send_text(first_frame)
        if reads_its_client:
            with pytest.raises(WebSocketDisconnect):
                await client.receive_text()

    assert await join_sideband("/v1/realtime", "rtc_test", _session, rejoin_delays=(_NEVER,)) is joined


async def _relay_read_then_closed_before_a_word(client: SidebandClientWebSocket) -> None:
    reading: Final = asyncio.create_task(client.receive_text())
    await asyncio.sleep(0)
    await client.close(code=1008, reason="OpenAI websocket passthrough is disabled")
    with pytest.raises(WebSocketDisconnect):
        await reading


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("first_frame", "joined"),
    [
        (None, False),
        ('{"type":"session.started"}', True),
        ('{"type":"error","error":{"message":"rate limited"}}', False),
    ],
    ids=["relay-started-and-closed-before-a-word", "first-session-event", "route-refused-the-session"],
)
async def test_a_sideband_that_waits_for_a_session_event_joins_only_once_the_provider_sends_one(
    first_frame: str | None, joined: bool
) -> None:
    async def _session(client: SidebandClientWebSocket, _metered_seconds: float) -> None:
        if first_frame is not None:
            await client.send_text(first_frame)
        await _relay_read_then_closed_before_a_word(client)

    assert (
        await join_sideband(
            "/v1/live/sessions", "live_test", _session, rejoin_delays=(_NEVER,), joins_on_session_event=True
        )
        is joined
    )


@pytest.mark.asyncio
async def test_a_sideband_that_waits_for_a_session_event_stops_rejoining_a_hop_that_closes_before_a_word() -> None:
    opened: Final[list[str]] = []

    async def _session(client: SidebandClientWebSocket, _metered_seconds: float) -> None:
        opened.append(client.url.path)
        if len(opened) == 1:
            await client.send_text('{"type":"session.started"}')
            return
        await _relay_read_then_closed_before_a_word(client)

    assert (
        await join_sideband(
            "/v1/live/sessions", "live_test", _session, rejoin_delays=(0, 0), joins_on_session_event=True
        )
        is True
    )
    await _background_work_done()

    assert opened == ["/v1/live/sessions"] * 3, "one join, then one rejoin per delay, none of them counted as joined"


@pytest.mark.asyncio
async def test_a_sideband_that_never_reaches_the_provider_is_given_up_on_and_stopped() -> None:
    outcome: Final[asyncio.Future[str]] = asyncio.get_running_loop().create_future()

    async def _session(_client: SidebandClientWebSocket, _metered_seconds: float) -> None:
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            outcome.set_result("stopped")
            raise

    assert await join_sideband("/v1/realtime", "rtc_test", _session, timeout=0, wind_down=0) is False
    assert await asyncio.wait_for(outcome, 1) == "stopped"


@pytest.mark.asyncio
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

    assert await join_sideband("/v1/realtime", "rtc_test", _session) is False
    assert await asyncio.wait_for(outcome, 1) == "released"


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
    assert await join_sideband("/v1/realtime", "rtc_test", _session, rejoin_delays=(0, 0, 0, 0, 0)) is True
    await asyncio.gather(*(asyncio.all_tasks() - tasks_before_join))

    assert opened == ["/v1/realtime"] * sessions_opened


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
    assert await join_sideband("/v1/live/sessions", "sess_test", _session, rejoin_delays=(0, 0, 0)) is True
    await asyncio.gather(*(asyncio.all_tasks() - tasks_before_join))

    assert told == [0.0, 6.5, 6.5, 15.75]


@pytest.mark.asyncio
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

    assert await join_sideband("/v1/live/sessions", "sess_test", _session, timeout=0) is False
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
    ("session", "timeout", "reason"),
    [
        (_refused_by_the_provider, 1.0, "Upstream realtime handshake rejected with HTTP 404"),
        (_connect_failed, 1.0, "Internal server error: [Errno 111] Connect call failed ('10.0.0.9', 443)"),
        (_not_admitted_by_the_proxy, 1.0, "Rate limit exceeded"),
        (_never_answers, 0.0, "the session did not start within 0s"),
        (_ends_without_a_word, 1.0, "the session ended before it started"),
    ],
    ids=["provider-refused-the-handshake", "connect-failed", "proxy-did-not-admit", "no-answer", "ended-silently"],
)
async def test_a_sideband_that_does_not_join_logs_the_call_and_why(
    session: Callable[[SidebandClientWebSocket], Awaitable[None]],
    timeout: float,
    reason: str,
    caplog: pytest.LogCaptureFixture,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(verbose_proxy_logger, "propagate", True)

    with caplog.at_level(logging.WARNING, logger=verbose_proxy_logger.name):
        joined: Final = await join_sideband(
            "/v1/realtime", "rtc_abc123", lambda client, _metered_seconds: session(client), timeout=timeout, wind_down=0
        )

    assert joined is False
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
        assert await join_sideband("/v1/realtime", "rtc_abc123", _session, rejoin_delays=()) is True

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
        assert await join_sideband("/v1/realtime", "rtc_abc123", _session, rejoin_delays=(0, 0, 0, 0, 0)) is True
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
        assert await join_sideband("/v1/live/sessions", "sess_test", _session, rejoin_delays=(0,)) is True
        await _background_work_done()

    assert _sideband_logs(caplog) == [
        (
            logging.INFO,
            "The proxy's sideband stopped rejoining sess_test on /v1/live/sessions, "
            f"so the call is not metered if it is still running: it dropped again after {len(opened) - 1} rejoins",
        )
    ]
