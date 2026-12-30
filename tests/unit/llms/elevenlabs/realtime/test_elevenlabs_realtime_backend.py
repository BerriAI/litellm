import asyncio
from collections.abc import Mapping
from types import TracebackType
from typing import Final

import pytest
from websockets.datastructures import Headers
from websockets.exceptions import ConnectionClosedError, ConnectionClosedOK, InvalidHandshake, InvalidStatus
from websockets.frames import Close
from websockets.http11 import Response

from litellm.llms.elevenlabs.realtime.backend import ElevenLabsRealtimeBackend
from litellm.types.llms.elevenlabs import ElevenLabsRealtimeConfigure

URL: Final = "wss://api.elevenlabs.io/v1/speech-to-text/realtime"
HEADERS: Final = {"xi-api-key": "secret"}
CONFIGURE: Final = ElevenLabsRealtimeConfigure(
    query="model_id=scribe_v2_realtime&audio_format=pcm_24000", sample_rate=24000
).model_dump_json()
KEEPALIVE: Final = '{"message_type":"input_audio_chunk","audio_base_64":"","commit":false,"sample_rate":24000}'


class FakeUpstream:
    def __init__(self, close_gate: asyncio.Event | None = None) -> None:
        self.sent: list[str | bytes] = []
        self.incoming: asyncio.Queue[str | bytes] = asyncio.Queue()
        self.closed = False
        self.close_gate = close_gate

    async def __aenter__(self) -> "FakeUpstream":
        return self

    async def __aexit__(
        self, exc_type: type[BaseException] | None, exc: BaseException | None, tb: TracebackType | None
    ) -> None:
        await self.close()

    async def send(self, message: str | bytes) -> None:
        self.sent.append(message)

    async def recv(self, decode: bool | None = None) -> str | bytes:
        return await self.incoming.get()

    async def close(self) -> None:
        if self.close_gate is not None:
            await self.close_gate.wait()
        self.closed = True


class RecordingConnect:
    def __init__(
        self,
        upstream: FakeUpstream,
        gate: asyncio.Event | None = None,
        failure: OSError | TimeoutError | InvalidHandshake | None = None,
    ) -> None:
        self.upstream = upstream
        self.gate = gate
        self.failure = failure
        self.calls: list[tuple[str, Mapping[str, str]]] = []

    async def __call__(self, url: str, headers: Mapping[str, str]) -> FakeUpstream:
        self.calls.append((url, headers))
        if self.gate is not None:
            await self.gate.wait()
        if self.failure is not None:
            raise self.failure
        return self.upstream


class ConnectSequence:
    def __init__(self, *opened: FakeUpstream) -> None:
        self.opened = opened
        self.calls = 0

    async def __call__(self, url: str, headers: Mapping[str, str]) -> FakeUpstream:
        upstream: Final = self.opened[self.calls]
        self.calls += 1
        return upstream


async def test_configure_opens_one_upstream_connection_with_the_query_and_auth_header():
    upstream: Final = FakeUpstream()
    connect: Final = RecordingConnect(upstream)
    backend: Final = ElevenLabsRealtimeBackend(URL, HEADERS, connect=connect)

    assert connect.calls == []
    await backend.send(CONFIGURE)
    await backend.send('{"message_type":"input_audio_chunk"}')

    assert connect.calls == [(f"{URL}?model_id=scribe_v2_realtime&audio_format=pcm_24000", HEADERS)]
    assert upstream.sent == ['{"message_type":"input_audio_chunk"}']


async def test_only_successfully_forwarded_audio_is_counted():
    class FailingUpstream(FakeUpstream):
        async def send(self, message: str | bytes) -> None:
            if self.sent:
                raise ConnectionClosedError(rcvd=Close(1006, ""), sent=None)
            await super().send(message)

    upstream: Final = FailingUpstream()
    durations: Final[list[float]] = []
    backend: Final = ElevenLabsRealtimeBackend(
        URL, HEADERS, connect=RecordingConnect(upstream), on_audio_sent=durations.append
    )
    chunk: Final = '{"message_type":"input_audio_chunk","audio_base_64":"AAAAAA==","commit":false,"sample_rate":2}'
    await backend.send(CONFIGURE)
    await backend.send(chunk)
    with pytest.raises(ConnectionClosedError):
        await backend.send(chunk)

    assert durations == [1.0]
    assert upstream.sent == [chunk]


async def test_audio_before_configure_is_rejected_without_connecting():
    connect: Final = RecordingConnect(FakeUpstream())
    backend: Final = ElevenLabsRealtimeBackend(URL, HEADERS, connect=connect)

    with pytest.raises(RuntimeError, match="before the ElevenLabs realtime session was configured"):
        await backend.send('{"message_type":"input_audio_chunk"}')
    assert connect.calls == []


async def test_recv_waits_for_the_upstream_connection():
    upstream: Final = FakeUpstream()
    backend: Final = ElevenLabsRealtimeBackend(URL, HEADERS, connect=RecordingConnect(upstream))
    pending: Final = asyncio.create_task(backend.recv())
    await asyncio.sleep(0)

    assert not pending.done()
    await backend.send(CONFIGURE)
    upstream.incoming.put_nowait('{"message_type":"session_started"}')
    assert await asyncio.wait_for(pending, timeout=1) == '{"message_type":"session_started"}'


async def test_close_before_configure_ends_recv_and_prevents_connecting():
    connect: Final = RecordingConnect(FakeUpstream())
    backend: Final = ElevenLabsRealtimeBackend(URL, HEADERS, connect=connect)
    pending: Final = asyncio.create_task(backend.recv())
    await asyncio.sleep(0)

    await backend.close()

    with pytest.raises(ConnectionClosedOK):
        await asyncio.wait_for(pending, timeout=1)
    with pytest.raises(ConnectionClosedOK):
        await backend.send(CONFIGURE)
    assert connect.calls == []


async def test_close_after_configure_closes_the_upstream_connection():
    upstream: Final = FakeUpstream()
    async with ElevenLabsRealtimeBackend(URL, HEADERS, connect=RecordingConnect(upstream)) as backend:
        await backend.send(CONFIGURE)

    assert upstream.closed


async def test_dialogue_prewarm_opens_the_socket_before_voice_registration():
    upstream: Final = FakeUpstream()
    connect: Final = RecordingConnect(upstream)
    backend: Final = ElevenLabsRealtimeBackend(URL, HEADERS, connect=connect, on_dialogue_event=lambda _: None)

    backend.start_prewarm()
    for _ in range(10):
        if connect.calls:
            break
        await asyncio.sleep(0)
    assert len(connect.calls) == 1
    assert upstream.sent == []

    await backend.send('{"voices":["speaker"]}')
    await backend.send('{"inputs":[{"text":"Hello","voice_id":"speaker"}]}')
    assert len(connect.calls) == 1
    assert upstream.sent == ['{"voices":["speaker"]}', '{"inputs":[{"text":"Hello","voice_id":"speaker"}]}']
    await backend.close()
    assert upstream.closed


async def test_close_during_dialogue_prewarm_cancels_the_handshake():
    upstream: Final = FakeUpstream()
    gate: Final = asyncio.Event()
    connect: Final = RecordingConnect(upstream, gate)
    backend: Final = ElevenLabsRealtimeBackend(URL, HEADERS, connect=connect, on_dialogue_event=lambda _: None)

    backend.start_prewarm()
    await asyncio.sleep(0)
    await backend.close()
    gate.set()
    await asyncio.sleep(0)

    assert connect.calls == [(URL, HEADERS)]
    assert upstream.sent == []


async def test_dialogue_prewarm_reconnects_when_idle_socket_closed_before_registration():
    class ClosedAfterIdle(FakeUpstream):
        async def send(self, message: str | bytes) -> None:
            if self.closed:
                raise ConnectionClosedOK(rcvd=Close(1000, ""), sent=None)
            await super().send(message)

    first: Final = ClosedAfterIdle()
    second: Final = FakeUpstream()
    connect: Final = ConnectSequence(first, second)
    backend: Final = ElevenLabsRealtimeBackend(URL, HEADERS, connect=connect, on_dialogue_event=lambda _: None)
    backend.start_prewarm()
    for _ in range(10):
        if connect.calls:
            break
        await asyncio.sleep(0)
    await first.close()

    await backend.send('{"voices":["speaker"]}')

    assert connect.calls == 2
    assert first.sent == []
    assert second.sent == ['{"voices":["speaker"]}']
    await backend.close()


async def test_dialogue_prewarm_registers_on_a_fresh_socket_once_elevenlabs_may_have_timed_out_the_first():
    first: Final = FakeUpstream()
    second: Final = FakeUpstream()
    connect: Final = ConnectSequence(first, second)
    backend: Final = ElevenLabsRealtimeBackend(
        URL, HEADERS, connect=connect, on_dialogue_event=lambda _: None, prewarm_max_age_seconds=0.01
    )
    backend.start_prewarm()
    await asyncio.sleep(0.02)

    await backend.send('{"voices":["speaker"]}')
    await backend.send('{"inputs":[{"text":"Hello","voice_id":"speaker"}]}')

    assert connect.calls == 2
    assert first.closed
    assert first.sent == []
    assert second.sent == ['{"voices":["speaker"]}', '{"inputs":[{"text":"Hello","voice_id":"speaker"}]}']
    await backend.close()


async def test_a_late_first_message_connects_again_while_the_stale_socket_is_still_closing():
    reconnecting: Final = asyncio.Event()
    stale: Final = FakeUpstream(close_gate=reconnecting)
    fresh: Final = FakeUpstream()
    opened: Final = ConnectSequence(stale, fresh)

    async def connect(url: str, headers: Mapping[str, str]) -> FakeUpstream:
        if opened.calls == 1:
            reconnecting.set()
        return await opened(url, headers)

    backend: Final = ElevenLabsRealtimeBackend(
        URL, HEADERS, connect=connect, on_dialogue_event=lambda _: None, prewarm_max_age_seconds=0.01
    )
    backend.start_prewarm()
    await asyncio.sleep(0.02)

    await asyncio.wait_for(backend.send('{"voices":["speaker"]}'), timeout=1)

    assert stale.closed
    assert fresh.sent == ['{"voices":["speaker"]}']
    await backend.close()


async def test_close_during_connect_closes_the_late_upstream_connection():
    upstream: Final = FakeUpstream()
    gate: Final = asyncio.Event()
    backend: Final = ElevenLabsRealtimeBackend(URL, HEADERS, connect=RecordingConnect(upstream, gate))
    configuring: Final = asyncio.create_task(backend.send(CONFIGURE))
    await asyncio.sleep(0)

    await backend.close()
    gate.set()

    with pytest.raises(ConnectionClosedOK):
        await asyncio.wait_for(configuring, timeout=1)
    assert upstream.closed


@pytest.mark.parametrize("message", [CONFIGURE, '{"message_type":"input_audio_chunk"}'])
async def test_send_during_connect_does_not_open_a_second_connection(message: str):
    gate: Final = asyncio.Event()
    connect: Final = RecordingConnect(FakeUpstream(), gate)
    backend: Final = ElevenLabsRealtimeBackend(URL, HEADERS, connect=connect)
    configuring: Final = asyncio.create_task(backend.send(CONFIGURE))
    await asyncio.sleep(0)

    try:
        with pytest.raises(RuntimeError, match="the ElevenLabs realtime session is already being configured"):
            await asyncio.wait_for(backend.send(message), timeout=1)
    finally:
        gate.set()
        await asyncio.wait_for(configuring, timeout=1)

    assert len(connect.calls) == 1


async def test_cancelled_connect_allows_a_new_configure_attempt():
    upstream: Final = FakeUpstream()
    gate: Final = asyncio.Event()
    connect: Final = RecordingConnect(upstream, gate)
    backend: Final = ElevenLabsRealtimeBackend(URL, HEADERS, connect=connect)
    configuring: Final = asyncio.create_task(backend.send(CONFIGURE))
    await asyncio.sleep(0)

    configuring.cancel()
    with pytest.raises(asyncio.CancelledError):
        await configuring

    new_gate: Final = asyncio.Event()
    connect.gate = new_gate
    retry: Final = asyncio.create_task(backend.send(CONFIGURE))
    for _ in range(10):
        if len(connect.calls) == 2:
            break
        await asyncio.sleep(0)
    try:
        assert len(connect.calls) == 2
    finally:
        new_gate.set()
        await asyncio.wait_for(retry, timeout=1)

    await backend.send('{"message_type":"input_audio_chunk"}')
    assert upstream.sent == ['{"message_type":"input_audio_chunk"}']


@pytest.mark.parametrize(
    "failure", [OSError("network failure"), TimeoutError("connect timeout"), asyncio.TimeoutError("handshake timeout")]
)
async def test_connection_failure_wakes_recv_and_rejects_later_sends(
    failure: OSError | TimeoutError | asyncio.TimeoutError,
):
    connect: Final = RecordingConnect(FakeUpstream(), failure=failure)
    backend: Final = ElevenLabsRealtimeBackend(URL, HEADERS, connect=connect)
    pending: Final = asyncio.create_task(backend.recv())
    await asyncio.sleep(0)

    try:
        await backend.send(CONFIGURE)
        with pytest.raises(ConnectionClosedError) as recv_error:
            await asyncio.wait_for(pending, timeout=1)
        assert recv_error.value.rcvd is not None
        assert recv_error.value.rcvd.code == 1011
        assert "ElevenLabs realtime connection failed" in recv_error.value.rcvd.reason
        with pytest.raises(ConnectionClosedError) as send_error:
            await backend.send(CONFIGURE)
        assert send_error.value.rcvd == recv_error.value.rcvd
        assert len(connect.calls) == 1
    finally:
        pending.cancel()
        await asyncio.gather(pending, return_exceptions=True)


async def test_handshake_failure_includes_http_status_in_close_reason():
    failure: Final = InvalidStatus(Response(401, "Unauthorized", Headers()))
    backend: Final = ElevenLabsRealtimeBackend(URL, HEADERS, connect=RecordingConnect(FakeUpstream(), failure=failure))

    await backend.send(CONFIGURE)

    with pytest.raises(ConnectionClosedError) as caught:
        await asyncio.wait_for(backend.recv(), timeout=1)
    assert caught.value.rcvd is not None
    assert caught.value.rcvd.code == 1011
    assert caught.value.rcvd.reason == "ElevenLabs realtime connection failed (HTTP 401)"


async def test_close_after_connection_failure_does_not_raise():
    backend: Final = ElevenLabsRealtimeBackend(
        URL, HEADERS, connect=RecordingConnect(FakeUpstream(), failure=OSError("network failure"))
    )

    await backend.send(CONFIGURE)
    await backend.close()

    with pytest.raises(ConnectionClosedError) as closed:
        await backend.recv()
    assert closed.value.rcvd is not None
    assert closed.value.rcvd.code == 1011


async def test_an_idle_session_sends_empty_audio_so_elevenlabs_keeps_it_open_without_billing_audio():
    upstream: Final = FakeUpstream()
    durations: Final[list[float]] = []
    backend: Final = ElevenLabsRealtimeBackend(
        URL, HEADERS, connect=RecordingConnect(upstream), on_audio_sent=durations.append, keepalive_seconds=0.02
    )
    await backend.send(CONFIGURE)
    await asyncio.sleep(0.2)
    await backend.close()

    assert len(upstream.sent) >= 2
    assert set(upstream.sent) == {KEEPALIVE}
    assert durations == []


async def test_client_audio_holds_off_the_keepalive():
    upstream: Final = FakeUpstream()
    backend: Final = ElevenLabsRealtimeBackend(URL, HEADERS, connect=RecordingConnect(upstream), keepalive_seconds=0.3)
    chunk: Final = '{"message_type":"input_audio_chunk","audio_base_64":"AAAA","commit":false,"sample_rate":24000}'
    await backend.send(CONFIGURE)
    for _ in range(15):
        await backend.send(chunk)
        await asyncio.sleep(0.03)
    await backend.close()

    assert KEEPALIVE not in upstream.sent


async def test_closing_the_session_stops_the_keepalive():
    upstream: Final = FakeUpstream()
    backend: Final = ElevenLabsRealtimeBackend(URL, HEADERS, connect=RecordingConnect(upstream), keepalive_seconds=0.02)
    await backend.send(CONFIGURE)
    await asyncio.sleep(0.1)
    await backend.close()
    sent_at_close: Final = len(upstream.sent)
    await asyncio.sleep(0.1)

    assert sent_at_close > 0
    assert len(upstream.sent) == sent_at_close


async def test_the_keepalive_stops_quietly_once_elevenlabs_closed_the_connection():
    class ClosedUpstream(FakeUpstream):
        async def send(self, message: str | bytes) -> None:
            await super().send(message)
            raise ConnectionClosedOK(rcvd=Close(1000, ""), sent=None)

    upstream: Final = ClosedUpstream()
    backend: Final = ElevenLabsRealtimeBackend(URL, HEADERS, connect=RecordingConnect(upstream), keepalive_seconds=0.02)
    await backend.send(CONFIGURE)
    await asyncio.sleep(0.2)

    assert upstream.sent == [KEEPALIVE]
    await backend.close()


async def test_idle_dialogue_keeps_the_socket_open_without_sending_or_billing_audio() -> None:
    sent: Final = asyncio.Event()
    registration: Final = '{"voices":["speaker"]}'

    class IdleConnection(FakeUpstream):
        async def send(self, message: str | bytes) -> None:
            await super().send(message)
            if message != registration:
                sent.set()
                await asyncio.Event().wait()

    upstream: Final = IdleConnection()
    forwarded: Final = asyncio.Queue[str | Close]()
    async with ElevenLabsRealtimeBackend(
        "wss://example.test",
        HEADERS,
        connect=RecordingConnect(upstream),
        on_dialogue_event=forwarded.put_nowait,
        keepalive_seconds=0,
    ) as backend:
        await backend.send(registration)
        await sent.wait()
    assert upstream.sent == [registration, '{"keep_alive":true}']
    assert forwarded.empty()
    assert upstream.closed


async def test_an_idle_dialogue_is_closed_like_session_close_once_the_idle_limit_passes() -> None:
    registration: Final = '{"voices":["speaker"]}'
    upstream: Final = FakeUpstream()
    forwarded: Final[list[str | Close]] = []
    async with ElevenLabsRealtimeBackend(
        "wss://example.test",
        HEADERS,
        connect=RecordingConnect(upstream),
        on_dialogue_event=forwarded.append,
        keepalive_seconds=0.01,
        max_idle_seconds=0.05,
    ) as backend:
        await backend.send(registration)
        await asyncio.sleep(0.3)

    assert upstream.sent[0] == registration
    assert upstream.sent[-1] == '{"close_socket":true}'
    assert set(upstream.sent[1:-1]) == {'{"keep_alive":true}'}
    assert forwarded == ['{"close_socket":true}']


async def test_client_text_keeps_a_dialogue_open_past_the_idle_limit() -> None:
    upstream: Final = FakeUpstream()
    async with ElevenLabsRealtimeBackend(
        "wss://example.test",
        HEADERS,
        connect=RecordingConnect(upstream),
        on_dialogue_event=lambda _: None,
        keepalive_seconds=0.01,
        max_idle_seconds=0.1,
    ) as backend:
        await backend.send('{"voices":["speaker"]}')
        for _ in range(15):
            await backend.send('{"inputs":[]}')
            await asyncio.sleep(0.02)

    assert '{"close_socket":true}' not in upstream.sent


async def test_a_dialogue_client_that_never_sends_text_is_closed_once_the_idle_limit_passes() -> None:
    prewarmed: Final = FakeUpstream()
    backend: Final = ElevenLabsRealtimeBackend(
        URL,
        HEADERS,
        connect=RecordingConnect(prewarmed),
        on_dialogue_event=lambda _: None,
        keepalive_seconds=0.01,
        max_idle_seconds=0.05,
    )
    backend.start_prewarm()

    with pytest.raises(ConnectionClosedOK):
        await asyncio.wait_for(backend.recv(), timeout=1)
    assert prewarmed.closed
    assert prewarmed.sent == []


async def test_closing_a_dialogue_ends_a_pending_recv_with_a_normal_closure() -> None:
    upstream: Final = FakeUpstream()
    backend: Final = ElevenLabsRealtimeBackend(
        "wss://example.test", HEADERS, connect=RecordingConnect(upstream), on_dialogue_event=lambda _: None
    )
    await backend.send('{"voices":["speaker"]}')
    assert await backend.recv() == '{"voices":["speaker"]}'
    pending: Final = asyncio.ensure_future(backend.recv())
    await asyncio.sleep(0)

    await backend.close()

    with pytest.raises(ConnectionClosedOK):
        await pending
