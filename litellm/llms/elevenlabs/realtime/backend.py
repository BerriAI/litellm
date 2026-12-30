import asyncio
import contextlib
from collections import deque
from collections.abc import Awaitable, Callable, Mapping
from types import TracebackType
from typing import Final, Literal, TypeAlias

from pydantic import BaseModel, ConfigDict, TypeAdapter, ValidationError
from typing_extensions import Self
from websockets.asyncio.client import ClientConnection
from websockets.exceptions import (
    ConnectionClosed,
    ConnectionClosedError,
    ConnectionClosedOK,
    InvalidHandshake,
    InvalidStatus,
)
from websockets.frames import Close

from litellm import verbose_logger
from litellm.constants import REALTIME_WEBSOCKET_MAX_MESSAGE_SIZE_BYTES
from litellm.llms.base_llm.realtime.transformation import RealtimeBackend
from litellm.types.llms.elevenlabs import ElevenLabsRealtimeConfigure

RealtimeConnect: TypeAlias = Callable[[str, Mapping[str, str]], Awaitable[RealtimeBackend]]

OPEN_TIMEOUT_SECONDS: Final = 8.0
KEEPALIVE_SECONDS: Final = 5.0
DIALOGUE_MAX_IDLE_SECONDS: Final = 300.0
DIALOGUE_PREWARM_MAX_AGE_SECONDS: Final = 15.0
DIALOGUE_KEEP_ALIVE: Final = '{"keep_alive":true}'
DIALOGUE_CLOSE: Final = '{"close_socket":true}'
DIALOGUE_FLUSH: Final = '{"flush":true}'


class _AudioChunk(BaseModel):
    model_config = ConfigDict(frozen=True)
    message_type: Literal["input_audio_chunk"]
    audio_base_64: str
    commit: bool
    sample_rate: int


_AUDIO_CHUNK_ADAPTER: Final = TypeAdapter(_AudioChunk)


async def open_realtime_websocket(url: str, headers: Mapping[str, str]) -> RealtimeBackend:
    from websockets.asyncio.client import connect

    from litellm.llms.custom_httpx.http_handler import realtime_ssl_for_url

    connection: Final = await connect(
        url,
        additional_headers=dict(headers),
        max_size=REALTIME_WEBSOCKET_MAX_MESSAGE_SIZE_BYTES,
        ssl=realtime_ssl_for_url(url),
        open_timeout=OPEN_TIMEOUT_SECONDS,
    )
    return _WebsocketBackend(connection)


class _WebsocketBackend:
    def __init__(self, connection: ClientConnection) -> None:
        self._connection: Final = connection

    async def __aenter__(self) -> Self:
        await self._connection.__aenter__()
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        await self._connection.__aexit__(exc_type, exc_value, traceback)

    async def send(self, message: str | bytes) -> None:
        await self._connection.send(message)

    async def recv(self, decode: bool | None = None) -> str | bytes:
        return await self._connection.recv(decode)

    async def close(self) -> None:
        await self._connection.close()


def _normal_closure() -> ConnectionClosedOK:
    return ConnectionClosedOK(rcvd=Close(1000, ""), sent=None)


def _failure_close(error: OSError | TimeoutError | asyncio.TimeoutError | InvalidHandshake) -> Close:
    reason: Final = (
        f"ElevenLabs realtime connection failed (HTTP {error.response.status_code})"
        if isinstance(error, InvalidStatus)
        else "ElevenLabs realtime connection failed"
    )
    verbose_logger.warning(reason)
    return Close(1011, reason)


def _keepalive_chunk(sample_rate: int) -> str:
    return _AudioChunk(
        message_type="input_audio_chunk", audio_base_64="", commit=False, sample_rate=sample_rate
    ).model_dump_json()


def _parse_configure(message: str | bytes) -> ElevenLabsRealtimeConfigure:
    try:
        return ElevenLabsRealtimeConfigure.model_validate_json(message)
    except ValidationError:
        raise RuntimeError("audio was sent before the ElevenLabs realtime session was configured") from None


class ElevenLabsRealtimeBackend:
    def __init__(
        self,
        url: str,
        headers: Mapping[str, str],
        *,
        connect: RealtimeConnect = open_realtime_websocket,
        on_audio_sent: Callable[[float], None] | None = None,
        on_dialogue_event: Callable[[str | Close], None] | None = None,
        keepalive_seconds: float = KEEPALIVE_SECONDS,
        max_idle_seconds: float | None = None,
        prewarm_max_age_seconds: float = DIALOGUE_PREWARM_MAX_AGE_SECONDS,
    ) -> None:
        self._url: Final = url
        self._headers: Final = headers
        self._connect: Final = connect
        self._on_audio_sent: Final = on_audio_sent
        self._on_dialogue_event: Final = on_dialogue_event
        self._registration: str | bytes | None = None
        self._replies: Final = deque[str | bytes]()
        self._replied: Final = asyncio.Event()
        self._receiving: asyncio.Future[str | bytes] | None = None
        self._keepalive_seconds: Final = keepalive_seconds
        self._max_idle_seconds: Final = max_idle_seconds
        self._prewarm_max_age_seconds: Final = prewarm_max_age_seconds
        self._prewarm_started_at: float = 0.0
        self._last_activity: float = 0.0
        self._ready: Final = asyncio.Event()
        self._activity: Final = asyncio.Event()
        self._keepalive: asyncio.Task[None] | None = None
        self._connection_task: asyncio.Task[RealtimeBackend | None] | None = None
        self._upstream: RealtimeBackend | None = None
        self._closed: bool = False
        self._opening: bool = False
        self._prewarming: bool = False
        self._failure: Close | None = None

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        await self.close()

    def _closure(self) -> ConnectionClosedError | ConnectionClosedOK:
        failure: Final = self._failure
        if failure is not None:
            return ConnectionClosedError(rcvd=failure, sent=None)
        return _normal_closure()

    def start_prewarm(self) -> None:
        if self._on_dialogue_event is not None and not self._closed and self._connection_task is None:
            self._connection_task = asyncio.create_task(self._connect_upstream(self._url))
            self._connection_task.add_done_callback(self._close_late_connection)
            self._prewarming = True
            self._prewarm_started_at = asyncio.get_running_loop().time()
            self.note_client_activity()

    def _prewarm_went_stale(self) -> bool:
        return (
            self._prewarming
            and self._connection_task is not None
            and self._connection_task.done()
            and asyncio.get_running_loop().time() - self._prewarm_started_at >= self._prewarm_max_age_seconds
        )

    def _close_late_connection(self, task: asyncio.Task[RealtimeBackend | None]) -> None:
        if task.cancelled() or task.exception() is not None or not self._closed:
            return
        if (opened := task.result()) is not None:
            asyncio.create_task(opened.close())

    def _connection_to_close(self, task: asyncio.Task[RealtimeBackend | None] | None) -> RealtimeBackend | None:
        if task is None or not task.done() or task.cancelled():
            return None
        if task.exception() is not None:
            return None
        opened: Final = task.result()
        return opened if opened is not None and opened is not self._upstream else None

    async def _connect_upstream(self, url: str) -> RealtimeBackend | None:
        try:
            return await self._connect(url, self._headers)
        except (OSError, TimeoutError, asyncio.TimeoutError, InvalidHandshake) as error:
            if not self._closed:
                self._failure = _failure_close(error)
                self._ready.set()
            return None

    async def _ensure_upstream(self, url: str) -> RealtimeBackend | None:
        connection_task: Final = self._connection_task or asyncio.create_task(self._connect_upstream(url))
        if self._connection_task is None:
            self._connection_task = connection_task
            connection_task.add_done_callback(self._close_late_connection)
        try:
            opened: Final = await asyncio.shield(connection_task)
        except asyncio.CancelledError:
            if connection_task is self._connection_task and not self._prewarming:
                self._connection_task = None
                connection_task.cancel()
                await asyncio.gather(connection_task, return_exceptions=True)
            raise
        if opened is None:
            return None
        if self._closed:
            raise _normal_closure()
        self._upstream = opened
        return opened

    async def _reconnect(self, url: str) -> RealtimeBackend | None:
        stale: Final = self._upstream or self._connection_to_close(self._connection_task)
        self._upstream = None
        self._failure = None
        self._ready.clear()
        self._connection_task = asyncio.create_task(self._connect_upstream(url))
        self._connection_task.add_done_callback(self._close_late_connection)
        if stale is not None:
            await stale.close()
        return await self._ensure_upstream(url)

    async def _send_registration(self, message: str | bytes, url: str) -> RealtimeBackend | None:
        upstream: Final = await (self._reconnect(url) if self._prewarm_went_stale() else self._ensure_upstream(url))
        if upstream is None:
            return None
        try:
            await upstream.send(message)
        except ConnectionClosed:
            if self._on_dialogue_event is None or self._closed:
                raise
            replacement: Final = await self._reconnect(url)
            if replacement is None:
                return None
            await replacement.send(message)
            self._registration = message
            self._prewarming = False
            return replacement
        self._registration = message
        self._prewarming = False
        return upstream

    async def send(self, message: str | bytes) -> None:
        if self._closed or self._failure is not None:
            raise self._closure()
        upstream: Final = self._upstream
        if upstream is not None:
            if self._on_dialogue_event is not None and message == self._registration:
                self._reply(message)
                return
            await upstream.send(message)
            self._mark_activity()
            if self._on_dialogue_event is not None and isinstance(message, str):
                self._on_dialogue_event(message)
                if message == DIALOGUE_CLOSE and self._keepalive is not None:
                    self._keepalive.cancel()
            if self._on_audio_sent is not None and isinstance(message, str):
                try:
                    chunk: Final = _AUDIO_CHUNK_ADAPTER.validate_json(message)
                except ValidationError:
                    return
                encoded: Final = chunk.audio_base_64
                audio_bytes: Final = len(encoded) // 4 * 3 - (len(encoded) - len(encoded.rstrip("=")))
                if chunk.sample_rate > 0:
                    self._on_audio_sent(audio_bytes / (chunk.sample_rate * 2))
            return
        if self._opening:
            raise RuntimeError("the ElevenLabs realtime session is already being configured")
        configure: Final = _parse_configure(message) if self._on_dialogue_event is None else None
        url: Final = self._url if configure is None else f"{self._url}?{configure.query}"
        self._opening = True
        try:
            opened: Final = (
                await self._send_registration(message, url) if configure is None else await self._ensure_upstream(url)
            )
        except ConnectionClosed:
            self._ready.set()
            raise
        finally:
            self._opening = False
        if opened is None:
            return
        if configure is None:
            self._reply(message)
        self._mark_activity()
        keepalive: Final = DIALOGUE_KEEP_ALIVE if configure is None else _keepalive_chunk(configure.sample_rate)
        self._keepalive = asyncio.create_task(self._keep_alive(opened, keepalive))
        self._ready.set()

    def _reply(self, message: str | bytes) -> None:
        self._replies.append(message)
        self._replied.set()

    def note_client_activity(self) -> None:
        self._last_activity = asyncio.get_running_loop().time()

    def _mark_activity(self) -> None:
        self.note_client_activity()
        self._activity.set()

    def _idle_too_long(self) -> bool:
        limit: Final = self._max_idle_seconds
        return limit is not None and asyncio.get_running_loop().time() - self._last_activity >= limit

    async def _went_idle(self) -> bool:
        self._activity.clear()
        try:
            await asyncio.wait_for(self._activity.wait(), self._keepalive_seconds)
        except asyncio.TimeoutError:
            return True
        return False

    async def _keep_alive(self, upstream: RealtimeBackend, chunk: str) -> None:
        while not self._closed:
            if await self._went_idle() and not await self._kept_alive(upstream, chunk):
                return

    async def _kept_alive(self, upstream: RealtimeBackend, chunk: str) -> bool:
        idle_too_long: Final = self._idle_too_long()
        try:
            await upstream.send(DIALOGUE_CLOSE if idle_too_long else chunk)
        except ConnectionClosed:
            return False
        if idle_too_long and self._on_dialogue_event is not None:
            self._on_dialogue_event(DIALOGUE_CLOSE)
        return not idle_too_long

    async def _registered_before_idle_limit(self) -> bool:
        while not self._ready.is_set():
            if self._idle_too_long():
                return False
            with contextlib.suppress(asyncio.TimeoutError):
                await asyncio.wait_for(self._ready.wait(), self._keepalive_seconds)
        return True

    async def recv(self, decode: bool | None = None) -> str | bytes:
        if self._prewarming and not await self._registered_before_idle_limit():
            await self.close()
            raise self._closure()
        await self._ready.wait()
        upstream: Final = self._upstream
        if upstream is None:
            raise self._closure()
        on_dialogue_event: Final = self._on_dialogue_event
        if on_dialogue_event is None:
            return await upstream.recv(decode)
        try:
            return await self._next_dialogue_frame(upstream, decode)
        except ConnectionClosed as error:
            close: Final = Close(error.rcvd.code if error.rcvd else 1006, "")
            on_dialogue_event(close)
            if close.code == 1000:
                raise _normal_closure() from None
            raise ConnectionClosedError(rcvd=close, sent=None) from None

    async def _next_dialogue_frame(self, upstream: RealtimeBackend, decode: bool | None) -> str | bytes:
        if self._replies:
            return self._replies.popleft()
        receiving: Final = self._receiving or asyncio.ensure_future(upstream.recv(decode))
        self._receiving = receiving
        self._replied.clear()
        replied: Final = asyncio.ensure_future(self._replied.wait())
        try:
            await asyncio.wait((receiving, replied), return_when=asyncio.FIRST_COMPLETED)
        finally:
            replied.cancel()
        if not receiving.done():
            return self._replies.popleft()
        self._receiving = None
        if receiving.cancelled():
            raise self._closure()
        return receiving.result()

    async def close(self) -> None:
        self._closed = True
        self._ready.set()
        receiving: Final = self._receiving
        if receiving is not None:
            receiving.cancel()
        keepalive: Final = self._keepalive
        if keepalive is not None:
            keepalive.cancel()
            await asyncio.gather(keepalive, return_exceptions=True)
        opened: Final = self._connection_to_close(self._connection_task)
        if opened is not None:
            await opened.close()
        upstream: Final = self._upstream
        if upstream is not None:
            await upstream.close()
