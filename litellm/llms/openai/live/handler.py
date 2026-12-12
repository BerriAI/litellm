import json
from collections.abc import Awaitable, Callable, Mapping
from contextlib import suppress
from dataclasses import dataclass
from datetime import datetime
from types import MappingProxyType
from typing import Final, Protocol, TypeAlias

from typing_extensions import ReadOnly, TypedDict

from litellm._logging import redact_secrets
from litellm.constants import (
    REALTIME_SESSION_ENDED_ABNORMALLY_KEY,
    REALTIME_SESSION_SUCCESS_LOGGED_KEY,
    REALTIME_WEBSOCKET_MAX_MESSAGE_SIZE_BYTES,
)
from litellm.litellm_core_utils.core_helpers import as_str_mapping
from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLogging
from litellm.litellm_core_utils.logging_worker import GLOBAL_LOGGING_WORKER, LoggingWorker
from litellm.litellm_core_utils.realtime_errors import realtime_error_event, websocket_close_reason
from litellm.llms.openai.realtime.handler import OpenAIRealtime
from litellm.rust_bridge import _rust
from litellm.types.utils import LiteLLMRealtimeStreamLoggingObject, Usage


class _LivePreCallInput(TypedDict):
    session_start: ReadOnly[Mapping[str, object]]


class _LivePreCallArgs(TypedDict):
    api_base: ReadOnly[str]
    headers: ReadOnly[Mapping[str, str]]
    complete_input_dict: ReadOnly[_LivePreCallInput]


@dataclass(frozen=True, slots=True)
class LiveAttach:
    """Join a session that already runs upstream, such as one a browser started over WebRTC."""

    session_id: str
    metered: bool
    metered_seconds: float = 0.0
    """Seconds of this session that earlier sidebands already billed, which the provider's running total repeats."""
    on_metered: Callable[[float], None] | None = None
    """Told the seconds this sideband billed, so the sideband that follows it can leave them out."""


@dataclass(frozen=True, slots=True)
class LiveUpstream:
    url: str
    headers: Mapping[str, str]


class LiveRelayedFrame(Protocol):
    """A client frame as the provider should get it, or why it will not be relayed."""

    @property
    def frame(self) -> str: ...

    @property
    def denial(self) -> str | None: ...


LiveClientFrameGate: TypeAlias = Callable[[str], Awaitable[LiveRelayedFrame]]
LiveProviderFrameGate: TypeAlias = Callable[[str, str], Awaitable[LiveRelayedFrame]]
"""Gates a client frame for the provider named by its second argument."""


class LiveClientWebSocket(Protocol):
    async def receive_text(self) -> str: ...

    async def send_text(self, data: str) -> None: ...

    async def close(self, code: int = 1000, reason: str | None = None) -> None: ...


class LiveRelay(Protocol):
    def __call__(
        self,
        *,
        client: "LiveRelayClient",
        gate: LiveClientFrameGate | None,
        url: str,
        headers: Mapping[str, str],
        session_start: str | None,
        model: str,
        attach_session_id: str | None,
        metered_seconds: float | None,
        max_message_size: int | None,
        elapsed_before_connect_seconds: float,
    ) -> Awaitable[_rust.LiveOutcome | None]: ...


@dataclass(frozen=True, slots=True)
class LiveRelayClient:
    """The client socket as the Rust relay calls it: `receive` answers None once the client is gone."""

    websocket: LiveClientWebSocket

    async def receive(self) -> str | None:
        from starlette.websockets import WebSocketDisconnect

        try:
            return await self.websocket.receive_text()
        except (WebSocketDisconnect, RuntimeError):
            return None

    async def send(self, frame: str) -> None:
        await self.websocket.send_text(frame)

    async def close(self, code: int, reason: str) -> None:
        await self.websocket.close(code=code, reason=reason)


@dataclass(frozen=True, slots=True)
class LiveSessionStart:
    frame: Mapping[str, object]
    model: str


def parse_live_session_start(first_message: str) -> LiveSessionStart | None:
    parsed: Final = _rust.parse_live_session_start(first_message)
    if parsed is None:
        return None
    frame, model = parsed
    return LiveSessionStart(frame=MappingProxyType(frame), model=model)


def _elapsed_before_connect(logging_obj: LiteLLMLogging, now: datetime) -> float:
    """How long the session's billing clock ran before the relay started, from the logged start the cost calculation
    also measures from."""
    start_time: Final = logging_obj.model_call_details.get("start_time")
    if isinstance(start_time, datetime) and (start_time.tzinfo is None) == (now.tzinfo is None):
        return max((now - start_time).total_seconds(), 0.0)
    return 0.0


async def _close_after_relay_failure(websocket: LiveClientWebSocket, error: Exception) -> None:
    redacted_error: Final = redact_secrets(str(error))
    with suppress(Exception):
        await websocket.send_text(realtime_error_event(redacted_error, error_type="server_error"))
    with suppress(Exception):
        await websocket.close(
            code=1011,
            reason=websocket_close_reason(redacted_error, fallback="Internal server error"),
        )


class OpenAILiveSessions(OpenAIRealtime):
    def __init__(
        self,
        logging_worker: LoggingWorker = GLOBAL_LOGGING_WORKER,
        relay: LiveRelay = _rust.relay_live_session,
        clock: Callable[[], datetime] = datetime.now,
    ) -> None:
        super().__init__()
        self._logging_worker = logging_worker
        self._relay = relay
        self._clock = clock

    def openai_upstream(self, api_base: str | None, api_key: str | None) -> LiveUpstream:
        if api_key is None:
            raise ValueError("api_key is required for OpenAI Live session calls")
        url, headers = _rust.openai_live_upstream(api_base or self._get_default_api_base(), api_key)
        return LiveUpstream(url=url, headers=MappingProxyType(headers))

    async def async_live_session(
        self,
        *,
        model: str,
        websocket: LiveClientWebSocket,
        logging_obj: LiteLLMLogging,
        session_start: Mapping[str, object],
        api_base: str | None,
        api_key: str | None,
        upstream: LiveUpstream | None = None,
        attach: LiveAttach | None = None,
        client_frame_gate: LiveClientFrameGate | None = None,
    ) -> None:
        resolved_upstream: Final = upstream if upstream is not None else self.openai_upstream(api_base, api_key)
        session: Final = as_str_mapping(session_start.get("session"))
        if session is None:
            raise TypeError("session_start.session must be a mapping")
        pre_call_args: Final[_LivePreCallArgs] = {
            "api_base": resolved_upstream.url,
            "headers": resolved_upstream.headers,
            "complete_input_dict": {"session_start": {**session_start, "session": {**session, "model": model}}},
        }
        try:
            logging_obj.pre_call(input=None, api_key=api_key, additional_args=pre_call_args)
            outcome: Final = await self._relay(
                client=LiveRelayClient(websocket),
                gate=client_frame_gate,
                url=resolved_upstream.url,
                headers=resolved_upstream.headers,
                session_start=json.dumps(session_start, default=dict) if attach is None else None,
                model=model,
                attach_session_id=None if attach is None else attach.session_id,
                metered_seconds=attach.metered_seconds if attach is not None and attach.metered else None,
                max_message_size=REALTIME_WEBSOCKET_MAX_MESSAGE_SIZE_BYTES,
                elapsed_before_connect_seconds=_elapsed_before_connect(logging_obj, self._clock()),
            )
        except Exception as error:  # noqa: BLE001  # a failure to start the relay must still close the client socket with a redacted reason
            await _close_after_relay_failure(websocket, error)
            return
        if outcome is None:
            return
        session_end_time: Final = self._clock()
        if attach is not None and attach.on_metered is not None:
            attach.on_metered(outcome.billed_seconds)
        if attach is None or attach.metered:
            logging_result: Final = LiteLLMRealtimeStreamLoggingObject.model_validate(
                {"usage": Usage(), "results": outcome.events}
            )
            self._logging_worker.ensure_initialized_and_enqueue(
                logging_obj.dispatch_success_handlers(
                    logging_result, end_time=session_end_time, prefer_async_handlers=True
                )
            )
            logging_obj.model_call_details[  # rebind-ok: flags the shared logging object as already logged
                REALTIME_SESSION_SUCCESS_LOGGED_KEY
            ] = True
        if outcome.ended_abnormally:
            logging_obj.model_call_details[  # rebind-ok: flags the shared logging object for the router
                REALTIME_SESSION_ENDED_ABNORMALLY_KEY
            ] = True
