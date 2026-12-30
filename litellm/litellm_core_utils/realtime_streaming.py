import asyncio
import base64
import functools
import io
import json
import time
import traceback
from collections.abc import Callable, Coroutine, Mapping, MutableMapping, Sequence
from dataclasses import dataclass
from enum import Enum, auto
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Final, NoReturn, Protocol, TypeAlias, TypedDict, cast, runtime_checkable

from pydantic import TypeAdapter, ValidationError
from typing_extensions import ReadOnly

import litellm
from litellm._logging import redact_internal_details_from_client_message, verbose_logger
from litellm._uuid import uuid
from litellm.constants import (
    BEDROCK_REALTIME_PENDING_OPENING_MESSAGE_SCOPE_KEY,
    REALTIME_GUARDRAIL_EVENT_ID_PREFIX,
    REALTIME_LAZY_SETUP_CONTENT_GRACE_SECONDS,
    REALTIME_LAZY_SETUP_DEADLINE_SECONDS,
    REALTIME_METERED_USAGE_KEY,
    REALTIME_OPEN_RESPONSE_USAGE_WAIT_SECONDS,
    REALTIME_OVER_LIMIT_USAGE_WAIT_SECONDS,
    REALTIME_OVER_TOKEN_LIMIT_CLOSE_CODE,
    REALTIME_SESSION_ENDED_ABNORMALLY_KEY,
    REALTIME_SESSION_FAILURE_LOGGED_KEY,
    REALTIME_SESSION_REFUSAL_KEY,
    REALTIME_SESSION_SLOT_RELEASED_KEY,
    REALTIME_SESSION_SUCCESS_LOGGED_KEY,
    REALTIME_TRANSCRIPTION_ADDON_MODELS_KEY,
)
from litellm.litellm_core_utils.audio_utils.utils import normalized_audio_duration_seconds, realtime_speech_characters
from litellm.litellm_core_utils.core_helpers import (
    as_str_mapping,
    decoded_json_object,
    json_contains,
    require_attributes,
    require_get,
    subscript,
    without,
)
from litellm.litellm_core_utils.logging_worker import GLOBAL_LOGGING_WORKER
from litellm.llms.base_llm.realtime.transcription_protocol import (
    SESSION_UPDATE_EVENT_TYPES,
    RealtimeClientEventRefusedError,
    RealtimeTranscriptionProtocolError,
)
from litellm.llms.base_llm.realtime.transformation import (
    BaseRealtimeConfig,
    RealtimeBackend,
    RealtimeSessionUpdateRejection,
)
from litellm.types.llms.openai import (
    OpenAIRealtimeEvents,
    OpenAIRealtimeOutputItemDone,
    OpenAIRealtimeResponseDelta,
    OpenAIRealtimeStreamResponseBaseObject,
    OpenAIRealtimeStreamSessionEvents,
    OpenAIRealtimeTranslationClosedEvent,
    OpenAIRealtimeTranslationDurationUsage,
)
from litellm.types.realtime import ALL_DELTA_TYPES, RealtimeResponseTypedDict

from .litellm_logging import Logging as LiteLLMLogging
from .realtime_errors import (
    client_close_code,
    close_after_guardrail_outage,
    realtime_error_event,
    websocket_close_reason,
)
from .realtime_guardrails import (
    RealtimeGuardedItem,
    RealtimeGuardrailBlock,
    RealtimeGuardrailRewrite,
    RealtimeGuardrailUnavailable,
    RealtimeGuardrailVerdict,
    RealtimeInstructions,
    RealtimeMessageText,
    RealtimeToolOutput,
    guardrail_violation_error_event,
    guardrail_voice_prompt_events,
    realtime_guarded_item,
    realtime_guardrail_verdict,
    realtime_instructions_verdict,
    realtime_runner_guardrail,
    realtime_screening_guardrails,
    realtime_verdict_or_unavailable,
    rewritten_event,
)
from .realtime_turn_limits import (
    RealtimeTurnLimiterSource,
    RealtimeTurnLimits,
    TurnRefusal,
    realtime_response_id,
    realtime_turn_limits,
    registered_realtime_turn_limiters,
    turn_token_usage,
)

if TYPE_CHECKING:
    from openai.types.realtime.realtime_audio_formats import RealtimeAudioFormats
    from websockets.asyncio.client import ClientConnection
    from websockets.exceptions import ConnectionClosed

    from litellm.types.guardrails import GuardrailEventHooks

    CLIENT_CONNECTION_CLASS = ClientConnection
else:
    CLIENT_CONNECTION_CLASS = Any


@dataclass(frozen=True, slots=True)
class BackendClose:
    code: int
    reason: str
    ended_by_token_limit: bool = False
    refused_request: bool = False
    upstream_closed: bool = True

    @property
    def ended_cleanly(self) -> bool:
        return self.code == 1000 or self.ended_by_token_limit

    @property
    def error_type(self) -> str:
        return "invalid_request_error" if self.refused_request else "server_error"

    @property
    def message(self) -> str:
        if self.refused_request or not self.upstream_closed:
            return self.reason
        if not self.reason:
            return f"upstream websocket closed with code {self.code}"
        return f"upstream websocket closed with code {self.code}: {self.reason}"


class ClientLoopExit(Enum):
    CLIENT_DISCONNECTED = auto()
    BACKEND_CLOSED = auto()
    RELAY_FAILED = auto()
    GUARDRAIL_UNAVAILABLE = auto()


OVER_TOKEN_LIMIT_CLOSE: Final = BackendClose(
    code=REALTIME_OVER_TOKEN_LIMIT_CLOSE_CODE,
    reason="session ended at its token rate limit",
    ended_by_token_limit=True,
)
UPSTREAM_RELAY_FAILED_CLOSE: Final = BackendClose(
    code=1011, reason="proxy failed while relaying the upstream websocket"
)
CLIENT_MESSAGE_RELAY_FAILED_CLOSE: Final = BackendClose(
    code=1011, reason="proxy failed while relaying a client message", upstream_closed=False
)
CLIENT_HUNG_UP_CLOSE: Final = BackendClose(code=1000, reason="client disconnected", upstream_closed=False)
_CLIENT_LOOP_ENDED_SESSION: Final = frozenset(
    {ClientLoopExit.CLIENT_DISCONNECTED, ClientLoopExit.RELAY_FAILED, ClientLoopExit.GUARDRAIL_UNAVAILABLE}
)
_CLIENT_LOOP_FAILED: Final = frozenset({ClientLoopExit.RELAY_FAILED, ClientLoopExit.GUARDRAIL_UNAVAILABLE})


def backend_close_from(error: "ConnectionClosed") -> BackendClose:
    if error.rcvd is None:
        return BackendClose(code=1006, reason=str(error))
    return BackendClose(code=error.rcvd.code, reason=error.rcvd.reason)


class _ASGIScope(TypedDict, total=False):
    """The part of an ASGI connection scope this module reads."""

    headers: ReadOnly[Sequence[tuple[bytes | str, bytes | str]]]


class _ResponseDoneBody(TypedDict, total=False):
    """The ``response`` body of a ``response.done`` event, as read for spend logging."""

    output: ReadOnly[Sequence[Mapping[str, object]]]


class ScopedWebSocket(Protocol):
    @property
    def scope(self) -> _ASGIScope: ...


@runtime_checkable
class _ReplayScopeWebSocket(Protocol):
    @property
    def scope(self) -> MutableMapping[str, object]: ...


def client_websocket_scope(websocket: object) -> MutableMapping[str, object] | None:
    return websocket.scope if isinstance(websocket, _ReplayScopeWebSocket) else None


class _ClientWebSocket(Protocol):
    async def send_text(self, data: str) -> None: ...
    async def close(self, code: int = 1000, reason: str | None = None) -> None: ...


class _ReceivingClientWebSocket(Protocol):
    async def receive_text(self) -> str: ...


class _LoggingWorker(Protocol):
    def ensure_initialized_and_enqueue(self, async_coroutine: Coroutine[object, object, None]) -> None: ...


_DECODED_JSON: Final = TypeAdapter(object)


_SESSION_FIELDS: Final = TypeAdapter(dict[str, object])
_NO_SESSION_FIELDS: Final[Mapping[str, object]] = MappingProxyType({})
_SESSION_MERGE_MAX_DEPTH: Final = 8


class _SessionUpdateFrame(TypedDict):
    type: ReadOnly[str]
    session: ReadOnly[Mapping[str, object]]


def _merge_session_fields(
    base: Mapping[str, object], update: Mapping[str, object], depth: int = 0
) -> Mapping[str, object]:
    def merged_value(key: str) -> object:
        if key not in update:
            return base[key]
        value: Final = update[key]
        base_value: Final = base.get(key)
        if depth < _SESSION_MERGE_MAX_DEPTH and isinstance(value, Mapping) and isinstance(base_value, Mapping):
            return _merge_session_fields(
                _SESSION_FIELDS.validate_python(base_value), _SESSION_FIELDS.validate_python(value), depth + 1
            )
        return update[key]

    return MappingProxyType({key: merged_value(key) for key in dict.fromkeys((*base, *update))})


def _session_update_frame(session: Mapping[str, object]) -> str:
    frame: Final[_SessionUpdateFrame] = {"type": "session.update", "session": session}
    return json.dumps(frame, default=_SESSION_FIELDS.validate_python)


def _spoken_text_item(texts: tuple[str, ...]) -> str:
    content: Final = tuple({"type": "input_text", "text": text} for text in texts)
    return json.dumps(
        {"type": "conversation.item.create", "item": {"type": "message", "role": "user", "content": content}}
    )


_HELD_SESSION_UPDATE_TOO_LARGE: Final = RealtimeSessionUpdateRejection(
    code="session_update_too_large",
    message=(
        "The session.update frames sent before the first conversation content add up to more than 10 MB, "
        "so this session.update was not applied"
    ),
    param="session",
)


def _unscreened_audio_error_event(client_event_id: object) -> Mapping[str, object]:
    return {
        "type": "error",
        "event_id": f"event_{uuid.uuid4()}",
        "error": {
            "type": "invalid_request_error",
            "code": "audio_input_not_screenable",
            "message": (
                "A realtime_input_transcription guardrail is on, and Gemini Live only transcribes a turn after it "
                "starts answering it, so audio input was not sent. Send text with conversation.item.create instead"
            ),
            "param": None,
            "event_id": client_event_id if isinstance(client_event_id, str) else None,
        },
    }


def _held_spoken_text_too_large_error_event(client_event_id: object) -> Mapping[str, object]:
    return {
        "type": "error",
        "event_id": f"event_{uuid.uuid4()}",
        "error": {
            "type": "invalid_request_error",
            "code": "held_text_too_large",
            "message": (
                "The text sent since the last response.create adds up to more than 10 MB, so this item was not "
                "added. Send response.create to speak the text held so far"
            ),
            "param": "item",
            "event_id": client_event_id if isinstance(client_event_id, str) else None,
        },
    }


def _decode_json(payload: str) -> object:
    return _DECODED_JSON.validate_python(json.loads(payload))


def _decode_json_object(payload: str) -> Mapping[str, object]:
    """Decode a realtime frame into its top-level field mapping."""
    return decoded_json_object(_decode_json(payload))


def _session_update_fields(client_event: Mapping[str, object]) -> Mapping[str, object]:
    session: Final = client_event.get("session")
    return _SESSION_FIELDS.validate_python(session) if isinstance(session, Mapping) else _NO_SESSION_FIELDS


_GUARDRAIL_TURN_DETECTION_GATE: Final[Mapping[str, object]] = MappingProxyType(
    {"type": "server_vad", "create_response": False}
)
_EMPTY_SESSION: Final[Mapping[str, object]] = MappingProxyType({})
_JSON_OBJECT: Final = TypeAdapter(Mapping[str, object])


def _json_object(value: object) -> Mapping[str, object] | None:
    return _JSON_OBJECT.validate_python(value) if isinstance(value, Mapping) else None


def _mapping_field(container: Mapping[str, object], key: str) -> Mapping[str, object] | None:
    return _json_object(container.get(key))


def _realtime_item_id(event: Mapping[str, object]) -> str | None:
    item: Final = as_str_mapping(event.get("item"))
    item_id: Final = event.get("item_id") if item is None else item.get("id")
    return item_id if isinstance(item_id, str) and item_id else None


_BETA_AUDIO_FORMAT_BY_GA_TYPE: Final[Mapping[str, str]] = MappingProxyType(
    {"audio/pcm": "pcm16", "audio/pcmu": "g711_ulaw", "audio/pcma": "g711_alaw"}
)
_GA_TO_BETA_TOP_LEVEL_SESSION_FIELDS: Final[Mapping[str, str]] = MappingProxyType(
    {"output_modalities": "modalities", "max_output_tokens": "max_response_output_tokens"}
)
_GA_TO_BETA_AUDIO_INPUT_FIELDS: Final[Mapping[str, str]] = MappingProxyType(
    {
        "format": "input_audio_format",
        "transcription": "input_audio_transcription",
        "noise_reduction": "input_audio_noise_reduction",
        "turn_detection": "turn_detection",
    }
)
_GA_TO_BETA_AUDIO_OUTPUT_FIELDS: Final[Mapping[str, str]] = MappingProxyType(
    {"format": "output_audio_format", "voice": "voice", "speed": "speed"}
)
_GA_ONLY_SESSION_FIELDS: Final = frozenset(("type", "audio", *_GA_TO_BETA_TOP_LEVEL_SESSION_FIELDS))


def _beta_session_value(ga_field: str, value: object) -> object:
    if ga_field == "output_modalities":
        return ["audio", "text"] if value == ["audio"] else value
    if ga_field != "format":
        return value
    ga_format: Final = _json_object(value)
    format_type: Final = None if ga_format is None else ga_format.get("type")
    return _BETA_AUDIO_FORMAT_BY_GA_TYPE.get(format_type, value) if isinstance(format_type, str) else value


def _beta_session_fields(ga_fields: Mapping[str, object], beta_names: Mapping[str, str]) -> Mapping[str, object]:
    return {
        beta_names[name]: _beta_session_value(name, value) for name, value in ga_fields.items() if name in beta_names
    }


def ga_session_to_beta(session: Mapping[str, object]) -> Mapping[str, object]:
    audio: Final = _mapping_field(session, "audio") or _EMPTY_SESSION
    return {
        **{key: value for key, value in session.items() if key not in _GA_ONLY_SESSION_FIELDS},
        **_beta_session_fields(session, _GA_TO_BETA_TOP_LEVEL_SESSION_FIELDS),
        **_beta_session_fields(_mapping_field(audio, "input") or _EMPTY_SESSION, _GA_TO_BETA_AUDIO_INPUT_FIELDS),
        **_beta_session_fields(_mapping_field(audio, "output") or _EMPTY_SESSION, _GA_TO_BETA_AUDIO_OUTPUT_FIELDS),
    }


_GA_ONLY_RESPONSE_FIELDS: Final = frozenset(("audio", "output_modalities"))
_GA_TO_BETA_RESPONSE_FIELDS: Final[Mapping[str, str]] = MappingProxyType({"output_modalities": "modalities"})


def ga_response_to_beta(response: Mapping[str, object]) -> Mapping[str, object]:
    audio: Final = _mapping_field(response, "audio") or _EMPTY_SESSION
    return {
        **{key: value for key, value in response.items() if key not in _GA_ONLY_RESPONSE_FIELDS},
        **_beta_session_fields(response, _GA_TO_BETA_RESPONSE_FIELDS),
        **_beta_session_fields(_mapping_field(audio, "output") or _EMPTY_SESSION, _GA_TO_BETA_AUDIO_OUTPUT_FIELDS),
    }


_JSON_ARRAY: Final = TypeAdapter(tuple[object, ...])
_GA_ASSISTANT_CONTENT_TYPE_BY_BETA_TYPE: Final[Mapping[str, str]] = MappingProxyType(
    {"text": "output_text", "audio": "output_audio"}
)


def _ga_assistant_content_block(block: object) -> object:
    content_block: Final = _json_object(block)
    block_type: Final = None if content_block is None else content_block.get("type")
    if content_block is None or not isinstance(block_type, str):
        return block
    ga_type: Final = _GA_ASSISTANT_CONTENT_TYPE_BY_BETA_TYPE.get(block_type)
    return block if ga_type is None else {**content_block, "type": ga_type}


def beta_item_to_ga(item: Mapping[str, object]) -> Mapping[str, object]:
    content: Final = item.get("content")
    if item.get("role") != "assistant" or not isinstance(content, list):
        return item
    return {**item, "content": [_ga_assistant_content_block(block) for block in _JSON_ARRAY.validate_python(content)]}


def _guardrail_event_id() -> str:
    return f"{REALTIME_GUARDRAIL_EVENT_ID_PREFIX}{uuid.uuid4().hex}"


def _error_event_id(event: Mapping[str, object]) -> str | None:
    error: Final = _mapping_field(event, "error")
    caused_by: Final = None if error is None else error.get("event_id")
    return caused_by if isinstance(caused_by, str) else None


_TurnDetectionGate: TypeAlias = Callable[[object], Mapping[str, object]]


def _turn_detection_with_auto_response_off(turn_detection: object) -> Mapping[str, object]:
    client_turn_detection: Final = _json_object(turn_detection)
    if client_turn_detection is None:
        return dict(_GUARDRAIL_TURN_DETECTION_GATE)
    return {**client_turn_detection, "create_response": False}


def _nested_turn_detection_part(session: Mapping[str, object], gate: _TurnDetectionGate) -> Mapping[str, object]:
    audio: Final = _mapping_field(session, "audio")
    if audio is None:
        return {}
    audio_input: Final = _mapping_field(audio, "input")
    if audio_input is None or "turn_detection" not in audio_input:
        return {}
    gated_input: Final = {
        **audio_input,
        "turn_detection": gate(audio_input["turn_detection"]),
    }
    return {"audio": {**audio, "input": gated_input}}


def _with_create_response_disabled(
    session: Mapping[str, object], gate: _TurnDetectionGate
) -> Mapping[str, object] | None:
    """``session`` with every turn_detection the client sent unable to auto-respond, or None when it sent none."""
    flat_part: Final = {"turn_detection": gate(session["turn_detection"])} if "turn_detection" in session else {}
    nested_part: Final = _nested_turn_detection_part(session, gate)
    if not flat_part and not nested_part:
        return None
    return {**session, **flat_part, **nested_part}


def _gate_session_update(
    session: object, gate: _TurnDetectionGate, inject_gate_when_absent: bool
) -> Mapping[str, object] | None:
    """The session to forward under a transcript guardrail, or None when the frame needs no change."""
    client_session: Final = _json_object(session)
    if client_session is None:
        return None
    gated: Final = _with_create_response_disabled(client_session, gate)
    if gated is not None or not inject_gate_when_absent:
        return gated
    return {**client_session, "turn_detection": gate(None)}


@functools.cache
def _translation_audio_format_adapter() -> "TypeAdapter[str | RealtimeAudioFormats | None]":
    from openai.types.realtime.realtime_audio_formats import RealtimeAudioFormats

    return TypeAdapter(str | RealtimeAudioFormats | None)


def _translation_audio_bytes_per_second(audio_format: "str | RealtimeAudioFormats | None") -> float | None:
    from openai.types.realtime.realtime_audio_formats import AudioPCM, AudioPCMA, AudioPCMU

    match audio_format:
        case "pcm16" | AudioPCM():
            return 48000.0
        case "g711_ulaw" | "g711_alaw" | AudioPCMU() | AudioPCMA():
            return 8000.0
        case _:
            pass
    return None


class RealtimeEventNormalizer(Protocol):
    def should_drop(self, event: object) -> bool: ...
    def normalize(self, event: dict[str, object]) -> dict[str, object]: ...
    def patch_outgoing_session(self, session: dict[str, object]) -> dict[str, object]: ...
    def gate_turn_detection(self, turn_detection: object, /) -> Mapping[str, object]: ...
    @property
    def deletes_conversation_items(self) -> bool: ...


class RealtimeUsageMeter(Protocol):
    def observe_client_event(self, event: Mapping[str, object]) -> None: ...
    def observe_backend_event(self, event: Mapping[str, object]) -> None: ...
    def snapshot(self) -> object: ...


DefaultLoggedRealTimeEventTypes: Final = [
    "session.created",
    "response.create",
    "response.done",
    "conversation.item.added",  # GA
    "conversation.item.done",  # GA
]


TRANSLATION_GUARDRAILS_UNSUPPORTED_MESSAGE: Final = "Translation sessions cannot enforce configured realtime guardrails"


def _guardrails_run_for_event_hooks(
    request_data: Mapping[str, object],
    event_hooks: Sequence["GuardrailEventHooks"],
    callbacks: Sequence[object],
) -> bool:
    from litellm.integrations.custom_guardrail import CustomGuardrail

    return any(
        isinstance(cb, CustomGuardrail)
        and any(cb.should_run_guardrail(data={**request_data, "stream": True}, event_type=et) for et in event_hooks)
        for cb in callbacks
    )


def _opted_out_of_always_on_guardrail(callback: object, request_data: Mapping[str, object]) -> bool:
    from litellm.integrations.custom_guardrail import CustomGuardrail

    return (
        isinstance(callback, CustomGuardrail)
        and callback.event_hook is None
        and callback.get_disable_global_guardrail(dict(request_data)) is True
    )


def translation_guardrails_apply(request_data: Mapping[str, object]) -> bool:
    from litellm.types.guardrails import GuardrailEventHooks

    callbacks: Final = tuple(
        callback for callback in litellm.callbacks if not _opted_out_of_always_on_guardrail(callback, request_data)
    )
    if _guardrails_run_for_event_hooks(request_data, (GuardrailEventHooks.post_call,), callbacks):
        return True
    if any(
        isinstance(bucket, Mapping) and "_guardrail_pipelines" in bucket
        for bucket in (request_data.get("metadata"), request_data.get("litellm_metadata"))
    ):
        from litellm.proxy.utils import pipeline_managed_guardrail_names

        if pipeline_managed_guardrail_names(request_data, "pre_call") or pipeline_managed_guardrail_names(
            request_data, "post_call"
        ):
            return True
    return realtime_guardrails_apply(request_data, callbacks)


def realtime_guardrails_apply(request_data: Mapping[str, object], callbacks: Sequence[object]) -> bool:
    from litellm.types.guardrails import GuardrailEventHooks

    check_data: Final = {**request_data, "stream": True}
    runner_event_hooks: Final = (GuardrailEventHooks.realtime_input_transcription, GuardrailEventHooks.pre_call)
    return any(
        realtime_runner_guardrail(callback, check_data, runner_event_hooks) is not None for callback in callbacks
    )


class RealTimeStreaming:
    def __init__(
        self,
        websocket: _ClientWebSocket,
        backend_ws: CLIENT_CONNECTION_CLASS | RealtimeBackend,
        logging_obj: LiteLLMLogging,
        provider_config: BaseRealtimeConfig | None = None,
        model: str = "",
        user_api_key_dict: object | None = None,
        request_data: Mapping[str, object] | None = None,
        backend_uses_beta_protocol: bool | None = None,
        force_transcription_model: str | None = None,
        event_normalizer: RealtimeEventNormalizer | None = None,
        usage_meter: RealtimeUsageMeter | None = None,
        logging_worker: _LoggingWorker = GLOBAL_LOGGING_WORKER,
        translation_session: bool = False,
        bridges_beta_client_to_ga: bool = False,
        drop_params: bool = False,
        listens_only: bool = False,
        forwards_response_instructions: bool = True,
        forwards_prompt_variables: bool = True,
        refuses_session_update: Callable[[Mapping[str, object]], bool] | None = None,
        lazy_setup_deadline_seconds: float = REALTIME_LAZY_SETUP_DEADLINE_SECONDS,
        lazy_setup_content_grace_seconds: float = REALTIME_LAZY_SETUP_CONTENT_GRACE_SECONDS,
        open_response_usage_wait_seconds: float = REALTIME_OPEN_RESPONSE_USAGE_WAIT_SECONDS,
        clock: Callable[[], float] = time.monotonic,
        turn_limiters: RealtimeTurnLimiterSource = registered_realtime_turn_limiters,
    ):
        self.websocket: _ClientWebSocket = websocket
        self._listens_only: Final = listens_only
        self._clock: Final = clock
        self._joined_at: Final = clock()
        self._call_closed_at: float | None = None
        self._lazy_setup_deadline: Final = clock() + lazy_setup_deadline_seconds
        self._lazy_setup_content_grace_seconds: Final = lazy_setup_content_grace_seconds
        self._open_response_usage_wait_seconds: Final = open_response_usage_wait_seconds
        self._open_response_ids: frozenset[str] = frozenset()
        self._held_client_content: tuple[str, ...] = ()
        self._held_client_content_bytes: int = 0
        self._held_client_content_deadline: float | None = None
        self._awaiting_setup_complete: bool = False
        self._response_relay_lock: Final = asyncio.Lock()
        self._replay_scope: Final = client_websocket_scope(self.websocket)
        self.backend_ws = backend_ws
        self.logging_obj = logging_obj
        self._logging_worker = logging_worker
        self.messages: list[object] = []
        self._backend_sent_frames: bool = False
        self._backend_sent_non_error_frames: bool = False
        self._terminal_error_sent = False
        self._backend_error_before_session: object = None
        self.input_message: dict = {}
        self.input_messages: list[dict[str, str]] = []
        self.session_tools: list[dict] = []
        self.tool_calls: list[dict] = []
        self._is_translation_session = translation_session
        self._bridges_beta_client_to_ga: Final = bridges_beta_client_to_ga
        self._remaps_all_beta_fields_to_ga: Final = bridges_beta_client_to_ga or translation_session
        self._drop_params: Final = drop_params
        self._translation_input_seconds = 0.0
        self._translation_input_bytes_per_second = 48000.0
        self._translation_output_seconds = 0.0
        self._translation_output_bytes_per_second = 48000.0
        self._translation_usage_finalized = False

        # Detect whether the client is explicitly opting into the beta protocol.
        self._client_wants_beta = self.detect_beta_header(self.websocket)
        self._backend_uses_beta_protocol = not translation_session and (
            self._client_wants_beta if backend_uses_beta_protocol is None else backend_uses_beta_protocol
        )

        _logged_real_time_event_types = litellm.logged_real_time_event_types

        if _logged_real_time_event_types is None:
            _logged_real_time_event_types = DefaultLoggedRealTimeEventTypes
        self.logged_real_time_event_types = _logged_real_time_event_types
        self.provider_config = provider_config
        self._forwards_response_instructions: Final = (
            provider_config.forwards_response_instructions()
            if provider_config is not None
            else forwards_response_instructions
        )
        self._forwards_session_instructions: Final = (
            provider_config.forwards_session_instructions() if provider_config is not None else True
        )
        self._forwards_prompt_variables: Final = (
            provider_config.forwards_prompt_variables() if provider_config is not None else forwards_prompt_variables
        )
        self._refuses_session_update: Final = refuses_session_update
        self.model = model
        self.current_delta_chunks: list[OpenAIRealtimeResponseDelta] | None = None
        self.current_output_item_id: str | None = None
        self.current_response_id: str | None = None
        self.current_conversation_id: str | None = None
        self.current_item_chunks: list[OpenAIRealtimeOutputItemDone] | None = None
        self.current_delta_type: ALL_DELTA_TYPES | None = None
        self.session_configuration_request: str | None = None
        self.user_api_key_dict = user_api_key_dict
        self.request_data: Mapping[str, object] = request_data or {}
        self._turn_limits: Final = realtime_turn_limits(
            turn_limiters, user_api_key_dict, logging_obj.model_call_details, model
        )
        self._ended_over_token_limit: bool = False
        self._client_exit: ClientLoopExit | None = None
        self._client_closed: bool = False
        self._refused_response_ids: frozenset[str] = frozenset()
        self._refused_item_ids: frozenset[str] = frozenset()
        self._over_limit_usage_wait: asyncio.Task[None] | None = None
        # Violation counter for end_session_after_n_fails support
        self._violation_count: int = 0
        # When a text message is blocked, hold the guardrail reason so the next
        # response.create can be rewritten to include the failure context.
        self._pending_guardrail_message: str | None = None
        self._held_spoken_text = io.StringIO()
        self._held_spoken_text_bytes = 0
        self._replayed_client_messages: tuple[str, ...] = ()
        # Track whether session.created has already been sent to the client
        # (e.g. synthetic event in deferred setup mode).
        self.session_created_sent_to_client: bool = False
        # Track whether we have already sent the guardrail turn-detection update
        # that disables provider auto-response for transcription guardrails.
        self._guardrail_turn_detection_update_sent: bool = False
        self._session_gate_sent: bool = False
        self._guardrail_cancel_event_ids: frozenset[str] = frozenset()
        # Deferred Gemini Live setup: Pipecat may stream audio before session.update.
        # Buffer client audio until the backend acknowledges setup (setupComplete).
        self._backend_setup_complete: bool = provider_config is None or provider_config.requires_session_configuration()
        self._flushing_pending_messages_until_setup: bool = False
        self._pending_messages_until_setup: list[str] = []
        self._pending_messages_byte_total: int = 0
        # Gemini Live rejects a follow-up BidiGenerateContentSetup once any
        # content (realtimeInput / clientContent / toolResponse) has been sent.
        self._content_sent_after_setup: bool = False
        self._held_session_update: Mapping[str, object] | None = None
        self._applied_session_fields: Mapping[str, object] | None = None
        self._held_session_update_bytes: int = 0
        self._unscreened_audio_refused: bool = False
        # Whether this is a transcription-only session (session.type == "transcription",
        # e.g. gpt-realtime-whisper). Such sessions must not be sent response.create and
        # their input_audio_transcription.completed usage drives duration-based cost.
        self._force_transcription_model = force_transcription_model
        self._is_transcription_session: bool = force_transcription_model is not None
        self._bound_nested_transcription_model: str | None = None
        # Optional per-provider GA event normalizer (e.g. XAIRealtimeNormalizer).
        self._event_normalizer = event_normalizer
        self._gate_turn_detection: Final[_TurnDetectionGate] = (
            _turn_detection_with_auto_response_off if event_normalizer is None else event_normalizer.gate_turn_detection
        )
        self._deletes_conversation_items: Final = (
            event_normalizer is None or event_normalizer.deletes_conversation_items
        )
        self._usage_meter = usage_meter

    @property
    def _session_created_sent_to_client(self) -> bool:
        return self.session_created_sent_to_client

    @_session_created_sent_to_client.setter
    def _session_created_sent_to_client(self, value: bool) -> None:
        self.session_created_sent_to_client = value

    # Per-connection caps for pre-setup audio frames (message count + total bytes).
    _MAX_BUFFERED_MESSAGES: int = 200
    _MAX_BUFFERED_BYTES: int = 10 * 1024 * 1024  # 10 MB

    _SESSION_EVENT_TYPES = frozenset(["session.created", "session.updated"])
    _RESPONSE_EVENT_TYPES: Final = frozenset(("response.created", "response.done"))
    _CLIENT_AUDIO_BUFFER_TYPES = frozenset(
        [
            "input_audio_buffer.append",
            "input_audio_buffer.commit",
            "input_audio_buffer.clear",
            "input_audio_buffer.end",
        ]
    )
    _CLIENT_AUDIO_BUFFER_COMMIT_TYPES = frozenset(["input_audio_buffer.commit", "input_audio_buffer.end"])
    _CLIENT_CONTENT_TYPES = frozenset(
        [
            "conversation.item.create",
            "response.create",
            "input_audio_buffer.append",
            "input_audio_buffer.commit",
            "input_audio_buffer.end",
        ]
    )
    _HELD_CONTENT_TYPES: Final = frozenset(["conversation.item.create", "input_audio_buffer.append"])
    _DEFERRED_SETUP_HELD_CONTENT_TYPES: Final = frozenset(["conversation.item.create"])
    _AUDIO_FORMAT_MAP: dict[str, dict[str, str | int]] = {
        "pcm16": {"type": "audio/pcm", "rate": 24000},
        "g711_ulaw": {"type": "audio/pcmu"},
        "g711_alaw": {"type": "audio/pcma"},
    }
    # GA name → beta name (when client WebSocket includes OpenAI-Beta: realtime=v1)
    _GA_TO_BETA_EVENT_TYPES: dict[str, str] = {
        "conversation.item.added": "conversation.item.created",
        "response.output_text.delta": "response.text.delta",
        "response.output_audio.delta": "response.audio.delta",
        "response.output_audio_transcript.delta": "response.audio_transcript.delta",
        "response.output_text.done": "response.text.done",
        "response.output_audio.done": "response.audio.done",
        "response.output_audio_transcript.done": "response.audio_transcript.done",
    }
    _GA_TO_BETA_CONTENT_TYPES: dict[str, str] = {
        "output_text": "text",
        "output_audio": "audio",
    }

    def _should_store_message(
        self,
        message_obj: object,
    ) -> bool:
        _msg_type: Final = subscript(message_obj, "type") if json_contains(message_obj, "type") else None
        if self.logged_real_time_event_types == "*":
            return True
        if isinstance(_msg_type, str) and _msg_type in self.logged_real_time_event_types:
            return True
        return False

    @classmethod
    def _logged_event_record_type(cls, event_type: object) -> Callable[..., Mapping[str, object]]:
        if event_type in cls._SESSION_EVENT_TYPES:
            return OpenAIRealtimeStreamSessionEvents
        return OpenAIRealtimeStreamResponseBaseObject

    def store_message(self, message: str | bytes | dict[str, object] | OpenAIRealtimeEvents):
        """Store message in list"""
        if isinstance(message, bytes):
            message = message.decode("utf-8")
        message_obj: Final = _DECODED_JSON.validate_python(
            message if isinstance(message, dict) else json.loads(message)
        )
        message_fields: Final = as_str_mapping(message_obj)
        if message_fields is not None:
            self._collect_tool_calls_from_response_done(message_fields)
        if not self._should_store_message(message_obj):
            if message_fields is not None and (characters := realtime_speech_characters(message_fields)):
                self.messages.append({"type": "response.done", "response": {"usage": {"input_characters": characters}}})
            return
        try:
            fields: Final = decoded_json_object(message_obj)
            typed_obj: Final = self._logged_event_record_type(fields.get("type", ""))(**fields)
        except Exception as e:
            verbose_logger.debug("Error parsing message for logging: %s", e)
            self.messages.append(message_obj)
            return
        self.messages.append(typed_obj)

    def _collect_user_input_from_client_event(self, message: str | dict) -> None:
        """Extract user text content from client WebSocket events for spend logging."""
        try:
            if isinstance(message, str):
                msg_obj = _DECODED_JSON.validate_python(json.loads(message))
            elif isinstance(message, dict):
                msg_obj = message
            else:
                return
            if not isinstance(msg_obj, dict):
                return

            msg_type: Final = msg_obj.get("type", "")

            if msg_type == "conversation.item.create":
                item: Final = msg_obj.get("item", {})
                if item.get("role") == "user":
                    content_list: Final = item.get("content", [])
                    for content in content_list:
                        if isinstance(content, dict) and content.get("type") == "input_text":
                            text = content.get("text", "")
                            if text:
                                self.input_messages.append({"role": "user", "content": text})
            elif msg_type == "session.update":
                session: Final = msg_obj.get("session", {})
                instructions: Final = session.get("instructions", "")
                if instructions:
                    self.input_messages.append({"role": "system", "content": instructions})
                tools: Final = session.get("tools")
                if tools and isinstance(tools, list):
                    self.session_tools = tools
                verbose_logger.debug("Realtime session.type: %s", session.get("type"))
        except (json.JSONDecodeError, AttributeError, TypeError):
            pass

    def _collect_user_input_from_backend_event(self, event_obj: Mapping[str, object]) -> None:
        """Extract user voice transcription from backend events for spend logging."""
        try:
            event_type: Final = event_obj.get("type", "")
            if event_type == "conversation.item.input_audio_transcription.completed":
                transcript: Final = cast(str, event_obj.get("transcript", ""))
                if transcript:
                    self.input_messages.append({"role": "user", "content": transcript})
        except (AttributeError, TypeError):
            pass

    def _detect_transcription_session_from_backend(self, event_obj: Mapping[str, object]) -> None:
        """Flag transcription-only sessions from backend session events."""
        match event_obj:
            case {"type": "transcription_session.created" | "transcription_session.updated"}:
                self._is_transcription_session = True
            case {"type": "session.created" | "session.updated", "session": {"type": "transcription"}}:
                self._is_transcription_session = True
            case _:
                return

    async def send_synthetic_session_created(self, event: Mapping[str, object]) -> None:
        event_obj: Final = dict(event)
        event_str: Final = json.dumps(event_obj)
        self.store_message(event_str)
        self._detect_transcription_session_from_backend(event_obj)
        await self.websocket.send_text(event_str)
        self.session_created_sent_to_client = True
        verbose_logger.debug("Sent synthetic session.created to client to unblock connection")

    def _capture_transcription_usage(self, event_obj: Mapping[str, object]) -> None:
        """
        Append a usage-only transcription completed event to the logged results so
        the cost calculator can bill it by audio duration. The default logged event
        types exclude this event, so it is captured here directly for transcription
        sessions rather than widening logging for every realtime session. Only the
        type and usage are kept — the transcript is already captured separately in
        input_messages, so it is not duplicated into the response log here.
        """
        try:
            usage: Final = as_str_mapping(event_obj.get("usage"))
            if usage is None:
                return
            # If this event type is already captured by store_message (e.g. the user
            # logs all realtime events), don't append a second copy.
            if self._should_store_message(event_obj):
                return
            self.messages.append(
                {
                    "type": "conversation.item.input_audio_transcription.completed",
                    "usage": usage,
                }
            )
        except (AttributeError, TypeError):
            pass

    def _flush_unbilled_session_usage(self) -> tuple[Mapping[str, object], ...]:
        if self.provider_config is None:
            return ()
        unbilled_response: Final = self.provider_config.unbilled_response_on_session_close(self.model)
        if unbilled_response is not None:
            self.store_message(unbilled_response)
        flushed_response: Final = () if unbilled_response is None else (unbilled_response,)
        usage: Final = self.provider_config.unbilled_usage_on_session_close(self.model)
        if usage is None:
            return flushed_response
        flush_event: Final = (
            cast(  # cast-ok: usage-only partial event, the same shape _capture_transcription_usage logs
                OpenAIRealtimeEvents,
                {
                    "type": "conversation.item.input_audio_transcription.completed",
                    "usage": usage,
                },
            )
        )
        self.store_message(flush_event)
        self._capture_transcription_usage(flush_event)
        return (*flushed_response, flush_event)

    def _collect_tool_calls_from_response_done(self, event_obj: Mapping[str, object] | OpenAIRealtimeEvents) -> None:
        """Extract function_call items from response.done events for spend logging."""
        try:
            if event_obj.get("type") != "response.done":
                return
            response: Final = cast(_ResponseDoneBody, event_obj.get("response", {}))
            item: Mapping[str, object]
            for item in response.get("output", []):
                if item.get("type") == "function_call":
                    self.tool_calls.append(
                        {
                            "id": item.get("call_id", ""),
                            "type": "function",
                            "function": {
                                "name": item.get("name", ""),
                                "arguments": item.get("arguments", "{}"),
                            },
                        }
                    )
        except (AttributeError, TypeError):
            pass

    def store_input(self, message: str | dict):
        """Store input message"""
        self.input_message = message if isinstance(message, dict) else {}
        self._collect_user_input_from_client_event(message)
        if self.logging_obj:
            self.logging_obj.pre_call(input=message, api_key="")

    async def log_messages(self):
        """Log messages in list"""
        self._finalize_translation_usage()
        if self.logging_obj:
            if self._usage_meter is not None:
                self.logging_obj.model_call_details[REALTIME_METERED_USAGE_KEY] = self._usage_meter.snapshot()
            if self.provider_config is not None:
                self.logging_obj.model_call_details[REALTIME_TRANSCRIPTION_ADDON_MODELS_KEY] = (
                    self.provider_config.transcription_addon_pricing_models()
                )
            if self.input_messages:
                self.logging_obj.model_call_details["messages"] = self.input_messages
            if self.session_tools or self.tool_calls:
                self.logging_obj.model_call_details["realtime_tools"] = self.session_tools
                self.logging_obj.model_call_details["realtime_tool_calls"] = self.tool_calls
            # Route through the bounded logging worker (per-coroutine timeout +
            # concurrency cap) instead of a bare create_task, so a slow callback
            # can't leave suspended tasks pinning each call's response in memory.
            self._logging_worker.ensure_initialized_and_enqueue(
                self.logging_obj.dispatch_success_handlers(self.messages, prefer_async_handlers=True)
            )
            self.logging_obj.model_call_details[REALTIME_SESSION_SUCCESS_LOGGED_KEY] = True

    def _capture_translation_output_audio(self, event_obj: Mapping[str, object]) -> None:
        if not self._is_translation_session:
            return
        if event_obj.get("type") == "session.closed":
            if self._call_closed_at is None:
                self._call_closed_at = self._clock()
            usage: Final = as_str_mapping(event_obj.get("usage"))
            output_seconds: Final = (
                normalized_audio_duration_seconds(usage.get("output_seconds")) if usage is not None else None
            )
            reported_input_seconds: Final = (
                normalized_audio_duration_seconds(usage.get("input_seconds")) if usage is not None else None
            )
            input_seconds: Final = (
                reported_input_seconds
                if reported_input_seconds is not None
                else self._translation_input_seconds or None
            )
            synthetic_output_seconds: Final = self._translation_output_seconds or None
            resolved_output_seconds: Final = output_seconds if output_seconds is not None else synthetic_output_seconds
            if input_seconds is not None or resolved_output_seconds is not None:
                if self._should_store_message(event_obj):
                    supplemental_usage: Final = OpenAIRealtimeTranslationDurationUsage(
                        type="duration",
                        input_seconds=float(input_seconds or 0.0) if reported_input_seconds is None else 0.0,
                        output_seconds=float(synthetic_output_seconds or 0.0) if output_seconds is None else 0.0,
                    )
                    if (
                        supplemental_usage.get("input_seconds", 0.0) > 0
                        or supplemental_usage.get("output_seconds", 0.0) > 0
                    ):
                        self.messages.append(
                            OpenAIRealtimeTranslationClosedEvent(
                                type="session.closed",
                                usage=supplemental_usage,
                            )
                        )
                else:
                    normalized_usage: Final = (
                        OpenAIRealtimeTranslationDurationUsage(
                            type="duration",
                            input_seconds=input_seconds,
                            output_seconds=float(resolved_output_seconds or 0.0),
                        )
                        if input_seconds is not None
                        else OpenAIRealtimeTranslationDurationUsage(
                            type="duration", output_seconds=float(resolved_output_seconds or 0.0)
                        )
                    )
                    self.messages.append(
                        OpenAIRealtimeTranslationClosedEvent(type="session.closed", usage=normalized_usage)
                    )
                self._translation_usage_finalized = True
            return
        self._capture_translation_audio_formats(event_obj)
        if event_obj.get("type") not in (
            "session.output_audio.delta",
            "response.output_audio.delta",
            "response.audio.delta",
        ):
            return
        delta: Final = event_obj.get("delta")
        if not isinstance(delta, str):
            return
        try:
            decoded: Final = base64.b64decode(delta, validate=True)
        except (ValueError, TypeError):
            return
        self._translation_output_seconds += len(decoded) / self._translation_output_bytes_per_second

    def _capture_translation_input_audio(self, message: str) -> None:
        if not self._is_translation_session:
            return
        try:
            event: Final = _decode_json_object(message)
        except (json.JSONDecodeError, TypeError):
            return
        if event.get("type") != "session.input_audio_buffer.append" or not isinstance(audio := event.get("audio"), str):
            return
        try:
            decoded: Final = base64.b64decode(audio, validate=True)
        except (ValueError, TypeError):
            return
        self._translation_input_seconds += len(decoded) / self._translation_input_bytes_per_second

    def _capture_translation_audio_formats(self, event_obj: Mapping[str, object]) -> None:
        if event_obj.get("type") not in ("session.created", "session.updated"):
            return
        session: Final = as_str_mapping(event_obj.get("session"))
        if session is None:
            return
        audio: Final = as_str_mapping(session.get("audio"))
        if audio is None:
            return
        for direction, raw_configuration in (("input", audio.get("input")), ("output", audio.get("output"))):
            if (configuration := as_str_mapping(raw_configuration)) is None:
                continue
            try:
                if (
                    bytes_per_second := _translation_audio_bytes_per_second(
                        _translation_audio_format_adapter().validate_python(configuration.get("format"))
                    )
                ) is None:
                    continue
            except ValidationError:
                continue
            if direction == "input":
                self._translation_input_bytes_per_second = bytes_per_second
            else:
                self._translation_output_bytes_per_second = bytes_per_second

    def _finalize_translation_usage(self) -> None:
        if self._translation_usage_finalized:
            return
        for event in self.messages:
            if require_get(event).get("type") != "session.closed":
                continue
            if (
                event_usage := as_str_mapping(require_get(event).get("usage"))
            ) is not None and normalized_audio_duration_seconds(event_usage.get("output_seconds")) is not None:
                self._translation_usage_finalized = True
                return
        if self._listens_only and self._is_translation_session:
            # A call the proxy only listens to sends its audio past the proxy and the provider reports no usage,
            # and a microphone track sends audio for as long as the call runs.
            ended_at: Final = self._clock() if self._call_closed_at is None else self._call_closed_at
            self._translation_input_seconds = max(ended_at - self._joined_at, 0.0)
        if self._translation_output_seconds == 0 and self._translation_input_seconds == 0:
            return
        synthetic_usage: Final = (
            OpenAIRealtimeTranslationDurationUsage(
                type="duration",
                input_seconds=self._translation_input_seconds,
                output_seconds=self._translation_output_seconds,
            )
            if self._translation_input_seconds > 0
            else OpenAIRealtimeTranslationDurationUsage(
                type="duration", output_seconds=self._translation_output_seconds
            )
        )
        self.messages.append(OpenAIRealtimeTranslationClosedEvent(type="session.closed", usage=synthetic_usage))
        self._translation_usage_finalized = True

    async def _send_to_backend(self, message: str) -> bool:
        if self._awaiting_setup_complete:
            await self._hold_client_content_until_setup_complete(message)
            return False
        return await self._forward_to_backend(message)

    async def _forward_to_backend(self, message: str) -> bool:
        """Send a message to the backend WebSocket.

        If a provider_config is set the message is first passed through
        transform_realtime_request so that provider-specific translation
        (e.g. dropping session.update for Vertex AI) is applied even for
        guardrail-injected messages.

        Returns True if at least one message was actually delivered to the
        backend, False if the provider transformation produced no output and
        the message was effectively dropped.
        """
        from litellm.proxy._types import ProxyException

        try:
            authorized_message: Final = await self._apply_nested_transcription_model_policy(message)
        except ProxyException as denied:
            denial_message: Final = redact_internal_details_from_client_message(denied.message)
            try:
                await self.websocket.send_text(realtime_error_event(denial_message, error_type="permission_error"))
            finally:
                await self.websocket.close(
                    code=1008,
                    reason=websocket_close_reason(
                        denial_message, fallback="Nested transcription model is not authorized"
                    ),
                )
            return False
        if self.provider_config:
            self._record_accepted_session_update(authorized_message)
            transformed: Final = self.provider_config.transform_realtime_request(
                authorized_message, self.model, self.session_configuration_request
            )
            sent = False
            for msg in transformed:
                if isinstance(msg, bytes):
                    await self.provider_config.pace_backend_send(msg)
                    await self.backend_ws.send(msg)
                    self._content_sent_after_setup = True
                    sent = True
                    continue
                try:
                    msg_obj = as_str_mapping(_decode_json(msg))
                except (json.JSONDecodeError, TypeError):
                    msg_obj = None
                if isinstance(msg_obj, dict) and self.provider_config.is_setup_message(msg_obj):
                    if self._content_sent_after_setup:
                        verbose_logger.debug("Dropping follow-up setup after content was already sent to backend")
                        continue
                    msg = self.maybe_inject_guardrail_auto_response_disable(msg)
                    await self.backend_ws.send(msg)
                    self._cache_session_configuration_request(msg)
                    self._awaiting_setup_complete = self.provider_config.setup_must_complete_before_content(msg_obj)
                    sent = True
                else:
                    is_content_message = isinstance(msg_obj, dict) and self.provider_config.is_content_message(msg_obj)
                    # Send first, then mutate state, so a failed send leaves both
                    # ``session_configuration_request`` and
                    # ``_content_sent_after_setup`` untouched. Caching or marking
                    # content before send would leave the session believing the
                    # backend received a setup/content frame it never got, causing
                    # subsequent client session.update messages to be dropped.
                    await self.backend_ws.send(msg)
                    self._cache_session_configuration_request(msg)
                    if is_content_message:
                        self._content_sent_after_setup = True
                    sent = True
            if sent:
                self._capture_translation_input_audio(authorized_message)
            return sent
        await self.backend_ws.send(authorized_message)
        if self._usage_meter is not None:
            sent_event: Final = self._parse_backend_event(authorized_message)
            if sent_event is not None:
                self._usage_meter.observe_client_event(sent_event)
        self._capture_translation_input_audio(authorized_message)
        return True

    async def _apply_nested_transcription_model_policy(self, message: str) -> str:
        if self._force_transcription_model is not None:
            return self._enforce_transcription_session_model(message)
        if self._is_translation_session:
            return await self._enforce_translation_nested_transcription_model(message)
        return message

    def _record_accepted_session_update(self, message: str) -> None:
        if self.provider_config is None or "session.update" not in message:
            return
        session: Final = as_str_mapping((self._session_update_message_obj(message) or {}).get("session"))
        if session is not None:
            self.provider_config.record_accepted_session_update(session)

    def _session_update_message_obj(self, message: str) -> Mapping[str, object] | None:
        try:
            message_obj: Final = _decode_json_object(message)
        except (json.JSONDecodeError, TypeError):
            return None
        if message_obj.get("type") not in (
            "session.update",
            "transcription_session.update",
        ):
            return None
        return message_obj

    def _nested_transcription_models_from_session(
        self,
        session: Mapping[str, object],
    ) -> tuple[str, ...]:
        audio: Final = as_str_mapping(session.get("audio"))
        audio_input: Final = as_str_mapping(audio.get("input")) if audio is not None else None
        nested_transcription: Final = audio_input.get("transcription") if audio_input is not None else None
        nested_model: Final = self._transcription_model_value(nested_transcription)
        flat_model: Final = self._transcription_model_value(session.get("input_audio_transcription"))
        return tuple(dict.fromkeys(model for model in (nested_model, flat_model) if model is not None))

    def _transcription_model_value(self, transcription_config: object) -> str | None:
        if (fields := as_str_mapping(transcription_config)) is None:
            return None
        model: Final = fields.get("model")
        if isinstance(model, str) and model:
            return model
        return None

    def _rewrite_session_update_transcription_model(self, message: str, authorized_model: str) -> str:
        message_obj: Final = self._session_update_message_obj(message)
        if message_obj is None:
            return message
        session: Final = as_str_mapping(message_obj.get("session"))
        if session is None:
            return message
        transcription: Final = as_str_mapping(session.get("input_audio_transcription"))
        rewrite_flat: Final = transcription is not None and transcription.get("model") != authorized_model
        audio: Final = as_str_mapping(session.get("audio"))
        audio_input: Final = as_str_mapping(audio.get("input")) if audio is not None else None
        nested_transcription: Final = (
            as_str_mapping(audio_input.get("transcription")) if audio_input is not None else None
        )
        rewrite_nested: Final = (
            nested_transcription is not None and nested_transcription.get("model") != authorized_model
        )
        if not rewrite_flat and not rewrite_nested:
            return message
        updated_session: Final = {
            **session,
            **(
                {"input_audio_transcription": {**transcription, "model": authorized_model}}
                if transcription is not None and rewrite_flat
                else {}
            ),
            **(
                {
                    "audio": {
                        **audio,
                        "input": {**audio_input, "transcription": {**nested_transcription, "model": authorized_model}},
                    }
                }
                if audio is not None and audio_input is not None and nested_transcription is not None and rewrite_nested
                else {}
            ),
        }
        return json.dumps({**message_obj, "session": updated_session})

    def _builds_setup_lazily(self) -> bool:
        if self.provider_config is None:
            return False
        return self.provider_config.builds_setup_from_session_update()

    def _holds_session_updates_until_first_content(self) -> bool:
        return self.session_configuration_request is None and self._builds_setup_lazily()

    def _is_update_the_provider_never_applies(self, client_event: Mapping[str, object]) -> bool:
        if client_event.get("type") != "session.update":
            return False
        if self._builds_setup_lazily():
            return self.session_configuration_request is not None or self._provider_refuses_forwarded(client_event)
        return self._refuses_session_update is not None and self._provider_refuses_forwarded(client_event)

    def _provider_refuses_forwarded(self, client_event: Mapping[str, object]) -> bool:
        """An update the relay cannot rewrite is refused only by the setup check the relay runs on it as sent"""
        try:
            forwarded: Final = _session_update_fields(self._forwarded_session_update(client_event)[0])
            return (
                self._refuses_session_update is not None and self._refuses_session_update(forwarded)
            ) or self._setup_update_rejection(forwarded) is not None
        except (AttributeError, TypeError):
            return self._setup_update_rejection(_session_update_fields(client_event)) is not None

    def _forwarded_session_update(self, client_event: Mapping[str, object]) -> tuple[Mapping[str, object], bool]:
        """The session.update as the backend gets it, and whether it carries the first guardrail turn_detection gate.

        The gate goes in before the GA remap so the injected ``create_response`` rides along with any client
        turn_detection fields into the nested ``audio.input.turn_detection`` path. Any later client turn_detection
        gets ``create_response`` forced off too, so a later update cannot re-enable VAD auto-response. A later update
        with no turn_detection is forwarded as is: OpenAI keeps the earlier disable for an unset field, and xAI falls
        back to its manual default, which never auto-responds.
        """
        gated_first: Final = (
            _gate_session_update(
                client_event.get("session", _EMPTY_SESSION), self._gate_turn_detection, inject_gate_when_absent=True
            )
            if self._injects_first_turn_detection_gate()
            else None
        )
        gated: Final = (
            gated_first
            if gated_first is not None or not self._should_disable_vad_auto_response()
            else _gate_session_update(
                client_event.get("session"), self._gate_turn_detection, inject_gate_when_absent=False
            )
        )
        gated_event: Final = client_event if gated is None else {**client_event, "session": gated}
        return self._with_patched_session(self._with_ga_session(gated_event)), gated_first is not None

    def _injects_first_turn_detection_gate(self) -> bool:
        return (
            self.session_configuration_request is None
            and self._held_session_update is None
            and not self._guardrail_turn_detection_update_sent
            and self._should_disable_vad_auto_response()
        )

    def _with_ga_session(self, client_event: Mapping[str, object]) -> Mapping[str, object]:
        if self._backend_uses_beta_protocol:
            return client_event
        session: Final = as_str_mapping(client_event.get("session", {}))
        if not isinstance(session, dict):
            return client_event
        ga_session: Final = _SESSION_FIELDS.validate_python(
            self._remap_beta_session_to_ga(
                session, all_beta_fields=self._remaps_all_beta_fields_to_ga, drop_temperature=self._drop_params
            )
        )
        return {**client_event, "session": without(ga_session, "type") if self._is_translation_session else ga_session}

    def _with_patched_session(self, client_event: Mapping[str, object]) -> Mapping[str, object]:
        normalizer: Final = self._event_normalizer
        session: Final = as_str_mapping(client_event.get("session"))
        if not normalizer or not isinstance(session, dict):
            return client_event
        return {**client_event, "session": normalizer.patch_outgoing_session(session)}

    def _setup_update_rejection(self, update: Mapping[str, object]) -> RealtimeSessionUpdateRejection | None:
        provider_config: Final = self.provider_config
        if provider_config is None or not provider_config.builds_setup_from_session_update():
            return None
        return provider_config.setup_session_update_rejection(
            self.model, update, setup_sent=self.session_configuration_request is not None
        )

    async def _rejected_setup_session_update(self, message: str) -> bool:
        provider_config: Final = self.provider_config
        if provider_config is None or not provider_config.builds_setup_from_session_update():
            return False
        client_event: Final = _decode_json_object(message)
        update: Final = _session_update_fields(client_event)
        if await self._refused_unbuildable_session_update(provider_config, client_event, update):
            return True
        if self._leaves_applied_setup_unchanged(update):
            provider_config.record_accepted_session_update(update)
            await self._acknowledge_session_setup(self._applied_session_fields or _NO_SESSION_FIELDS)
            return True
        rejection: Final = self._setup_update_rejection(update)
        if rejection is None:
            return False
        await self.websocket.send_text(json.dumps(rejection.error_event(client_event.get("event_id"))))
        return True

    async def _refused_unbuildable_session_update(
        self, provider_config: BaseRealtimeConfig, client_event: Mapping[str, object], update: Mapping[str, object]
    ) -> bool:
        unbuildable: Final = await asyncio.to_thread(provider_config.unbuildable_session_update_rejection, update)
        if unbuildable is None:
            return False
        await self.websocket.send_text(json.dumps(unbuildable.error_event(client_event.get("event_id"))))
        return True

    async def _refused_buffered_session_update(self, message: str) -> bool:
        provider_config: Final = self.provider_config
        if provider_config is None:
            return False
        try:
            client_event: Final = _decode_json_object(message)
        except (json.JSONDecodeError, TypeError):
            return False
        session: Final = client_event.get("session")
        if client_event.get("type") != "session.update" or not isinstance(session, Mapping):
            return False
        return await self._refused_unbuildable_session_update(
            provider_config, client_event, _SESSION_FIELDS.validate_python(session)
        )

    def _held_session_update_message(self) -> str:
        return _session_update_frame(self._held_session_update or _NO_SESSION_FIELDS)

    async def _hold_session_update(self, message: str) -> None:
        client_event: Final = _decode_json(message)
        if self._held_session_update_bytes + len(message.encode("utf-8")) > RealTimeStreaming._MAX_BUFFERED_BYTES:
            await self.websocket.send_text(
                json.dumps(
                    _HELD_SESSION_UPDATE_TOO_LARGE.error_event(decoded_json_object(client_event).get("event_id"))
                )
            )
            return
        session: Final = decoded_json_object(client_event).get("session")
        update: Final = _SESSION_FIELDS.validate_python(session) if isinstance(session, Mapping) else _NO_SESSION_FIELDS
        held: Final = _merge_session_fields(self._held_session_update or _NO_SESSION_FIELDS, update)
        self._held_session_update = held
        self._held_session_update_bytes = len(_session_update_frame(held).encode("utf-8"))
        await self._acknowledge_session_setup(held)

    def _setup_preview(self, session: Mapping[str, object]) -> str | None:
        if self.provider_config is None:
            return None
        preview: Final = self.provider_config.transform_realtime_request(
            _session_update_frame(session), self.model, None
        )
        return next(
            (frame for frame in preview if isinstance(frame, str) and json_contains(_decode_json(frame), "setup")), None
        )

    def _leaves_applied_setup_unchanged(self, update: Mapping[str, object]) -> bool:
        applied: Final = self._applied_session_fields
        if self.session_configuration_request is None or applied is None:
            return False
        applied_setup: Final = self._setup_preview(applied)
        merged_setup: Final = self._setup_preview(_merge_session_fields(applied, update))
        return (
            applied_setup is not None
            and merged_setup is not None
            and _decode_json(applied_setup) == _decode_json(merged_setup)
        )

    async def _acknowledge_session_setup(self, session: Mapping[str, object]) -> None:
        if self.provider_config is None:
            return
        setup: Final = self._setup_preview(session)
        if setup is None:
            return
        acknowledged: Final = self.provider_config.transform_session_created_event(
            self.model, str(self.logging_obj.litellm_trace_id), setup
        )
        if acknowledged is None:
            return
        event: Final[Mapping[str, object]] = {**acknowledged, "type": "session.updated"}
        event_str: Final = json.dumps(event)
        self.store_message(event_str)
        await self._send_event_to_client(event, event_str)

    async def _send_held_session_update_as_setup(self) -> None:
        held: Final = self._held_session_update
        if held is None:
            return
        message: Final = self._held_session_update_message()
        self._held_session_update = None
        self._held_session_update_bytes = 0
        if await self._send_to_backend(message):
            self._applied_session_fields = held
            await self._send_held_client_content()

    def _holds_client_content(self, msg_type: object, message: str) -> bool:
        held_types: Final = (
            RealTimeStreaming._DEFERRED_SETUP_HELD_CONTENT_TYPES
            if self._uses_deferred_backend_setup()
            else RealTimeStreaming._HELD_CONTENT_TYPES
        )
        return (
            msg_type in held_types
            and self._held_session_update is not None
            and self._holds_session_updates_until_first_content()
            and not self._pending_messages_until_setup
            and len(self._held_client_content) < RealTimeStreaming._MAX_BUFFERED_MESSAGES
            and self._held_client_content_bytes + len(message.encode("utf-8")) <= RealTimeStreaming._MAX_BUFFERED_BYTES
        )

    async def _hold_client_content_until_setup_complete(self, message: str) -> None:
        if (
            len(self._held_client_content) >= RealTimeStreaming._MAX_BUFFERED_MESSAGES
            or self._held_client_content_bytes + len(message.encode("utf-8")) > RealTimeStreaming._MAX_BUFFERED_BYTES
        ):
            await self.websocket.send_text(
                realtime_error_event(
                    "The session is still being set up and its buffer is full, so this message was not sent. "
                    "Retry after session.updated",
                    error_type="invalid_request_error",
                )
            )
            return
        self._hold_client_content(message)

    def _hold_client_content(self, message: str) -> None:
        if self._held_client_content_deadline is None:
            self._held_client_content_deadline = self._clock() + self._lazy_setup_content_grace_seconds
        self._held_client_content = (*self._held_client_content, message)
        self._held_client_content_bytes += len(message.encode("utf-8"))

    async def _release_content_held_for_setup_complete(self) -> None:
        """Frames that arrive while these are being sent queue up behind them,
        so the gate only opens once nothing is left to send."""
        while self._held_client_content:
            for message in self._take_held_client_content():
                await self._forward_unless_refused(message)
        self._awaiting_setup_complete = False

    async def _forward_unless_refused(self, message: str) -> bool:
        try:
            return await self._forward_to_backend(message)
        except RealtimeClientEventRefusedError as e:
            await self.websocket.send_text(realtime_error_event(str(e), error_type="invalid_request_error"))
            return False

    def _take_held_client_content(self) -> Sequence[str]:
        held: Final = self._collapse_buffered_audio_messages(list(self._held_client_content))
        self._held_client_content = ()
        self._held_client_content_bytes = 0
        self._held_client_content_deadline = None
        return held

    async def _send_held_client_content(self) -> None:
        held: Final = self._held_client_content
        self._held_client_content = ()
        self._held_client_content_bytes = 0
        self._held_client_content_deadline = None
        for message in held:
            await self._send_client_message_to_backend(message)

    async def _send_client_message_to_backend(self, message: str) -> bool:
        try:
            return await self._send_to_backend(message)
        except RealtimeTranscriptionProtocolError as e:
            await self.websocket.send_text(realtime_error_event(str(e), error_type="invalid_request_error"))
            if self._uses_deferred_backend_setup() and not isinstance(e, RealtimeClientEventRefusedError):
                await self._close_client(CLIENT_MESSAGE_RELAY_FAILED_CLOSE, notify=False)
                raise
            return False

    def _setup_deadline(self) -> float:
        content_deadline: Final = self._held_client_content_deadline
        return (
            self._lazy_setup_deadline if content_deadline is None else min(self._lazy_setup_deadline, content_deadline)
        )

    async def _send_setup_before_content(self, msg_type: object) -> None:
        if self._holds_session_updates_until_first_content():
            await self._send_held_session_update_as_setup()
        await self._send_default_setup_before_first_client_message(msg_type)

    async def _receive_client_message_before_setup_deadline(self) -> str | None:
        if not self._holds_session_updates_until_first_content():
            return await self._receive_client_message()
        receive: Final = asyncio.ensure_future(self._receive_client_message())
        try:
            done, _ = await asyncio.wait((receive,), timeout=self._setup_deadline() - self._clock())
            if not done:
                await self._send_setup_before_content(None)
            return await receive
        finally:
            receive.cancel()

    async def _send_default_setup_before_first_client_message(self, msg_type: object) -> None:
        if self.session_configuration_request is not None or self.provider_config is None:
            return
        if msg_type == "session.update" or (
            self._uses_deferred_backend_setup()
            and (msg_type in RealTimeStreaming._CLIENT_AUDIO_BUFFER_TYPES or self._pending_messages_until_setup)
        ):
            return
        default_setup: Final = self.provider_config.session_configuration_request(self.model)
        if not default_setup:
            return
        setup: Final = self.maybe_inject_guardrail_auto_response_disable(default_setup)
        await self.backend_ws.send(setup)
        self._cache_session_configuration_request(setup)
        self._applied_session_fields = _NO_SESSION_FIELDS
        await self._send_held_client_content()

    def _enforce_transcription_session_model(self, message: str) -> str:
        """Force client transcription session updates to the authorized model.

        `/v1/realtime?intent=transcription` may intentionally omit `model` from
        the upstream URL for Azure compatibility, but the proxy still authorizes
        a resolved LiteLLM model before opening the backend websocket. If a
        client later sends a transcription `session.update`, any model embedded
        in that update must be rewritten to the same authorized model instead of
        allowing a post-auth model/deployment switch.

        Normal realtime sessions keep their independent nested transcription
        model behavior because `_force_transcription_model` is only set for
        transcription-intent websocket routes.
        """
        if self._force_transcription_model is None:
            return message

        message_obj: Final = self._session_update_message_obj(message)
        if message_obj is None:
            return message
        session: Final = as_str_mapping(message_obj.get("session"))
        if session is not None and session.get("type") == "transcription":
            self._is_transcription_session = True
        return self._rewrite_session_update_transcription_model(message, self._force_transcription_model)

    async def _enforce_translation_nested_transcription_model(self, message: str) -> str:
        message_obj: Final = self._session_update_message_obj(message)
        session: Final = as_str_mapping(message_obj.get("session")) if message_obj is not None else None
        bound_model: Final = self._bound_nested_transcription_model
        requested_models: Final = (
            tuple(model for model in self._nested_transcription_models_from_session(session) if model != bound_model)
            if session is not None
            else ()
        )
        if not requested_models:
            return (
                message
                if bound_model is None
                else self._rewrite_session_update_transcription_model(message, bound_model)
            )

        valid_token: Final = self.user_api_key_dict

        from litellm.proxy._types import UserAPIKeyAuth
        from litellm.proxy.auth.auth_checks import can_key_call_resolved_model
        from litellm.proxy.proxy_server import llm_model_list, llm_router
        from litellm.proxy.realtime_endpoints.endpoints import nested_transcription_upstream_model

        if not isinstance(valid_token, UserAPIKeyAuth):
            return message

        for requested_model in requested_models:
            await can_key_call_resolved_model(
                model=requested_model,
                valid_token=valid_token,
                llm_model_list=llm_model_list,
                llm_router=llm_router,
            )
        upstream_model: Final = nested_transcription_upstream_model(
            requested_models[0], valid_token.team_id, llm_router
        )
        self._bound_nested_transcription_model = upstream_model
        return self._rewrite_session_update_transcription_model(message, upstream_model)

    def _uses_deferred_backend_setup(self) -> bool:
        """True when setup is deferred until the client's first session.update."""
        if self.provider_config is None:
            return False
        return not self.provider_config.requires_session_configuration()

    @staticmethod
    def _collapse_buffered_audio_messages(messages: list[str]) -> list[str]:
        """Apply ``input_audio_buffer.clear`` semantics before replaying buffered frames.

        During deferred Gemini Live setup, ``clear`` is buffered alongside appends.
        On flush each append becomes a provider ``realtimeInput``; ``clear`` must
        drop preceding uncommitted appends instead of being forwarded as a no-op.
        """
        collapsed: Final[list[str]] = []
        pending_appends: list[str] = []

        for message in messages:
            try:
                msg_type = _decode_json_object(message).get("type")
            except (json.JSONDecodeError, TypeError):
                collapsed.extend(pending_appends)
                pending_appends = []
                collapsed.append(message)
                continue

            if msg_type == "input_audio_buffer.append":
                pending_appends.append(message)
            elif msg_type == "input_audio_buffer.clear":
                pending_appends = []
            elif msg_type in RealTimeStreaming._CLIENT_AUDIO_BUFFER_COMMIT_TYPES:
                collapsed.extend(pending_appends)
                pending_appends = []
                collapsed.append(message)
            else:
                collapsed.extend(pending_appends)
                pending_appends = []
                collapsed.append(message)

        collapsed.extend(pending_appends)
        return collapsed

    def _sync_pending_messages_byte_total(self) -> None:
        self._pending_messages_byte_total = sum(
            len(message.encode("utf-8")) for message in self._pending_messages_until_setup
        )

    def _should_buffer_client_message_until_setup(self, message: str) -> bool:
        if not self._uses_deferred_backend_setup():
            return False
        if self._backend_setup_complete and not self._flushing_pending_messages_until_setup:
            return False
        try:
            msg_obj: Final = _decode_json_object(message)
        except (json.JSONDecodeError, TypeError):
            return False
        return msg_obj.get("type") in RealTimeStreaming._CLIENT_AUDIO_BUFFER_TYPES

    def _buffer_pending_message_until_setup(self, message: str) -> None:
        try:
            msg_type = _decode_json_object(message).get("type")
        except (json.JSONDecodeError, TypeError):
            msg_type = None

        if msg_type == "input_audio_buffer.clear":
            self._pending_messages_until_setup = self._collapse_buffered_audio_messages(
                self._pending_messages_until_setup + [message]
            )
            self._sync_pending_messages_byte_total()
            return

        msg_bytes: Final = len(message.encode("utf-8"))
        if (
            len(self._pending_messages_until_setup) < RealTimeStreaming._MAX_BUFFERED_MESSAGES
            and self._pending_messages_byte_total + msg_bytes <= RealTimeStreaming._MAX_BUFFERED_BYTES
        ):
            self._pending_messages_until_setup.append(message)
            self._pending_messages_byte_total += msg_bytes
        else:
            verbose_logger.warning(
                "Pre-setup buffer full (%d messages / %d bytes); dropping frame",
                len(self._pending_messages_until_setup),
                self._pending_messages_byte_total,
            )

    async def _flush_pending_messages_until_setup(self) -> bool:
        pending: Final = self._collapse_buffered_audio_messages(self._pending_messages_until_setup)
        self._pending_messages_until_setup = []
        self._pending_messages_byte_total = 0
        for idx, message in enumerate(pending):
            try:
                if await self._refused_buffered_session_update(message):
                    continue
                await self._send_client_message_to_backend(message)
            except Exception as e:
                unsent = pending[idx:]
                self._pending_messages_until_setup = unsent + self._pending_messages_until_setup
                self._pending_messages_byte_total = sum(
                    len(msg.encode("utf-8")) for msg in self._pending_messages_until_setup
                )
                verbose_logger.debug(
                    "Failed to flush buffered client message after setup: %s (%d buffered message(s) retained)",
                    e,
                    len(unsent),
                )
                return False
        return True

    def _should_drop_event_from_client(self, event: object) -> bool:
        """Return True for provider-specific events that must not reach GA clients."""
        if self._event_normalizer is not None:
            return self._event_normalizer.should_drop(event)
        return False

    def _normalize_event_for_ga_client(self, event: dict[str, object]) -> dict[str, object]:
        """Apply per-provider GA normalization before forwarding to clients."""
        if self._event_normalizer is not None:
            return self._event_normalizer.normalize(event)
        return event

    def _event_to_client_json(self, event: dict[str, object]) -> str:
        return json.dumps(self._session_event_for_client(self._normalize_event_for_ga_client(event)))

    def _session_event_for_client(self, event: Mapping[str, object]) -> Mapping[str, object]:
        if not self._bridges_beta_client_to_ga:
            return event
        event_type: Final = event.get("type")
        if event_type in self._SESSION_EVENT_TYPES:
            session: Final = _mapping_field(event, "session")
            return event if session is None else {**event, "session": ga_session_to_beta(session)}
        if event_type in self._RESPONSE_EVENT_TYPES:
            response: Final = _mapping_field(event, "response")
            return event if response is None else {**event, "response": ga_response_to_beta(response)}
        return event

    async def _send_event_to_client(self, event: object, event_str: str) -> bool:
        if self._client_closed or self._should_drop_event_from_client(event):
            return False
        fields: Final = as_str_mapping(event)
        if isinstance(fields, dict):
            event = self._without_refused_turn_output(self._normalize_event_for_ga_client(fields))
            event_str = json.dumps(event)
        if self._client_wants_beta and isinstance(event, dict):
            try:
                translated: Final = self._translate_event_to_beta(event)
                if translated is None:
                    return False
                await self.websocket.send_text(json.dumps(self._session_event_for_client(translated)))
                return True
            except Exception as e:
                verbose_logger.warning(
                    "Failed to translate %s to beta protocol, forwarding untranslated event to client: %s",
                    event.get("type"),
                    e,
                )
        await self.websocket.send_text(event_str)
        return True

    def _cache_session_configuration_request(self, transformed_message: str) -> None:
        """Store setup payload once sent to backend.

        Updates the cached setup on every successful setup send so follow-up
        ``session.update`` messages (which produce a merged setup with new
        ``generationConfig`` / ``systemInstruction`` / etc.) are reflected in
        the cache used by downstream readers (``transform_session_created_event``,
        ``return_new_content_delta_events`` modality lookup, ...).
        """
        try:
            message_obj: Final = _decode_json(transformed_message)
            if json_contains(message_obj, "setup"):
                self.session_configuration_request = transformed_message
        except (json.JSONDecodeError, TypeError):
            return

    def _make_turn_detection_update(self, turn_detection: Mapping[str, object]) -> dict[str, object]:
        session: Final[dict[str, object]] = (
            {"turn_detection": turn_detection}
            if self._backend_uses_beta_protocol
            else {"type": "realtime", "audio": {"input": {"turn_detection": turn_detection}}}
        )
        return {"type": "session.update", "session": session}

    def _make_disable_auto_response_message(self) -> str:
        """Return a session.update that disables VAD auto-response."""
        return json.dumps(
            {**self._make_turn_detection_update(self._gate_turn_detection(None)), "event_id": _guardrail_event_id()}
        )

    async def _send_guardrail_cancel(self, response_id: str | None = None) -> bool:
        event_id: Final = _guardrail_event_id()
        self._guardrail_cancel_event_ids = self._guardrail_cancel_event_ids | {event_id}
        target: Final = {} if response_id is None else {"response_id": response_id}
        return await self._send_to_backend(json.dumps({"type": "response.cancel", "event_id": event_id, **target}))

    async def _cancelled_refused_turn(self, response_id: str | None) -> bool:
        try:
            return await self._send_guardrail_cancel(response_id)
        except RealtimeTranscriptionProtocolError as e:
            verbose_logger.debug("Realtime: the provider cannot cancel a turn refused over its limit: %s", e)
            return False

    async def _refuses_turn_over_token_limit(self) -> bool:
        if self._turn_limits is None:
            return False
        refusal: Final = await self._turn_limits.refuse_turn()
        if refusal is None:
            return False
        await self.websocket.send_text(refusal.event)
        return True

    def _client_event_starts_response(self, client_event: Mapping[str, object]) -> bool:
        if self.provider_config is None:
            return client_event.get("type") == "response.create"
        return self.provider_config.client_event_starts_response(client_event)

    def _client_event_ends_turn(self, client_event: Mapping[str, object]) -> bool:
        return self.provider_config is None or self.provider_config.client_event_ends_turn(client_event)

    async def _send_proxy_response_create(self, events: Sequence[str]) -> None:
        if await self._refuses_turn_over_token_limit():
            return
        for event in events:
            await self._send_to_backend(event)

    async def _end_session_over_token_limit(self, refusal: TurnRefusal) -> None:
        self._ended_over_token_limit = True
        await self.websocket.send_text(refusal.event)
        await self._close_client(OVER_TOKEN_LIMIT_CLOSE)
        await self.backend_ws.close()

    async def _end_session_after_refused_response(self, refusal: TurnRefusal, *, client_was_told: bool) -> None:
        self._ended_over_token_limit = True
        if not client_was_told:
            await self.websocket.send_text(refusal.event)
        await self._close_client(OVER_TOKEN_LIMIT_CLOSE)
        self._over_limit_usage_wait = asyncio.create_task(self._close_backend_after_usage_wait())

    async def _close_backend_after_usage_wait(self) -> None:
        await asyncio.sleep(REALTIME_OVER_LIMIT_USAGE_WAIT_SECONDS)
        await self.backend_ws.close()

    async def _dropped_after_token_limit_end(self, frame: object, *, logged: bool = False) -> bool:
        if not self._ended_over_token_limit:
            return False
        event: Final = as_str_mapping(frame)
        if event is None:
            return True
        if self._turn_limits is not None:
            await self._count_billed_frame(event, self._turn_limits, logged=logged)
        if self._over_limit_usage_wait is not None and event.get("type") == "response.done":
            await self.backend_ws.close()
        return True

    async def _count_billed_frame(
        self, event: Mapping[str, object], turn_limits: RealtimeTurnLimits, *, logged: bool = False
    ) -> None:
        event_type: Final = event.get("type")
        is_transcription: Final = (
            self._is_transcription_session and event_type == "conversation.item.input_audio_transcription.completed"
        )
        if event_type != "response.done" and not is_transcription:
            return
        if not logged:
            self.store_message(dict(event))
            if is_transcription:
                self._capture_transcription_usage(dict(event))
        await turn_limits.charge(event)

    async def _forward_unparsed_backend_frame(self, raw_response: str) -> None:
        if not self._ended_over_token_limit:
            await self.websocket.send_text(raw_response)

    async def _session_ended_by_turn_limits(self, event: Mapping[str, object]) -> bool:
        if self._turn_limits is None:
            return False
        if self._is_refused_turn_output(event):
            return True
        response_id: Final = realtime_response_id(event)
        if self._listens_only or event.get("type") != "response.created":
            return False
        refusal: Final = await self._turn_limits.refusal()
        if refusal is None or not refusal.stops_started_turn:
            return False
        if response_id is not None:
            self._refused_response_ids = self._refused_response_ids | {response_id}
        if await self._cancelled_refused_turn(response_id):
            await self.websocket.send_text(refusal.event)
            return False
        await self._end_session_after_refused_response(refusal, client_was_told=self._turn_limits.turn_refused)
        return True

    def _is_refused_turn_output(self, event: Mapping[str, object]) -> bool:
        event_type: Final = event.get("type")
        if event_type == "response.done":
            return False
        item_id: Final = _realtime_item_id(event)
        if realtime_response_id(event) in self._refused_response_ids:
            if item_id is not None:
                self._refused_item_ids = self._refused_item_ids | {item_id}
            return True
        if not isinstance(event_type, str) or not event_type.startswith("conversation.item."):
            return False
        return item_id in self._refused_item_ids

    def _without_refused_turn_output(self, event: Mapping[str, object]) -> Mapping[str, object]:
        response: Final = as_str_mapping(event.get("response"))
        if response is None or event.get("type") != "response.done":
            return event
        if response.get("id") not in self._refused_response_ids:
            return event
        return {**event, "response": {**response, "output": ()}}

    async def _charge_finished_turn(self, event: object) -> None:
        finished: Final = as_str_mapping(event)
        if self._turn_limits is not None and finished is not None and finished.get("type") == "response.done":
            await self._turn_limits.charge(finished)

    async def _session_ended_by_transcription_limits(self, event: Mapping[str, object]) -> bool:
        if self._turn_limits is None or not self._is_transcription_session or turn_token_usage(event) is None:
            return False
        await self._turn_limits.charge(event)
        if self._listens_only:
            return False
        refusal: Final = await self._turn_limits.refusal()
        if refusal is None or not refusal.stops_started_turn:
            return False
        await self._end_session_over_token_limit(refusal)
        return True

    async def _send_blocked_turn_to_backend(self, pre_block_backend_message: str | None, item_id: str | None) -> None:
        if pre_block_backend_message is None and not self._has_assistant_turn:
            return
        await self._send_setup_before_content("conversation.item.create")
        # Deliver any caller-supplied backend message FIRST so that
        # protocol contracts requiring a specific ordering (e.g.
        # Gemini Live's mandatory ``toolResponse`` after a
        # ``toolCall``) are honored before the guardrail's own
        # clientContent / cancel messages are sent.
        if pre_block_backend_message is not None:
            await self._send_to_backend(pre_block_backend_message)
        if self._has_assistant_turn:
            await self._withdraw_blocked_turn(item_id)

    async def _withdraw_blocked_turn(self, item_id: str | None) -> None:
        await self._send_guardrail_cancel()
        if item_id is not None and self._deletes_conversation_items:
            await self._send_to_backend(json.dumps({"type": "conversation.item.delete", "item_id": item_id}))

    def _is_guardrail_cancel_error(self, event: Mapping[str, object]) -> bool:
        return _error_event_id(event) in self._guardrail_cancel_event_ids

    async def _send_session_gate_once(self) -> None:
        """Gate the backend's default turn_detection ahead of the first client session.update, which overrides it."""
        if self._session_gate_sent or not self._should_disable_vad_auto_response():
            return
        self._session_gate_sent = True
        await self._send_to_backend(self._make_disable_auto_response_message())

    async def _maybe_send_guardrail_turn_detection_update(self) -> None:
        """Disable provider auto-response once when transcription guardrails are enabled."""
        if self._guardrail_turn_detection_update_sent:
            return
        if not self._should_disable_vad_auto_response():
            return
        sent: Final = await self._send_to_backend(self._make_disable_auto_response_message())
        # Only mark as sent when the provider transformation actually delivered
        # the update to the backend. Otherwise (e.g. Gemini drops session.update
        # after the initial setup), leave the flag unset so future opportunities
        # — such as a duplicate session.created — can retry.
        if sent:
            self._guardrail_turn_detection_update_sent = True

    def maybe_inject_guardrail_auto_response_disable(self, setup_message: str) -> str:
        """Fold the transcription-guardrail auto-response disable into the setup.

        Gemini/Vertex Live reject a second ``setup`` (1007), so the guardrail's
        ``automaticActivityDetection.disabled=true`` cannot be delivered as a
        follow-up session.update; it must live in the one-and-only setup, or a
        ``realtime_input_transcription`` guardrail is bypassed (the model
        auto-responds before the proxy can gate the turn). Applies only to the
        bidi ``setup`` shape; OpenAI sessions accept follow-up updates and so are
        left untouched (handled by ``_maybe_send_guardrail_turn_detection_update``).
        """
        if self._guardrail_turn_detection_update_sent:
            return setup_message
        if not self._has_audio_transcription_guardrails():
            return setup_message
        try:
            obj: Final = _DECODED_JSON.validate_python(json.loads(setup_message))
        except (json.JSONDecodeError, TypeError):
            return setup_message
        setup: Final = obj.get("setup") if isinstance(obj, dict) else None
        if not isinstance(setup, dict):
            return setup_message
        automatic: Final = setup.setdefault("realtimeInputConfig", {}).setdefault("automaticActivityDetection", {})
        automatic["disabled"] = True
        self._guardrail_turn_detection_update_sent = True
        verbose_logger.debug(
            "Realtime: folded automaticActivityDetection.disabled=true into setup for transcription-guardrail gating"
        )
        return json.dumps(obj)

    _maybe_inject_guardrail_auto_response_disable = maybe_inject_guardrail_auto_response_disable

    def _guardrail_callbacks(self) -> Sequence[object]:
        """A session that only listens to a call it does not carry cannot hold back or replace a turn, so it screens nothing."""
        return () if self._listens_only else litellm.callbacks

    def _has_realtime_guardrails_for_event_hooks(
        self,
        event_hooks: Sequence["GuardrailEventHooks"],
    ) -> bool:
        return _guardrails_run_for_event_hooks(self.request_data, event_hooks, self._guardrail_callbacks())

    def _has_audio_transcription_guardrails(self) -> bool:
        """Return True when a guardrail is configured for the audio/VAD transcript path.

        Only ``realtime_input_transcription`` hooks disable ``server_vad`` auto-response.
        ``pre_call`` / ``post_call`` guardrails (e.g. Model Armor on chat completions)
        must not override ``turn_detection.create_response`` on realtime sessions.
        """
        from litellm.types.guardrails import GuardrailEventHooks

        return self._has_realtime_guardrails_for_event_hooks([GuardrailEventHooks.realtime_input_transcription])

    @property
    def _has_assistant_turn(self) -> bool:
        return not self._is_transcription_session and (
            self.provider_config is None or self.provider_config.has_assistant_turn()
        )

    @property
    def _ends_sessions_with_normal_close(self) -> bool:
        return self.provider_config is not None and self.provider_config.ends_sessions_with_normal_close()

    def _should_disable_vad_auto_response(self) -> bool:
        """Transcription and translation sessions have no assistant turn to gate and reject realtime session updates."""
        return (
            self._has_assistant_turn and not self._is_translation_session and self._has_audio_transcription_guardrails()
        )

    def _refuses_unscreened_audio(self, msg_type: object) -> bool:
        return (
            msg_type in RealTimeStreaming._CLIENT_AUDIO_BUFFER_TYPES
            and self._builds_setup_lazily()
            and self._should_disable_vad_auto_response()
        )

    async def _refuse_unscreened_audio(self, msg_type: object, message: str) -> None:
        if self._unscreened_audio_refused and msg_type not in RealTimeStreaming._CLIENT_AUDIO_BUFFER_COMMIT_TYPES:
            return
        self._unscreened_audio_refused = True
        await self.websocket.send_text(
            json.dumps(_unscreened_audio_error_event(_decode_json_object(message).get("event_id")))
        )

    async def run_realtime_guardrails(
        self,
        transcript: object,
        item_id: str | None = None,
        pre_block_backend_message: str | None = None,
        event_hooks: Sequence["GuardrailEventHooks"] | None = None,
    ) -> bool:
        """
        Returns True if blocked (synthetic warning already sent to client).
        Returns False if clean (caller should send response.create to the backend).
        """
        from litellm.types.guardrails import GuardrailEventHooks

        if isinstance(transcript, str):
            verdict: Final = await self.apply_realtime_guardrails(
                (transcript,), "user", item_id, pre_block_backend_message, event_hooks
            )
            return isinstance(verdict, RealtimeGuardrailBlock)
        if realtime_screening_guardrails(
            "user",
            event_hooks or (GuardrailEventHooks.realtime_input_transcription,),
            {**self.request_data, "stream": True},
            self._guardrail_callbacks(),
        ):
            raise TypeError(f"Realtime guardrails cannot screen a {type(transcript).__name__} transcript")
        return False

    def _spoken_text_to_hold(self, guarded_item: RealtimeGuardedItem | None) -> tuple[str, ...] | None:
        from litellm.types.guardrails import GuardrailEventHooks

        if not isinstance(guarded_item, RealtimeMessageText) or guarded_item.role != "user":
            return None
        if self._is_transcription_session or self._has_assistant_turn:
            return None
        screening: Final = realtime_screening_guardrails(
            "user", (GuardrailEventHooks.pre_call,), {**self.request_data, "stream": True}, self._guardrail_callbacks()
        )
        return guarded_item.texts if screening else None

    async def _hold_spoken_text(self, spoken_text: tuple[str, ...], client_event_id: object) -> None:
        text: Final = "".join(spoken_text)
        held_bytes: Final = self._held_spoken_text_bytes + len(text.encode("utf-8"))
        if held_bytes > RealTimeStreaming._MAX_BUFFERED_BYTES:
            await self.websocket.send_text(json.dumps(_held_spoken_text_too_large_error_event(client_event_id)))
            return
        self._held_spoken_text.write(text)
        self._held_spoken_text_bytes = held_bytes

    async def _screen_held_spoken_texts(
        self, client_event: Mapping[str, object]
    ) -> tuple[str, ...] | RealtimeGuardrailBlock | RealtimeGuardrailUnavailable:
        held: Final = (self._held_spoken_text.getvalue(),)
        self._held_spoken_text = io.StringIO()
        self._held_spoken_text_bytes = 0
        match await self._screen_client_item(RealtimeMessageText(role="user", texts=held), client_event):
            case RealtimeGuardrailBlock() as block:
                self._pending_guardrail_message = held[0]
                return block
            case RealtimeGuardrailUnavailable() as unavailable:
                return unavailable
            case RealtimeGuardrailRewrite(texts=masked):
                return masked
            case None:
                return held

    async def _client_item_verdict(self, guarded_item: RealtimeGuardedItem) -> RealtimeGuardrailVerdict:
        from litellm.types.guardrails import GuardrailEventHooks

        pre_call: Final = (GuardrailEventHooks.pre_call,)
        match guarded_item:
            case RealtimeToolOutput(texts=texts):
                return await realtime_guardrail_verdict(
                    texts, "tool", pre_call, self.request_data, self.user_api_key_dict, self._guardrail_callbacks()
                )
            case RealtimeMessageText(role=role, texts=texts):
                return await realtime_guardrail_verdict(
                    texts, role, pre_call, self.request_data, self.user_api_key_dict, self._guardrail_callbacks()
                )
            case RealtimeInstructions(texts=texts):
                return await realtime_instructions_verdict(
                    texts, pre_call, self.request_data, self.user_api_key_dict, self._guardrail_callbacks()
                )

    async def _screen_client_item(
        self, guarded_item: RealtimeGuardedItem | None, client_event: Mapping[str, object]
    ) -> RealtimeGuardrailVerdict | RealtimeGuardrailUnavailable:
        if guarded_item is None:
            return None
        verdict: Final = await realtime_verdict_or_unavailable(self._client_item_verdict(guarded_item))
        if self._is_update_the_provider_never_applies(client_event):
            return verdict if isinstance(verdict, RealtimeGuardrailRewrite) else None
        if not isinstance(verdict, RealtimeGuardrailBlock):
            return verdict
        match guarded_item:
            case RealtimeToolOutput(texts=texts, sanitized_event=sanitized_event):
                await self._report_blocked_turn(verdict, texts, None, sanitized_event)
            case RealtimeMessageText(texts=texts):
                await self._report_blocked_turn(verdict, texts, None, None)
            case RealtimeInstructions():
                await self._report_blocked_instructions(verdict, client_event)
        return verdict

    async def _report_blocked_instructions(
        self, block: RealtimeGuardrailBlock, client_event: Mapping[str, object]
    ) -> None:
        self._violation_count += 1
        verbose_logger.warning("[realtime guardrail] BLOCKED instructions (violation %d)", self._violation_count)
        await self.websocket.send_text(guardrail_violation_error_event(block.message))
        if self._client_event_starts_response(client_event) and self._has_assistant_turn:
            await self._send_proxy_response_create(guardrail_voice_prompt_events(block.message))
        if block.ends_session(self._violation_count):
            verbose_logger.warning("[realtime guardrail] ending session after violation %d", self._violation_count)
            await self.backend_ws.close()

    async def apply_realtime_guardrails(
        self,
        texts: tuple[str, ...],
        role: str,
        item_id: str | None = None,
        pre_block_backend_message: str | None = None,
        event_hooks: Sequence["GuardrailEventHooks"] | None = None,
    ) -> RealtimeGuardrailVerdict:
        """
        Run registered guardrails on realtime text (transcript, user message, tool output).

        A block has already been reported to the client and the backend when this returns.
        A rewrite carries the masked texts the caller forwards in place of the originals.

        ``pre_block_backend_message`` (if provided) is sent to the backend
        BEFORE any of the guardrail's own backend messages when a block is
        triggered. This is needed for protocol contracts that require a
        specific message to be sent first — e.g. Gemini Live requires a
        matching ``toolResponse`` immediately after a ``toolCall`` before any
        other client messages can be accepted.

        ``event_hooks`` selects which guardrail modes to evaluate. Audio/VAD
        transcript completion uses ``realtime_input_transcription`` only;
        typed user messages and tool outputs use ``pre_call``.
        """
        from litellm.types.guardrails import GuardrailEventHooks

        verdict: Final = await realtime_guardrail_verdict(
            texts,
            role,
            event_hooks if event_hooks is not None else (GuardrailEventHooks.realtime_input_transcription,),
            self.request_data,
            self.user_api_key_dict,
            self._guardrail_callbacks(),
        )
        if isinstance(verdict, RealtimeGuardrailBlock):
            await self._report_blocked_turn(verdict, texts, item_id, pre_block_backend_message)
        return verdict

    async def _report_blocked_turn(
        self,
        block: RealtimeGuardrailBlock,
        texts: tuple[str, ...],
        item_id: str | None,
        pre_block_backend_message: str | None,
    ) -> None:
        self._violation_count += 1
        verbose_logger.warning(
            "[realtime guardrail] BLOCKED transcript (violation %d): %r",
            self._violation_count,
            " ".join(texts)[:80],
        )
        try:
            await self._send_blocked_turn_to_backend(pre_block_backend_message, item_id)
        finally:
            await self.websocket.send_text(guardrail_violation_error_event(block.message))
        if self._has_assistant_turn:
            await self._send_proxy_response_create(guardrail_voice_prompt_events(block.message))

        if block.ends_session(self._violation_count):
            verbose_logger.warning("[realtime guardrail] ending session after violation %d", self._violation_count)
            await self.backend_ws.close()

    async def _handle_provider_config_message(self, raw_response: str) -> None:
        """Process a backend message when a provider_config is set (transformed path)."""
        provider_config: Final = self.provider_config
        if provider_config is None:
            raise RuntimeError("Provider response handling requires a provider configuration")
        async with self._response_relay_lock:
            returned_object: Final = provider_config.transform_realtime_response(
                raw_response,
                self.model,
                self.logging_obj,
                realtime_response_transform_input={
                    "session_configuration_request": self.session_configuration_request,
                    "current_output_item_id": self.current_output_item_id,
                    "current_response_id": self.current_response_id,
                    "current_delta_chunks": self.current_delta_chunks,
                    "current_conversation_id": self.current_conversation_id,
                    "current_item_chunks": self.current_item_chunks,
                    "current_delta_type": self.current_delta_type,
                },
            )
            await self._relay_transformed_response(returned_object)

    async def _cancelled_response_locally(self, message: str) -> bool:
        provider_config: Final = self.provider_config
        if provider_config is None or not provider_config.cancels_responses_locally():
            return False
        requested_response_id: Final = _decode_json_object(message).get("response_id")
        async with self._response_relay_lock:
            returned_object: Final = provider_config.cancel_response_locally(
                {
                    "session_configuration_request": self.session_configuration_request,
                    "current_output_item_id": self.current_output_item_id,
                    "current_response_id": self.current_response_id,
                    "current_delta_chunks": self.current_delta_chunks,
                    "current_conversation_id": self.current_conversation_id,
                    "current_item_chunks": self.current_item_chunks,
                    "current_delta_type": self.current_delta_type,
                },
                requested_response_id if isinstance(requested_response_id, str) else None,
            )
            if returned_object is None:
                return False
            await self._relay_transformed_response(returned_object)
            return True

    async def _relay_transformed_response(self, returned_object: RealtimeResponseTypedDict) -> None:
        transformed_response: Final = returned_object["response"]
        self.current_output_item_id = returned_object["current_output_item_id"]
        self.current_response_id = returned_object["current_response_id"]
        self.current_delta_chunks = returned_object["current_delta_chunks"]
        self.current_conversation_id = returned_object["current_conversation_id"]
        self.current_item_chunks = returned_object["current_item_chunks"]
        self.current_delta_type = returned_object["current_delta_type"]
        self.session_configuration_request = returned_object["session_configuration_request"]
        events: Final = transformed_response if isinstance(transformed_response, list) else [transformed_response]
        logged_before_send: Final = self._log_audio_usage_before_sending(events)
        for index, event in enumerate(events):
            if await self._dropped_after_token_limit_end(
                event, logged=index in logged_before_send
            ) or self._should_drop_event_from_client(event):
                continue
            if isinstance(event, dict):
                self._detect_transcription_session_from_backend(event)
                self._capture_translation_output_audio(event)
                if await self._session_ended_by_turn_limits(event):
                    continue
            is_session_created_event = isinstance(event, dict) and event.get("type") == "session.created"
            if is_session_created_event:
                if self._awaiting_setup_complete:
                    await self._release_content_held_for_setup_complete()
                await self._complete_deferred_backend_setup()
                if self.session_created_sent_to_client and self._builds_setup_lazily():
                    await self._maybe_send_guardrail_turn_detection_update()
                    continue
                if self.session_created_sent_to_client:
                    # A synthetic session.created (with placeholder defaults) was
                    # already forwarded to the client when we connected.  The
                    # provider's real session.created (e.g. emitted from Gemini
                    # `setupComplete`) carries the authoritative modalities/model
                    # from the client's session.update.  Re-emit it as
                    # `session.updated` so the client learns the corrected
                    # configuration without seeing two `session.created` events.
                    event = {**event, "type": "session.updated"}
                else:
                    self.session_created_sent_to_client = True
            event_str = json.dumps(event)
            ## For audio/VAD guardrail path: forward the (possibly retyped)
            ## session.created first, then invoke the one-time guardrail
            ## turn-detection update.  ``_maybe_send_guardrail_turn_detection_update``
            ## is idempotent (gated by ``_guardrail_turn_detection_update_sent``),
            ## so duplicate session.created events — including those emitted
            ## after a synthetic session.created from ``llm_http_handler`` in
            ## deferred-setup mode — still get a single chance to inject the
            ## update if a prior attempt was dropped by the provider transform.
            if is_session_created_event and self._should_disable_vad_auto_response():
                self.store_message(event_str)
                await self._send_event_to_client(event, event_str)
                await self._maybe_send_guardrail_turn_detection_update()
                continue
            ## GUARDRAIL: run on transcription events in provider_config path too
            if isinstance(event, dict) and event.get("type") == "conversation.item.input_audio_transcription.completed":
                transcript = event.get("transcript", "")
                await self._send_event_to_client(event, event_str)
                if await self._session_ended_by_transcription_limits(event):
                    continue
                blocked = await self.run_realtime_guardrails(transcript)
                if not blocked and self._should_disable_vad_auto_response():
                    await self._send_proxy_response_create((json.dumps({"type": "response.create"}),))
                continue
            ## LOGGING
            if index not in logged_before_send:
                self.store_message(event_str)
            await self._charge_finished_turn(event)
            if await self._send_event_to_client(event, event_str) and returned_object.get("terminal_error"):
                self._terminal_error_sent = True

    def _log_audio_usage_before_sending(self, events: Sequence[object]) -> frozenset[int]:
        if self._ended_over_token_limit:
            return frozenset()
        mappings: Final = tuple((index, as_str_mapping(event)) for index, event in enumerate(events))
        billable: Final = tuple(
            (index, event)
            for index, event in mappings
            if event is not None
            and (
                event.get("type") == "conversation.item.input_audio_transcription.completed"
                or realtime_speech_characters(event) > 0
            )
            and not self._should_drop_event_from_client(event)
        )
        for _, event in billable:
            self.store_message(dict(event))
            if event.get("type") == "conversation.item.input_audio_transcription.completed":
                self._collect_user_input_from_backend_event(event)
                self._capture_transcription_usage(event)
        return frozenset(index for index, _ in billable)

    async def _complete_deferred_backend_setup(self) -> None:
        if not self._uses_deferred_backend_setup() or self._backend_setup_complete:
            return
        self._backend_setup_complete = True
        self._flushing_pending_messages_until_setup = True
        try:
            while self._pending_messages_until_setup and await self._flush_pending_messages_until_setup():
                pass
        finally:
            self._flushing_pending_messages_until_setup = False

    @staticmethod
    def _decoded_backend_frame(received: str | bytes) -> str | None:
        if not isinstance(received, bytes):
            return received
        try:
            return received.decode("utf-8")
        except UnicodeDecodeError:
            verbose_logger.warning("Received non-UTF-8 binary frame from backend, skipping.")
            return None

    @staticmethod
    def _parse_backend_event(raw_response: str) -> dict[str, object] | None:
        """Parse a backend frame once. Returns None for non-JSON or non-object frames."""
        try:
            event: Final = as_str_mapping(_decode_json(raw_response))
        except (json.JSONDecodeError, TypeError):
            return None
        return event if isinstance(event, dict) else None

    async def _handle_raw_backend_message(self, event_obj: dict[str, object], raw_response: str) -> bool:
        """Process a backend message without provider_config (raw path).

        Returns True if the caller should skip the default store+forward (i.e. continue the loop).
        """
        event_type: Final = event_obj.get("type")

        # Send session.created to the client FIRST so it stays in sync, then inject
        # the disable-auto-response session.update; otherwise a backend error could
        # reach the client before it sees session.created.
        if event_type == "session.created" and self._should_disable_vad_auto_response():
            self.store_message(event_obj)
            await self.websocket.send_text(self._event_to_client_json(event_obj))
            await self._send_session_gate_once()
            return True

        if event_type == "conversation.item.input_audio_transcription.completed":
            transcript: Final = event_obj.get("transcript", "")
            self._collect_user_input_from_backend_event(event_obj)
            self.store_message(event_obj)
            await self.websocket.send_text(self._event_to_client_json(event_obj))

            if self._is_transcription_session:
                self._capture_transcription_usage(event_obj)
            if await self._session_ended_by_transcription_limits(event_obj):
                return True

            item_id: Final = event_obj.get("item_id")
            blocked: Final = await self.run_realtime_guardrails(
                transcript,
                item_id=item_id if isinstance(item_id, str) else None,
            )
            if not blocked and self._should_disable_vad_auto_response():
                await self._send_proxy_response_create((json.dumps({"type": "response.create"}),))
            return True
        return False

    async def _relay_backend_messages(self) -> NoReturn:
        while True:
            received = await self._receive_backend_frame()
            self._backend_sent_frames = True

            if (raw_response := self._decoded_backend_frame(received)) is None:
                continue

            if self.provider_config:
                self._backend_sent_non_error_frames = True
                try:
                    await self._handle_provider_config_message(raw_response)
                except Exception as e:
                    verbose_logger.exception("Error processing backend message, skipping: %s", e)
                    continue
            else:
                event = self._parse_backend_event(raw_response)
                self._note_backend_event(event)
                if event is None:
                    await self._forward_unparsed_backend_frame(raw_response)
                    continue
                self._track_open_response(event)

                if self._should_drop_event_from_client(event):
                    continue

                if self._usage_meter is not None:
                    self._usage_meter.observe_backend_event(event)

                if event.get("type") == "error" and self._is_guardrail_cancel_error(event):
                    verbose_logger.debug("Realtime: not forwarding an error caused by a guardrail event: %s", event)
                    continue

                self._detect_transcription_session_from_backend(event)
                self._capture_translation_output_audio(event)
                if await self._dropped_after_token_limit_end(event) or await self._handle_raw_backend_message(
                    event, raw_response
                ):
                    continue

                event = self._normalize_event_for_ga_client(event)
                if await self._session_ended_by_turn_limits(event):
                    continue
                self.store_message(event)
                await self._charge_finished_turn(event)

                if not self._client_wants_beta:
                    await self.websocket.send_text(json.dumps(self._without_refused_turn_output(event)))
                    continue

                translated = self._translate_event_to_beta(event)
                if translated is None:
                    continue
                await self.websocket.send_text(
                    json.dumps(self._session_event_for_client(self._without_refused_turn_output(translated)))
                )

    def _note_backend_event(self, event: Mapping[str, object] | None) -> None:
        if event is None or event.get("type") != "error":
            self._backend_sent_non_error_frames = True
        elif not self._backend_sent_non_error_frames and self._backend_error_before_session is None:
            self._backend_error_before_session = event.get("error")

    def _track_open_response(self, event: Mapping[str, object]) -> None:
        response_id: Final = realtime_response_id(event)
        if response_id is None:
            return
        if event.get("type") == "response.created":
            self._open_response_ids = self._open_response_ids | {response_id}
        elif event.get("type") == "response.done":
            self._open_response_ids = self._open_response_ids - {response_id}

    async def _receive_backend_frame(self) -> str | bytes:
        try:
            return await self.backend_ws.recv(decode=False)
        except TypeError:
            return await self.backend_ws.recv()

    async def _record_open_response_end(self) -> None:
        received: Final = self._decoded_backend_frame(await self._receive_backend_frame())
        event: Final = None if received is None else self._parse_backend_event(received)
        if event is None:
            return
        open_before: Final = self._open_response_ids
        self._track_open_response(event)
        for response_id in self._open_response_ids - open_before:
            await self._send_guardrail_cancel(response_id)
        if event.get("type") != "response.done":
            return
        normalized: Final = self._normalize_event_for_ga_client(event)
        self.store_message(normalized)
        await self._charge_finished_turn(normalized)

    async def _cancel_and_record_open_responses(self) -> None:
        for response_id in self._open_response_ids:
            await self._send_guardrail_cancel(response_id)
        while self._open_response_ids:
            await self._record_open_response_end()

    async def _release_parallel_slot_before_usage_wait(self) -> None:
        if self._turn_limits is None or not await self._turn_limits.release_session_slot():
            return
        self.logging_obj.model_call_details[REALTIME_SESSION_SLOT_RELEASED_KEY] = True

    @property
    def _waits_for_cut_off_usage(self) -> bool:
        return not self._listens_only and self._usage_meter is None and self._open_response_usage_wait_seconds > 0

    async def _settle_open_responses(self) -> None:
        import websockets

        if not self._open_response_ids or not self._waits_for_cut_off_usage:
            return
        await self._release_parallel_slot_before_usage_wait()
        try:
            await asyncio.wait_for(self._cancel_and_record_open_responses(), self._open_response_usage_wait_seconds)
        except asyncio.TimeoutError:
            verbose_logger.warning(
                "Realtime session %s (%s): the provider did not report usage for %d cut-off response(s) within %s s, "
                "so the session is logged without it",
                self.logging_obj.model_call_details.get("litellm_call_id"),
                self.model,
                len(self._open_response_ids),
                self._open_response_usage_wait_seconds,
            )
        except websockets.exceptions.ConnectionClosed as e:
            verbose_logger.warning(
                "Realtime session %s (%s): the provider closed the connection before reporting usage for %d "
                "cut-off response(s), so the session is logged without it: %r",
                self.logging_obj.model_call_details.get("litellm_call_id"),
                self.model,
                len(self._open_response_ids),
                e,
            )

    async def _settle_open_responses_then_end_session(self, transport_refusal: Exception | None) -> None:
        try:
            if self._client_exit is ClientLoopExit.RELAY_FAILED:
                await self._close_client(CLIENT_MESSAGE_RELAY_FAILED_CLOSE)
            await self._settle_open_responses()
        finally:
            await self._end_backend_session(transport_refusal)

    async def _end_backend_session_after_open_responses(self, transport_refusal: Exception | None) -> None:
        ending: Final = asyncio.ensure_future(self._settle_open_responses_then_end_session(transport_refusal))
        try:
            await asyncio.shield(ending)
        except asyncio.CancelledError:
            await ending
            raise

    async def backend_to_client_send_messages(self) -> BackendClose:
        import websockets
        from starlette.websockets import WebSocketDisconnect

        try:
            await self._relay_backend_messages()
        except websockets.exceptions.ConnectionClosed as e:
            if isinstance(e, websockets.exceptions.ConnectionClosedOK) and self._ends_sessions_with_normal_close:
                verbose_logger.debug("Realtime backend closed normally - %s", e)
            elif self._listens_only:
                verbose_logger.warning("The provider closed the connection the proxy listens to a call on - %s", e)
            else:
                verbose_logger.exception("Connection closed in backend to client send messages - %s", e)
            close: Final = backend_close_from(e)
            await self._end_backend_session(self._upstream_refusal(e) if self._backend_refused_session(close) else None)
            return OVER_TOKEN_LIMIT_CLOSE if self._ended_over_token_limit else close
        except asyncio.CancelledError:
            await (
                self._end_backend_session_after_open_responses(self._refusal_before_relay_ended())
                if self._client_exit in _CLIENT_LOOP_ENDED_SESSION
                else self._end_backend_session(self._refusal_before_relay_ended())
            )
            raise
        except RealtimeTranscriptionProtocolError as e:
            verbose_logger.warning("Ended a realtime session the provider cannot serve as asked: %s", e)
            await self._end_backend_session(self._refusal_before_relay_ended())
            return BackendClose(code=1008, reason=str(e), refused_request=True)
        except WebSocketDisconnect as e:
            verbose_logger.debug("Client disconnected while the proxy relayed a provider event: %s", e)
            await self._end_backend_session_after_open_responses(self._refusal_before_relay_ended())
            return CLIENT_HUNG_UP_CLOSE
        except Exception as e:
            verbose_logger.exception("Error in backend to client send messages: %s", e)
            self.logging_obj.model_call_details[REALTIME_SESSION_ENDED_ABNORMALLY_KEY] = True
            await self._close_client(UPSTREAM_RELAY_FAILED_CLOSE)
            await self._end_backend_session_after_open_responses(self._refusal_before_relay_ended())
            return UPSTREAM_RELAY_FAILED_CLOSE

    def _backend_refused_session(self, close: BackendClose) -> bool:
        heard_nothing: Final = self._listens_only and self._is_translation_session and not self._backend_sent_frames
        if heard_nothing and close.code in (1000, 1006):
            # A translation call sends its listener nothing while nobody speaks, and the provider
            # refuses to let a listener join a call that is over.
            return False
        return (
            not self._backend_sent_non_error_frames
            and (close.code != 1000 or self._backend_sent_frames)
            and not self._holds_session_updates_until_first_content()
        )

    async def _end_backend_session(self, transport_refusal: Exception | None) -> None:
        if self._over_limit_usage_wait is not None:
            self._over_limit_usage_wait.cancel()
        flushed: Final = self._flush_unbilled_session_usage()
        if self._turn_limits is not None:
            for event in flushed:
                await self._turn_limits.charge(event)
        await self._log_session_end(transport_refusal)

    def _upstream_refusal(self, close: Exception) -> Exception:
        error_before_session: Final = self._error_before_session()
        return close if error_before_session is None else error_before_session

    def _refusal_before_relay_ended(self) -> Exception | None:
        return None if self._backend_sent_non_error_frames else self._error_before_session()

    def _error_before_session(self) -> Exception | None:
        from litellm.responses.streaming_iterator import map_stream_error_to_exception

        if self._backend_error_before_session is None:
            return None
        provider: Final = self.logging_obj.model_call_details.get("custom_llm_provider")
        return map_stream_error_to_exception(
            self._backend_error_before_session,
            model=self.model,
            custom_llm_provider=provider if isinstance(provider, str) else "",
            logging_obj=self.logging_obj,
        )

    async def _log_session_end(self, transport_refusal: Exception | None) -> None:
        provider_refusal: Final = None if self.provider_config is None else self.provider_config.session_refusal()
        refusal: Final = provider_refusal or transport_refusal
        if refusal is None:
            await self.log_messages()
            return
        await self.log_backend_refusal(refusal)

    async def log_backend_refusal(self, error: Exception) -> None:
        if not self.logging_obj:
            return
        self._logging_worker.ensure_initialized_and_enqueue(
            self.logging_obj.dispatch_failure_handlers(error, traceback.format_exc(), prefer_async_handlers=True)
        )
        self.logging_obj.model_call_details[REALTIME_SESSION_FAILURE_LOGGED_KEY] = True
        self.logging_obj.model_call_details[REALTIME_SESSION_REFUSAL_KEY] = error

    @staticmethod
    def detect_beta_header(websocket: object) -> bool:
        """Return True if the client sent 'OpenAI-Beta: realtime=v1'.

        Checks the raw ASGI scope headers so it works for both FastAPI WebSocket
        objects and any test doubles that expose a .scope dict.
        """
        try:
            headers: Final = require_attributes(websocket, ScopedWebSocket, "scope").scope.get("headers", [])
            for name, value in headers:
                if isinstance(name, bytes):
                    name = name.decode("latin-1")
                if isinstance(value, bytes):
                    value = value.decode("latin-1")
                if name.lower() == "openai-beta" and "realtime=v1" in value.lower():
                    return True
        except Exception:
            pass
        return False

    _detect_beta_header = detect_beta_header

    @staticmethod
    def _remap_beta_session_to_ga(session: dict, all_beta_fields: bool = False, drop_temperature: bool = False) -> dict:
        """
        Convert a beta-style session.update payload to the GA nested schema.

        Beta → GA field mappings
        ─────────────────────────────────────────────────────────────────────
        session.type                    (inject "realtime" if absent)
        session.modalities              → session.output_modalities
        session.voice                   → session.audio.output.voice
        session.input_audio_format      → session.audio.input.format  (with type/rate)
        session.output_audio_format     → session.audio.output.format (with type/rate)
        session.turn_detection          → session.audio.input.turn_detection
        session.input_audio_transcription → session.audio.input.transcription
        Only with all_beta_fields:
        session.input_audio_noise_reduction → session.audio.input.noise_reduction
        session.speed                   → session.audio.output.speed
        session.max_response_output_tokens → session.max_output_tokens
        session.temperature             (dropped when drop_temperature)
        ─────────────────────────────────────────────────────────────────────
        Fields not in the mapping (instructions, tools, etc.) are passed through.
        GA clients that already use the nested shape are unaffected.
        """
        # Work on a shallow copy so we don't mutate the caller's dict
        session = dict(session)

        # 1. Ensure session.type is present
        if "type" not in session:
            session["type"] = "realtime"

        # 2. Rename modalities → output_modalities and normalise combinations.
        # Beta allowed ["audio", "text"] together; GA only supports ["audio"] or
        # ["text"] as single-element lists. When both are present we prefer
        # ["audio"] because audio mode already delivers transcripts via events.
        if "modalities" in session:
            mods: Final = session.pop("modalities")
            if "output_modalities" not in session:
                mods_set: Final = {m.lower() for m in (mods or [])}
                if "audio" in mods_set:
                    session["output_modalities"] = ["audio"]
                elif "text" in mods_set:
                    session["output_modalities"] = ["text"]

        # 3-7. Lift flat audio fields into the nested audio object
        audio: Final[dict[str, object]] = {}
        inp: Final[dict[str, object]] = {}
        out: Final[dict[str, object]] = {}

        # voice → audio.output.voice
        if "voice" in session:
            out["voice"] = session.pop("voice")

        # input_audio_format → audio.input.format
        if "input_audio_format" in session:
            raw = session.pop("input_audio_format")
            inp["format"] = RealTimeStreaming._AUDIO_FORMAT_MAP.get(raw, raw) if isinstance(raw, str) else raw

        # output_audio_format → audio.output.format
        if "output_audio_format" in session:
            raw = session.pop("output_audio_format")
            out["format"] = RealTimeStreaming._AUDIO_FORMAT_MAP.get(raw, raw) if isinstance(raw, str) else raw

        # turn_detection → audio.input.turn_detection
        if "turn_detection" in session:
            inp["turn_detection"] = session.pop("turn_detection")

        # input_audio_transcription → audio.input.transcription
        if "input_audio_transcription" in session:
            inp["transcription"] = session.pop("input_audio_transcription")

        if all_beta_fields and "input_audio_noise_reduction" in session:
            inp["noise_reduction"] = session.pop("input_audio_noise_reduction")

        if all_beta_fields and "speed" in session:
            out["speed"] = session.pop("speed")

        if all_beta_fields and "max_response_output_tokens" in session:
            max_tokens: Final = session.pop("max_response_output_tokens")
            session.setdefault("max_output_tokens", max_tokens)

        if all_beta_fields and drop_temperature:
            session.pop("temperature", None)

        if inp:
            audio["input"] = inp
        if out:
            audio["output"] = out

        if audio:
            # Merge with any existing GA-style `audio` block the client already set,
            # letting the remapped values take precedence within each sub-key.
            existing: Final = {**(session.get("audio") or {})}
            for sub_key, sub_val in audio.items():
                if sub_key in existing and isinstance(existing[sub_key], dict) and isinstance(sub_val, dict):
                    existing[sub_key] = {**existing[sub_key], **sub_val}
                else:
                    existing[sub_key] = sub_val
            session["audio"] = existing

        return session

    @staticmethod
    def _remap_beta_response_to_ga(response: Mapping[str, object], drop_temperature: bool) -> dict[str, object]:
        moved: Final = frozenset(
            ("modalities", "voice", "output_audio_format", "max_response_output_tokens")
            + (("temperature",) if drop_temperature else ())
        )
        raw_format: Final = response.get("output_audio_format")
        output_audio: Final = {
            **({} if "voice" not in response else {"voice": response["voice"]}),
            **(
                {}
                if "output_audio_format" not in response
                else {
                    "format": RealTimeStreaming._AUDIO_FORMAT_MAP.get(raw_format, raw_format)
                    if isinstance(raw_format, str)
                    else raw_format
                }
            ),
        }
        modalities: Final = response.get("modalities")
        modality_names: Final = (
            frozenset(m.lower() for m in modalities if isinstance(m, str))
            if isinstance(modalities, list)
            else frozenset()
        )
        output_modalities: Final = (
            ["audio"] if "audio" in modality_names else ["text"] if "text" in modality_names else None
        )
        existing_audio: Final = as_str_mapping(response.get("audio")) or {}
        existing_output: Final = as_str_mapping(existing_audio.get("output")) or {}
        return {
            **{key: value for key, value in response.items() if key not in moved},
            **(
                {}
                if output_modalities is None or "output_modalities" in response
                else {"output_modalities": output_modalities}
            ),
            **(
                {}
                if "max_response_output_tokens" not in response or "max_output_tokens" in response
                else {"max_output_tokens": response["max_response_output_tokens"]}
            ),
            **(
                {} if not output_audio else {"audio": {**existing_audio, "output": {**existing_output, **output_audio}}}
            ),
        }

    @staticmethod
    def _translate_event_to_beta(event: dict) -> dict[str, object] | None:
        """Translate a single GA event dict to its beta equivalent.

        Returns None when the event must be dropped (the GA-only
        conversation.item.done has no beta counterpart). Returns the original
        event object unchanged when no translation applies; otherwise returns a
        translated copy.
        """
        event_type: Final = event.get("type", "")

        if event_type == "conversation.item.done":
            return None

        renamed_type: Final = RealTimeStreaming._GA_TO_BETA_EVENT_TYPES.get(event_type)
        has_item: Final = isinstance(event.get("item"), dict)
        response: Final = event.get("response")
        has_response_output: Final = isinstance(response, dict) and isinstance(response.get("output"), list)
        if renamed_type is None and not has_item and not has_response_output:
            return event

        translated: Final = dict(event)
        if renamed_type is not None:
            translated["type"] = renamed_type
        if has_item:
            translated["item"] = RealTimeStreaming._translate_item_content_types(dict(translated["item"]))
        if has_response_output:
            resp: Final = dict(translated["response"])
            resp["output"] = [
                (RealTimeStreaming._translate_item_content_types(dict(o)) if isinstance(o, dict) else o)
                for o in resp["output"]
            ]
            translated["response"] = resp

        return translated

    @staticmethod
    def _translate_item_content_types(item: dict[str, object]) -> dict[str, object]:
        """Replace GA content type names with beta names inside a single item."""
        if "content" not in item or not isinstance(item["content"], list):
            return item
        new_content: Final = []
        for block in item["content"]:
            if isinstance(block, dict) and block.get("type") in RealTimeStreaming._GA_TO_BETA_CONTENT_TYPES:
                block = dict(block)
                block["type"] = RealTimeStreaming._GA_TO_BETA_CONTENT_TYPES[block["type"]]
            new_content.append(block)
        item["content"] = new_content
        return item

    async def _receive_client_message(self) -> str | None:
        refused_opening_message: Final = (
            None
            if self._replay_scope is None
            else self._replay_scope.pop(BEDROCK_REALTIME_PENDING_OPENING_MESSAGE_SCOPE_KEY, None)
        )
        if isinstance(refused_opening_message, str):
            return refused_opening_message
        try:
            return await require_attributes(self.websocket, _ReceivingClientWebSocket, "receive_text").receive_text()
        except Exception as e:  # noqa: BLE001  # whatever the client socket raises, the client is gone
            verbose_logger.debug("Client disconnected: %s", e)
            return None

    async def _next_client_message(self) -> tuple[str | None, bool]:
        replayed: Final = self._replayed_client_messages
        if not replayed:
            return await self._receive_client_message_before_setup_deadline(), False
        self._replayed_client_messages = replayed[1:]
        return replayed[0], True

    async def client_ack_messages(self) -> ClientLoopExit:
        import websockets

        client_event: Mapping[str, object]
        try:
            while True:
                message, replayed = await self._next_client_message()
                if message is None:
                    return ClientLoopExit.CLIENT_DISCONNECTED
                if not replayed and self.provider_config is not None:
                    self.provider_config.note_client_message()

                ## GUARDRAIL: intercept conversation.item.create and instructions for text-based injection.
                guardrail_turn_detection_injected = False
                msg_type: object = None
                starts_response = False
                try:
                    client_event = _decode_json_object(message)
                    msg_type = client_event.get("type")
                    starts_response = self._client_event_starts_response(client_event)
                    if msg_type == "conversation.item.create":
                        self._pending_guardrail_message = None

                    guarded_item = realtime_guarded_item(
                        client_event,
                        self._forwards_response_instructions,
                        forwards_session_instructions=self._forwards_session_instructions,
                        forwards_prompt_variables=self._forwards_prompt_variables,
                    )
                    if not replayed and (spoken_text := self._spoken_text_to_hold(guarded_item)) is not None:
                        await self._hold_spoken_text(spoken_text, client_event.get("event_id"))
                        continue
                    if self._held_spoken_text_bytes and self._client_event_ends_turn(client_event):
                        match await self._screen_held_spoken_texts(client_event):
                            case RealtimeGuardrailUnavailable():
                                self._client_closed = True
                                await close_after_guardrail_outage(self.websocket)
                                return ClientLoopExit.GUARDRAIL_UNAVAILABLE
                            case RealtimeGuardrailBlock():
                                pass
                            case screened_text:
                                self._replayed_client_messages = (_spoken_text_item(screened_text), message)
                                continue

                    if msg_type == "response.create" and self._pending_guardrail_message:
                        # The guardrail already sent the synthetic AI bubble — drop this
                        # response.create so OpenAI doesn't generate an additional response.
                        self._pending_guardrail_message = None
                        continue

                    match None if replayed else await self._screen_client_item(guarded_item, client_event):
                        case RealtimeGuardrailUnavailable():
                            self._client_closed = True
                            await close_after_guardrail_outage(self.websocket)
                            return ClientLoopExit.GUARDRAIL_UNAVAILABLE
                        case RealtimeGuardrailBlock():
                            if isinstance(guarded_item, RealtimeMessageText):
                                self._pending_guardrail_message = " ".join(guarded_item.texts)
                            continue
                        case RealtimeGuardrailRewrite(texts=masked_texts):
                            client_event = rewritten_event(
                                client_event, masked_texts, prompt_variables=self._forwards_prompt_variables
                            )
                            message = json.dumps(client_event)
                        case None:
                            pass

                    if msg_type == "session.update":
                        forwarded, guardrail_turn_detection_injected = self._forwarded_session_update(client_event)
                        if guardrail_turn_detection_injected:
                            verbose_logger.debug(
                                "Injected turn_detection into first session.update for audio transcription guardrails"
                            )
                        if forwarded is not client_event:
                            client_event = forwarded
                            message = json.dumps(client_event)

                    if (
                        msg_type == "response.create"
                        and self._remaps_all_beta_fields_to_ga
                        and (beta_response := as_str_mapping(client_event.get("response"))) is not None
                    ):
                        client_event = {
                            **client_event,
                            "response": self._remap_beta_response_to_ga(
                                beta_response, drop_temperature=self._drop_params
                            ),
                        }
                        message = json.dumps(client_event)

                    if (
                        msg_type == "conversation.item.create"
                        and self._bridges_beta_client_to_ga
                        and (beta_item := as_str_mapping(client_event.get("item"))) is not None
                    ):
                        client_event = {**client_event, "item": beta_item_to_ga(beta_item)}
                        message = json.dumps(client_event)

                except (json.JSONDecodeError, AttributeError):
                    pass

                if self._refuses_unscreened_audio(msg_type):
                    await self._refuse_unscreened_audio(msg_type, message)
                    continue

                if self._ended_over_token_limit:
                    continue

                if starts_response and await self._refuses_turn_over_token_limit():
                    continue

                ## LOGGING
                # Log after any in-place modifications (GA remap, guardrail
                # turn_detection injection) so audit logs reflect what we
                # actually forward to the backend.
                self.store_input(message=message)

                if self._holds_client_content(msg_type, message):
                    self._hold_client_content(message)
                    continue
                if self._held_client_content and msg_type != "session.update":
                    await self._send_setup_before_content(msg_type)

                if msg_type in RealTimeStreaming._CLIENT_CONTENT_TYPES and self._uses_deferred_backend_setup():
                    await self._send_setup_before_content(msg_type)

                if self._should_buffer_client_message_until_setup(message):
                    self._buffer_pending_message_until_setup(message)
                    continue

                if self._pending_messages_until_setup:
                    should_send_setup_before_buffered_messages = (
                        not self._backend_setup_complete
                        and not self._flushing_pending_messages_until_setup
                        and msg_type in SESSION_UPDATE_EVENT_TYPES
                    )
                    if not should_send_setup_before_buffered_messages:
                        self._buffer_pending_message_until_setup(message)
                        if self._backend_setup_complete and not self._flushing_pending_messages_until_setup:
                            await self._flush_pending_messages_until_setup()
                        continue

                if self._flushing_pending_messages_until_setup:
                    self._buffer_pending_message_until_setup(message)
                    continue

                ## FORWARD TO BACKEND
                # Only mark the guardrail turn_detection update as sent after the
                # backend actually accepted the message. Setting the flag earlier
                # would permanently disable the injection if ``_send_to_backend``
                # raised — neither this loop nor
                # ``_maybe_send_guardrail_turn_detection_update`` would retry.
                if msg_type == "session.update" and self.provider_config is None:
                    await self._send_session_gate_once()
                if msg_type == "session.update" and await self._rejected_setup_session_update(message):
                    continue
                if msg_type == "session.update" and self._holds_session_updates_until_first_content():
                    await self._hold_session_update(message)
                    if self._pending_messages_until_setup:
                        await self._send_held_session_update_as_setup()
                    continue
                if msg_type == "response.cancel" and await self._cancelled_response_locally(message):
                    continue
                if msg_type in RealTimeStreaming._CLIENT_CONTENT_TYPES:
                    await self._send_setup_before_content(msg_type)
                sent = await self._send_client_message_to_backend(message)
                if guardrail_turn_detection_injected and sent:
                    self._guardrail_turn_detection_update_sent = True

        except websockets.exceptions.ConnectionClosed as e:
            verbose_logger.debug("Backend closed while forwarding a client message: %s", e)
            return ClientLoopExit.BACKEND_CLOSED
        except Exception as e:
            verbose_logger.debug("Error in client ack messages: %s", e)
            return ClientLoopExit.RELAY_FAILED

    async def bidirectional_forward(self) -> None:
        if self._is_translation_session and not self._listens_only and translation_guardrails_apply(self.request_data):
            await self.websocket.send_text(
                realtime_error_event(TRANSLATION_GUARDRAILS_UNSUPPORTED_MESSAGE, error_type="guardrail_error")
            )
            await self.websocket.close(code=1008, reason=TRANSLATION_GUARDRAILS_UNSUPPORTED_MESSAGE)
            return
        forward_task: Final = asyncio.create_task(self.backend_to_client_send_messages())
        client_task: Final = asyncio.create_task(self.client_ack_messages())
        try:
            await asyncio.wait((forward_task, client_task), return_when=asyncio.FIRST_COMPLETED)
            if self._ended_over_token_limit:
                await forward_task
                return
            client_exit: Final = client_task.result() if client_task.done() else None
            self._client_exit = client_exit
            if client_exit in _CLIENT_LOOP_FAILED and self.logging_obj:
                self.logging_obj.model_call_details[REALTIME_SESSION_ENDED_ABNORMALLY_KEY] = True
            if client_exit in _CLIENT_LOOP_ENDED_SESSION:
                return
            close: Final = await forward_task
            if not close.ended_cleanly and self.logging_obj:
                self.logging_obj.model_call_details[REALTIME_SESSION_ENDED_ABNORMALLY_KEY] = True
            await self._close_client(close, notify=not self._terminal_error_sent)
        finally:
            forward_task.cancel()
            client_task.cancel()
            await asyncio.gather(forward_task, client_task, return_exceptions=True)

    async def _close_client(self, close: BackendClose, notify: bool = True) -> None:
        if self._client_closed:
            return
        self._client_closed = True
        redacted_message: Final = redact_internal_details_from_client_message(close.message)
        redacted_reason: Final = redact_internal_details_from_client_message(close.reason)
        try:
            if notify and not close.ended_cleanly:
                await self.websocket.send_text(realtime_error_event(redacted_message, error_type=close.error_type))
            await self.websocket.close(
                code=client_close_code(close.code),
                reason=websocket_close_reason(redacted_reason, fallback=redacted_message),
            )
        except Exception as e:  # noqa: BLE001  # the client may already be gone; the session is over either way
            verbose_logger.debug("Could not relay the upstream close to the client: %s", e)


def client_sent_openai_beta_realtime_header(websocket: object) -> bool:
    """True when the client WebSocket includes ``OpenAI-Beta: realtime=v1``."""
    return RealTimeStreaming.detect_beta_header(websocket)
