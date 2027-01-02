import asyncio
import json
import re
from collections import deque
from collections.abc import Mapping
from dataclasses import dataclass
from itertools import chain
from types import MappingProxyType
from typing import Final, Literal
from urllib.parse import urlencode

from pydantic import JsonValue, TypeAdapter, ValidationError
from typing_extensions import Self
from websockets.exceptions import ConnectionClosed
from websockets.frames import Close

from litellm import verbose_logger
from litellm._uuid import uuid
from litellm.litellm_core_utils.litellm_logging import Logging
from litellm.litellm_core_utils.realtime_guardrails import RealtimeMessageText, realtime_guarded_item
from litellm.llms.base_llm.realtime.transcription_protocol import (
    RealtimeTranscriptionProtocolError,
    build_realtime_wss_url,
    error_event,
    json_mapping,
    json_object,
    json_string,
    new_event_id,
)
from litellm.llms.base_llm.realtime.transformation import BaseRealtimeConfig, RealtimeBackend
from litellm.llms.elevenlabs.common_utils import ElevenLabsException, normalize_model, realtime_kind
from litellm.llms.elevenlabs.realtime.backend import (
    DIALOGUE_CLOSE,
    DIALOGUE_FLUSH,
    DIALOGUE_KEEP_ALIVE,
    DIALOGUE_MAX_IDLE_SECONDS,
    KEEPALIVE_SECONDS,
    OPEN_TIMEOUT_SECONDS,
    ElevenLabsRealtimeBackend,
    RealtimeConnect,
    open_realtime_websocket,
)
from litellm.llms.elevenlabs.realtime.transformation import (
    ElevenLabsProtocolError,
    SessionUpdateRejected,
    realtime_api_key,
)
from litellm.llms.elevenlabs.text_to_speech.transformation import ElevenLabsTextToSpeechConfig
from litellm.secret_managers.main import get_secret_str
from litellm.types.llms.elevenlabs import ElevenLabsDialogueMessage, ElevenLabsDialogueOptions
from litellm.types.llms.openai import (
    OpenAIRealtimeContentPartDone,
    OpenAIRealtimeDoneEvent,
    OpenAIRealtimeEvents,
    OpenAIRealtimeOutputItemDone,
    OpenAIRealtimeResponseAudioDone,
    OpenAIRealtimeResponseContentPart,
    OpenAIRealtimeResponseContentPartAdded,
    OpenAIRealtimeResponseDelta,
    OpenAIRealtimeResponseDoneObject,
    OpenAIRealtimeStreamResponseBaseObject,
    OpenAIRealtimeStreamResponseOutputItem,
    OpenAIRealtimeStreamResponseOutputItemAdded,
    OpenAIRealtimeStreamSessionEvents,
)
from litellm.types.realtime import RealtimeResponseTransformInput, RealtimeResponseTypedDict

_PATH: Final = "/v1/text-to-dialogue/stream-input"
_GENERATION_MIN_CHARACTERS: Final = 40
_GENERATION_MIN_WORDS: Final = 8
_MAX_INPUT_CHARACTERS: Final = 2000
_JSON_VALUE: Final[TypeAdapter[JsonValue]] = TypeAdapter(JsonValue)
_INPUT_CHUNK: Final = re.compile(
    rf".{{1,{_MAX_INPUT_CHARACTERS - 1}}}(?:\s|\Z)|.{{1,{_MAX_INPUT_CHARACTERS}}}", re.DOTALL
)
_OPENAI_OUTPUT_FORMATS: Final = MappingProxyType(
    {
        "pcm_24000": ("pcm16", "audio/pcm"),
        "ulaw_8000": ("g711_ulaw", "audio/pcmu"),
        "alaw_8000": ("g711_alaw", "audio/pcma"),
    }
)


def _voice_id(voice: str) -> str:
    name: Final = voice.strip()
    if not name:
        raise ElevenLabsProtocolError("ElevenLabs requires a non-empty voice ID")
    return ElevenLabsTextToSpeechConfig.VOICE_MAPPINGS.get(name.lower(), name)


@dataclass(frozen=True, slots=True)
class _Waiting:
    words: int = 0
    last_word_at: int = 0
    end: int = 0

    def after(self, typed: str, at: int) -> "_Waiting":
        trimmed: Final = typed.rstrip()
        if not trimmed:
            return self
        continues_last_word: Final = self.words > 0 and self.end == at and not typed[0].isspace()
        typed_words: Final = len(trimmed.split(None, _GENERATION_MIN_WORDS))
        return _Waiting(
            words=min(self.words + typed_words - (1 if continues_last_word else 0), _GENERATION_MIN_WORDS),
            last_word_at=(
                self.last_word_at
                if continues_last_word and typed_words == 1
                else at + len(trimmed) - len(trimmed.rsplit(None, 1)[-1])
            ),
            end=at + len(trimmed),
        )

    def starts_generation(self, characters: int) -> bool:
        return self.words >= _GENERATION_MIN_WORDS and characters >= _GENERATION_MIN_CHARACTERS

    def held_back(self) -> "_Waiting":
        return _Waiting(words=1, last_word_at=self.last_word_at, end=self.end)


def _registration(voice: str) -> str:
    return json.dumps({"voices": [voice]})


def _requested_format(value: JsonValue) -> str | None:
    match value:
        case str():
            return value
        case {"type": "audio/pcm", "rate": rate} if rate != 24000:
            return None
        case {"type": str(kind)}:
            return kind
        case _:
            return None


def _keeps_output_format(value: JsonValue, output_format: str) -> bool:
    requested: Final = _requested_format(value)
    return requested == output_format or requested in _OPENAI_OUTPUT_FORMATS.get(output_format, ())


def _openai_output_format(output_format: str) -> str:
    names: Final = _OPENAI_OUTPUT_FORMATS.get(output_format)
    return output_format if names is None else names[0]


def _is_empty_text_part(part: JsonValue) -> bool:
    return isinstance(part, dict) and part.get("type") == "input_text" and part.get("text") == ""


def _is_empty_user_text(item: JsonValue | None) -> bool:
    if not isinstance(item, dict) or item.get("role", "user") != "user":
        return False
    content: Final = item.get("content")
    return isinstance(content, list) and bool(content) and all(map(_is_empty_text_part, content))


def _input_chunks(text: str) -> tuple[str, ...]:
    if len(text) <= _MAX_INPUT_CHARACTERS:
        return (text,)
    return tuple(_INPUT_CHUNK.findall(text))


def _honored(setting: str, value: JsonValue, output_format: str) -> bool:
    match setting:
        case "type" | "model" | "voice" | "audio" | "audio.output" | "audio.output.voice":
            return True
        case "modalities" | "output_modalities":
            return isinstance(value, list) and "audio" in value
        case "output_audio_format" | "audio.output.format":
            return _keeps_output_format(value, output_format)
        case _:
            return value in (None, "", [], {})


def _ignored_settings(session: Mapping[str, JsonValue], output_format: str) -> tuple[str, ...]:
    audio: Final = json_mapping(session.get("audio"), "audio")
    output: Final = json_mapping(audio.get("output"), "audio.output")
    settings: Final = (
        *session.items(),
        *((f"audio.{key}", value) for key, value in audio.items()),
        *((f"audio.output.{key}", value) for key, value in output.items()),
    )
    return tuple(setting for setting, value in settings if not _honored(setting, value, output_format))


def _ignored_response_settings(response: Mapping[str, JsonValue], output_format: str, voice: str) -> tuple[str, ...]:
    ignored: Final = _ignored_settings(response, output_format)
    audio: Final = json_mapping(response.get("audio"), "audio")
    output: Final = json_mapping(audio.get("output"), "audio.output")
    requested: Final = json_string(output.get("voice", response.get("voice")), "voice")
    if requested is None or _voice_id(requested) == voice:
        return ignored
    return (*ignored, "voice")


def _error_type(status_code: int) -> str:
    if status_code == 429:
        return "rate_limit_exceeded"
    return "server_error" if status_code >= 500 else "invalid_request_error"


def _dialogue_error(message: ElevenLabsDialogueMessage) -> ElevenLabsException:
    if message.error in ("authentication_required", "invalid_api_key", "unauthorized"):
        return ElevenLabsException(status_code=401, message="ElevenLabs dialogue authentication failed")
    if message.error in (
        "quota_exceeded",
        "rate_limited",
        "rate_limit_exceeded",
        "concurrent_limit_exceeded",
        "too_many_concurrent_requests",
        "system_busy",
    ):
        return ElevenLabsException(status_code=429, message="ElevenLabs dialogue limit exceeded")
    return ElevenLabsException(
        status_code=502 if message.code == 1011 else 400,
        message=f"ElevenLabs rejected the dialogue request: {message.error}",
    )


class ElevenLabsDialogueConfig(BaseRealtimeConfig):
    def __init__(
        self,
        options: ElevenLabsDialogueOptions | None = None,
        *,
        connect: RealtimeConnect = open_realtime_websocket,
        drop_params: bool = False,
        keepalive_seconds: float = KEEPALIVE_SECONDS,
        max_idle_seconds: float = DIALOGUE_MAX_IDLE_SECONDS,
    ) -> None:
        self._options: Final = options or ElevenLabsDialogueOptions()
        self._connect: Final = connect
        self._drop_params: Final = drop_params
        self._keepalive_seconds: Final = keepalive_seconds
        self._max_idle_seconds: Final = max_idle_seconds
        self._voice = _voice_id(self._options.voice)
        self._session_id = ""
        self._registered = False
        self._closing = False
        self._response_id = f"resp_{uuid.uuid4().hex}"
        self._response_started = False
        self._characters = 0
        self._generating_through = 0
        self._waiting = _Waiting()
        self._flushed: Final = deque[int]()
        self._new_turn = False
        self._received_audio = False
        self._generated_at_last_audio = 0
        self._billed_turn = False
        self._refusal: ElevenLabsException | None = None
        self._backend: ElevenLabsRealtimeBackend | None = None

    @classmethod
    def from_params(cls, params: Mapping[str, object], *, drop_params: bool = False) -> Self:
        return cls(
            ElevenLabsDialogueOptions.model_validate(
                {key: params[key] for key in ElevenLabsDialogueOptions.model_fields if params.get(key) is not None}
            ),
            drop_params=drop_params,
        )

    def validate_environment(
        self, headers: Mapping[str, str], model: str, api_key: str | None = None
    ) -> dict[str, str]:  # mutable-ok: BaseRealtimeConfig contract
        return {
            **{key: value for key, value in headers.items() if key.lower() not in ("authorization", "xi-api-key")},
            "xi-api-key": realtime_api_key(api_key),
        }

    def get_complete_url(self, api_base: str | None, model: str, api_key: str | None = None) -> str:
        if realtime_kind(model) != "dialogue":
            raise ValueError(f"Unsupported ElevenLabs dialogue model: {model}")
        url: Final = build_realtime_wss_url(
            api_base or get_secret_str("ELEVENLABS_API_BASE"),
            default_url=f"wss://api.elevenlabs.io{_PATH}",
            path=_PATH,
            provider="ElevenLabs",
        )
        options: Final = self._options
        fields: Final = (
            ("model_id", normalize_model(model)),
            ("output_format", options.output_format),
            ("language_code", options.language_code),
            ("apply_text_normalization", options.apply_text_normalization),
            ("seed", options.seed),
            ("enable_logging", str(options.enable_logging).lower() if options.enable_logging is not None else None),
        )
        query: Final = urlencode(tuple((key, value) for key, value in fields if value is not None))
        return f"{url}?{query}"

    async def open_backend(self, url: str, headers: Mapping[str, str]) -> RealtimeBackend:
        backend: Final = ElevenLabsRealtimeBackend(
            url,
            headers,
            connect=self._connect,
            on_dialogue_event=self._record_dialogue_event,
            keepalive_seconds=self._keepalive_seconds,
            max_idle_seconds=self._max_idle_seconds,
        )
        backend.start_prewarm()
        self._backend = backend
        return backend

    def note_client_message(self) -> None:
        if self._backend is not None:
            self._backend.note_client_activity()

    def requires_session_configuration(self) -> bool:
        return True

    def transform_session_created_event(
        self, model: str, logging_session_id: str, session_configuration_request: str | None = None
    ) -> OpenAIRealtimeStreamSessionEvents:
        self._session_id = logging_session_id
        return self._session(model, "session.created")

    def _session(
        self, model: str, kind: Literal["session.created", "session.updated"]
    ) -> OpenAIRealtimeStreamSessionEvents:
        return {
            "type": kind,
            "event_id": new_event_id(),
            "session": {
                "id": self._session_id,
                "model": normalize_model(model),
                "voice": self._voice,
                "modalities": ["audio"],
                "output_audio_format": _openai_output_format(self._options.output_format),
            },
        }

    def _session_voice(self, session: Mapping[str, JsonValue], model: str) -> str | SessionUpdateRejected:
        if session.get("type") not in (None, "realtime"):
            return SessionUpdateRejected("ElevenLabs dialogue requires a realtime session")
        requested: Final = json_string(session.get("model"), "model")
        if requested is not None and normalize_model(requested) != normalize_model(model):
            return SessionUpdateRejected("The session model cannot be changed")
        refusal: Final = self._refused_settings(_ignored_settings(session, self._options.output_format))
        if refusal is not None:
            return SessionUpdateRejected(refusal)
        audio: Final = json_mapping(session.get("audio"), "audio")
        output: Final = json_mapping(audio.get("output"), "audio.output")
        voice: Final = json_string(output.get("voice", session.get("voice")), "voice")
        selected: Final = self._voice if voice is None else _voice_id(voice)
        if self._registered and self._voice != selected:
            return SessionUpdateRejected("ElevenLabs registers one voice per connection")
        return selected

    def _refused_settings(self, ignored: tuple[str, ...]) -> str | None:
        if not ignored:
            return None
        if not self._drop_params:
            return f"ElevenLabs dialogue cannot apply {', '.join(ignored)}. Leave them out or set drop_params"
        verbose_logger.warning("ElevenLabs dialogue: dropping unsupported settings %s", ignored)
        return None

    def _setup(self) -> tuple[str, ...]:
        if self._registered:
            return ()
        self._registered = True
        return (_registration(self._voice),)

    def client_event_starts_response(self, client_event: Mapping[str, object]) -> bool:
        return client_event.get("type") == "conversation.item.create"

    def client_event_ends_turn(self, client_event: Mapping[str, object]) -> bool:
        match client_event:
            case {"type": "response.create"}:
                return self._applies_response_options(client_event.get("response"))
            case {"type": "session.close"}:
                return True
            case {"flush": True} | {"close_socket": True} if len(client_event) == 1:
                return True
            case _:
                return False

    def _applies_response_options(self, response: object) -> bool:
        try:
            ignored: Final = self._ignored_response_options(_JSON_VALUE.validate_python(response))
        except (ValidationError, RealtimeTranscriptionProtocolError):
            return False
        return self._drop_params or not ignored

    def _ignored_response_options(self, response: JsonValue | None) -> tuple[str, ...]:
        return _ignored_response_settings(json_mapping(response, "response"), self._options.output_format, self._voice)

    def has_assistant_turn(self) -> bool:
        return False

    def ends_sessions_with_normal_close(self) -> bool:
        return True

    def forwards_session_instructions(self) -> bool:
        return False

    def _user_text_frames(self, event: Mapping[str, JsonValue]) -> tuple[str, ...]:
        item: Final = realtime_guarded_item(event)
        if item is None and _is_empty_user_text(event.get("item")):
            return ()
        if not isinstance(item, RealtimeMessageText) or item.role != "user":
            raise ElevenLabsProtocolError("Send a user message with input_text content")
        chunks: Final = tuple(chain.from_iterable(_input_chunks(text) for text in item.texts))
        inputs: Final = tuple(
            {
                "text": chunk,
                "voice_id": self._voice,
                **({"new_turn": True} if self._new_turn and index == 0 else {}),
            }
            for index, chunk in enumerate(chunks)
        )
        frames: Final = (
            (inputs,)
            if sum(len(chunk) for chunk in chunks) <= _MAX_INPUT_CHARACTERS
            else tuple((part,) for part in inputs)
        )
        return (*self._setup(), *(json.dumps({"inputs": frame}) for frame in frames))

    def transform_realtime_request(
        self, message: str, model: str, session_configuration_request: str | None = None
    ) -> tuple[str, ...]:
        if self._closing:
            raise ElevenLabsProtocolError("The dialogue session is closing")
        event: Final = json_object(message, ElevenLabsProtocolError)
        match event:
            case {"type": "session.update"}:
                voice: Final = self._session_voice(json_mapping(event.get("session"), "session"), model)
                if isinstance(voice, SessionUpdateRejected):
                    raise ElevenLabsProtocolError(voice.reason)
                self._voice = voice
                return (_registration(voice),) if self._registered else self._setup()
            case {"type": "conversation.item.create"}:
                return self._user_text_frames(event)
            case {"type": "response.create"}:
                refusal: Final = self._refused_settings(self._ignored_response_options(event.get("response")))
                if refusal is not None:
                    raise ElevenLabsProtocolError(refusal)
                if not self._characters:
                    raise ElevenLabsProtocolError("Send text with conversation.item.create before response.create")
                return self._flush()
            case {"type": "response.cancel"} if not self._drop_params:
                raise ElevenLabsProtocolError("response.cancel is not supported by ElevenLabs Text to Dialogue")
            case {"type": "session.close"}:
                return self._close()
            case {"flush": True} if len(event) == 1:
                return self._flush()
            case {"close_socket": True} if len(event) == 1:
                return self._close()
            case {"keep_alive": True} if len(event) == 1:
                return (DIALOGUE_KEEP_ALIVE,) if self._registered else ()
            case {"type": event_type} if self._drop_params:
                verbose_logger.warning("ElevenLabs dialogue: dropping unsupported client event %s", event_type)
                return ()
            case _:
                raise ElevenLabsProtocolError("Unsupported ElevenLabs dialogue event")

    def _flush(self) -> tuple[str, ...]:
        return (DIALOGUE_FLUSH,) if self._characters else ()

    def _close(self) -> tuple[str, ...]:
        self._closing = True
        return (*self._setup(), DIALOGUE_CLOSE)

    def _reject(self, error: ElevenLabsException) -> None:
        self._closing = True
        self._waiting = _Waiting()
        if self._received_audio:
            self._characters = self._generated_at_last_audio
            self._generating_through = self._characters
            self._flushed.clear()
            return
        self._characters = 0
        self._generating_through = 0
        self._flushed.clear()
        if not self._billed_turn and self._refusal is None:
            self._refusal = error

    def _record_dialogue_event(self, message: str | Close) -> None:
        if isinstance(message, Close):
            if message.code != 1000 or self._characters or self._flushed:
                self._reject(
                    ElevenLabsException(
                        status_code=403 if message.code == 1008 else 502,
                        message="ElevenLabs closed the dialogue session before completing synthesis",
                    )
                )
            return
        if message == DIALOGUE_KEEP_ALIVE:
            return
        if message in (DIALOGUE_FLUSH, DIALOGUE_CLOSE):
            self._new_turn = True
            if self._characters:
                self._flushed.append(self._characters)
                self._characters = 0
                self._generating_through = 0
                self._waiting = _Waiting()
            return
        inputs: Final = json_object(message).get("inputs")
        if isinstance(inputs, list):
            self._new_turn = False
            typed: Final = "".join(
                text for part in inputs if isinstance(part, dict) and isinstance(text := part.get("text"), str)
            )
            self._waiting = self._waiting.after(typed, self._characters)
            self._characters += len(typed)
            if self._waiting.starts_generation(self._characters - self._generating_through):
                self._generating_through = self._waiting.last_word_at
                self._waiting = self._waiting.held_back()

    def _start_generation(self) -> None:
        self._generating_through = self._characters
        self._waiting = _Waiting()

    def session_refusal(self) -> Exception | None:
        return self._refusal

    def accepts_transcription_intent(self) -> bool:
        return False

    def _response_item(
        self, status: Literal["completed", "incomplete", "in_progress"]
    ) -> OpenAIRealtimeStreamResponseOutputItem:
        return {
            "id": f"item_{self._response_id}",
            "object": "realtime.item",
            "type": "message",
            "role": "assistant",
            "status": status,
            "content": [{"type": "output_audio", "transcript": None}],
        }

    def _start_response(self) -> tuple[OpenAIRealtimeEvents, ...]:
        if self._response_started:
            return ()
        self._response_started = True
        response: Final[OpenAIRealtimeStreamResponseBaseObject] = {
            "type": "response.created",
            "event_id": new_event_id(),
            "response": {
                "id": self._response_id,
                "object": "realtime.response",
                "status": "in_progress",
                "status_details": None,
                "output": [],
                "output_modalities": ["audio"],
                "usage": None,
            },
        }
        item: Final = self._response_item("in_progress")
        item_added: Final[OpenAIRealtimeStreamResponseOutputItemAdded] = {
            "type": "response.output_item.added",
            "event_id": new_event_id(),
            "response_id": self._response_id,
            "output_index": 0,
            "item": {**item, "content": []},
        }
        part: Final[OpenAIRealtimeResponseContentPart] = {"type": "audio", "transcript": None}
        part_added: Final[OpenAIRealtimeResponseContentPartAdded] = {
            "type": "response.content_part.added",
            "event_id": new_event_id(),
            "response_id": self._response_id,
            "item_id": f"item_{self._response_id}",
            "output_index": 0,
            "content_index": 0,
            "part": part,
        }
        return response, item_added, part_added

    def _done(self, characters: int, status: Literal["completed", "incomplete"]) -> OpenAIRealtimeDoneEvent:
        response: Final[OpenAIRealtimeResponseDoneObject] = {
            "id": self._response_id,
            "object": "realtime.response",
            "status": status,
            "status_details": None,
            "output": [self._response_item(status)],
            "output_modalities": ["audio"],
            "usage": {"input_characters": characters, "input_tokens": 0, "output_tokens": 0, "total_tokens": 0},
        }
        return {
            "type": "response.done",
            "event_id": new_event_id(),
            "response": response,
        }

    def unbilled_response_on_session_close(self, model: str) -> OpenAIRealtimeDoneEvent | None:
        remaining: Final = sum(self._flushed) + self._generating_through
        if self._refusal is not None or not remaining:
            return None
        self._flushed.clear()
        self._characters = 0
        self._generating_through = 0
        self._waiting = _Waiting()
        return self._done(remaining, "incomplete")

    def _finish_turn(
        self, final: bool, status: Literal["completed", "incomplete"] = "completed"
    ) -> tuple[OpenAIRealtimeEvents, ...]:
        if not self._flushed and not self._characters:
            return ()
        drain: Final = final or not self._flushed
        characters: Final = sum(self._flushed) + self._characters if drain else self._flushed.popleft()
        if drain:
            self._characters = 0
            self._generating_through = 0
            self._waiting = _Waiting()
            self._flushed.clear()
        audio_done: Final[OpenAIRealtimeResponseAudioDone] = {
            "type": "response.output_audio.done",
            "event_id": new_event_id(),
            "response_id": self._response_id,
            "item_id": f"item_{self._response_id}",
            "output_index": 0,
            "content_index": 0,
        }
        content_done: Final[OpenAIRealtimeContentPartDone] = {
            "type": "response.content_part.done",
            "event_id": new_event_id(),
            "response_id": self._response_id,
            "item_id": f"item_{self._response_id}",
            "output_index": 0,
            "content_index": 0,
            "part": {"type": "audio", "transcript": None},
        }
        item_done: Final[OpenAIRealtimeOutputItemDone] = {
            "type": "response.output_item.done",
            "event_id": new_event_id(),
            "response_id": self._response_id,
            "output_index": 0,
            "item": self._response_item(status),
        }
        done: Final = self._done(characters, status)
        self._billed_turn = True
        self._received_audio = False
        started: Final = self._start_response()
        self._response_started = False
        self._response_id = f"resp_{uuid.uuid4().hex}"
        return (*started, audio_done, content_done, item_done, done)

    def _events(self, message: ElevenLabsDialogueMessage, model: str) -> tuple[OpenAIRealtimeEvents, ...]:
        if message.error:
            error: Final = _dialogue_error(message)
            self._reject(error)
            completed: Final = self._finish_turn(final=True, status="incomplete") if self._response_started else ()
            return (
                *completed,
                error_event(error.message, _error_type(error.status_code), code=message.error),
            )
        if message.voices:
            return (self._session(model, "session.updated"),)
        if message.audio:
            self._received_audio = True
            if not self._flushed and not self._generating_through:
                self._start_generation()
            self._generated_at_last_audio = self._flushed[0] if self._flushed else self._generating_through
            delta: Final[OpenAIRealtimeResponseDelta] = {
                "type": "response.output_audio.delta",
                "event_id": new_event_id(),
                "response_id": self._response_id,
                "item_id": f"item_{self._response_id}",
                "output_index": 0,
                "content_index": 0,
                "delta": message.audio,
            }
            started: Final = self._start_response()
            if message.is_final_audio_for_turn or message.is_final:
                return (*started, delta, *self._finish_turn(message.is_final))
            return (*started, delta)
        if message.is_final_audio_for_turn or message.is_final:
            return self._finish_turn(message.is_final)
        return ()

    def transform_realtime_response(
        self,
        message: str | bytes,
        model: str,
        logging_obj: Logging,
        realtime_response_transform_input: RealtimeResponseTransformInput,
    ) -> RealtimeResponseTypedDict:
        try:
            frame: Final = ElevenLabsDialogueMessage.model_validate_json(message)
        except ValidationError:
            return {
                **realtime_response_transform_input,
                "response": error_event("Invalid ElevenLabs dialogue frame"),
            }
        return {
            **realtime_response_transform_input,
            "response": list(self._events(frame, model)),
            "terminal_error": bool(frame.error),
        }

    async def health_check(self, model: str, api_base: str | None, api_key: str | None) -> bool:
        url: Final = self.get_complete_url(api_base, model)
        headers: Final = self.validate_environment({}, model, api_key)
        backend: Final = await self._connect(url, headers)
        async with backend:
            try:
                return await asyncio.wait_for(self._probe(backend), OPEN_TIMEOUT_SECONDS)
            except asyncio.TimeoutError:
                raise ElevenLabsException(
                    status_code=504, message="ElevenLabs dialogue health check timed out"
                ) from None
            except (ConnectionClosed, ValidationError):
                raise ElevenLabsException(status_code=502, message="ElevenLabs dialogue health check failed") from None

    async def _probe(self, backend: RealtimeBackend) -> bool:
        await backend.send(_registration(self._voice))
        await backend.send(DIALOGUE_CLOSE)
        while True:
            match ElevenLabsDialogueMessage.model_validate_json(await backend.recv()):
                case ElevenLabsDialogueMessage(error=str()) as failure:
                    raise _dialogue_error(failure)
                case ElevenLabsDialogueMessage(is_final=True):
                    return True
                case _:
                    continue
