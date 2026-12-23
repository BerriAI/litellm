import asyncio
import base64
import json
import math
import os
import unicodedata
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass, replace
from types import MappingProxyType
from typing import Final, get_args
from urllib.parse import urlencode

from pydantic import JsonValue, StrictStr, TypeAdapter, ValidationError
from typing_extensions import assert_never
from websockets.exceptions import ConnectionClosed

from litellm import verbose_logger
from litellm._uuid import uuid
from litellm.litellm_core_utils.audio_utils.utils import normalized_audio_duration_seconds
from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj
from litellm.llms.base_llm.realtime.transcription_protocol import (
    RealtimeTranscriptionProtocolError,
    TranscriptionAudioFormat,
    build_realtime_wss_url,
    cleared_event,
    completed_event,
    decode_pcm16_append,
    delta_event,
    duration_usage,
    error_event,
    json_integer,
    json_mapping,
    json_object,
    parse_transcription_session_update,
    speech_event,
    transcription_session,
    transcription_session_created_event,
    transcription_session_updated_event,
    uses_server_vad,
)
from litellm.llms.base_llm.realtime.transformation import (
    BaseRealtimeConfig,
    RealtimeBackend,
    RealtimeSessionUpdateRejection,
)
from litellm.llms.elevenlabs.common_utils import ElevenLabsException, normalize_model, supports_realtime
from litellm.llms.elevenlabs.realtime.backend import (
    OPEN_TIMEOUT_SECONDS,
    ElevenLabsRealtimeBackend,
    RealtimeConnect,
    open_realtime_websocket,
)
from litellm.secret_managers.main import get_secret_str
from litellm.types.llms.elevenlabs import (
    ElevenLabsCommitStrategy,
    ElevenLabsCommittedTranscript,
    ElevenLabsErrorMessage,
    ElevenLabsErrorType,
    ElevenLabsInputAudioChunk,
    ElevenLabsParsedServerMessage,
    ElevenLabsPartialTranscript,
    ElevenLabsProviderEvent,
    ElevenLabsRealtimeConfigure,
    ElevenLabsRealtimeOptions,
    ElevenLabsServerMessage,
    ElevenLabsServerMessageUnion,
    ElevenLabsSessionStarted,
    ElevenLabsWarning,
)
from litellm.types.llms.openai import (
    OpenAIRealtimeElevenLabsExtensionEvent,
    OpenAIRealtimeEvents,
    OpenAIRealtimeTranscriptionSession,
    OpenAIRealtimeTranscriptionSessionCreated,
)
from litellm.types.realtime import (
    RealtimeInputAudioTranscriptionUsage,
    RealtimeResponseTransformInput,
    RealtimeResponseTypedDict,
)

DEFAULT_ELEVENLABS_REALTIME_URL: Final = "wss://api.elevenlabs.io/v1/speech-to-text/realtime"
MAX_AUDIO_CHUNK_BYTES: Final = 32_000
MIN_COMMIT_AUDIO_SECONDS: Final = 0.3
_REALTIME_PATH: Final = "/v1/speech-to-text/realtime"
SUPPORTED_SAMPLE_RATES: Final = frozenset((8_000, 16_000, 22_050, 24_000, 44_100, 48_000))
_DEFAULT_SAMPLE_RATE: Final = 24_000
_BACKEND_NAME: Final = "ElevenLabs Scribe realtime"
_KNOWN_SERVER_MESSAGE_TYPES: Final = frozenset(
    ("session_started", "partial_transcript", "committed_transcript", "warning", *get_args(ElevenLabsErrorType))
)
_SERVER_MESSAGE_ADAPTER: Final = TypeAdapter[ElevenLabsServerMessageUnion](ElevenLabsServerMessage)
_KEYTERMS_ADAPTER: Final = TypeAdapter[tuple[StrictStr, ...]](tuple[StrictStr, ...])
_ERROR_STATUS_CODES: Final[Mapping[ElevenLabsErrorType, int]] = MappingProxyType(
    {
        "auth_error": 401,
        "quota_exceeded": 429,
        "rate_limited": 429,
        "invalid_request": 400,
        "input_error": 400,
        "commit_throttled": 429,
        "unaccepted_terms": 403,
        "queue_overflow": 429,
        "session_time_limit_exceeded": 400,
        "chunk_size_exceeded": 413,
        "insufficient_audio_activity": 400,
    }
)


class ElevenLabsProtocolError(RealtimeTranscriptionProtocolError):
    pass


def _query_value(value: bool | float | str) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    return str(value)


def _optional_item(name: str, value: bool | float | str | None) -> Iterator[tuple[str, str]]:
    if value is not None:
        yield name, _query_value(value)


def _repeated_items(name: str, values: tuple[str, ...] | None) -> Iterator[tuple[str, str]]:
    yield from ((name, value) for value in values or ())


def _option_query_items(options: ElevenLabsRealtimeOptions) -> Iterator[tuple[str, str]]:
    yield from _repeated_items("keyterms", options.keyterms)
    yield from _repeated_items("secondary_languages", options.secondary_languages)
    yield from _optional_item("end_of_turn_threshold", options.end_of_turn_threshold)
    yield from _optional_item("eager_end_of_turn_threshold", options.eager_end_of_turn_threshold)
    yield from _optional_item("use_multi_channel", options.use_multi_channel)
    yield from _optional_item("no_verbatim", options.no_verbatim)
    yield from _optional_item("multilang_mode", options.multilang_mode)
    yield from _optional_item("include_timestamps", options.include_timestamps)
    yield from _optional_item("include_language_detection", options.include_language_detection)
    yield from _optional_item("diarize", options.diarize)
    yield from _optional_item("infer_speaker_names", options.infer_speaker_names)
    yield from _entity_items("entity_detection", options.entity_detection)
    yield from _entity_items("entity_redaction", options.entity_redaction)
    yield from _optional_item("entity_redaction_mode", options.entity_redaction_mode)
    yield from _optional_item("transcript_edit", options.transcript_edit)
    yield from _optional_item("filter_background_audio", options.filter_background_audio)
    yield from _optional_item("vad_threshold", options.vad_threshold)
    yield from _optional_item("vad_silence_threshold_secs", options.vad_silence_threshold_secs)
    yield from _optional_item("min_speech_duration_ms", options.min_speech_duration_ms)
    yield from _optional_item("min_silence_duration_ms", options.min_silence_duration_ms)
    yield from _optional_item("keepalive_interval_ms", options.keepalive_interval_ms)
    yield from _optional_item("enable_logging", options.enable_logging)


def _entity_items(name: str, values: str | tuple[str, ...] | None) -> Iterator[tuple[str, str]]:
    if isinstance(values, str):
        yield name, values
        return
    yield from _repeated_items(name, values)


@dataclass(frozen=True, slots=True)
class ElevenLabsSessionConfig:
    model: str
    sample_rate: int
    channels: int
    commit_strategy: ElevenLabsCommitStrategy
    language: str | None
    options: ElevenLabsRealtimeOptions

    @property
    def bytes_per_second(self) -> int:
        return self.sample_rate * self.channels * 2

    @property
    def usage_multiplier(self) -> float:
        return float(self.channels if self.options.use_multi_channel else 1)

    def query(self) -> str:
        return urlencode(tuple(self._query_items()))

    def openai_session(self, session_id: str) -> OpenAIRealtimeTranscriptionSession:
        return transcription_session(
            session_id=session_id,
            model=self.model,
            sample_rate=self.sample_rate,
            language=self.language,
            server_vad=self.commit_strategy == "vad",
        )

    def _query_items(self) -> Iterator[tuple[str, str]]:
        yield "model_id", self.model
        yield "audio_format", f"pcm_{self.sample_rate}"
        yield "commit_strategy", self.commit_strategy
        if self.language is not None:
            yield "language_code", self.language
        if self.channels > 1:
            yield "num_channels", str(self.channels)
        yield from _option_query_items(self.options)


def default_session_config(options: ElevenLabsRealtimeOptions, model: str) -> ElevenLabsSessionConfig:
    return ElevenLabsSessionConfig(
        model=normalize_model(model),
        sample_rate=_DEFAULT_SAMPLE_RATE,
        channels=options.num_channels or 1,
        commit_strategy=options.commit_strategy or "manual",
        language=None,
        options=options,
    )


def realtime_options_from_params(params: Mapping[str, object]) -> ElevenLabsRealtimeOptions:
    provided: Final = {
        name: params[name] for name in ElevenLabsRealtimeOptions.model_fields if params.get(name) is not None
    }
    try:
        return ElevenLabsRealtimeOptions.model_validate(provided)
    except ValidationError as e:
        raise ValueError(f"Invalid ElevenLabs realtime options: {e}") from None


@dataclass(frozen=True, slots=True)
class SessionUpdateRejected:
    """A session.update ElevenLabs can't serve. `session_config_or_raise` turns it into the client's error."""

    reason: str


def normalize_language(language: str) -> str | SessionUpdateRejected:
    primary: Final = language.strip().replace("_", "-").split("-", 1)[0].casefold()
    if not (2 <= len(primary) <= 3 and primary.isascii() and primary.isalpha()):
        return SessionUpdateRejected("language must be an ISO 639-1 or ISO 639-3 code")
    return primary


def _parse_sample_rate(audio_format: TranscriptionAudioFormat | None) -> int | SessionUpdateRejected:
    if audio_format is None:
        return _DEFAULT_SAMPLE_RATE
    if audio_format.layout == "beta":
        if audio_format.encoding != "pcm16":
            return SessionUpdateRejected(f"{_BACKEND_NAME} requires pcm16 input audio")
        return _DEFAULT_SAMPLE_RATE
    if not audio_format.is_pcm16:
        return SessionUpdateRejected(f"{_BACKEND_NAME} requires audio/pcm input audio")
    rate: Final = _DEFAULT_SAMPLE_RATE if audio_format.rate is None else audio_format.rate
    if rate not in SUPPORTED_SAMPLE_RATES:
        return SessionUpdateRejected(f"{_BACKEND_NAME} supports PCM16 at 8000, 16000, 22050, 24000, 44100, or 48000 Hz")
    return rate


def _session_options(
    payload: str, defaults: ElevenLabsRealtimeOptions, *, drop_params: bool
) -> ElevenLabsRealtimeOptions | SessionUpdateRejected:
    message: Final = json_object(payload, ElevenLabsProtocolError)
    session: Final = json_mapping(message.get("session"), "session", ElevenLabsProtocolError)
    audio: Final = json_mapping(session.get("audio"), "session.audio", ElevenLabsProtocolError)
    audio_input: Final = json_mapping(audio.get("input"), "session.audio.input", ElevenLabsProtocolError)
    beta_transcription: Final = session.get("input_audio_transcription")
    ga_transcription: Final = audio_input.get("transcription")
    transcription: Final = json_mapping(
        beta_transcription if beta_transcription is not None else ga_transcription,
        "input audio transcription",
        ElevenLabsProtocolError,
    )
    allowed: Final = frozenset(ElevenLabsRealtimeOptions.model_fields)
    unsupported_transcription: Final = tuple(
        sorted(name for name in transcription if name not in allowed | {"model", "language"})
    )
    unsupported_audio: Final = tuple(
        sorted(
            name
            for name in audio_input
            if name not in {"format", "transcription", "turn_detection", "use_multi_channel", "num_channels"}
        )
    )
    if (unsupported_transcription or unsupported_audio) and not drop_params:
        unsupported: Final = (*unsupported_transcription, *unsupported_audio)
        return SessionUpdateRejected(f"{_BACKEND_NAME} does not support session settings {unsupported}")
    if unsupported_transcription or unsupported_audio:
        verbose_logger.warning(
            "ElevenLabs realtime: dropping unsupported session settings %s",
            (*unsupported_transcription, *unsupported_audio),
        )
    requested_multi_channel: Final = audio_input.get("use_multi_channel")
    if requested_multi_channel is not None and not isinstance(requested_multi_channel, bool):
        return SessionUpdateRejected("use_multi_channel must be a boolean")
    requested_channels: Final = json_integer(
        audio_input.get("num_channels"), "session.audio.input.num_channels", ElevenLabsProtocolError
    )
    turn_detection: Final = json_mapping(
        audio_input.get("turn_detection", session.get("turn_detection")),
        "turn_detection",
        ElevenLabsProtocolError,
    )
    vad_threshold: Final = turn_detection.get("threshold")
    silence_ms: Final = turn_detection.get("silence_duration_ms")
    if silence_ms is not None and (isinstance(silence_ms, bool) or not isinstance(silence_ms, int)):
        return SessionUpdateRejected("turn_detection.silence_duration_ms must be an integer")
    unsupported_vad: Final = tuple(
        sorted(name for name in turn_detection if name not in {"type", "threshold", "silence_duration_ms"})
    )
    if unsupported_vad and not drop_params:
        return SessionUpdateRejected(f"{_BACKEND_NAME} does not support turn_detection settings {unsupported_vad}")
    if unsupported_vad:
        verbose_logger.warning("ElevenLabs realtime: dropping unsupported turn_detection settings %s", unsupported_vad)
    fields: Final = {
        **{name: transcription[name] for name in allowed if name in transcription and transcription[name] is not None},
        **({"use_multi_channel": requested_multi_channel} if requested_multi_channel is not None else {}),
        **({"num_channels": requested_channels} if requested_channels is not None else {}),
        **({"vad_threshold": vad_threshold} if vad_threshold is not None else {}),
        **({"vad_silence_threshold_secs": silence_ms / 1000} if silence_ms is not None else {}),
    }
    configured: Final = {name: getattr(defaults, name) for name in allowed if getattr(defaults, name) is not None}
    try:
        return ElevenLabsRealtimeOptions.model_validate({**configured, **fields})
    except ValidationError as error:
        first: Final = error.errors(include_input=False)[0]
        location: Final = ".".join(str(item) for item in first["loc"])
        return SessionUpdateRejected(f"Invalid ElevenLabs realtime setting {location}: {first['msg']}")


def _validate_option_combinations(
    options: ElevenLabsRealtimeOptions, commit_strategy: ElevenLabsCommitStrategy
) -> str | None:
    if options.keyterms is not None and (len(options.keyterms) > 100 or sum(map(len, options.keyterms)) > 1_000):
        return "keyterms must contain at most 100 entries and 1000 characters"
    if options.infer_speaker_names and not options.diarize:
        return "infer_speaker_names requires diarize"
    if options.infer_speaker_names and options.entity_redaction is not None:
        return "infer_speaker_names cannot be combined with entity_redaction"
    if options.diarize and options.filter_background_audio:
        return "diarize cannot be combined with filter_background_audio"
    if options.transcript_edit is not None and (
        options.entity_detection is not None or options.entity_redaction is not None
    ):
        return "transcript_edit cannot be combined with entity_detection or entity_redaction"
    if options.eager_end_of_turn_threshold is not None:
        threshold: Final = options.end_of_turn_threshold or 0.9
        if options.eager_end_of_turn_threshold > threshold:
            return "eager_end_of_turn_threshold must not exceed end_of_turn_threshold"
    if commit_strategy != "turn_prediction" and (
        options.end_of_turn_threshold is not None or options.eager_end_of_turn_threshold is not None
    ):
        return "end_of_turn_threshold and eager_end_of_turn_threshold require turn_prediction"
    return None


def parse_session_update(
    payload: str, options: ElevenLabsRealtimeOptions, expected_model: str, *, drop_params: bool = False
) -> ElevenLabsSessionConfig | SessionUpdateRejected:
    model: Final = normalize_model(expected_model)
    update: Final = parse_transcription_session_update(payload, ElevenLabsProtocolError)
    if update.session_type not in (None, "transcription", "realtime"):
        return SessionUpdateRejected(f"{_BACKEND_NAME} supports transcription sessions only")
    model_changed: Final = update.model is not None and normalize_model(update.model) != model
    if model_changed and not drop_params:
        return SessionUpdateRejected(
            f"realtime session model cannot be changed: send {model} or leave transcription.model out"
        )
    if model_changed:
        verbose_logger.warning("ElevenLabs realtime: dropping transcription.model %s", update.model)
    configured_options: Final = _session_options(payload, options, drop_params=drop_params)
    if isinstance(configured_options, SessionUpdateRejected):
        return configured_options
    raw_message: Final = json_object(payload, ElevenLabsProtocolError)
    raw_session: Final = json_mapping(raw_message.get("session"), "session", ElevenLabsProtocolError)
    raw_audio: Final = json_mapping(raw_session.get("audio"), "session.audio", ElevenLabsProtocolError)
    raw_input: Final = json_mapping(raw_audio.get("input"), "session.audio.input", ElevenLabsProtocolError)
    raw_transcription: Final = json_mapping(
        raw_session.get("input_audio_transcription")
        if raw_session.get("input_audio_transcription") is not None
        else raw_input.get("transcription"),
        "input audio transcription",
        ElevenLabsProtocolError,
    )
    configured_channels: Final = configured_options.num_channels
    audio_channels: Final = None if update.audio_format is None else update.audio_format.channels
    channels: Final = audio_channels or configured_channels or 1
    if audio_channels is not None and configured_channels is not None and audio_channels != configured_channels:
        return SessionUpdateRejected("audio format channels and num_channels must match")
    if channels < 1:
        return SessionUpdateRejected("num_channels must be at least one")
    turn_detection_present: Final = "turn_detection" in raw_input or "turn_detection" in raw_session
    commit_strategy: Final = (
        configured_options.commit_strategy or "manual"
        if "commit_strategy" in raw_transcription
        else ("vad" if uses_server_vad(update, _BACKEND_NAME, drop_params, ElevenLabsProtocolError) else "manual")
        if turn_detection_present
        else options.commit_strategy or "manual"
    )
    invalid_combination: Final = _validate_option_combinations(configured_options, commit_strategy)
    if invalid_combination is not None:
        return SessionUpdateRejected(invalid_combination)
    sample_rate: Final = _parse_sample_rate(update.audio_format)
    if isinstance(sample_rate, SessionUpdateRejected):
        return sample_rate
    language: Final = None if update.language is None else normalize_language(update.language)
    if isinstance(language, SessionUpdateRejected):
        return language
    return ElevenLabsSessionConfig(
        model=model,
        sample_rate=sample_rate,
        channels=channels,
        commit_strategy=commit_strategy,
        language=language,
        options=configured_options,
    )


def session_config_or_raise(outcome: ElevenLabsSessionConfig | SessionUpdateRejected) -> ElevenLabsSessionConfig:
    """The one place a rejected session.update becomes the protocol error the client receives."""
    match outcome:
        case ElevenLabsSessionConfig():
            return outcome
        case SessionUpdateRejected(reason=reason):
            raise ElevenLabsProtocolError(reason)
        case _:
            assert_never(outcome)


def session_created_event(
    config: ElevenLabsSessionConfig, session_id: str
) -> OpenAIRealtimeTranscriptionSessionCreated:
    return transcription_session_created_event(config.openai_session(session_id))


def parse_server_message(payload: str | bytes) -> ElevenLabsParsedServerMessage | None:
    try:
        text: Final = payload.decode("utf-8") if isinstance(payload, bytes) else payload
    except UnicodeDecodeError:
        raise ElevenLabsProtocolError("ElevenLabs sent a message that is not valid UTF-8") from None
    message: Final = json_object(text, ElevenLabsProtocolError)
    message_type: Final = message.get("message_type")
    if not isinstance(message_type, str):
        verbose_logger.debug("ElevenLabs realtime: dropping unsupported server message %s", message_type)
        return None
    if message_type not in _KNOWN_SERVER_MESSAGE_TYPES:
        return ElevenLabsProviderEvent(
            message_type=message_type,
            data=MappingProxyType({name: value for name, value in message.items() if name != "message_type"}),
        )
    try:
        return _SERVER_MESSAGE_ADAPTER.validate_python(message)
    except ValidationError:
        raise ElevenLabsProtocolError(f"ElevenLabs sent an invalid {message_type} message") from None


def _elevenlabs_extension_event(
    message_type: str, data: Mapping[str, JsonValue]
) -> OpenAIRealtimeElevenLabsExtensionEvent:
    return {"type": "elevenlabs.event", "event_type": message_type, "data": dict(data)}


def elevenlabs_error(message: ElevenLabsErrorMessage) -> ElevenLabsException:
    verbose_logger.warning("ElevenLabs realtime %s: %s", message.message_type, message.error)
    return ElevenLabsException(
        status_code=_ERROR_STATUS_CODES.get(message.message_type, 500),
        message=f"ElevenLabs realtime transcription failed: {message.message_type}",
    )


def _new_item_id() -> str:
    return f"item_{uuid.uuid4().hex}"


def _is_wide(text: str) -> bool:
    return any(unicodedata.east_asian_width(char) in ("W", "F") for char in text)


def _streams_by_word(text: str) -> bool:
    words: Final = text.split()
    spaced: Final = text.isascii() or len(words) > 1
    return spaced and not (words and _is_wide(words[-1]))


def _next_delta(emitted: str, text: str) -> str:
    stable: Final = " ".join(text.split())
    if stable.startswith(emitted) or not _streams_by_word(stable):
        return stable[len(emitted) :]
    new_words: Final = " ".join(stable.split()[len(emitted.split()) :])
    return f" {new_words}" if new_words and emitted else new_words


def _without_trailing_punctuation(text: str) -> str:
    end: Final = next(
        (index for index in range(len(text), 0, -1) if not unicodedata.category(text[index - 1]).startswith("P")), 0
    )
    return text[:end]


def _stable_text(previous: str | None, text: str) -> str:
    if _streams_by_word(text):
        return " ".join(text.split()[:-1])
    if previous is None:
        return ""
    return _without_trailing_punctuation(os.path.commonprefix((previous, text))[: len(text) - 1])


@dataclass(frozen=True, slots=True)
class _Turn:
    item_id: str
    emitted: str
    previous: str | None


def _cleared_events(turn: _Turn | None) -> tuple[OpenAIRealtimeEvents, ...]:
    stopped: Final[tuple[OpenAIRealtimeEvents, ...]] = (
        () if turn is None else (speech_event("input_audio_buffer.speech_stopped", turn.item_id),)
    )
    return (*stopped, cleared_event())


class ElevenLabsEventTransformer:
    def __init__(self, *, new_item_id: Callable[[], str] = _new_item_id) -> None:
        self._new_item_id: Final = new_item_id
        self._turn: _Turn | None = None
        self._unbilled_seconds: float = 0.0
        self._session_started: bool = False
        self._refusal: ElevenLabsException | None = None
        self._uncommitted_seconds: float = 0.0
        self._pending_commit_discards: tuple[bool, ...] = ()
        self._usage_multiplier: float = 1.0
        self._session_created_sent: bool = False
        self._keyterms_enabled: bool = False
        self._keyterms_usage_seconds: float = 0.0
        self._transcript_edit_usage_seconds: float = 0.0

    @property
    def refusal(self) -> ElevenLabsException | None:
        return self._refusal

    def set_usage_multiplier(self, multiplier: float) -> None:
        self._usage_multiplier = multiplier

    def set_keyterms_enabled(self, enabled: bool) -> None:
        self._keyterms_enabled = enabled

    def mark_session_created_sent(self) -> None:
        self._session_created_sent = True

    def addon_usage(self, model: str) -> tuple[tuple[str, float], ...]:
        return tuple(
            (addon_model, seconds)
            for addon_model, seconds in (
                (f"elevenlabs/{model}/keyterms", self._keyterms_usage_seconds),
                (f"elevenlabs/{model}/transcript_edit", self._transcript_edit_usage_seconds),
            )
            if seconds > 0
        )

    def record_audio(self, seconds: float) -> None:
        billed_seconds: Final = seconds * self._usage_multiplier
        self._unbilled_seconds += billed_seconds
        if self._keyterms_enabled:
            self._keyterms_usage_seconds += billed_seconds

    def queue_audio(self, seconds: float) -> None:
        self._uncommitted_seconds += seconds

    def commit_audio(self, *, discard: bool) -> float | None:
        uncommitted: Final = self._uncommitted_seconds
        if uncommitted <= 0:
            return None
        self._uncommitted_seconds = 0.0
        self._pending_commit_discards = (*self._pending_commit_discards, discard)
        return max(MIN_COMMIT_AUDIO_SECONDS - uncommitted, 0.0)

    def take_unbilled_usage(self) -> RealtimeInputAudioTranscriptionUsage | None:
        seconds: Final = self._unbilled_seconds
        if seconds <= 0:
            return None
        self._unbilled_seconds = 0.0
        return duration_usage(seconds)

    def transform(
        self, message: ElevenLabsParsedServerMessage, config: ElevenLabsSessionConfig
    ) -> tuple[OpenAIRealtimeEvents, ...]:
        match message:
            case ElevenLabsSessionStarted(session_id=session_id):
                self._session_started = True
                session: Final = config.openai_session(session_id)
                event: Final = (
                    transcription_session_updated_event(session)
                    if self._session_created_sent
                    else transcription_session_created_event(session)
                )
                return (event,)
            case ElevenLabsPartialTranscript(text=text):
                return self._partial(text, config)
            case ElevenLabsCommittedTranscript(text=text):
                return self._committed(text, config)
            case ElevenLabsWarning(warning=warning):
                verbose_logger.warning("ElevenLabs realtime warning: %s", warning)
                return (_elevenlabs_extension_event("warning", {"warning": warning}),)
            case ElevenLabsErrorMessage():
                return (self._report(elevenlabs_error(message)),)
            case ElevenLabsProviderEvent(message_type=message_type, data=data):
                return (_elevenlabs_extension_event(message_type, data),)
            case _:
                assert_never(message)

    def _report(self, error: ElevenLabsException) -> OpenAIRealtimeEvents:
        if not self._session_started and self._refusal is None:
            self._refusal = error
        return error_event(error.message, "invalid_request_error" if error.status_code < 500 else "server_error")

    def _partial(self, text: str, config: ElevenLabsSessionConfig) -> tuple[OpenAIRealtimeEvents, ...]:
        unstable: Final = (
            (_elevenlabs_extension_event("partial_transcript", {"text": text}),)
            if config.options.include_unstable_partials
            else ()
        )
        # ElevenLabs answers commits in order, so partials before the oldest answer belong to that commit
        if not text or self._pending_commit_discards[:1] == (True,):
            return unstable
        turn: Final = self._turn
        current: Final = turn if turn is not None else _Turn(item_id=self._new_item_id(), emitted="", previous=None)
        started: Final[tuple[OpenAIRealtimeEvents, ...]] = (
            (speech_event("input_audio_buffer.speech_started", current.item_id),) if turn is None else ()
        )
        delta: Final = _next_delta(current.emitted, _stable_text(current.previous, text))
        self._turn = _Turn(item_id=current.item_id, emitted=current.emitted + delta, previous=text)
        return (*unstable, *started, *((delta_event(current.item_id, delta),) if delta else ()))

    def _committed(self, text: str, config: ElevenLabsSessionConfig) -> tuple[OpenAIRealtimeEvents, ...]:
        turn: Final = self._turn
        self._turn = None
        answered_commit: Final = self._pending_commit_discards[:1]
        self._pending_commit_discards = self._pending_commit_discards[1:]
        if answered_commit == (True,):
            return _cleared_events(turn)
        if turn is None and not text and answered_commit != (False,):
            return ()
        item_id: Final = self._new_item_id() if turn is None else turn.item_id
        started: Final[tuple[OpenAIRealtimeEvents, ...]] = (
            (speech_event("input_audio_buffer.speech_started", item_id),) if turn is None else ()
        )
        tail: Final = _next_delta("" if turn is None else turn.emitted, text)
        usage: Final = self.take_unbilled_usage()
        seconds: Final = None if usage is None else normalized_audio_duration_seconds(usage.get("seconds"))
        if config.options.transcript_edit is not None and seconds is not None:
            self._transcript_edit_usage_seconds += max(10.0, seconds)
        return (
            *started,
            *((delta_event(item_id, tail),) if tail else ()),
            speech_event("input_audio_buffer.speech_stopped", item_id),
            completed_event(item_id, text, usage),
        )


def _silence(seconds: float, sample_rate: int, channels: int) -> bytes:
    return bytes(2 * channels * math.ceil(seconds * sample_rate))


def build_elevenlabs_realtime_url(api_base: str | None) -> str:
    return build_realtime_wss_url(
        api_base, default_url=DEFAULT_ELEVENLABS_REALTIME_URL, path=_REALTIME_PATH, provider="ElevenLabs"
    )


def _default_backend_factory(
    url: str, headers: Mapping[str, str], on_audio_sent: Callable[[float], None]
) -> RealtimeBackend:
    return ElevenLabsRealtimeBackend(url, headers, on_audio_sent=on_audio_sent)


class ElevenLabsRealtimeConfig(BaseRealtimeConfig):
    def __init__(
        self,
        *,
        options: ElevenLabsRealtimeOptions | None = None,
        drop_params: bool = False,
        backend_factory: Callable[
            [str, Mapping[str, str], Callable[[float], None]], RealtimeBackend
        ] = _default_backend_factory,
        transformer: ElevenLabsEventTransformer | None = None,
    ) -> None:
        self._options: Final = options or ElevenLabsRealtimeOptions()
        self._drop_params: Final = drop_params
        self._backend_factory: Final = backend_factory
        self._transformer: Final = transformer or ElevenLabsEventTransformer()
        self._config: ElevenLabsSessionConfig | None = None
        self._session_id: str | None = None
        self._pending_keyterms_updates: tuple[tuple[str, ...], ...] = ()

    def validate_environment(
        self,
        headers: dict[str, str],  # mutable-ok: BaseRealtimeConfig contract
        model: str,
        api_key: str | None = None,
    ) -> dict[str, str]:  # mutable-ok: BaseRealtimeConfig contract
        key: Final = (api_key or get_secret_str("ELEVENLABS_API_KEY") or "").strip()
        if not key:
            raise ValueError("ElevenLabs API key is required. Set ELEVENLABS_API_KEY environment variable.")
        return {**headers, "xi-api-key": key}

    def get_complete_url(self, api_base: str | None, model: str, api_key: str | None = None) -> str:
        if not supports_realtime(model):
            raise ValueError(f"Unsupported ElevenLabs realtime model: {model}")
        return build_elevenlabs_realtime_url(api_base or get_secret_str("ELEVENLABS_API_BASE"))

    async def open_backend(self, url: str, headers: Mapping[str, str]) -> RealtimeBackend | None:
        return self._backend_factory(url, headers, self._transformer.record_audio)

    def is_setup_message(self, msg_obj: Mapping[str, object]) -> bool:
        return msg_obj.get("kind") == "configure"

    def transform_session_created_event(
        self,
        model: str,
        logging_session_id: str,
        session_configuration_request: str | None = None,
    ) -> OpenAIRealtimeTranscriptionSessionCreated:
        self._session_id = logging_session_id
        config: Final = default_session_config(self._options, model)
        self._transformer.set_usage_multiplier(config.usage_multiplier)
        self._transformer.set_keyterms_enabled(bool(config.options.keyterms))
        self._transformer.mark_session_created_sent()
        return session_created_event(config, logging_session_id)

    def transform_realtime_request(
        self,
        message: str,
        model: str,
        session_configuration_request: str | None = None,
    ) -> tuple[str, ...]:
        request: Final = json_object(message, ElevenLabsProtocolError)
        match request.get("type"):
            case "session.update" | "transcription_session.update":
                return self._configure(message, model)
            case "input_audio_buffer.append":
                return self._append_audio(request)
            case "input_audio_buffer.commit" | "input_audio_buffer.end":
                return self._commit(discard=False)
            case "input_audio_buffer.clear":
                return self._commit(discard=True)
            case "update_keyterms":
                return self._update_keyterms(request)
            case event_type:
                verbose_logger.debug("ElevenLabs realtime: dropping unsupported client event %s", event_type)
                return ()

    def session_refusal(self) -> Exception | None:
        return self._transformer.refusal

    def unbilled_usage_on_session_close(self, model: str) -> RealtimeInputAudioTranscriptionUsage | None:
        if self._transformer.refusal is not None:
            return None
        return self._transformer.take_unbilled_usage()

    def transcription_addon_pricing_models(self) -> tuple[str, ...]:
        return ()

    def transcription_addon_usage(self) -> tuple[tuple[str, float], ...]:
        if self._config is None:
            return ()
        return self._transformer.addon_usage(self._config.model)

    def transform_realtime_response(
        self,
        message: str | bytes,
        model: str,
        logging_obj: LiteLLMLoggingObj,
        realtime_response_transform_input: RealtimeResponseTransformInput,
    ) -> RealtimeResponseTypedDict:
        server_message: Final = parse_server_message(message)
        events: Final = () if server_message is None else self._server_events(server_message)
        result: Final[RealtimeResponseTypedDict] = {
            "response": list(events),
            "current_output_item_id": realtime_response_transform_input.get("current_output_item_id"),
            "current_response_id": realtime_response_transform_input.get("current_response_id"),
            "current_delta_chunks": realtime_response_transform_input.get("current_delta_chunks"),
            "current_conversation_id": realtime_response_transform_input.get("current_conversation_id"),
            "current_item_chunks": realtime_response_transform_input.get("current_item_chunks"),
            "current_delta_type": realtime_response_transform_input.get("current_delta_type"),
            "session_configuration_request": realtime_response_transform_input.get("session_configuration_request"),
        }
        return result

    def _server_events(self, message: ElevenLabsParsedServerMessage) -> tuple[OpenAIRealtimeEvents, ...]:
        if isinstance(message, ElevenLabsSessionStarted):
            verbose_logger.info("ElevenLabs realtime session started: %s", message.session_id)
        if isinstance(message, ElevenLabsProviderEvent) and message.message_type == "keyterms_updated":
            self._apply_keyterms_update()
        elif isinstance(message, ElevenLabsProviderEvent) and message.message_type == "keyterms_update_rejected":
            self._pending_keyterms_updates = self._pending_keyterms_updates[1:]
        reported: Final = (
            message.model_copy(update={"session_id": self._session_id})
            if isinstance(message, ElevenLabsSessionStarted) and self._session_id is not None
            else message
        )
        return self._transformer.transform(reported, self._require_config())

    def _configure(self, message: str, model: str) -> tuple[str, ...]:
        if self._config is not None:
            raise ElevenLabsProtocolError(
                "ElevenLabs Scribe Live accepts one session configuration per connection; session.update was not applied"
            )
        config: Final = session_config_or_raise(
            parse_session_update(message, self._options, model, drop_params=self._drop_params)
        )
        self._config = config
        self._transformer.set_usage_multiplier(config.usage_multiplier)
        self._transformer.set_keyterms_enabled(bool(config.options.keyterms))
        return (
            ElevenLabsRealtimeConfigure(
                query=config.query(), sample_rate=config.sample_rate, channels=config.channels
            ).model_dump_json(),
        )

    def setup_session_update_rejection(
        self, model: str, session: Mapping[str, object], *, setup_sent: bool
    ) -> RealtimeSessionUpdateRejection | None:
        if self._config is None:
            return None
        return RealtimeSessionUpdateRejection(
            code="session_update_not_applied",
            message=(
                "ElevenLabs Scribe Live accepts one session configuration per connection, and this session already "
                "sent its configuration, so this session.update was not applied. Put every setting in the first "
                "session.update"
            ),
            param="session",
        )

    def builds_setup_from_session_update(self) -> bool:
        return True

    def defer_setup_until_first_content(self) -> bool:
        return False

    def _update_keyterms(self, request: Mapping[str, JsonValue]) -> tuple[str, ...]:
        config: Final = self._require_config()
        try:
            keyterms: Final = _KEYTERMS_ADAPTER.validate_python(request.get("keyterms"))
        except ValidationError:
            raise ElevenLabsProtocolError("update_keyterms requires a list of strings") from None
        options: Final = config.options.model_copy(update={"keyterms": keyterms})
        invalid: Final = _validate_option_combinations(options, config.commit_strategy)
        if invalid is not None:
            raise ElevenLabsProtocolError(invalid)
        self._pending_keyterms_updates = (*self._pending_keyterms_updates, keyterms)
        return (json.dumps({"message_type": "update_keyterms", "keyterms": keyterms}, separators=(",", ":")),)

    def _apply_keyterms_update(self) -> None:
        config: Final = self._require_config()
        if not self._pending_keyterms_updates:
            return
        keyterms: Final = self._pending_keyterms_updates[0]
        self._pending_keyterms_updates = self._pending_keyterms_updates[1:]
        options: Final = config.options.model_copy(update={"keyterms": keyterms})
        self._config = replace(config, options=options)
        self._transformer.set_keyterms_enabled(bool(keyterms))

    def _commit(self, *, discard: bool) -> tuple[str, ...]:
        config: Final = self._require_config()
        padding_seconds: Final = self._transformer.commit_audio(discard=discard)
        if padding_seconds is None:
            return ()
        return (self._audio_chunk(_silence(padding_seconds, config.sample_rate, config.channels), commit=True),)

    def _append_audio(self, request: Mapping[str, JsonValue]) -> tuple[str, ...]:
        config: Final = self._require_config()
        audio: Final = decode_pcm16_append(request.get("audio"), error=ElevenLabsProtocolError)
        self._transformer.queue_audio(len(audio) / config.bytes_per_second)
        return tuple(
            self._audio_chunk(audio[start : start + MAX_AUDIO_CHUNK_BYTES], commit=False)
            for start in range(0, len(audio), MAX_AUDIO_CHUNK_BYTES)
        )

    def _audio_chunk(self, audio: bytes, *, commit: bool) -> str:
        chunk: Final[ElevenLabsInputAudioChunk] = {
            "message_type": "input_audio_chunk",
            "audio_base_64": base64.b64encode(audio).decode("ascii"),
            "commit": commit,
            "sample_rate": self._require_config().sample_rate,
        }
        return json.dumps(chunk, separators=(",", ":"))

    def _require_config(self) -> ElevenLabsSessionConfig:
        if self._config is None:
            raise ElevenLabsProtocolError("session.update must configure the ElevenLabs session before audio is sent")
        return self._config


def elevenlabs_realtime_config(params: Mapping[str, object], *, drop_params: bool) -> ElevenLabsRealtimeConfig:
    return ElevenLabsRealtimeConfig(options=realtime_options_from_params(params), drop_params=drop_params)


async def _next_frame(backend: RealtimeBackend) -> str | bytes:
    try:
        return await backend.recv()
    except ConnectionClosed:
        raise ElevenLabsException(
            status_code=502, message="ElevenLabs closed the realtime session before starting it"
        ) from None


async def _session_start_outcome(backend: RealtimeBackend) -> bool:
    while True:
        match parse_server_message(await _next_frame(backend)):
            case ElevenLabsSessionStarted():
                return True
            case ElevenLabsErrorMessage() as error:
                raise elevenlabs_error(error)
            case _:
                continue


async def elevenlabs_realtime_health_check(
    model: str,
    api_base: str | None,
    api_key: str | None,
    options: ElevenLabsRealtimeOptions,
    *,
    connect: RealtimeConnect = open_realtime_websocket,
    start_timeout: float = OPEN_TIMEOUT_SECONDS,
) -> bool:
    config: Final = ElevenLabsRealtimeConfig()
    url: Final = config.get_complete_url(api_base, model)
    headers: Final = config.validate_environment({}, model, api_key)
    backend: Final = await connect(f"{url}?{default_session_config(options, model).query()}", headers)
    try:
        return await asyncio.wait_for(_session_start_outcome(backend), start_timeout)
    except asyncio.TimeoutError:
        raise ElevenLabsException(
            status_code=504, message="ElevenLabs did not start the realtime session in time"
        ) from None
    finally:
        await backend.close()
