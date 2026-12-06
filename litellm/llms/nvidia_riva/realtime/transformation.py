import asyncio
import time
from collections.abc import Callable, Mapping
from typing import Final

from pydantic import BaseModel, ConfigDict, JsonValue
from typing_extensions import Self

from litellm import verbose_logger
from litellm._uuid import uuid
from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj
from litellm.llms.base_llm.chat.transformation import BaseLLMException
from litellm.llms.base_llm.realtime.transcription_protocol import (
    SESSION_UPDATE_EVENT_TYPES,
    cleared_event,
    completed_event,
    decode_pcm16_append,
    delta_event,
    duration_usage,
    error_event,
    ignored_session_settings,
    json_object,
    new_event_id,
    parse_transcription_session_update,
    speech_event,
    transcription_session,
    transcription_session_created_event,
)
from litellm.llms.base_llm.realtime.transformation import BaseRealtimeConfig, RealtimeBackend
from litellm.llms.nvidia_riva.common_utils import NvidiaRivaException, normalize_language_code
from litellm.llms.nvidia_riva.realtime.backend import (
    ClearFrame,
    CommitFrame,
    ErrorFrame,
    Frame,
    NvidiaRivaRealtimeBackend,
    NvidiaRivaRealtimeProtocolError,
    RecognitionSettings,
    StartFrame,
    TextFrame,
    TurnDoneFrame,
    decode_frame,
    encode_frame,
)
from litellm.types.llms.openai import (
    OpenAIRealtimeEvents,
    OpenAIRealtimeInputAudioTranscriptionInterim,
    OpenAIRealtimeTranscriptionSessionCreated,
)
from litellm.types.realtime import (
    RealtimeInputAudioTranscriptionUsage,
    RealtimeResponseTransformInput,
    RealtimeResponseTypedDict,
)

OPENAI_DEFAULT_SAMPLE_RATE_HZ: Final = 24000
INTERIM_EVENT_TYPE: Final = "conversation.item.input_audio_transcription.interim"
_HEALTH_CHECK_SAMPLE_RATE_HZ: Final = 16000
_HEALTH_CHECK_SILENCE: Final = b"\x00\x00" * 1600
_HEALTH_CHECK_TIMEOUT_SECONDS: Final = 15.0
_GRPC_URL_SCHEMES: Final = ("https://", "grpcs://", "http://", "grpc://")


class NvidiaRivaRealtimeOptions(BaseModel):
    model_config = ConfigDict(extra="ignore", frozen=True)

    language_code: str = "en-US"
    enable_automatic_punctuation: bool = True
    profanity_filter: bool = False
    verbatim_transcripts: bool = False
    riva_model_name: str = ""
    interim_results: bool = False
    use_ssl: bool | None = None
    nvcf_function_id: str | None = None
    endpointing_config: Mapping[str, JsonValue] | None = None


def recognition_settings(
    options: NvidiaRivaRealtimeOptions, language: str | None, sample_rate: int
) -> RecognitionSettings:
    return {
        "language_code": normalize_language_code(language) if language else options.language_code,
        "sample_rate_hertz": sample_rate,
        "audio_channel_count": 1,
        "enable_automatic_punctuation": options.enable_automatic_punctuation,
        "profanity_filter": options.profanity_filter,
        "verbatim_transcripts": options.verbatim_transcripts,
        "model": options.riva_model_name,
        "endpointing_config": options.endpointing_config,
    }


def _grpc_target(api_base: str | None) -> str:
    if not api_base:
        raise ValueError("NVIDIA Riva realtime needs api_base as host:port (e.g. 10.0.0.5:50051)")
    scheme: Final = next((prefix for prefix in _GRPC_URL_SCHEMES if api_base.startswith(prefix)), "")
    return api_base[len(scheme) :].rstrip("/")


def _metadata_from_headers(headers: Mapping[str, str]) -> tuple[tuple[str, str], ...]:
    return tuple(
        (key.lower(), value)
        for key, value in headers.items()
        if key.lower() in ("authorization", "function-id") and value
    )


class NvidiaRivaRealtimeConfig(BaseRealtimeConfig):
    def __init__(
        self,
        *,
        options: NvidiaRivaRealtimeOptions | None = None,
        drop_params: bool = False,
        backend_factory: Callable[..., RealtimeBackend] = NvidiaRivaRealtimeBackend,
    ) -> None:
        self._options: Final = options or NvidiaRivaRealtimeOptions()
        self._drop_params: Final = drop_params
        self._backend_factory: Final = backend_factory
        self._language: str | None = None
        self._sample_rate: int = OPENAI_DEFAULT_SAMPLE_RATE_HZ
        self._turn_open: bool = False
        self._turn_bytes: int = 0
        self._item_id: str | None = None
        self._finals: tuple[str, ...] = ()

    @classmethod
    def from_litellm_params(cls, litellm_params: Mapping[str, object], *, drop_params: bool = False) -> Self:
        return cls(options=NvidiaRivaRealtimeOptions.model_validate(dict(litellm_params)), drop_params=drop_params)

    @property
    def options(self) -> NvidiaRivaRealtimeOptions:
        return self._options

    def requires_session_configuration(self) -> bool:
        return True

    def validate_environment(
        self,
        headers: dict[str, str],  # mutable-ok: BaseRealtimeConfig contract
        model: str,
        api_key: str | None = None,
    ) -> dict[str, str]:  # mutable-ok: BaseRealtimeConfig contract
        function_id: Final = self._options.nvcf_function_id
        return {
            **headers,
            **({"authorization": f"Bearer {api_key}"} if api_key else {}),
            **({"function-id": function_id} if function_id else {}),
        }

    def get_complete_url(self, api_base: str | None, model: str, api_key: str | None = None) -> str:
        return _grpc_target(api_base)

    async def open_backend(self, url: str, headers: Mapping[str, str]) -> RealtimeBackend:
        use_ssl: Final = (
            self._options.use_ssl if self._options.use_ssl is not None else bool(self._options.nvcf_function_id)
        )
        return self._backend_factory(url, use_ssl=use_ssl, metadata=_metadata_from_headers(headers))

    def get_error_class(self, error_message: str, status_code: int, headers: object) -> BaseLLMException:
        return NvidiaRivaException(status_code=status_code, message=error_message)

    def transform_session_created_event(
        self,
        model: str,
        logging_session_id: str,
        session_configuration_request: str | None = None,
    ) -> OpenAIRealtimeTranscriptionSessionCreated:
        return transcription_session_created_event(
            transcription_session(
                session_id=logging_session_id,
                model=model,
                sample_rate=self._sample_rate,
                language=self._language,
                server_vad=False,
            )
        )

    def transform_realtime_request(
        self,
        message: str,
        model: str,
        session_configuration_request: str | None = None,
    ) -> tuple[str | bytes, ...]:
        request: Final = json_object(message, NvidiaRivaRealtimeProtocolError)
        event_type: Final = request.get("type")
        if event_type in SESSION_UPDATE_EVENT_TYPES:
            self._apply_session_update(message)
            return ()
        if event_type == "input_audio_buffer.append":
            audio: Final = decode_pcm16_append(request.get("audio"), error=NvidiaRivaRealtimeProtocolError)
            start: Final = self._open_turn()
            self._turn_bytes += len(audio)
            return (*start, audio)
        if event_type in ("input_audio_buffer.commit", "input_audio_buffer.end"):
            if not self._turn_open:
                return ()
            self._turn_open, self._turn_bytes = False, 0
            return (encode_frame(CommitFrame()),)
        if event_type == "input_audio_buffer.clear":
            self._turn_open, self._turn_bytes = False, 0
            return (encode_frame(ClearFrame()),)
        verbose_logger.debug("NVIDIA Riva realtime: dropping unsupported client event %s", event_type)
        return ()

    def _apply_session_update(self, message: str) -> None:
        update: Final = parse_transcription_session_update(message, NvidiaRivaRealtimeProtocolError)
        audio_format: Final = update.audio_format
        if audio_format is not None:
            if audio_format.encoding is not None and not audio_format.is_pcm16:
                raise NvidiaRivaRealtimeProtocolError("NVIDIA Riva realtime takes PCM16 audio only")
            if audio_format.channels not in (None, 1):
                raise NvidiaRivaRealtimeProtocolError("NVIDIA Riva realtime takes mono audio only")
            if audio_format.rate is not None:
                self._sample_rate = audio_format.rate
        if update.language:
            self._language = update.language
        ignored: Final = ignored_session_settings(update)
        if ignored and not self._drop_params:
            verbose_logger.warning("NVIDIA Riva realtime: ignoring unsupported session settings %s", ignored)

    def _open_turn(self) -> tuple[str, ...]:
        if self._turn_open:
            return ()
        self._turn_open, self._turn_bytes = True, 0
        settings: Final = recognition_settings(self._options, self._language, self._sample_rate)
        return (encode_frame(StartFrame(config=settings)),)

    def transform_realtime_response(
        self,
        message: str | bytes,
        model: str,
        logging_obj: LiteLLMLoggingObj,
        realtime_response_transform_input: RealtimeResponseTransformInput,
    ) -> RealtimeResponseTypedDict:
        result: Final[RealtimeResponseTypedDict] = {
            "response": list(self._client_events(decode_frame(message))),
            "current_output_item_id": realtime_response_transform_input.get("current_output_item_id"),
            "current_response_id": realtime_response_transform_input.get("current_response_id"),
            "current_delta_chunks": realtime_response_transform_input.get("current_delta_chunks"),
            "current_conversation_id": realtime_response_transform_input.get("current_conversation_id"),
            "current_item_chunks": realtime_response_transform_input.get("current_item_chunks"),
            "current_delta_type": realtime_response_transform_input.get("current_delta_type"),
            "session_configuration_request": realtime_response_transform_input.get("session_configuration_request"),
        }
        return result

    def _client_events(self, frame: Frame) -> tuple[OpenAIRealtimeEvents, ...]:
        if isinstance(frame, ErrorFrame):
            return (error_event(frame.message),)
        if isinstance(frame, TurnDoneFrame):
            return self._end_turn(frame)
        if not isinstance(frame, TextFrame):
            return ()
        started: Final = self._start_item()
        item_id: Final = self._current_item_id()
        if frame.riva == "final":
            if not frame.text:
                return started
            delta: Final = (" " if self._finals else "") + frame.text
            self._finals = (*self._finals, frame.text)
            return (*started, delta_event(item_id, delta))
        if self._options.interim_results and frame.text:
            interim: Final[OpenAIRealtimeInputAudioTranscriptionInterim] = {
                "type": "conversation.item.input_audio_transcription.interim",
                "event_id": new_event_id(),
                "item_id": item_id,
                "content_index": 0,
                "transcript": frame.text,
            }
            return (*started, interim)
        return started

    def _start_item(self) -> tuple[OpenAIRealtimeEvents, ...]:
        if self._item_id is not None:
            return ()
        item_id: Final = f"item_{uuid.uuid4().hex}"
        self._item_id = item_id
        return (speech_event("input_audio_buffer.speech_started", item_id),)

    def _current_item_id(self) -> str:
        if self._item_id is None:
            raise NvidiaRivaRealtimeProtocolError("no open transcription item")
        return self._item_id

    def _end_turn(self, frame: TurnDoneFrame) -> tuple[OpenAIRealtimeEvents, ...]:
        item_id: Final = self._item_id
        transcript: Final = " ".join(self._finals)
        self._item_id, self._finals = None, ()
        stopped: Final[tuple[OpenAIRealtimeEvents, ...]] = (
            () if item_id is None else (speech_event("input_audio_buffer.speech_stopped", item_id),)
        )
        if frame.discarded:
            return (*stopped, cleared_event())
        completed_item: Final = item_id or f"item_{uuid.uuid4().hex}"
        return (*stopped, completed_event(completed_item, transcript, duration_usage(frame.seconds)))

    def unbilled_usage_on_session_close(self, model: str) -> RealtimeInputAudioTranscriptionUsage | None:
        if not self._turn_open or self._turn_bytes == 0:
            return None
        return duration_usage(round(self._turn_bytes / 2 / self._sample_rate, 3))


async def nvidia_riva_realtime_health_check(
    model: str, api_base: str | None, api_key: str | None, options: NvidiaRivaRealtimeOptions
) -> bool:
    config: Final = NvidiaRivaRealtimeConfig(options=options)
    backend: Final = await config.open_backend(
        config.get_complete_url(api_base, model), config.validate_environment({}, model, api_key)
    )
    async with backend:
        settings: Final = recognition_settings(options, None, _HEALTH_CHECK_SAMPLE_RATE_HZ)
        await backend.send(encode_frame(StartFrame(config=settings)))
        await backend.send(_HEALTH_CHECK_SILENCE)
        await backend.send(encode_frame(CommitFrame()))
        deadline: Final = time.monotonic() + _HEALTH_CHECK_TIMEOUT_SECONDS
        while (remaining := deadline - time.monotonic()) > 0:
            frame = decode_frame(await asyncio.wait_for(backend.recv(), timeout=remaining))
            if isinstance(frame, TurnDoneFrame):
                return True
            if isinstance(frame, ErrorFrame):
                raise NvidiaRivaException(status_code=frame.status, message=frame.message)
    raise NvidiaRivaException(status_code=504, message="NVIDIA Riva did not finish the health-check stream")
