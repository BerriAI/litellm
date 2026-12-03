import json
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from itertools import accumulate, chain, takewhile
from math import ceil
from types import MappingProxyType
from typing import Annotated, ClassVar, Final, Literal, TypeAlias
from urllib.parse import parse_qs, urlencode, urlsplit

import httpx
from httpx import Headers
from pydantic import BaseModel, ConfigDict, Discriminator, Tag, TypeAdapter, ValidationError

import litellm
from litellm.litellm_core_utils.audio_utils.utils import calculate_request_duration, process_audio_file
from litellm.litellm_core_utils.core_helpers import as_str_mapping
from litellm.litellm_core_utils.safe_json_loads import safe_json_loads_value
from litellm.llms.base_llm.audio_transcription.transformation import (
    AudioTranscriptionRequestData,
    BaseAudioTranscriptionConfig,
)
from litellm.llms.base_llm.chat.transformation import BaseLLMException
from litellm.types.llms.openai import AllMessageValues, OpenAIAudioTranscriptionOptionalParams
from litellm.types.utils import FileTypes, TranscriptionResponse, TranscriptionUsageDurationObject

from ..common_utils import GradiumException, caller_json_config, gradium_api_key, gradium_api_url


@dataclass(frozen=True, slots=True)
class _InputFormat:
    content_type: str
    bytes_per_second: int | None = None


_WAV: Final = "wav"
_OPUS: Final = "opus"
_INPUT_FORMATS: Final[Mapping[str, _InputFormat]] = MappingProxyType(
    {
        _WAV: _InputFormat("audio/wav"),
        _OPUS: _InputFormat("audio/ogg"),
        "pcm": _InputFormat("audio/pcm", 48_000),
        **{f"pcm_{rate}": _InputFormat("audio/pcm", rate * 2) for rate in (8000, 16000, 22050, 24000, 44100, 48000)},
        **{companded: _InputFormat("audio/pcm", 8000) for companded in ("ulaw_8000", "mulaw_8000", "alaw_8000")},
    }
)
_FORMATS_BY_EXTENSION: Final[Mapping[str, str]] = MappingProxyType(
    {"wav": _WAV, "pcm": "pcm", "ogg": _OPUS, "opus": _OPUS}
)


class _Text(BaseModel):
    model_config = ConfigDict(frozen=True)

    type: Literal["text"]
    text: str
    start_s: float
    stream_id: int = 0


class _EndText(BaseModel):
    model_config = ConfigDict(frozen=True)

    type: Literal["end_text"]
    stop_s: float
    stream_id: int = 0


class _Step(BaseModel):
    model_config = ConfigDict(frozen=True)

    type: Literal["step"]
    total_duration_s: float | None = None


class _Error(BaseModel):
    model_config = ConfigDict(frozen=True)

    type: Literal["error"]
    message: str


class _EndOfStream(BaseModel):
    model_config = ConfigDict(frozen=True)

    type: Literal["end_of_stream"]


class _Ignored(BaseModel):
    model_config = ConfigDict(frozen=True)


_KNOWN_KINDS: Final = frozenset({"text", "end_text", "step", "error", "end_of_stream"})


def _message_kind(value: object) -> str:
    fields: Final = as_str_mapping(value)
    kind: Final = fields.get("type") if fields is not None else None
    return kind if isinstance(kind, str) and kind in _KNOWN_KINDS else "ignored"


_Message: TypeAlias = _Text | _EndText | _Step | _Error | _EndOfStream | _Ignored
_MESSAGE: Final[TypeAdapter[_Message]] = TypeAdapter(
    Annotated[
        Annotated[_Text, Tag("text")]
        | Annotated[_EndText, Tag("end_text")]
        | Annotated[_Step, Tag("step")]
        | Annotated[_Error, Tag("error")]
        | Annotated[_EndOfStream, Tag("end_of_stream")]
        | Annotated[_Ignored, Tag("ignored")],
        Discriminator(_message_kind),
    ],
    config=ConfigDict(hide_input_in_errors=True),
)
_JSON_CONFIG: Final = TypeAdapter(dict[str, object])
_TEMPERATURE: Final = TypeAdapter(float)
_NO_STOPS: Final[Mapping[int, float]] = MappingProxyType({})
_JSON_CONFIG_FORM_FIELD_PREFIX: Final = "json_config["


class _Segment(BaseModel):
    model_config = ConfigDict(frozen=True)

    id: int
    start: float
    end: float
    text: str


@dataclass(frozen=True, slots=True)
class _Chunk:
    start: float
    end: float
    text: str
    stream_id: int


_PHRASE_ENDINGS: Final = (
    ".",
    "?",
    "!",
    ",",
    ";",
    ":",
    "\u2026",
    "\u3001",
    "\u3002",
    "\uff01",
    "\uff0c",
    "\uff1a",
    "\uff1b",
    "\uff1f",
)


def _with_stop(later_stops: Mapping[int, float], message: _Message) -> Mapping[int, float]:
    if not isinstance(message, _EndText):
        return later_stops
    return MappingProxyType({**later_stops, message.stream_id: message.stop_s})


def _chunks(messages: Sequence[_Message]) -> tuple[_Chunk, ...]:
    stops_after: Final = tuple(accumulate(reversed(messages), _with_stop, initial=_NO_STOPS))
    texts: Final = tuple(
        (index, message)
        for index, message in enumerate(messages)
        if isinstance(message, _Text) and message.text.strip()
    )
    return tuple(
        _Chunk(
            start=text.start_s,
            end=stops_after[len(messages) - 1 - index].get(text.stream_id, text.start_s),
            text=text.text.strip(),
            stream_id=text.stream_id,
        )
        for index, text in texts
    )


def _opens_segment(chunks: Sequence[_Chunk], index: int) -> bool:
    if index == 0:
        return True
    previous: Final = chunks[index - 1]
    return previous.text.endswith(_PHRASE_ENDINGS) or previous.stream_id != chunks[index].stream_id


def _segment(segment_id: int, chunks: Sequence[_Chunk]) -> _Segment:
    return _Segment(
        id=segment_id,
        start=chunks[0].start,
        end=chunks[-1].end,
        text=" ".join(chunk.text for chunk in chunks),
    )


def _segments(chunks: Sequence[_Chunk]) -> tuple[_Segment, ...]:
    if not chunks:
        return ()
    starts: Final = tuple(index for index in range(len(chunks)) if _opens_segment(chunks, index))
    return tuple(
        _segment(segment_id, chunks[start:end])
        for segment_id, (start, end) in enumerate(zip(starts, (*starts[1:], len(chunks)), strict=True))
    )


def _chunk_words(chunk: _Chunk) -> tuple[Mapping[str, object], ...]:
    return tuple({"word": word, "start": chunk.start, "end": chunk.end} for word in chunk.text.split())


def _words(chunks: Sequence[_Chunk]) -> tuple[Mapping[str, object], ...]:
    return tuple(chain.from_iterable(_chunk_words(chunk) for chunk in chunks))


def _processed_audio(messages: Sequence[_Message]) -> bool:
    return any(
        isinstance(message, _Text) or (isinstance(message, _Step) and bool(message.total_duration_s))
        for message in messages
    )


_FRAME_MS: Final = 80
_FRAMES_METERED_AFTER_LAST_STEP: Final = 3


def _metered_seconds(messages: Sequence[_Message]) -> int | None:
    durations: Final = tuple(
        message.total_duration_s
        for message in messages
        if isinstance(message, _Step) and message.total_duration_s is not None
    )
    if not durations:
        return None
    frames: Final = round(max(durations) * 1000 / _FRAME_MS) + _FRAMES_METERED_AFTER_LAST_STEP
    return ceil(frames * _FRAME_MS / 1000)


_RIFF_HEADER_BYTES: Final = 12
_RIFF_CHUNK_HEADER_BYTES: Final = 8
_RIFF_MAX_CHUNKS_BEFORE_FMT: Final = 32
_WAV_PCM_16_BIT: Final = (1, 16)
_OGG_PAGE_HEADER_BYTES: Final = 27
_OPUS_HEAD: Final = b"OpusHead"


def _riff_chunk_size(audio: bytes, offset: int) -> int:
    return int.from_bytes(audio[offset + 4 : offset + _RIFF_CHUNK_HEADER_BYTES], "little")


def _next_riff_chunk(audio: bytes, offset: int) -> int:
    size: Final = _riff_chunk_size(audio, offset)
    return offset + _RIFF_CHUNK_HEADER_BYTES + size + size % 2


def _riff_chunk_offsets(audio: bytes) -> Iterator[int]:
    return takewhile(
        lambda offset: offset + _RIFF_CHUNK_HEADER_BYTES <= len(audio),
        accumulate(
            range(_RIFF_MAX_CHUNKS_BEFORE_FMT),
            lambda offset, _: _next_riff_chunk(audio, offset),
            initial=_RIFF_HEADER_BYTES,
        ),
    )


def _riff_chunk(audio: bytes, chunk_id: bytes) -> bytes | None:
    offset: Final = next(
        (offset for offset in _riff_chunk_offsets(audio) if audio[offset : offset + 4] == chunk_id), None
    )
    if offset is None:
        return None
    body_start: Final = offset + _RIFF_CHUNK_HEADER_BYTES
    return audio[body_start : body_start + _riff_chunk_size(audio, offset)]


def _wav_sample_format(audio: bytes) -> tuple[int, int] | None:
    fmt: Final = _riff_chunk(audio, b"fmt ")
    if fmt is None or len(fmt) < 16:
        return None
    return int.from_bytes(fmt[:2], "little"), int.from_bytes(fmt[14:16], "little")


def _ogg_holds_opus(audio: bytes) -> bool:
    if len(audio) < _OGG_PAGE_HEADER_BYTES:
        return False
    first_packet: Final = _OGG_PAGE_HEADER_BYTES + audio[_OGG_PAGE_HEADER_BYTES - 1]
    return audio[first_packet : first_packet + len(_OPUS_HEAD)] == _OPUS_HEAD


def _undecodable_audio(audio: bytes) -> str | None:
    sniffed: Final = _sniffed_format(audio)
    if sniffed == _WAV and _wav_sample_format(audio) != _WAV_PCM_16_BIT:
        return "WAV files only with 16-bit PCM samples"
    if sniffed == _OPUS and not _ogg_holds_opus(audio):
        return "Ogg files only with Opus audio"
    return None


def _sniffed_format(audio: bytes) -> str | None:
    if audio[:4] == b"RIFF" and audio[8:12] == b"WAVE":
        return _WAV
    if audio[:4] == b"OggS":
        return _OPUS
    return None


def _extension(filename: str) -> str:
    return filename.rpartition(".")[2].lower() if "." in filename else ""


_FormField: TypeAlias = tuple[tuple[str, ...], object]


def _form_field_value(value: object) -> object:
    return safe_json_loads_value(value, default=value) if isinstance(value, str) else value


def _form_field_path(key: str) -> tuple[str, ...]:
    return tuple(key.removeprefix(_JSON_CONFIG_FORM_FIELD_PREFIX).removesuffix("]").split("]["))


def _nested_form_value(fields: Sequence[_FormField]) -> object:
    leaf: Final = next((value for path, value in fields if not path), None)
    return _form_field_value(leaf) if leaf is not None else _nested_form_fields(fields)


def _nested_form_fields(fields: Sequence[_FormField]) -> Mapping[str, object]:
    heads: Final = tuple(dict.fromkeys(path[0] for path, _ in fields))
    return MappingProxyType(
        {
            head: _nested_form_value(tuple((path[1:], value) for path, value in fields if path[0] == head))
            for head in heads
        }
    )


def _json_config_from_form_fields(params: Mapping[str, object]) -> Mapping[str, object]:
    return _nested_form_fields(
        tuple(
            (_form_field_path(key), value)
            for key, value in params.items()
            if key.startswith(_JSON_CONFIG_FORM_FIELD_PREFIX)
        )
    )


class GradiumAudioTranscriptionConfig(BaseAudioTranscriptionConfig):
    ASR_ENDPOINT_PATH = "/api/speech/asr"
    AUTO_DETECT_LANGUAGE = "any"
    RESPONSE_FORMATS: ClassVar[frozenset[str]] = frozenset({"json", "text", "verbose_json"})

    def get_supported_openai_params(
        self, model: str
    ) -> list[OpenAIAudioTranscriptionOptionalParams]:  # mutable-ok: BaseAudioTranscriptionConfig declares list
        return ["language", "temperature", "response_format", "timestamp_granularities"]

    def map_openai_params(
        self,
        non_default_params: dict[str, object],  # mutable-ok: signature fixed by BaseAudioTranscriptionConfig
        optional_params: dict[str, object],  # mutable-ok: signature fixed by BaseAudioTranscriptionConfig
        model: str,
        drop_params: bool,
    ) -> dict[str, object]:  # mutable-ok: callers merge provider params into it downstream
        response_format: Final = non_default_params.get("response_format")
        unsupported_format: Final = response_format is not None and response_format not in self.RESPONSE_FORMATS
        if unsupported_format and not drop_params:
            raise litellm.UnsupportedParamsError(
                status_code=400,
                message=(
                    f"Gradium speech-to-text does not support response_format={response_format!r}. "
                    f"Supported values: {sorted(self.RESPONSE_FORMATS)}. Set drop_params to true to drop it."
                ),
                llm_provider="gradium",
                model=model,
            )
        return {
            **optional_params,
            **{key: value for key, value in non_default_params.items() if key in ("language", "temperature")},
        }

    def _json_config(self, model: str, optional_params: Mapping[str, object]) -> Mapping[str, object]:
        caller_config: Final = self._caller_json_config(model, optional_params)
        language: Final = optional_params.get("language") or caller_config.get("language") or self.AUTO_DETECT_LANGUAGE
        temperature: Final = optional_params.get("temperature")
        return {
            **caller_config,
            "language": language,
            **({"temp": self._temperature(model, temperature)} if temperature is not None else {}),
        }

    @staticmethod
    def _caller_json_config(model: str, optional_params: Mapping[str, object]) -> Mapping[str, object]:
        form_config: Final = _json_config_from_form_fields(optional_params)
        if form_config:
            return form_config
        raw: Final = caller_json_config(optional_params)
        if raw is None:
            return MappingProxyType({})
        try:
            return (
                _JSON_CONFIG.validate_json(raw) if isinstance(raw, str | bytes) else _JSON_CONFIG.validate_python(raw)
            )
        except ValidationError as error:
            raise litellm.BadRequestError(
                message="Gradium json_config must be a JSON object.",
                model=model,
                llm_provider="gradium",
            ) from error

    @staticmethod
    def _temperature(model: str, temperature: object) -> float:
        try:
            return _TEMPERATURE.validate_python(temperature)
        except ValidationError as error:
            raise litellm.BadRequestError(
                message=f"Gradium temperature must be a number, got {temperature!r}.",
                model=model,
                llm_provider="gradium",
            ) from error

    @staticmethod
    def _requested_input_format(model: str, optional_params: Mapping[str, object]) -> str | None:
        requested: Final = optional_params.get("input_format")
        if requested is None:
            return None
        if isinstance(requested, str) and requested in _INPUT_FORMATS:
            return requested
        raise litellm.BadRequestError(
            message=f"Gradium input_format must be one of {sorted(_INPUT_FORMATS)}, got {requested!r}.",
            model=model,
            llm_provider="gradium",
        )

    def get_complete_url(
        self,
        api_base: str | None,
        api_key: str | None,
        model: str,
        optional_params: dict[str, object],  # mutable-ok: signature fixed by BaseAudioTranscriptionConfig
        litellm_params: dict[str, object],  # mutable-ok: signature fixed by BaseAudioTranscriptionConfig
        stream: bool | None = None,
    ) -> str:
        input_format: Final = self._requested_input_format(model, optional_params)
        query: Final = urlencode(
            {
                "model": model,
                "json_config": json.dumps(
                    self._json_config(model, optional_params), separators=(",", ":"), default=dict
                ),
                **({"input_format": input_format} if input_format is not None else {}),
            }
        )
        return f"{gradium_api_url(api_base, model, self.ASR_ENDPOINT_PATH)}?{query}"

    def validate_environment(
        self,
        headers: dict[str, str],  # mutable-ok: signature fixed by BaseAudioTranscriptionConfig
        model: str,
        messages: list[AllMessageValues],  # mutable-ok: signature fixed by BaseAudioTranscriptionConfig
        optional_params: dict[str, object],  # mutable-ok: signature fixed by BaseAudioTranscriptionConfig
        litellm_params: dict[str, object],  # mutable-ok: signature fixed by BaseAudioTranscriptionConfig
        api_key: str | None = None,
        api_base: str | None = None,
    ) -> dict[str, str]:  # mutable-ok: the handler sets Content-Type on the returned headers
        return {**headers, "x-api-key": gradium_api_key(api_key, model)}

    def get_error_class(
        self,
        error_message: str,
        status_code: int,
        headers: dict[str, str] | Headers,  # mutable-ok: signature fixed by BaseAudioTranscriptionConfig
    ) -> BaseLLMException:
        return GradiumException(message=error_message, status_code=status_code, headers=headers)

    def transform_audio_transcription_request(
        self,
        model: str,
        audio_file: FileTypes,
        optional_params: dict[str, object],  # mutable-ok: signature fixed by BaseAudioTranscriptionConfig
        litellm_params: dict[str, object],  # mutable-ok: signature fixed by BaseAudioTranscriptionConfig
    ) -> AudioTranscriptionRequestData:
        audio: Final = process_audio_file(audio_file)
        input_format: Final = (
            self._requested_input_format(model, optional_params)
            or _sniffed_format(audio.file_content)
            or _FORMATS_BY_EXTENSION.get(_extension(audio.filename))
        )
        if input_format is None:
            raise litellm.BadRequestError(
                message=(
                    f"Gradium speech-to-text cannot read {audio.filename!r}. Send WAV, Ogg Opus or raw PCM audio, "
                    f"or set input_format to one of {sorted(_INPUT_FORMATS)}."
                ),
                model=model,
                llm_provider="gradium",
            )
        undecodable: Final = _undecodable_audio(audio.file_content) if input_format in (_WAV, _OPUS) else None
        if undecodable is not None:
            raise litellm.BadRequestError(
                message=f"Gradium speech-to-text reads {undecodable}, so it cannot read {audio.filename!r}.",
                model=model,
                llm_provider="gradium",
            )
        return AudioTranscriptionRequestData(
            data=audio.file_content, content_type=_INPUT_FORMATS[input_format].content_type
        )

    def transform_audio_transcription_response(self, raw_response: httpx.Response) -> TranscriptionResponse:
        try:
            messages: Final = tuple(
                _MESSAGE.validate_json(line) for line in raw_response.text.split("\n") if line.strip()
            )
        except ValidationError as error:
            raise GradiumException(
                message=f"Gradium answered a malformed transcription stream: {error}",
                status_code=502,
                headers=raw_response.headers,
            ) from error

        if not messages:
            raise GradiumException(
                message=(
                    "Gradium returned no transcription. Check the language, the json_config settings "
                    "and that the audio matches its declared format."
                ),
                status_code=400,
                headers=raw_response.headers,
            )
        failure: Final = next(
            ((index, message) for index, message in enumerate(messages) if isinstance(message, _Error)), None
        )
        if failure is not None:
            failure_index, failure_message = failure
            raise GradiumException(
                message=failure_message.message,
                status_code=502 if _processed_audio(messages[:failure_index]) else 400,
                headers=raw_response.headers,
            )
        if not any(isinstance(message, _EndOfStream) for message in messages):
            raise GradiumException(
                message="Gradium closed the transcription stream before end_of_stream.",
                status_code=502,
                headers=raw_response.headers,
            )

        chunks: Final = _chunks(messages)
        segments: Final = _segments(chunks)
        audio_seconds: Final = self._raw_audio_seconds(raw_response.request) or calculate_request_duration(
            raw_response.request.content
        )
        billed_seconds: Final = _metered_seconds(messages) or audio_seconds
        response: Final = TranscriptionResponse(text=" ".join(segment.text for segment in segments))
        response["segments"] = tuple(segment.model_dump() for segment in segments)
        response["words"] = _words(chunks)
        response["duration"] = audio_seconds
        if audio_seconds:
            response.usage = TranscriptionUsageDurationObject(type="duration", seconds=audio_seconds)
        if billed_seconds is not None:
            response.set_audio_transcription_billed_seconds(billed_seconds)
        return response

    @staticmethod
    def _raw_audio_seconds(request: httpx.Request) -> float | None:
        requested: Final = parse_qs(urlsplit(str(request.url)).query).get("input_format", ())
        input_format: Final = (
            requested[0] if requested else "pcm" if "audio/pcm" in request.headers.get_list("content-type") else None
        )
        bytes_per_second: Final = _INPUT_FORMATS[input_format].bytes_per_second if input_format is not None else None
        return len(request.content) / bytes_per_second if bytes_per_second else None
