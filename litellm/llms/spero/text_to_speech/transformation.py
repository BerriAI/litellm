from collections.abc import Mapping
from types import MappingProxyType
from typing import TYPE_CHECKING, ClassVar, Final, TypeVar

import httpx
from pydantic import BaseModel, ConfigDict, TypeAdapter, ValidationError

import litellm
from litellm.litellm_core_utils.core_helpers import drops_unsupported_params
from litellm.litellm_core_utils.dot_notation_indexing import delete_nested_values
from litellm.litellm_core_utils.tool_fields import drop_policy
from litellm.litellm_core_utils.url_utils import join_api_base
from litellm.llms.base_llm.chat.transformation import BaseLLMException
from litellm.llms.base_llm.text_to_speech.transformation import (
    BaseTextToSpeechConfig,
    TextToSpeechRequestData,
)
from litellm.types.utils import is_litellm_owned_kwarg

from ..common_utils import SperoException, SperoModelInfo

if TYPE_CHECKING:
    from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj
    from litellm.types.llms.openai import HttpxBinaryResponseContent

_HeaderValue = TypeVar("_HeaderValue")

_CALLER_FIELDS: Final = TypeAdapter(Mapping[str, object], config=ConfigDict(hide_input_in_errors=True))
_PROVIDER_SET_HEADERS: Final = frozenset(("authorization", "content-type"))
_NOT_REQUEST_FIELDS: Final = frozenset(
    (
        "drop_params",
        "additional_drop_params",
        "extra_body",
        "extra_headers",
        "model",
        "input",
        "voice",
        "instructions",
    )
)
_RESPONSE_MEDIA_TYPES: Final[Mapping[str, str]] = MappingProxyType(
    {
        "mp3": "audio/mpeg",
        "wav": "audio/wav",
        "flac": "audio/flac",
        "opus": "audio/opus",
        "pcm": "audio/pcm",
        "ulaw": "audio/basic",
    }
)


class _SperoSpeechRequest(BaseModel):
    model_config = ConfigDict(frozen=True, extra="ignore")

    input: str
    response_format: str = "pcm"


def _without_provider_set_headers(headers: Mapping[str, _HeaderValue]) -> Mapping[str, _HeaderValue]:
    return MappingProxyType(
        {name: value for name, value in headers.items() if name.lower() not in _PROVIDER_SET_HEADERS}
    )


def _extra_body_fields(extra_body: object) -> Mapping[str, object]:
    if not isinstance(extra_body, Mapping):
        return MappingProxyType({})
    return MappingProxyType(
        {
            key: value
            for key, value in _CALLER_FIELDS.validate_python(extra_body).items()
            if value is not None and key not in _NOT_REQUEST_FIELDS and not is_litellm_owned_kwarg(key)
        }
    )


def _valid_speed(value: object, min_speed: float, max_speed: float) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and min_speed <= float(value) <= max_speed


def _valid_sample_rate(value: object, supported: frozenset[int]) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value in supported


def _voice_candidate(voice: object, default_voice: str) -> str | None:
    if isinstance(voice, str):
        stripped: Final = voice.strip()
        return stripped if stripped else default_voice
    if isinstance(voice, Mapping):
        return next(
            (
                raw.strip()
                for key in ("voice_id", "id", "name")
                if isinstance((raw := voice.get(key)), str) and raw.strip()
            ),
            None,
        )
    return None


def _parse_sent_request(raw_response: httpx.Response) -> _SperoSpeechRequest | None:
    try:
        if raw_response.request is not None and raw_response.request.content:
            return _SperoSpeechRequest.model_validate_json(raw_response.request.content)
    except (ValidationError, RuntimeError):
        return None
    return None


class SperoTextToSpeechConfig(BaseTextToSpeechConfig):
    supports_streaming: ClassVar[bool] = True

    DEFAULT_MODEL: ClassVar[str] = "spero-v1"
    DEFAULT_VOICE: ClassVar[str] = "spero-f1"
    SPERO_STREAM_KEY: ClassVar[str] = "__spero_stream__"
    MIN_SPEED: ClassVar[float] = 0.9
    MAX_SPEED: ClassVar[float] = 1.1
    SUPPORTED_SAMPLE_RATES: ClassVar[frozenset[int]] = frozenset((8000, 16000, 24000))
    FILE_RESPONSE_FORMATS: ClassVar[frozenset[str]] = frozenset(("mp3", "wav", "flac", "opus", "pcm", "ulaw"))
    STREAM_RESPONSE_FORMATS: ClassVar[frozenset[str]] = frozenset(("pcm", "wav"))
    PUBLIC_VOICES: ClassVar[frozenset[str]] = frozenset(("spero-f1", "spero-m1"))
    OPENAI_VOICE_MAPPINGS: ClassVar[Mapping[str, str]] = MappingProxyType(
        {
            "alloy": "spero-f1",
            "nova": "spero-f1",
            "shimmer": "spero-f1",
            "coral": "spero-f1",
            "sage": "spero-f1",
            "marin": "spero-f1",
            "echo": "spero-m1",
            "fable": "spero-m1",
            "onyx": "spero-m1",
            "ash": "spero-m1",
            "ballad": "spero-m1",
            "verse": "spero-m1",
            "cedar": "spero-m1",
        }
    )

    def get_supported_openai_params(
        self, model: str
    ) -> list[str]:  # mutable-ok: base class contract returns a plain list
        return ["voice", "response_format", "speed"]

    def _resolve_voice(
        self,
        model: str,
        voice: object,
        should_drop: bool,
    ) -> str:
        if voice is None:
            return self.DEFAULT_VOICE
        candidate: Final = _voice_candidate(voice, self.DEFAULT_VOICE)
        if candidate is None:
            if should_drop:
                return self.DEFAULT_VOICE
            raise litellm.BadRequestError(
                message="Spero TTS takes `voice` as a voice id string ('spero-f1' or 'spero-m1').",
                model=model,
                llm_provider="spero",
            )
        return self.OPENAI_VOICE_MAPPINGS.get(candidate.lower(), candidate)

    def map_openai_params(
        self,
        model: str,
        optional_params: Mapping[str, object],
        voice: object = None,
        drop_params: bool = False,
        kwargs: Mapping[str, object] | None = None,
    ) -> tuple[str | None, dict[str, object]]:  # mutable-ok: base class contract returns a plain dict
        caller_kwargs: Final = kwargs or {}
        policy: Final = drop_policy(caller_kwargs)
        should_drop: Final = drop_params or drops_unsupported_params(caller_kwargs.get("drop_params"))

        resolved_voice: Final = self._resolve_voice(model=model, voice=voice, should_drop=should_drop)
        extra_fields: Final = _extra_body_fields(caller_kwargs.get("extra_body"))
        candidate_keys: Final = ("sample_rate", "response_format", "speed", "stream")
        merged: Final[Mapping[str, object]] = MappingProxyType(
            {
                **{key: extra_fields[key] for key in candidate_keys if extra_fields.get(key) is not None},
                **{key: caller_kwargs[key] for key in candidate_keys if caller_kwargs.get(key) is not None},
                **{key: val for key, val in optional_params.items() if val is not None},
            }
        )

        # Reject OpenAI-only instructions unless drop_params is set
        if merged.get("instructions") is not None and not should_drop:
            raise litellm.UnsupportedParamsError(
                status_code=400,
                message="Spero TTS does not support `instructions`. Set drop_params to true to drop it.",
                model=model,
                llm_provider="spero",
            )

        is_streaming: Final = merged.get("stream") is True
        allowed_formats: Final = self.STREAM_RESPONSE_FORMATS if is_streaming else self.FILE_RESPONSE_FORMATS
        response_format: Final = merged.get("response_format")
        invalid_format: Final = response_format is not None and (
            not isinstance(response_format, str) or response_format not in allowed_formats
        )
        if invalid_format and not should_drop:
            raise litellm.UnsupportedParamsError(
                status_code=400,
                message=(
                    f"Spero TTS does not support response_format={response_format!r} "
                    f"{'for streaming' if is_streaming else 'for batch synthesis'}. "
                    f"Supported values: {sorted(allowed_formats)}."
                ),
                model=model,
                llm_provider="spero",
            )

        speed: Final = None if is_streaming else merged.get("speed")
        invalid_speed: Final = speed is not None and not _valid_speed(speed, self.MIN_SPEED, self.MAX_SPEED)
        if invalid_speed and not should_drop:
            raise litellm.BadRequestError(
                message=f"Spero TTS `speed` must be between {self.MIN_SPEED} and {self.MAX_SPEED}, got {speed!r}.",
                model=model,
                llm_provider="spero",
            )

        sample_rate: Final = None if is_streaming else merged.get("sample_rate")
        invalid_sample_rate: Final = sample_rate is not None and not _valid_sample_rate(
            sample_rate, self.SUPPORTED_SAMPLE_RATES
        )
        if invalid_sample_rate and not should_drop:
            raise litellm.BadRequestError(
                message=(
                    f"Spero TTS `sample_rate` must be one of {sorted(self.SUPPORTED_SAMPLE_RATES)}, "
                    f"got {sample_rate!r}."
                ),
                model=model,
                llm_provider="spero",
            )

        dropped_keys: Final = frozenset(
            key
            for key, should_omit in (
                ("instructions", True),
                ("stream", not is_streaming),
                ("speed", is_streaming or invalid_speed),
                ("sample_rate", is_streaming or invalid_sample_rate),
                ("response_format", invalid_format),
            )
            if should_omit
        )
        cleaned: Final = {key: val for key, val in merged.items() if key not in dropped_keys}
        request_params: Final = dict(delete_nested_values(cleaned, policy.additional_drop_params))
        return resolved_voice, request_params

    def validate_environment(
        self,
        headers: Mapping[str, str],
        model: str,
        api_key: str | None = None,
        api_base: str | None = None,
    ) -> dict[str, str]:  # mutable-ok: base class contract returns a plain dict
        resolved_key: Final = SperoModelInfo.get_api_key(api_key)
        if not resolved_key:
            raise litellm.AuthenticationError(
                message="Spero API key is required. Set SPERO_API_KEY or pass api_key.",
                model=model,
                llm_provider="spero",
            )
        return {
            **_without_provider_set_headers(headers),
            "Authorization": f"Bearer {resolved_key}",
            "Content-Type": "application/json",
        }

    def transform_caller_headers(self, headers: Mapping[str, object]) -> Mapping[str, object]:
        return _without_provider_set_headers(headers)

    def get_complete_url(
        self,
        model: str,
        api_base: str | None,
        litellm_params: Mapping[str, object],
    ) -> str:
        return join_api_base(SperoModelInfo.get_api_base(api_base), "audio/speech")

    def transform_text_to_speech_request(
        self,
        model: str,
        input: object,
        voice: str | None,
        optional_params: Mapping[str, object],
        litellm_params: Mapping[str, object],
        headers: Mapping[str, str],
    ) -> TextToSpeechRequestData:
        if not isinstance(input, str):
            raise litellm.BadRequestError(
                message="Spero TTS `input` must be a string.",
                model=model,
                llm_provider="spero",
            )

        is_streaming: Final = bool(
            litellm_params.get(self.SPERO_STREAM_KEY) is True or optional_params.get("stream") is True
        )
        stream_omitted: Final = frozenset(("speed", "sample_rate")) if is_streaming else frozenset(("stream",))
        body: Final = {
            "model": model or self.DEFAULT_MODEL,
            "input": input,
            "voice": voice or self.DEFAULT_VOICE,
            **{
                key: value
                for key, value in optional_params.items()
                if value is not None and key not in _NOT_REQUEST_FIELDS and key not in stream_omitted
            },
            **({"stream": True} if is_streaming else {}),
        }
        return TextToSpeechRequestData(dict_body=body)

    def transform_text_to_speech_response(
        self,
        model: str,
        raw_response: httpx.Response,
        logging_obj: "LiteLLMLoggingObj",
    ) -> "HttpxBinaryResponseContent":
        if raw_response.status_code >= 400:
            error_text: Final = raw_response.text
            raw_response.close()
            raise SperoException(
                message=error_text,
                status_code=raw_response.status_code,
                headers=raw_response.headers,
            )
        return self._audio_content(raw_response)

    async def async_transform_text_to_speech_response(
        self,
        model: str,
        raw_response: httpx.Response,
        logging_obj: "LiteLLMLoggingObj",
    ) -> "HttpxBinaryResponseContent":
        if raw_response.status_code >= 400:
            error_bytes: Final = await raw_response.aread()
            await raw_response.aclose()
            raise SperoException(
                message=error_bytes.decode("utf-8", errors="replace"),
                status_code=raw_response.status_code,
                headers=raw_response.headers,
            )
        return self._audio_content(raw_response)

    def _audio_content(self, raw_response: httpx.Response) -> "HttpxBinaryResponseContent":
        from litellm.types.llms.openai import HttpxBinaryResponseContent

        sent: Final = _parse_sent_request(raw_response)
        content_type: Final = (
            next(iter(raw_response.headers.get_list("content-type")), "").split(";")[0].strip().lower()
        )
        if not content_type or content_type == "application/octet-stream":
            fmt: Final = sent.response_format if sent is not None else "pcm"
            media_type: Final = _RESPONSE_MEDIA_TYPES.get(fmt, "audio/pcm")
            raw_response.headers["content-type"] = media_type  # rebind-ok: httpx exposes headers only as mutable

        speech: Final = HttpxBinaryResponseContent(raw_response)
        if sent is not None:
            speech.hidden_params = {**speech.hidden_params, "billed_characters": len(sent.input)}
        return speech

    def get_error_class(
        self,
        error_message: str,
        status_code: int,
        headers: dict[str, object] | httpx.Headers,  # mutable-ok: BaseLLMException takes a plain dict or httpx.Headers
    ) -> BaseLLMException:
        return SperoException(message=error_message, status_code=status_code, headers=headers)
