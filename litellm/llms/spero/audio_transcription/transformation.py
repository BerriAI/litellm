import json
from collections.abc import Mapping, Sequence
from types import MappingProxyType
from typing import Final

import httpx
from pydantic import ConfigDict, TypeAdapter, ValidationError

import litellm
from litellm.constants import OPENAI_TRANSCRIPTION_PARAMS
from litellm.litellm_core_utils.audio_utils.utils import process_audio_file
from litellm.litellm_core_utils.core_helpers import as_object_list, as_str_mapping, drops_unsupported_params
from litellm.litellm_core_utils.url_utils import join_api_base
from litellm.llms.base_llm.audio_transcription.transformation import (
    AudioTranscriptionRequestData,
    BaseAudioTranscriptionConfig,
)
from litellm.llms.base_llm.chat.transformation import BaseLLMException
from litellm.types.llms.openai import (
    AllMessageValues,
    OpenAIAudioTranscriptionOptionalParams,
)
from litellm.types.utils import FileTypes, TranscriptionResponse

from ..common_utils import SperoException, SperoModelInfo

_DECODED_JSON: Final = TypeAdapter(dict[str, object], config=ConfigDict(hide_input_in_errors=True))
_TRANSCRIPTION_MODES: Final = frozenset(("verbatim", "clean", "verbatim_latin"))
_RESPONSE_FORMATS: Final = frozenset(("json", "text", "srt", "verbose_json", "vtt"))
_NOT_FORM_FIELDS: Final = frozenset(
    (
        "model",
        "file",
        "extra_body",
        "extra_headers",
        "additional_drop_params",
        "drop_params",
        "OPENAI_TRANSCRIPTION_PARAMS",
    )
)
_OPTIONAL_RESPONSE_FIELDS: Final = ("task", "language", "duration", "segments", "words", "usage")


def _serialize_form_scalar(value: object) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, Mapping):
        return json.dumps(value, default=str)
    return str(value)


def _dropped_names(dropped: object) -> frozenset[str]:
    return frozenset(name for name in as_object_list(dropped) or () if isinstance(name, str))


def _caller_headers(headers: Mapping[str, object]) -> Mapping[str, str]:
    return MappingProxyType(
        {
            name: value if isinstance(value, str) else json.dumps(value)
            for name, value in headers.items()
            if value is not None and name.lower() != "authorization"
        }
    )


class SperoAudioTranscriptionConfig(BaseAudioTranscriptionConfig):
    @property
    def custom_llm_provider(self) -> str:
        return litellm.LlmProviders.SPERO.value

    @property
    def has_native_transcription_endpoint(self) -> bool:
        return True

    def get_supported_openai_params(
        self, model: str
    ) -> list[OpenAIAudioTranscriptionOptionalParams]:  # mutable-ok: base class contract returns a plain list
        return [
            "language",
            "prompt",
            "response_format",
            "temperature",
            "stream",
        ]

    def map_openai_params(
        self,
        non_default_params: Mapping[str, object],
        optional_params: Mapping[str, object],
        model: str,
        drop_params: bool,
    ) -> dict[str, object]:  # mutable-ok: base class contract returns a plain dict
        supported_params: Final = frozenset(self.get_supported_openai_params(model))
        should_drop: Final = drop_params or litellm.drop_params is True
        response_format: Final = non_default_params.get("response_format")
        invalid_format: Final = "response_format" in non_default_params and (
            not isinstance(response_format, str) or response_format not in _RESPONSE_FORMATS
        )
        if invalid_format and not should_drop:
            raise litellm.UnsupportedParamsError(
                status_code=400,
                message=(
                    f"Spero audio transcription does not support response_format={response_format!r}. "
                    f"Supported formats: {sorted(_RESPONSE_FORMATS)}."
                ),
                model=model,
                llm_provider="spero",
            )
        mapped: Final = {
            k: v
            for k, v in non_default_params.items()
            if k in supported_params
            and not (k == "response_format" and invalid_format)
            and not (k == "stream" and v is False)
        }
        return {**optional_params, **mapped}

    def validate_environment(
        self,
        headers: Mapping[str, object],
        model: str,
        messages: Sequence[AllMessageValues],
        optional_params: Mapping[str, object],
        litellm_params: Mapping[str, object],
        api_key: str | None = None,
        api_base: str | None = None,
    ) -> dict[str, object]:  # mutable-ok: base class contract returns a plain dict
        resolved_key: Final = SperoModelInfo.get_api_key(api_key)
        if not resolved_key:
            raise litellm.AuthenticationError(
                message="Spero API key is required. Set SPERO_API_KEY or pass api_key.",
                model=model,
                llm_provider="spero",
            )
        extra_headers: Final = (
            as_str_mapping(optional_params.get("extra_headers"))
            or as_str_mapping(litellm_params.get("extra_headers"))
            or {}
        )
        return {
            **_caller_headers({**headers, **extra_headers}),
            "Authorization": f"Bearer {resolved_key}",
        }

    def get_complete_url(
        self,
        api_base: str | None,
        api_key: str | None,
        model: str,
        optional_params: Mapping[str, object],
        litellm_params: Mapping[str, object],
        stream: bool | None = None,
    ) -> str:
        return join_api_base(SperoModelInfo.get_api_base(api_base), "audio/transcriptions")

    def transform_audio_transcription_request(
        self,
        model: str,
        audio_file: FileTypes,
        optional_params: Mapping[str, object],
        litellm_params: Mapping[str, object],
    ) -> AudioTranscriptionRequestData:
        processed_audio: Final = process_audio_file(audio_file)

        drops_unsupported: Final = drops_unsupported_params(litellm_params.get("drop_params"))
        dropped: Final = _dropped_names(optional_params.get("additional_drop_params"))
        extra_body: Final = as_str_mapping(optional_params.get("extra_body")) or {}
        merged: Final[Mapping[str, object]] = MappingProxyType(
            {
                **{k: v for k, v in extra_body.items() if k not in dropped},
                **{k: v for k, v in optional_params.items() if k not in dropped},
            }
        )

        transcription_mode: Final = merged.get("transcription_mode")
        invalid_mode: Final = transcription_mode is not None and (
            not isinstance(transcription_mode, str) or transcription_mode not in _TRANSCRIPTION_MODES
        )
        if invalid_mode and not drops_unsupported:
            raise litellm.UnsupportedParamsError(
                status_code=400,
                message=(
                    f"Spero audio transcription does not support transcription_mode={transcription_mode!r}. "
                    f"Supported modes: {sorted(_TRANSCRIPTION_MODES)}."
                ),
                model=model,
                llm_provider="spero",
            )

        excluded: Final = (
            _NOT_FORM_FIELDS
            | (frozenset(OPENAI_TRANSCRIPTION_PARAMS) - frozenset(self.get_supported_openai_params(model)))
            | (frozenset(("transcription_mode",)) if invalid_mode else frozenset())
        )
        form_fields: Final[Mapping[str, str]] = MappingProxyType(
            {
                "model": model,
                **{
                    key: _serialize_form_scalar(value)
                    for key, value in merged.items()
                    if value is not None and key not in excluded and not (key == "stream" and value is False)
                },
            }
        )

        files: Final = {
            "file": (
                processed_audio.filename,
                processed_audio.file_content,
                processed_audio.content_type,
            )
        }
        return AudioTranscriptionRequestData(data=dict(form_fields), files=files)

    def transform_audio_transcription_response(
        self,
        raw_response: httpx.Response,
    ) -> TranscriptionResponse:
        if raw_response.status_code >= 400:
            raise self.get_error_class(
                error_message=raw_response.text,
                status_code=raw_response.status_code,
                headers=raw_response.headers,
            )

        content_type: Final = (
            next(iter(raw_response.headers.get_list("content-type")), "").split(";")[0].strip().lower()
        )
        if content_type and content_type != "application/json":
            return TranscriptionResponse(text=raw_response.text)

        try:
            payload: Final = _DECODED_JSON.validate_python(raw_response.json())
        except (json.JSONDecodeError, ValueError, ValidationError):
            if not content_type:
                return TranscriptionResponse(text=raw_response.text)
            raise SperoException(
                message="Received invalid JSON response from Spero audio transcription",
                status_code=raw_response.status_code,
                headers=raw_response.headers,
            )

        raw_text: Final = payload.get("text")
        text: Final = raw_text if isinstance(raw_text, str) else ""
        response: Final = TranscriptionResponse(text=text)
        for field in _OPTIONAL_RESPONSE_FIELDS:
            if field in payload and payload[field] is not None:
                response[field] = payload[field]

        duration: Final = payload.get("duration")
        duration_entry: Final[Mapping[str, object]] = (
            {"audio_transcription_duration": float(duration)}
            if isinstance(duration, (int, float)) and not isinstance(duration, bool)
            else MappingProxyType({})
        )
        hidden_params: Final[dict[str, object]] = {  # mutable-ok: TranscriptionResponse._hidden_params requires a dict
            **payload,
            **duration_entry,
        }
        response._hidden_params = hidden_params  # pyright: ignore[reportPrivateUsage]  # TranscriptionResponse exposes no public hidden-params setter
        return response

    def get_error_class(
        self,
        error_message: str,
        status_code: int,
        headers: dict[str, object] | httpx.Headers,  # mutable-ok: BaseLLMException takes a plain dict or httpx.Headers
    ) -> BaseLLMException:
        return SperoException(message=error_message, status_code=status_code, headers=headers)
