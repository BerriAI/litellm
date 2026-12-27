"""
Support for Mistral Voxtral audio transcription via ``/v1/audio/transcriptions``.

API reference: https://docs.mistral.ai/api/#tag/audio/operation/audio_transcriptions_v1_audio_transcriptions_post
"""

import json
from collections.abc import Mapping
from typing import Final

import httpx2 as httpx
from pydantic import TypeAdapter

from litellm.litellm_core_utils.audio_utils.utils import process_audio_file
from litellm.litellm_core_utils.core_helpers import json_contains, require_get, subscript
from litellm.litellm_core_utils.url_utils import join_api_base
from litellm.llms.base_llm.audio_transcription.transformation import (
    AudioTranscriptionRequestData,
    BaseAudioTranscriptionConfig,
)
from litellm.llms.base_llm.chat.transformation import BaseLLMException
from litellm.secret_managers.main import get_secret_str
from litellm.types.llms.openai import (
    AllMessageValues,
    OpenAIAudioTranscriptionOptionalParams,
)
from litellm.types.utils import FileTypes, TranscriptionResponse

_DECODED_JSON: Final = TypeAdapter(object)
_OBJECT_TUPLE: Final = TypeAdapter(tuple[object, ...])


def _serialize_scalar(value: object) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, Mapping):
        return json.dumps(value, default=str)
    return str(value)


def _serialize_form_value(value: object) -> str | tuple[str, ...]:
    if isinstance(value, (list, tuple)):
        return tuple(_serialize_scalar(item) for item in _OBJECT_TUPLE.validate_python(value))
    return _serialize_scalar(value)


class MistralAudioTranscriptionException(BaseLLMException):
    pass


class MistralAudioTranscriptionConfig(BaseAudioTranscriptionConfig):
    def get_supported_openai_params(self, model: str) -> list[OpenAIAudioTranscriptionOptionalParams]:
        return [
            "language",
            "temperature",
            "timestamp_granularities",
            "response_format",
        ]

    def map_openai_params(
        self,
        non_default_params: Mapping[str, object],
        optional_params: dict[str, object],
        model: str,
        drop_params: bool,
    ) -> dict[str, object]:
        supported_params: Final = self.get_supported_openai_params(model)
        for k, v in non_default_params.items():
            if k in supported_params:
                optional_params[k] = v
        return optional_params

    def get_complete_url(
        self,
        api_base: str | None,
        api_key: str | None,
        model: str,
        optional_params: Mapping[str, object],
        litellm_params: Mapping[str, object],
        stream: bool | None = None,
    ) -> str:
        return join_api_base("https://api.mistral.ai/v1" if api_base is None else api_base, "audio/transcriptions")

    def get_error_class(
        self, error_message: str, status_code: int, headers: dict[str, object] | httpx.Headers
    ) -> BaseLLMException:
        return MistralAudioTranscriptionException(
            message=error_message,
            status_code=status_code,
            headers=headers,
        )

    def validate_environment(
        self,
        headers: Mapping[str, object],
        model: str,
        messages: list[AllMessageValues],
        optional_params: Mapping[str, object],
        litellm_params: Mapping[str, object],
        api_key: str | None = None,
        api_base: str | None = None,
    ) -> dict[str, object]:
        if api_key is None:
            api_key = get_secret_str("MISTRAL_API_KEY")

        default_headers: Final[dict[str, object]] = {
            "Authorization": f"Bearer {api_key}",
            "accept": "application/json",
        }
        default_headers.update(headers or {})
        return default_headers

    def transform_audio_transcription_request(
        self,
        model: str,
        audio_file: FileTypes,
        optional_params: Mapping[str, object],
        litellm_params: Mapping[str, object],
    ) -> AudioTranscriptionRequestData:
        processed_audio: Final = process_audio_file(audio_file)

        form_fields: Final[dict[str, object]] = {
            "model": model,
        }

        # OpenAI-compatible params
        for key in self.get_supported_openai_params(model):
            value = optional_params.get(key)
            if value is not None:
                form_fields[key] = value

        # Mistral-specific params (e.g. diarize)
        provider_specific_params: Final = self.get_provider_specific_params(
            model=model,
            optional_params=optional_params,
            openai_params=self.get_supported_openai_params(model),
        )
        for key, value in provider_specific_params.items():
            form_fields[key] = _serialize_form_value(value)

        files: Final = {
            "file": (
                processed_audio.filename,
                processed_audio.file_content,
                processed_audio.content_type,
            )
        }

        return AudioTranscriptionRequestData(data=form_fields, files=files)

    def transform_audio_transcription_response(
        self,
        raw_response: httpx.Response,
    ) -> TranscriptionResponse:
        try:
            response_json: Final = _DECODED_JSON.validate_python(raw_response.json())
        except Exception:
            raise MistralAudioTranscriptionException(
                message="Received non-JSON response from Mistral audio transcription",
                status_code=raw_response.status_code,
                headers=raw_response.headers,
            )

        text: Final = require_get(response_json).get("text") or ""
        response: Final = (
            TranscriptionResponse(text=text)
            if isinstance(text, str)
            else TranscriptionResponse.model_validate({"text": text})
        )

        # Preserve Mistral-specific fields (e.g. diarization segments)
        if json_contains(response_json, "segments"):
            response["segments"] = subscript(response_json, "segments")
        if json_contains(response_json, "language"):
            response["language"] = subscript(response_json, "language")

        response.hidden_params = response_json  # pyright: ignore[reportAttributeAccessIssue]  # main stored it as is
        return response
