"""
Support for Scaleway's OpenAI-compatible `/v1/audio/transcriptions` endpoint.

API reference: https://www.scaleway.com/en/developers/api/generative-apis/#path-audio-create-an-audio-transcription
"""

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


class ScalewayAudioTranscriptionException(BaseLLMException):
    pass


class ScalewayAudioTranscriptionConfig(BaseAudioTranscriptionConfig):
    def get_supported_openai_params(self, model: str) -> list[OpenAIAudioTranscriptionOptionalParams]:
        return [
            "language",
            "prompt",
            "response_format",
            "temperature",
            "timestamp_granularities",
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
        return join_api_base("https://api.scaleway.ai/v1" if api_base is None else api_base, "audio/transcriptions")

    def get_error_class(
        self, error_message: str, status_code: int, headers: dict[str, object] | httpx.Headers
    ) -> BaseLLMException:
        return ScalewayAudioTranscriptionException(
            message=error_message,
            status_code=status_code,
            headers=headers,
        )

    def validate_environment(
        self,
        headers: Mapping[str, str],
        model: str,
        messages: list[AllMessageValues],
        optional_params: Mapping[str, object],
        litellm_params: Mapping[str, object],
        api_key: str | None = None,
        api_base: str | None = None,
    ) -> dict[str, str]:
        if api_key is None:
            api_key = get_secret_str("SCW_SECRET_KEY")

        if not api_key:
            raise ScalewayAudioTranscriptionException(
                message=(
                    "Scaleway API key not found. Pass `api_key=...` or set the SCW_SECRET_KEY environment variable."
                ),
                status_code=401,
                headers={},
            )

        default_headers: Final = {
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

        form_fields: Final[dict[str, object]] = {"model": model}
        for key in self.get_supported_openai_params(model):
            value = optional_params.get(key)
            if value is not None:
                form_fields[key] = value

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
        content_type: Final = (raw_response.headers.get("content-type") or "").lower()
        if "application/json" not in content_type:
            return TranscriptionResponse(text=raw_response.text)

        try:
            response_json: Final = _DECODED_JSON.validate_python(raw_response.json())
        except Exception:
            raise ScalewayAudioTranscriptionException(
                message="Received non-JSON response from Scaleway audio transcription",
                status_code=raw_response.status_code,
                headers=raw_response.headers,
            )

        text: Final = require_get(response_json).get("text") or ""
        response: Final = (
            TranscriptionResponse(text=text)
            if isinstance(text, str)
            else TranscriptionResponse.model_validate({"text": text})
        )

        if json_contains(response_json, "segments"):
            response["segments"] = subscript(response_json, "segments")
        if json_contains(response_json, "language"):
            response["language"] = subscript(response_json, "language")

        response.hidden_params = response_json  # pyright: ignore[reportAttributeAccessIssue]  # main stores the raw body
        return response
