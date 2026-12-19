"""Translates OpenAI's `/v1/audio/transcriptions` to Sarvam's `/speech-to-text`.

Sarvam serves Saaras v4 for speech recognition across Indian languages. The
endpoint takes a multipart upload plus a `model` field and returns JSON with a
`transcript` key, so the response needs one mapping rather than a passthrough.
"""

from collections.abc import Mapping
from typing import Final

import httpx
from pydantic import BaseModel, ConfigDict, TypeAdapter, ValidationError

import litellm
from litellm.litellm_core_utils.audio_utils.utils import process_audio_file
from litellm.llms.base_llm.audio_transcription.transformation import (
    AudioTranscriptionRequestData,
    BaseAudioTranscriptionConfig,
)
from litellm.llms.base_llm.chat.transformation import BaseLLMException
from litellm.secret_managers.main import get_secret_str
from litellm.types.llms.openai import AllMessageValues, OpenAIAudioTranscriptionOptionalParams
from litellm.types.utils import FileTypes, TranscriptionResponse

SARVAM_API_BASE: Final = "https://api.sarvam.ai"
SARVAM_STT_PATH: Final = "/speech-to-text"
SARVAM_DEFAULT_STT_MODEL: Final = "saaras:v4"

# OpenAI's `language` maps to Sarvam's `language_code` (a BCP-47 tag such as
# "hi-IN"). Everything else OpenAI sends for transcriptions has no Sarvam
# equivalent, so it is dropped rather than forwarded blindly.
_SUPPORTED_OPENAI_PARAMS: Final = ("language",)

_JSON_OBJECT: Final = TypeAdapter(dict[str, object])


class SarvamAudioTranscriptionError(BaseLLMException):
    pass


class _SarvamTranscriptionBody(BaseModel):
    model_config = ConfigDict(extra="allow", hide_input_in_errors=True)

    transcript: str = ""
    language_code: str | None = None
    request_id: str | None = None


def _string_field(value: object) -> str | None:
    return value if isinstance(value, str) and value.strip() else None


class SarvamAudioTranscriptionConfig(BaseAudioTranscriptionConfig):
    """Sarvam Saaras speech-to-text."""

    def get_supported_openai_params(self, model: str) -> list[OpenAIAudioTranscriptionOptionalParams]:
        return list(_SUPPORTED_OPENAI_PARAMS)

    def map_openai_params(
        self,
        non_default_params: dict,
        optional_params: dict,
        model: str,
        drop_params: bool,
    ) -> dict:
        mapped: Final = dict(optional_params)
        language: Final = _string_field(non_default_params.get("language"))
        if language is not None:
            mapped["language_code"] = language
        elif not drop_params and "language" in non_default_params:
            raise litellm.UnsupportedParamsError(
                message="Sarvam requires `language` to be a BCP-47 string such as 'hi-IN'",
                model=model,
                llm_provider="sarvam",
            )
        return mapped

    def validate_environment(
        self,
        headers: dict,
        model: str,
        messages: list[AllMessageValues],
        optional_params: dict,
        litellm_params: dict,
        api_key: str | None = None,
        api_base: str | None = None,
    ) -> dict:
        resolved_key: Final = api_key or get_secret_str("SARVAM_API_KEY")
        if resolved_key is None:
            raise ValueError("SARVAM_API_KEY is not set. Set it or pass api_key=...")
        return {
            **headers,
            # Sarvam authenticates with this header, not `Authorization`.
            "api-subscription-key": resolved_key,
        }

    def get_complete_url(
        self,
        api_base: str | None,
        api_key: str | None,
        model: str,
        optional_params: dict,
        litellm_params: dict,
        stream: bool | None = None,
    ) -> str:
        base: Final = (api_base or SARVAM_API_BASE).rstrip("/")
        if base.endswith(SARVAM_STT_PATH):
            return base
        return f"{base}{SARVAM_STT_PATH}"

    def transform_audio_transcription_request(
        self,
        model: str,
        audio_file: FileTypes,
        optional_params: dict[str, object],
        litellm_params: dict[str, object],
    ) -> AudioTranscriptionRequestData:
        audio: Final = process_audio_file(audio_file)
        data: Final[dict[str, object]] = {"model": model or SARVAM_DEFAULT_STT_MODEL}
        language: Final = _string_field(optional_params.get("language_code"))
        if language is not None:
            data["language_code"] = language
        files: Final = {"file": (audio.filename, audio.file_content, audio.content_type)}
        return AudioTranscriptionRequestData(data=data, files=files)

    def transform_audio_transcription_response(self, raw_response: httpx.Response) -> TranscriptionResponse:
        if "application/json" not in raw_response.headers.get("content-type", ""):
            return TranscriptionResponse(text=raw_response.text)
        try:
            body: Final = _SarvamTranscriptionBody.model_validate(_JSON_OBJECT.validate_python(raw_response.json()))
        except ValidationError:
            return TranscriptionResponse(text=raw_response.text)
        response: Final[TranscriptionResponse] = TranscriptionResponse(text=body.transcript)
        if body.language_code is not None:
            response._hidden_params["language"] = body.language_code
        if body.request_id is not None:
            response._hidden_params["request_id"] = body.request_id
        return response

    def get_error_class(
        self,
        error_message: str,
        status_code: int,
        headers: dict | httpx.Headers,
    ) -> BaseLLMException:
        return SarvamAudioTranscriptionError(
            status_code=status_code,
            message=error_message,
            headers=dict(headers) if isinstance(headers, Mapping) else headers,
        )
