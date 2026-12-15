"""
Yoob speech-to-text on its OpenAI-compatible `/v1/audio/transcriptions` endpoint.

Models: `yoob-asr-pro-v1` (most accurate) and `yoob-asr-turbo-v1` (fastest).
"""

from collections.abc import Mapping
from typing import Final

import httpx
from pydantic import TypeAdapter

from litellm.litellm_core_utils.audio_utils.utils import process_audio_file
from litellm.litellm_core_utils.core_helpers import json_contains, require_get, subscript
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

from ..common_utils import YoobException, resolve_yoob_api_base, resolve_yoob_api_key

_DECODED_JSON: Final = TypeAdapter(object)

# Yoob-specific form fields a caller can pass through (e.g. `vocabulary="Yoob, LiteLLM"`).
_YOOB_FORM_FIELDS: Final = ("vocabulary", "emotion")


class YoobAudioTranscriptionConfig(BaseAudioTranscriptionConfig):
    def get_supported_openai_params(
        self, model: str
    ) -> list[  # mutable-ok: overrides the BaseAudioTranscriptionConfig signature
        OpenAIAudioTranscriptionOptionalParams
    ]:
        return ["language", "response_format", "timestamp_granularities"]

    def map_openai_params(
        self,
        non_default_params: Mapping[str, object],
        optional_params: dict[str, object],  # mutable-ok: overrides the BaseAudioTranscriptionConfig signature
        model: str,
        drop_params: bool,
    ) -> dict[str, object]:  # mutable-ok: overrides the BaseAudioTranscriptionConfig signature
        supported_params: Final = self.get_supported_openai_params(model)
        optional_params.update(
            {k: v for k, v in non_default_params.items() if k in supported_params or k in _YOOB_FORM_FIELDS}
        )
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
        return join_api_base(resolve_yoob_api_base(api_base), "audio/transcriptions")

    def get_error_class(
        self,
        error_message: str,
        status_code: int,
        headers: dict[str, object] | httpx.Headers,  # mutable-ok: overrides the BaseAudioTranscriptionConfig signature
    ) -> BaseLLMException:
        return YoobException(message=error_message, status_code=status_code, headers=headers)

    def validate_environment(
        self,
        headers: Mapping[str, str],
        model: str,
        messages: list[AllMessageValues],  # mutable-ok: overrides the BaseAudioTranscriptionConfig signature
        optional_params: Mapping[str, object],
        litellm_params: Mapping[str, object],
        api_key: str | None = None,
        api_base: str | None = None,
    ) -> dict[str, str]:  # mutable-ok: overrides the BaseAudioTranscriptionConfig signature
        key: Final = resolve_yoob_api_key(api_key)
        if not key:
            raise YoobException(
                message="Yoob API key not found. Pass `api_key=...` or set the YOOB_API_KEY environment variable.",
                status_code=401,
                headers={},
            )
        return {"Authorization": f"Bearer {key}", "accept": "application/json", **(headers or {})}

    def transform_audio_transcription_request(
        self,
        model: str,
        audio_file: FileTypes,
        optional_params: Mapping[str, object],
        litellm_params: Mapping[str, object],
    ) -> AudioTranscriptionRequestData:
        processed_audio: Final = process_audio_file(audio_file)

        form_fields: Final[dict[str, object]] = {"model": model}  # mutable-ok: httpx form data
        for key in (*self.get_supported_openai_params(model), *_YOOB_FORM_FIELDS):
            value = optional_params.get(key)
            if isinstance(value, bool):
                form_fields[key] = "true" if value else "false"
            elif value is not None:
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
        except ValueError:  # json.JSONDecodeError and pydantic.ValidationError are both ValueErrors
            raise YoobException(
                message="Received non-JSON response from Yoob audio transcription",
                status_code=raw_response.status_code,
                headers=raw_response.headers,
            )

        if not json_contains(response_json, "text"):
            raise YoobException(
                message="Malformed Yoob audio transcription response: no `text` field",
                status_code=raw_response.status_code,
                headers=raw_response.headers,
            )
        text: Final = require_get(response_json).get("text") or ""
        response: Final = (
            TranscriptionResponse(text=text)
            if isinstance(text, str)
            else TranscriptionResponse.model_validate({"text": text})
        )
        for field in ("segments", "language", "duration"):
            if json_contains(response_json, field):
                response[field] = subscript(response_json, field)

        response.hidden_params = response_json  # pyright: ignore[reportAttributeAccessIssue]  # main stores the raw body
        return response
