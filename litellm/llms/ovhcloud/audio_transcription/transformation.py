"""
Support for OVHCloud AI Endpoints `/v1/audio/transcriptions` endpoint.

Our unified API follows the OpenAI standard.
More information on our website: https://endpoints.ai.cloud.ovh.net
"""

from collections.abc import Mapping
from typing import Final

import httpx
from pydantic import ConfigDict, TypeAdapter

from litellm.litellm_core_utils.audio_utils.utils import process_audio_file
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

from ..utils import OVHCloudException

_JSON_OBJECT: Final = TypeAdapter(Mapping[str, object], config=ConfigDict(hide_input_in_errors=True))
_DECODED_JSON: Final = TypeAdapter(object)
_OVHCLOUD_BOOLEAN_FORM_PARAMS: Final = ("diarize",)


def _as_form_boolean(value: object) -> object:
    lowered: Final = str(value).lower()
    return lowered if lowered in ("true", "false") else value


class OVHCloudAudioTranscriptionConfig(BaseAudioTranscriptionConfig):
    def get_supported_openai_params(self, model: str) -> list[OpenAIAudioTranscriptionOptionalParams]:
        # OVHCloud implements the OpenAI-compatible Whisper interface.
        # We pass through the same optional params as the OpenAI Whisper API.
        return [
            "language",
            "prompt",
            "response_format",
            "timestamp_granularities",
            "temperature",
        ]

    def map_openai_params(
        self,
        non_default_params: dict[str, object],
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
        base_url: Final = "https://oai.endpoints.kepler.ai.cloud.ovh.net/v1" if api_base is None else api_base
        return join_api_base(base_url, "audio/transcriptions")

    def get_error_class(
        self, error_message: str, status_code: int, headers: dict[str, object] | httpx.Headers
    ) -> BaseLLMException:
        return OVHCloudException(
            message=error_message,
            status_code=status_code,
            headers=headers,
        )

    def validate_environment(
        self,
        headers: dict,
        model: str,
        messages: list[AllMessageValues],
        optional_params: Mapping[str, object],
        litellm_params: Mapping[str, object],
        api_key: str | None = None,
        api_base: str | None = None,
    ) -> dict:
        if api_key is None:
            api_key = get_secret_str("OVHCLOUD_API_KEY")

        default_headers: Final = {
            "Authorization": f"Bearer {api_key}",
            "accept": "application/json",
        }

        # Caller can override / extend headers if needed
        default_headers.update(headers or {})
        return default_headers

    def transform_audio_transcription_request(
        self,
        model: str,
        audio_file: FileTypes,
        optional_params: Mapping[str, object],
        litellm_params: Mapping[str, object],
    ) -> AudioTranscriptionRequestData:
        """
        Transform the audio transcription request into OpenAI-compatible form-data.

        OVHCloud follows OpenAI's `/audio/transcriptions` format, so we:
        - Build a multipart form-data body with `file`, `model`, and optional params
        - Let the shared HTTP handler set the proper content-type boundary
        """
        processed_audio: Final = process_audio_file(audio_file)

        # Base form fields: model + OpenAI-compatible optional params
        form_fields: Final[dict[str, object]] = {
            "model": model,
        }

        for key in self.get_supported_openai_params(model):
            value = optional_params.get(key)
            if value is not None:
                form_fields[key] = value

        form_fields.update(
            {
                key: _as_form_boolean(optional_params[key])
                for key in _OVHCLOUD_BOOLEAN_FORM_PARAMS
                if optional_params.get(key) is not None
            }
        )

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
        """
        Transform OVHCloud audio transcription response to OpenAI-compatible TranscriptionResponse.
        """
        try:
            response_json: Final = _DECODED_JSON.validate_python(raw_response.json())
        except Exception:
            raise OVHCloudException(
                message="Received non-JSON response from OVHCloud audio transcription",
                status_code=raw_response.status_code,
                headers=raw_response.headers,
            )

        payload: Final = _JSON_OBJECT.validate_python(response_json)
        text: Final = payload.get("text") or payload.get("transcript") or ""
        speaker_fields: Final = {"diarization": payload["diarization"]} if "diarization" in payload else {}
        response: Final = TranscriptionResponse(text=text).model_copy(update=speaker_fields)

        # OVHCloud field migration (deadline: 2026-05-11):
        # `duration` is replaced by `seconds` in STT responses.
        # Prefer `seconds`, fall back to `duration`, normalize to `duration`
        # so downstream consumers see a consistent key.
        duration: Final = (
            payload["seconds"] if "seconds" in payload and payload["seconds"] is not None else payload.get("duration")
        )
        response.hidden_params = dict(payload) if duration is None else {**payload, "duration": duration}
        return response
