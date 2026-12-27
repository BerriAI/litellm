import base64
from collections.abc import Mapping, Sequence
from typing import Final

import httpx
from pydantic import TypeAdapter

from litellm.litellm_core_utils.audio_utils.utils import process_audio_file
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

from ..common_utils import (
    unwrap_workers_ai_result,
    workers_ai_headers,
    workers_ai_run_api_base,
    workers_ai_run_url,
)

_PAYLOAD: Final = TypeAdapter(dict[str, object])
_RESULT: Final = TypeAdapter(Mapping[str, object])
_RESPONSE_FIELDS: Final = ("segments", "words", "duration")


class CloudflareAudioTranscriptionError(BaseLLMException):
    pass


def _language(result: Mapping[str, object]) -> object:
    info: Final = result.get("transcription_info")
    if isinstance(info, Mapping) and info.get("language") is not None:
        return info["language"]
    return result.get("language")


class CloudflareAudioTranscriptionConfig(BaseAudioTranscriptionConfig):
    def get_supported_openai_params(
        self, model: str
    ) -> list[OpenAIAudioTranscriptionOptionalParams]:  # mutable-ok: base class signature returns list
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
        optional_params: Mapping[str, object],
        model: str,
        drop_params: bool,
    ) -> dict[str, object]:  # mutable-ok: base class signature returns dict
        supported_params: Final = self.get_supported_openai_params(model)
        return {
            **optional_params,
            **{key: value for key, value in non_default_params.items() if key in supported_params},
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
        return workers_ai_run_url(workers_ai_run_api_base(api_base), model)

    def get_error_class(
        self,
        error_message: str,
        status_code: int,
        headers: dict[str, object] | httpx.Headers,  # mutable-ok: base class signature takes dict
    ) -> BaseLLMException:
        return CloudflareAudioTranscriptionError(message=error_message, status_code=status_code, headers=headers)

    def validate_environment(
        self,
        headers: Mapping[str, str],
        model: str,
        messages: Sequence[AllMessageValues],
        optional_params: Mapping[str, object],
        litellm_params: Mapping[str, object],
        api_key: str | None = None,
        api_base: str | None = None,
    ) -> dict[str, str]:  # mutable-ok: base class signature returns dict
        return workers_ai_headers(headers, api_key)

    def transform_audio_transcription_request(
        self,
        model: str,
        audio_file: FileTypes,
        optional_params: Mapping[str, object],
        litellm_params: Mapping[str, object],
    ) -> AudioTranscriptionRequestData:
        processed_audio: Final = process_audio_file(audio_file)
        body: Final[dict[str, object]] = {
            "audio": base64.b64encode(processed_audio.file_content).decode(),
        }
        if optional_params.get("language") is not None:
            body["language"] = optional_params["language"]
        if optional_params.get("prompt") is not None:
            body["initial_prompt"] = optional_params["prompt"]
        if optional_params.get("temperature") is not None:
            body["temperature"] = optional_params["temperature"]
        return AudioTranscriptionRequestData(data=body)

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
        payload: Final = _PAYLOAD.validate_json(raw_response.content)
        result: Final = _RESULT.validate_python(unwrap_workers_ai_result(payload))
        return self._response_from_result(result, payload, response_format=None)

    def transform_audio_transcription_response_for_request(
        self,
        model: str,
        raw_response: httpx.Response,
        optional_params: Mapping[str, object],
    ) -> TranscriptionResponse:
        if raw_response.status_code >= 400:
            raise self.get_error_class(
                error_message=raw_response.text,
                status_code=raw_response.status_code,
                headers=raw_response.headers,
            )
        payload: Final = _PAYLOAD.validate_json(raw_response.content)
        result: Final = _RESULT.validate_python(unwrap_workers_ai_result(payload))
        response_format: Final = optional_params.get("response_format")
        return self._response_from_result(
            result,
            payload,
            response_format=response_format if isinstance(response_format, str) else None,
        )

    def _response_from_result(
        self,
        result: Mapping[str, object],
        payload: Mapping[str, object],
        response_format: str | None,
    ) -> TranscriptionResponse:
        vtt: Final = result.get("vtt")
        text: Final = result.get("text")
        transcript: Final = (
            vtt if response_format == "vtt" and isinstance(vtt, str) else text if isinstance(text, str) else ""
        )
        language: Final = _language(result)
        response: Final = TranscriptionResponse(
            text=transcript,
            **{field: result[field] for field in _RESPONSE_FIELDS if field in result},
            **({"language": language} if language is not None else {}),
        )
        response.hidden_params = dict(payload)
        return response
