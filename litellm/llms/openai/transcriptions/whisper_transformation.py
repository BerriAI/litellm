import json
from collections.abc import Mapping
from typing import Final

from httpx2 import Headers, Response
from pydantic import TypeAdapter
from typing_extensions import TypedDict

from litellm.litellm_core_utils.core_helpers import json_contains, keyword_arguments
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

from ..common_utils import OpenAIError

_DECODED_JSON: Final = TypeAdapter(object)


class _TranscriptionResponseFields(TypedDict, total=False, extra_items=object):
    pass


def _header_value(headers: Mapping[str, str], key: str, default: str) -> str:
    return headers.get(key, default)


class OpenAIWhisperAudioTranscriptionConfig(BaseAudioTranscriptionConfig):
    def get_complete_url(
        self,
        api_base: str | None,
        api_key: str | None,
        model: str,
        optional_params: dict[str, object],
        litellm_params: dict[str, object],
        stream: bool | None = None,
    ) -> str:
        """
        OPTIONAL

        Get the complete url for the request

        Some providers need `model` in `api_base`
        """
        ## get the api base, attach the endpoint - v1/audio/transcriptions
        # strip trailing slash if present
        api_base = api_base.rstrip("/") if api_base else ""

        # if endswith "/v1"
        if api_base and api_base.endswith("/v1"):
            api_base = join_api_base(api_base, "audio/transcriptions")
        else:
            api_base = join_api_base(api_base, "v1/audio/transcriptions")

        return api_base or ""

    def get_supported_openai_params(self, model: str) -> list[OpenAIAudioTranscriptionOptionalParams]:
        """
        Get the supported OpenAI params for the `whisper-1` models
        """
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
        """
        Map the OpenAI params to the Whisper params
        """
        supported_params: Final = self.get_supported_openai_params(model)
        for k, v in non_default_params.items():
            if k in supported_params:
                optional_params[k] = v
        return optional_params

    def validate_environment(
        self,
        headers: dict[str, object],
        model: str,
        messages: list[AllMessageValues],
        optional_params: dict[str, object],
        litellm_params: dict[str, object],
        api_key: str | None = None,
        api_base: str | None = None,
    ) -> dict[str, object]:
        api_key = api_key or get_secret_str("OPENAI_API_KEY")

        auth_header: Final = {
            "Authorization": f"Bearer {api_key}",
        }

        headers.update(auth_header)
        return headers

    def transform_audio_transcription_request(
        self,
        model: str,
        audio_file: FileTypes,
        optional_params: dict[str, object],
        litellm_params: dict[str, object],
    ) -> AudioTranscriptionRequestData:
        """
        Transform the audio transcription request
        """
        data: Final = {"model": model, "file": audio_file, **optional_params}

        if "response_format" not in data:
            data["response_format"] = "verbose_json"  # ensures 'duration' is received - used for cost calculation

        return AudioTranscriptionRequestData(
            data=data,
        )

    def get_error_class(
        self, error_message: str, status_code: int, headers: dict[str, object] | Headers
    ) -> BaseLLMException:
        return OpenAIError(
            status_code=status_code,
            message=error_message,
            headers=headers,
        )

    def transform_audio_transcription_response(
        self,
        raw_response: Response,
    ) -> TranscriptionResponse:
        try:
            raw_response_json: Final = _DECODED_JSON.validate_python(raw_response.json())
        except json.JSONDecodeError:
            content_type: Final = _header_value(raw_response.headers, "content-type", "").lower()
            if "application/json" in content_type:
                raise
            return TranscriptionResponse(text=raw_response.text)

        if any(json_contains(raw_response_json, key) for key in TranscriptionResponse.model_fields):
            return TranscriptionResponse(
                **_TranscriptionResponseFields(**keyword_arguments(raw_response_json, TranscriptionResponse))
            )
        else:
            raise ValueError("Invalid response format. Received response does not match the expected format.")
