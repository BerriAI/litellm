"""
AirCaps AI speech to text (A5S Async v1) on its OpenAI-compatible `/v1/audio/transcriptions` endpoint.

API reference: https://aircaps.ai/docs/guides/openai-compatibility
"""

from collections.abc import Mapping, Sequence
from typing import Final

from httpx import Headers, Response
from pydantic import ConfigDict, TypeAdapter, ValidationError

import litellm
from litellm.constants import AIRCAPS_DEFAULT_API_BASE
from litellm.litellm_core_utils.audio_utils.utils import process_audio_file
from litellm.litellm_core_utils.url_utils import join_api_base
from litellm.llms.base_llm.audio_transcription.transformation import (
    AudioTranscriptionRequestData,
    BaseAudioTranscriptionConfig,
)
from litellm.llms.base_llm.chat.transformation import BaseLLMException
from litellm.secret_managers.main import get_secret_str
from litellm.types.llms.base_model import LiteLLMBaseModel
from litellm.types.llms.openai import (
    AllMessageValues,
    OpenAIAudioTranscriptionOptionalParams,
)
from litellm.types.utils import FileTypes, TranscriptionResponse, TranscriptionUsageDurationObject

_NOT_FORM_FIELDS: Final = frozenset({"model", "file", "extra_body"})
_LIST_FIELD_NAMES: Final = {"timestamp_granularities": "timestamp_granularities[]"}
_OBJECT_TUPLE: Final = TypeAdapter(tuple[object, ...])
_STRING_OBJECT_DICT: Final = TypeAdapter(dict[str, object])
_RESPONSE_FIELDS_SET_BY_NAME: Final = frozenset({"text", "usage", "languages"})


class AirCapsAudioTranscriptionError(BaseLLMException):
    pass


class _AirCapsErrorDetail(LiteLLMBaseModel):
    model_config = ConfigDict(frozen=True, hide_input_in_errors=True)

    message: str


class _AirCapsErrorBody(LiteLLMBaseModel):
    model_config = ConfigDict(frozen=True, hide_input_in_errors=True)

    error: _AirCapsErrorDetail


class _AirCapsTranscription(LiteLLMBaseModel):
    model_config = ConfigDict(frozen=True, hide_input_in_errors=True)

    text: str
    usage: TranscriptionUsageDurationObject | None = None


def aircaps_error_message(error_body: str, status_code: int) -> str:
    """AirCaps AI explains a refusal in `error.message`. Any other body is left out of the message."""
    try:
        reason: Final = _AirCapsErrorBody.model_validate_json(error_body).error.message
    except ValidationError:
        return f"AirCaps AI error (HTTP {status_code})"
    return f"AirCaps AI error (HTTP {status_code}): {reason}"


def _form_value(value: object) -> str | list[str]:  # mutable-ok: httpx sends a list value as repeated form fields
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (list, tuple)):
        return [str(item) for item in _OBJECT_TUPLE.validate_python(value)]
    return str(value)


def _upstream_response_format(requested: object) -> object:
    """`text` is asked for as `json`, which carries the same transcript plus the billed `usage`. The proxy still
    answers a `text` request with the plain transcript."""
    return "json" if requested == "text" else requested


class AirCapsAudioTranscriptionConfig(BaseAudioTranscriptionConfig):
    @property
    def custom_llm_provider(self) -> str:
        return litellm.LlmProviders.AIRCAPS.value

    def get_supported_openai_params(
        self, model: str
    ) -> list[OpenAIAudioTranscriptionOptionalParams]:  # mutable-ok: base class signature returns list
        return ["language", "response_format", "timestamp_granularities"]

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
            **{k: v for k, v in non_default_params.items() if k in supported_params},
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
        return join_api_base(api_base or AIRCAPS_DEFAULT_API_BASE, "audio/transcriptions")

    def validate_environment(
        self,
        headers: dict[str, object],  # mutable-ok: base class signature takes and returns dict
        model: str,
        messages: Sequence[AllMessageValues],
        optional_params: Mapping[str, object],
        litellm_params: Mapping[str, object],
        api_key: str | None = None,
        api_base: str | None = None,
    ) -> dict[str, object]:  # mutable-ok: base class signature returns dict
        resolved_key: Final = api_key or get_secret_str("AIRCAPS_API_KEY")
        if not resolved_key:
            raise AirCapsAudioTranscriptionError(
                message="AirCaps AI API key not found. Pass `api_key=...` or set the AIRCAPS_API_KEY environment "
                "variable.",
                status_code=401,
                headers={},
            )
        return {**headers, "Authorization": f"Bearer {resolved_key}"}

    def transform_audio_transcription_request(
        self,
        model: str,
        audio_file: FileTypes,
        optional_params: Mapping[str, object],
        litellm_params: Mapping[str, object],
    ) -> AudioTranscriptionRequestData:
        processed_audio: Final = process_audio_file(audio_file)
        extra_body: Final = optional_params.get("extra_body")
        params: Final[Mapping[str, object]] = {
            **(_STRING_OBJECT_DICT.validate_python(extra_body) if isinstance(extra_body, Mapping) else {}),
            **optional_params,
            "response_format": _upstream_response_format(optional_params.get("response_format")),
        }
        form_data: Final[dict[str, str | list[str]]] = {  # mutable-ok: httpx multipart takes a dict of fields
            "model": model,
            **{
                _LIST_FIELD_NAMES.get(k, k): _form_value(v)
                for k, v in params.items()
                if v is not None and k not in _NOT_FORM_FIELDS
            },
        }
        files: Final = {
            "file": (
                processed_audio.filename,
                processed_audio.file_content,
                processed_audio.content_type,
            )
        }
        return AudioTranscriptionRequestData(data=form_data, files=files)

    def transform_audio_transcription_response(
        self,
        raw_response: Response,
    ) -> TranscriptionResponse:
        try:
            body: Final = _STRING_OBJECT_DICT.validate_json(raw_response.content)
            payload: Final = _AirCapsTranscription.model_validate(body)
        except ValidationError:
            raise AirCapsAudioTranscriptionError(
                message="AirCaps AI returned a transcription response LiteLLM could not read",
                status_code=raw_response.status_code,
                headers=raw_response.headers,
            )
        return TranscriptionResponse(
            text=payload.text,
            usage=payload.usage,
            languages=None,
            **{k: v for k, v in body.items() if k not in _RESPONSE_FIELDS_SET_BY_NAME},
        )

    def get_error_class(
        self,
        error_message: str,
        status_code: int,
        headers: dict[str, object] | Headers,  # mutable-ok: base class signature takes dict
    ) -> BaseLLMException:
        return AirCapsAudioTranscriptionError(
            message=aircaps_error_message(error_message, status_code),
            status_code=status_code,
            headers=headers,
        )
