from collections.abc import Mapping, Sequence
from typing import ClassVar, Final

import httpx2 as httpx
from pydantic import TypeAdapter

from litellm.litellm_core_utils.audio_utils.transcription_streaming import transcription_stream_requested
from litellm.litellm_core_utils.audio_utils.utils import process_audio_file
from litellm.litellm_core_utils.core_helpers import as_str_mapping, set_response_cost_in_hidden_params
from litellm.litellm_core_utils.provider_affinity import add_provider_affinity_header
from litellm.llms.base_llm.audio_transcription.transformation import AudioTranscriptionRequestData
from litellm.llms.base_llm.chat.transformation import BaseLLMException
from litellm.llms.openai.transcriptions.whisper_transformation import OpenAIWhisperAudioTranscriptionConfig
from litellm.llms.opencode.common_utils import (
    OPENCODE_PROVIDER,
    opencode_api_base,
    opencode_api_key,
    opencode_reported_cost,
)
from litellm.types.llms.openai import OpenAIAudioTranscriptionOptionalParams
from litellm.types.utils import FileTypes, TranscriptionResponse

_JSON_OBJECT: Final = TypeAdapter(dict[str, object])


def _explicit_headers(optional_params: Mapping[str, object]) -> Mapping[str, object]:
    extra_body: Final = as_str_mapping(optional_params.get("extra_body")) or {}
    nested: Final = as_str_mapping(extra_body.get("extra_headers")) or {}
    direct: Final = as_str_mapping(optional_params.get("extra_headers")) or {}
    return {**nested, **direct}


class OpenCodeAudioTranscriptionConfig(OpenAIWhisperAudioTranscriptionConfig):
    llm_provider: ClassVar[str] = OPENCODE_PROVIDER

    @property
    def has_native_transcription_endpoint(self) -> bool:
        return True

    def get_complete_url(
        self,
        api_base: str | None,
        api_key: str | None,
        model: str,
        optional_params: Mapping[str, object],
        litellm_params: Mapping[str, object],
        stream: bool | None = None,
    ) -> str:
        return super().get_complete_url(
            opencode_api_base(api_base, model=model, provider=self.llm_provider),
            api_key,
            model,
            dict(optional_params),
            dict(litellm_params),
            stream,
        )

    def get_supported_openai_params(
        self, model: str
    ) -> list[  # mutable-ok: BaseAudioTranscriptionConfig contract returns a list
        OpenAIAudioTranscriptionOptionalParams
    ]:
        return [
            "language",
            "languages",
            "prompt",
            "keywords",
            "response_format",
            "temperature",
            "timestamp_granularities",
            "include",
        ]

    def validate_environment(
        self,
        headers: Mapping[str, object],
        model: str,
        messages: Sequence[object],
        optional_params: Mapping[str, object],
        litellm_params: Mapping[str, object],
        api_key: str | None = None,
        api_base: str | None = None,
    ) -> dict[str, object]:  # mutable-ok: BaseAudioTranscriptionConfig contract returns a plain dict
        import litellm

        resolved_key: Final = opencode_api_key(api_key, self.llm_provider)
        if not resolved_key:
            raise litellm.AuthenticationError(
                message="Set OPENCODE_API_KEY or pass api_key for OpenCode audio transcription.",
                llm_provider=self.llm_provider,
                model=model,
            )
        return add_provider_affinity_header(
            {**_explicit_headers(optional_params), **headers, "Authorization": f"Bearer {resolved_key}"},
            litellm_params,
            "x-opencode-session",
        )

    def transform_audio_transcription_request(
        self,
        model: str,
        audio_file: FileTypes,
        optional_params: Mapping[str, object],
        litellm_params: Mapping[str, object],
    ) -> AudioTranscriptionRequestData:
        import litellm

        extra_body: Final = as_str_mapping(optional_params.get("extra_body")) or {}
        if any(transcription_stream_requested(source.get("stream")) for source in (extra_body, optional_params)):
            raise litellm.BadRequestError(
                message="OpenCode audio transcription through LiteLLM does not support stream.",
                model=model,
                llm_provider=self.llm_provider,
            )
        processed_audio: Final = process_audio_file(audio_file)
        options: Final = {
            **{
                key: value
                for key, value in extra_body.items()
                if value is not None and key not in ("extra_headers", "stream")
            },
            **{
                key: value
                for key, value in optional_params.items()
                if value is not None and key not in ("extra_headers", "extra_body", "stream")
            },
        }
        fields: Final[dict[str, object]] = {  # mutable-ok: httpx form data contract takes a dict
            "model": model,
            **{
                (f"{key}[]" if isinstance(value, (list, tuple)) and not key.endswith("[]") else key): value
                for key, value in options.items()
            },
        }
        files: Final = {"file": (processed_audio.filename, processed_audio.file_content, processed_audio.content_type)}
        return AudioTranscriptionRequestData(data=fields, files=files)

    def transform_audio_transcription_response(self, raw_response: httpx.Response) -> TranscriptionResponse:
        response: Final = super().transform_audio_transcription_response(raw_response)
        if "application/json" not in raw_response.headers.get("content-type", "").lower():  # pyright: ignore[reportAny]  # httpx Headers.get is untyped
            return response
        payload: Final = _JSON_OBJECT.validate_json(raw_response.content)
        reported_cost: Final = opencode_reported_cost(payload.get("usage"), self.llm_provider)
        if reported_cost is not None:
            set_response_cost_in_hidden_params(response, reported_cost)
        return response

    def get_error_class(
        self, error_message: str, status_code: int, headers: Mapping[str, object] | httpx.Headers
    ) -> BaseLLMException:
        return super().get_error_class(error_message, status_code, dict(headers))
