import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Final

import httpx
from pydantic import BaseModel, ConfigDict, TypeAdapter, ValidationError

from litellm.exceptions import AuthenticationError, BadRequestError, UnsupportedParamsError
from litellm.litellm_core_utils.audio_utils.utils import process_audio_file
from litellm.litellm_core_utils.core_helpers import as_str_mapping
from litellm.litellm_core_utils.url_utils import ensure_api_route
from litellm.llms.base_llm.audio_transcription.transformation import (
    AudioTranscriptionRequestData,
    BaseAudioTranscriptionConfig,
)
from litellm.llms.base_llm.chat.transformation import BaseLLMException
from litellm.secret_managers.main import get_secret_str
from litellm.types.llms.openai import AllMessageValues, OpenAIAudioTranscriptionOptionalParams
from litellm.types.utils import FileTypes, TranscriptionResponse

_TERMS: Final = TypeAdapter(tuple[str, ...])
_NATIVE_FIELDS: Final = ("mode", "input_audio_codec", "with_timestamps")
_AUTH: Final = "api-subscription-key"
_RAW_PCM: Final = ("pcm_s16le", "pcm_l16", "pcm_raw")


class _Timing(BaseModel):
    model_config = ConfigDict(frozen=True, strict=True, hide_input_in_errors=True)
    text: str
    start: float | None
    end: float | None


class _Transcript(BaseModel):
    model_config = ConfigDict(frozen=True, hide_input_in_errors=True)
    transcript: str
    language_code: str | None = None
    language_probability: float | None = None
    request_id: str | None = None
    words: tuple[_Timing, ...] | None = None
    segments: tuple[_Timing, ...] | None = None
    timestamps: Mapping[str, Sequence[str | float]] | None = None


def _capability(model: str, field: str) -> bool:
    from litellm.utils import catalog_with_runtime_registrations

    row: Final = catalog_with_runtime_registrations().get(f"sarvam/{model.removeprefix('sarvam/')}")
    flags: Final = as_str_mapping(row.get("provider_specific_entry")) if row else None
    return (flags or {}).get(field, 1) == 1


def _terms(value: object, model: str) -> tuple[str, ...]:
    try:
        return _TERMS.validate_json(value) if isinstance(value, str) else _TERMS.validate_python(value)
    except ValidationError:
        raise BadRequestError(message="Expected a list of strings", model=model, llm_provider="sarvam") from None


def raw_pcm_duration(file: FileTypes, params: Mapping[str, object]) -> float | None:
    extra: Final = as_str_mapping(params.get("extra_body")) or {}
    if extra.get("input_audio_codec", params.get("input_audio_codec")) not in _RAW_PCM:
        return None
    return len(process_audio_file(file).file_content) / (16000 * 2)


def _language(value: object) -> object:
    if isinstance(value, str) and value.isalpha() and len(value) in (2, 3):
        return f"{'od' if value.lower() == 'or' else value.lower()}-IN"
    return value


def _unsupported(model: str, param: str) -> UnsupportedParamsError:
    return UnsupportedParamsError(message=f"{model} does not support {param}", model=model, llm_provider="sarvam")


class SarvamAudioTranscriptionConfig(BaseAudioTranscriptionConfig):
    def get_supported_openai_params(
        self, model: str
    ) -> list[OpenAIAudioTranscriptionOptionalParams]:  # mutable-ok: public capability API returns a list
        return [
            "language",
            "response_format",
            "timestamp_granularities",
            *(["keywords"] if _capability(model, "sarvam_keyterms") else []),
        ]

    def map_openai_params(
        self,
        non_default_params: Mapping[str, object],
        optional_params: Mapping[str, object],
        model: str,
        drop_params: bool,
    ) -> dict[str, object]:  # mutable-ok: callers add provider-specific parameters
        fmt: Final = non_default_params.get("response_format")
        if fmt not in (None, "text", "json", "verbose_json") and not drop_params:
            raise _unsupported(model, f"response_format={fmt}")
        granularities: Final = non_default_params.get("timestamp_granularities")
        selected: Final = _terms(granularities, model) if granularities is not None else ()
        if len(selected) > 1 and not drop_params:
            raise _unsupported(model, "multiple timestamp granularities in one request")
        return {
            **optional_params,
            **({"language_code": _language(language)} if (language := non_default_params.get("language")) else {}),
            **({"keyterms": terms} if (terms := non_default_params.get("keywords")) is not None else {}),
            **({"timestamp_granularity": selected[0]} if len(selected) == 1 else {}),
        }

    def validate_environment(
        self,
        headers: Mapping[str, object],
        model: str,
        messages: Sequence[AllMessageValues],
        optional_params: Mapping[str, object],
        litellm_params: Mapping[str, object],
        api_key: str | None = None,
        api_base: str | None = None,
    ) -> dict[str, object]:  # mutable-ok: shared HTTP handler accepts mutable headers
        key: Final = api_key or get_secret_str("SARVAM_API_KEY")
        if not key:
            raise AuthenticationError(message="Set SARVAM_API_KEY or pass api_key", llm_provider="sarvam", model=model)
        return {
            **{k: v for k, v in headers.items() if k.lower() not in (_AUTH, "authorization", "content-type")},
            _AUTH: key,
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
        return ensure_api_route(api_base or "https://api.sarvam.ai", "speech-to-text")

    def transform_audio_transcription_request(
        self,
        model: str,
        audio_file: FileTypes,
        optional_params: Mapping[str, object],
        litellm_params: Mapping[str, object],
    ) -> AudioTranscriptionRequestData:
        import litellm

        fields: Final = {**optional_params, **(as_str_mapping(optional_params.get("extra_body")) or {})}
        drop: Final = litellm_params.get("drop_params") is True or litellm.drop_params is True
        terms: Final = fields.get("keyterms")
        accepts_terms: Final = _capability(model, "sarvam_keyterms")
        if terms is not None and not accepts_terms and not drop:
            raise _unsupported(model, "keyterms")
        timing: Final = fields.get("timestamp_granularity")
        accepts_timing: Final = timing != "word" or (
            fields.get("mode") != "translate" and _capability(model, "sarvam_word_timestamps")
        )
        if not accepts_timing and not drop:
            raise _unsupported(model, "word timestamps for this mode")
        audio: Final = process_audio_file(audio_file)
        if not audio.file_content:
            raise BadRequestError(message="Provide a non-empty audio file", model=model, llm_provider="sarvam")
        content_type: Final = (
            "application/octet-stream" if fields.get("input_audio_codec") in _RAW_PCM else audio.content_type
        )
        return AudioTranscriptionRequestData(
            data={
                "model": model,
                **{key: fields[key] for key in _NATIVE_FIELDS if fields.get(key) is not None},
                **({"language_code": fields["language_code"]} if fields.get("language_code") is not None else {}),
                **({"timestamp_granularity": timing} if timing is not None and accepts_timing else {}),
                **(
                    {"keyterms": json.dumps(_terms(terms, model), ensure_ascii=False)}
                    if terms is not None and accepts_terms
                    else {}
                ),
            },
            files={"file": (Path(audio.filename).name, audio.file_content, content_type)},
        )

    def transform_audio_transcription_response(self, raw_response: httpx.Response) -> TranscriptionResponse:
        try:
            result: Final = _Transcript.model_validate_json(raw_response.content)
        except ValidationError:
            raise BaseLLMException(502, "Invalid Sarvam transcription response", headers=raw_response.headers) from None
        return TranscriptionResponse.model_validate(
            {
                "text": result.transcript,
                **({"language": result.language_code} if result.language_code is not None else {}),
                **result.model_dump(
                    include={"language_probability", "request_id", "timestamps", "segments"}, exclude_none=True
                ),
                **(
                    {"words": [{"word": word.text, "start": word.start, "end": word.end} for word in result.words]}
                    if result.words is not None
                    else {}
                ),
            }
        )

    def get_error_class(
        self, error_message: str, status_code: int, headers: Mapping[str, object] | httpx.Headers
    ) -> BaseLLMException:
        return BaseLLMException(status_code, error_message, headers=dict(headers))
