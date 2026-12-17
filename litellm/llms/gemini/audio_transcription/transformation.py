import base64
from collections.abc import Mapping, Sequence
from typing import Final

from httpx import Headers, Response
from pydantic import TypeAdapter

from litellm.litellm_core_utils.audio_utils.subtitle_utils import SUBTITLE_RESPONSE_FORMATS
from litellm.litellm_core_utils.audio_utils.utils import (
    normalize_transcription_language_to_bcp47,
    parse_google_duration_seconds,
    process_audio_file,
)
from litellm.litellm_core_utils.url_utils import join_api_base
from litellm.llms.base_llm.audio_transcription.transformation import (
    AudioTranscriptionRequestData,
    BaseAudioTranscriptionConfig,
)
from litellm.llms.base_llm.chat.transformation import BaseLLMException
from litellm.llms.gemini.common_utils import GeminiError, GeminiModelInfo
from litellm.types.llms.gemini_audio_transcription import (
    GeminiTranscriptionAudioInput,
    GeminiTranscriptionConfig,
    GeminiTranscriptionContent,
    GeminiTranscriptionInteractionRequest,
    GeminiTranscriptionInteractionResponse,
    GeminiTranscriptionWordAnnotation,
)
from litellm.types.llms.openai import (
    AllMessageValues,
    OpenAIAudioTranscriptionOptionalParams,
)
from litellm.types.utils import (
    FileTypes,
    TranscriptionResponse,
    TranscriptionUsageInputTokenDetailsObject,
    TranscriptionUsageTokensObject,
)

INTERACTIONS_API_REVISION: Final = "2026-05-20"
WORD_INFO_ANNOTATION_TYPE: Final = "word_info"
_DECODED_JSON: Final = TypeAdapter(object)


class GeminiAudioTranscriptionConfig(BaseAudioTranscriptionConfig):
    """
    Maps OpenAI /v1/audio/transcriptions onto the Gemini Interactions API
    (POST /v1beta/interactions) for transcription models like
    gemini-3.5-transcribe. https://ai.google.dev/gemini-api/docs/transcribe
    """

    def get_supported_openai_params(
        self, model: str
    ) -> list[OpenAIAudioTranscriptionOptionalParams]:  # mutable-ok: BaseAudioTranscriptionConfig signature
        return ["language", "response_format", "timestamp_granularities"]

    @property
    def supports_subtitle_synthesis(self) -> bool:
        return True

    def map_openai_params(
        self,
        non_default_params: Mapping[str, object],
        optional_params: Mapping[str, object],
        model: str,
        drop_params: bool,
    ) -> dict[str, object]:  # mutable-ok: BaseAudioTranscriptionConfig signature
        supported_params: Final = frozenset(self.get_supported_openai_params(model))
        accepted: Final = tuple((k, v) for k, v in non_default_params.items() if k in supported_params)
        return dict((*optional_params.items(), *accepted))

    def get_error_class(
        self,
        error_message: str,
        status_code: int,
        headers: dict[str, object] | Headers,  # mutable-ok: base signature and BaseLLMException take dict | Headers
    ) -> BaseLLMException:
        return GeminiError(status_code=status_code, message=error_message, headers=headers)

    def validate_environment(
        self,
        headers: Mapping[str, str],
        model: str,
        messages: Sequence[AllMessageValues],
        optional_params: Mapping[str, object],
        litellm_params: Mapping[str, object],
        api_key: str | None = None,
        api_base: str | None = None,
    ) -> dict[str, str]:  # mutable-ok: BaseAudioTranscriptionConfig signature
        resolved_api_key: Final = GeminiModelInfo.get_api_key(api_key)
        if not resolved_api_key:
            raise GeminiError(
                status_code=401,
                message="Google API key is required. Set GOOGLE_API_KEY or GEMINI_API_KEY environment variable.",
            )
        return {
            **headers,
            "Content-Type": "application/json",
            "x-goog-api-key": resolved_api_key,
            "Api-Revision": INTERACTIONS_API_REVISION,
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
        return join_api_base(GeminiModelInfo.get_api_base(api_base), "v1beta/interactions")

    def transform_audio_transcription_request(
        self,
        model: str,
        audio_file: FileTypes,
        optional_params: Mapping[str, object],
        litellm_params: Mapping[str, object],
    ) -> AudioTranscriptionRequestData:
        processed_audio: Final = process_audio_file(audio_file)
        audio_input: Final = GeminiTranscriptionAudioInput(
            type="audio",
            data=base64.b64encode(processed_audio.file_content).decode("utf-8"),
            mime_type=processed_audio.content_type,
        )
        request: Final = _build_interaction_request(
            model=model,
            audio_input=audio_input,
            transcription_config=_build_transcription_config(optional_params),
        )
        return AudioTranscriptionRequestData(data=dict(request))

    def transform_audio_transcription_response(
        self,
        raw_response: Response,
    ) -> TranscriptionResponse:
        try:
            response_json: Final = _DECODED_JSON.validate_python(raw_response.json())
        except ValueError:
            raise GeminiError(
                status_code=raw_response.status_code,
                message="Received non-JSON response from Gemini Interactions API",
            )
        parsed: Final[GeminiTranscriptionInteractionResponse] = GeminiTranscriptionInteractionResponse.model_validate(
            response_json
        )
        if parsed.status != "completed":
            raise GeminiError(
                status_code=raw_response.status_code,
                message=f"Gemini transcription interaction did not complete (status={parsed.status})",
            )
        text_contents: Final[tuple[GeminiTranscriptionContent, ...]] = tuple(
            content
            for step in parsed.steps
            for content in step.content
            if content.type == "text" and content.text is not None
        )
        response: Final = TranscriptionResponse(text=" ".join(content.text or "" for content in text_contents))
        response["task"] = "transcribe"
        words: Final = tuple(
            word
            for content in text_contents
            for annotation in content.annotations
            if (word := _annotation_to_word(annotation)) is not None
        )
        if words:
            response["words"] = list(words)
            segments: Final = tuple(_content_segment(content) for content in text_contents)
            response["segments"] = list(segments)
            last_word_end: Final = words[-1].get("end")
            if last_word_end is not None:
                response["duration"] = last_word_end
        if parsed.usage is not None:
            audio_tokens: Final = sum(
                by_modality.tokens
                for by_modality in parsed.usage.input_tokens_by_modality
                if by_modality.modality == "audio"
            )
            response.usage = TranscriptionUsageTokensObject(
                type="tokens",
                input_tokens=parsed.usage.total_input_tokens,
                output_tokens=parsed.usage.total_output_tokens,
                total_tokens=parsed.usage.total_tokens,
                input_token_details=TranscriptionUsageInputTokenDetailsObject(
                    audio_tokens=audio_tokens,
                    text_tokens=parsed.usage.total_input_tokens - audio_tokens,
                ),
            )
        return response


_EMPTY_TRANSCRIPTION_CONFIG: Final[GeminiTranscriptionConfig] = {}
_WORD_TIMESTAMP_CONFIG: Final[GeminiTranscriptionConfig] = {
    "mode": {
        "type": "verbatim",
        "timestamp_granularities": ("word",),
        "diarization_mode": "speaker",
    },
}


def _build_interaction_request(
    model: str,
    audio_input: GeminiTranscriptionAudioInput,
    transcription_config: GeminiTranscriptionConfig,
) -> GeminiTranscriptionInteractionRequest:
    if not transcription_config:
        bare_request: Final[GeminiTranscriptionInteractionRequest] = {
            "model": model.removeprefix("gemini/"),
            "input": (audio_input,),
        }
        return bare_request
    configured_request: Final[GeminiTranscriptionInteractionRequest] = {
        "model": model.removeprefix("gemini/"),
        "input": (audio_input,),
        "generation_config": {"transcription_config": transcription_config},
    }
    return configured_request


def _language_config(language: object) -> GeminiTranscriptionConfig:
    if not isinstance(language, str) or not language:
        return _EMPTY_TRANSCRIPTION_CONFIG
    language_config: Final[GeminiTranscriptionConfig] = {
        "language_codes": (normalize_transcription_language_to_bcp47(language),),
    }
    return language_config


def _wants_word_granularity(timestamp_granularities: object) -> bool:
    if not isinstance(timestamp_granularities, list):
        return False
    for granularity in timestamp_granularities:  # pyright: ignore[reportUnknownVariableType]  # runtime list check
        if isinstance(granularity, str) and granularity in ("word", "segment"):
            return True
    return False


def _timestamp_config(timestamp_granularities: object, response_format: object) -> GeminiTranscriptionConfig:
    wants_word_timestamps: Final = _wants_word_granularity(timestamp_granularities) or (
        isinstance(response_format, str)
        and (response_format in SUBTITLE_RESPONSE_FORMATS or response_format == "verbose_json")
    )
    return _WORD_TIMESTAMP_CONFIG if wants_word_timestamps else _EMPTY_TRANSCRIPTION_CONFIG


def _build_transcription_config(optional_params: Mapping[str, object]) -> GeminiTranscriptionConfig:
    transcription_config: Final[GeminiTranscriptionConfig] = {
        **_language_config(optional_params.get("language")),
        **_timestamp_config(optional_params.get("timestamp_granularities"), optional_params.get("response_format")),
    }
    return transcription_config


def _annotation_to_word(annotation: GeminiTranscriptionWordAnnotation) -> Mapping[str, str | float] | None:
    if annotation.type != WORD_INFO_ANNOTATION_TYPE or annotation.text is None:
        return None
    entries: Final = (
        ("word", annotation.text),
        ("start", parse_google_duration_seconds(annotation.start_offset)),
        ("end", parse_google_duration_seconds(annotation.end_offset)),
        ("speaker", annotation.speaker),
    )
    return {key: value for key, value in entries if value is not None}


def _content_words(content: GeminiTranscriptionContent) -> tuple[Mapping[str, str | float], ...]:
    return tuple(word for annotation in content.annotations if (word := _annotation_to_word(annotation)) is not None)


def _word_times(words: tuple[Mapping[str, str | float], ...], key: str) -> tuple[float, ...]:
    values: Final = tuple(word.get(key) for word in words)
    return tuple(value for value in values if isinstance(value, float))


def _timed_fields(starts: tuple[float, ...], ends: tuple[float, ...]) -> Mapping[str, object]:
    if starts and ends:
        return {"start": min(starts), "end": max(ends)}
    if starts:
        return {"start": min(starts)}
    if ends:
        return {"end": max(ends)}
    return {}


def _words_field(words: tuple[Mapping[str, str | float], ...]) -> Mapping[str, object]:
    if not words:
        return {}
    return {"words": list(words)}


def _content_segment(content: GeminiTranscriptionContent) -> Mapping[str, object]:
    content_words: Final = _content_words(content)
    timings: Final[Mapping[str, object]] = _timed_fields(
        _word_times(content_words, "start"),
        _word_times(content_words, "end"),
    )
    word_fields: Final[Mapping[str, object]] = _words_field(content_words)
    segment: Final[Mapping[str, object]] = {"text": content.text or "", **timings, **word_fields}
    return segment
