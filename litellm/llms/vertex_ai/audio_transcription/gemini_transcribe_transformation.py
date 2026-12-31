import base64
import itertools
from collections.abc import Mapping, Sequence
from typing import Final

from httpx import Headers, Response
from pydantic import TypeAdapter

import litellm
from litellm.exceptions import UnsupportedParamsError
from litellm.litellm_core_utils.audio_utils.utils import (
    audio_bytes_duration_seconds,
    normalize_transcription_language_to_bcp47,
    parse_google_duration_seconds,
    process_audio_file,
    requested_transcription_diarization,
    requests_word_timestamps,
)
from litellm.litellm_core_utils.url_utils import join_api_base
from litellm.llms.base_llm.audio_transcription.transformation import (
    AudioTranscriptionRequestData,
    BaseAudioTranscriptionConfig,
)
from litellm.llms.base_llm.chat.transformation import BaseLLMException
from litellm.llms.vertex_ai.audio_transcription.transformation import (
    validate_vertex_transcription_location,
    validate_vertex_transcription_project_id,
)
from litellm.llms.vertex_ai.common_utils import (
    VertexAIError,
    get_vertex_base_url,
    pop_vertex_request_labels,
    vertex_ai_keeps_speaker_labels_with_custom_vocabulary,
)
from litellm.llms.vertex_ai.request_labels import vertex_request_label_fields, without_caller_labels_header
from litellm.llms.vertex_ai.vertex_llm_base import VertexBase
from litellm.types.llms.openai import (
    AllMessageValues,
    OpenAIAudioTranscriptionOptionalParams,
)
from litellm.types.llms.vertex_ai_gemini_transcription import (
    VertexGeminiTranscriptionAudioConfig,
    VertexGeminiTranscriptionContent,
    VertexGeminiTranscriptionGenerationConfig,
    VertexGeminiTranscriptionInlineData,
    VertexGeminiTranscriptionPart,
    VertexGeminiTranscriptionRequest,
    VertexGeminiTranscriptionResponse,
    VertexGeminiTranscriptionResponsePart,
)
from litellm.types.utils import (
    FileTypes,
    TranscriptionResponse,
    TranscriptionUsageInputTokenDetailsObject,
    TranscriptionUsageTokensObject,
)

DEFAULT_GEMINI_TRANSCRIBE_LOCATION: Final = "global"
AUDIO_MODALITY: Final = "AUDIO"
VIDEO_MIME_PREFIX: Final = "video/"
SUPPORTED_RESPONSE_FORMATS: Final = ("json", "text", "verbose_json")
_DECODED_JSON: Final = TypeAdapter(object)
_KEYWORD_ENTRIES: Final = TypeAdapter(tuple[object, ...])
# Vertex answers 400 to a customVocabulary of more than this many entries.
_VERTEX_MAX_CUSTOM_VOCABULARY_TERMS: Final = 1000
# The vocabulary counts toward the model's input token limit, which the audio shares.
_MAX_CUSTOM_VOCABULARY_CHARACTERS: Final = 10_000
# Past this length Vertex drops passages from the transcript, or repeats itself until it runs out
# of output, more often once customVocabulary is set, and its reply does not say so.
_MAX_CUSTOM_VOCABULARY_AUDIO_SECONDS: Final = 30 * 60
# An encoder pads a recording cut at the limit by a few frames, so an MP3 of it measures slightly over.
_ENCODER_PADDING_SECONDS: Final = 1


class VertexGeminiAudioTranscriptionConfig(BaseAudioTranscriptionConfig, VertexBase):
    def __init__(self) -> None:
        BaseAudioTranscriptionConfig.__init__(self)
        VertexBase.__init__(self)

    def get_supported_openai_params(
        self, model: str
    ) -> list[OpenAIAudioTranscriptionOptionalParams]:  # mutable-ok: BaseAudioTranscriptionConfig signature
        return ["language", "keywords", "response_format", "timestamp_granularities"]

    def map_openai_params(
        self,
        non_default_params: Mapping[str, object],
        optional_params: Mapping[str, object],
        model: str,
        drop_params: bool,
    ) -> dict[str, object]:  # mutable-ok: BaseAudioTranscriptionConfig signature
        supported_params: Final = frozenset(self.get_supported_openai_params(model))
        mapped: Final = {
            **optional_params,
            **{k: v for k, v in non_default_params.items() if k in supported_params},
        }
        response_format: Final = mapped.get("response_format")
        if response_format is None or response_format in SUPPORTED_RESPONSE_FORMATS:
            return mapped
        if drop_params or litellm.drop_params:
            return {k: v for k, v in mapped.items() if k != "response_format"}
        raise UnsupportedParamsError(
            status_code=400,
            message=(
                f"Vertex AI Gemini transcription does not support response_format={response_format!r}. "
                f"Supported values: {', '.join(SUPPORTED_RESPONSE_FORMATS)}. "
                "To drop unsupported openai params from the call, set `litellm.drop_params = True`"
            ),
        )

    def get_error_class(
        self,
        error_message: str,
        status_code: int,
        headers: dict | Headers,  # mutable-ok: base signature and VertexAIError take dict | Headers
    ) -> BaseLLMException:
        return VertexAIError(status_code=status_code, message=error_message, headers=headers)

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
        vertex_params: Final = dict(litellm_params)
        access_token, project_id = self._ensure_access_token(
            credentials=self.safe_get_vertex_ai_credentials(vertex_params),
            project_id=self.safe_get_vertex_ai_project(vertex_params),
            custom_llm_provider="vertex_ai",
        )
        return {
            **without_caller_labels_header(headers),
            "Authorization": f"Bearer {access_token}",
            "x-goog-user-project": project_id,
            "Content-Type": "application/json",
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
        vertex_params: Final = dict(litellm_params)
        location: Final = validate_vertex_transcription_location(
            self.safe_get_vertex_ai_location(vertex_params), default_location=DEFAULT_GEMINI_TRANSCRIBE_LOCATION
        )
        project_id: Final = validate_vertex_transcription_project_id(
            self.safe_get_vertex_ai_project(vertex_params) or self._resolve_project_id_from_credentials(vertex_params)
        )
        base_url: Final = api_base or get_vertex_base_url(location)
        bare_model: Final = model.removeprefix("vertex_ai/")
        model_path: Final = f"projects/{project_id}/locations/{location}/publishers/google/models/{bare_model}"
        return join_api_base(base_url, f"v1/{model_path}:generateContent")

    def _resolve_project_id_from_credentials(self, litellm_params: Mapping[str, object]) -> str:
        vertex_params: Final = dict(litellm_params)
        _, project_id = self._ensure_access_token(
            credentials=self.safe_get_vertex_ai_credentials(vertex_params),
            project_id=None,
            custom_llm_provider="vertex_ai",
        )
        return project_id

    def transform_audio_transcription_request(
        self,
        model: str,
        audio_file: FileTypes,
        optional_params: Mapping[str, object],
        litellm_params: Mapping[str, object],
    ) -> AudioTranscriptionRequestData:
        processed_audio: Final = process_audio_file(audio_file)
        word_timestamps: Final = requests_word_timestamps(optional_params.get("timestamp_granularities"))
        request_body: Final = VertexGeminiTranscriptionRequest(
            contents=(
                VertexGeminiTranscriptionContent(
                    role="user",
                    parts=(
                        VertexGeminiTranscriptionPart(
                            inlineData=VertexGeminiTranscriptionInlineData(
                                mimeType=_audio_mime_type(processed_audio.content_type),
                                data=base64.b64encode(processed_audio.file_content).decode("utf-8"),
                            )
                        ),
                    ),
                ),
            ),
            generationConfig=VertexGeminiTranscriptionGenerationConfig(
                audioTranscriptionConfig=_audio_transcription_config(
                    model,
                    optional_params.get("language"),
                    _keywords_for_audio(optional_params.get("keywords"), processed_audio.file_content),
                    word_timestamps=word_timestamps,
                    diarize=requested_transcription_diarization(
                        optional_params, litellm_params, llm_provider="vertex_ai", word_timestamps=word_timestamps
                    ),
                )
            ),
        )
        labels: Final = pop_vertex_request_labels(None, dict(litellm_params)) if vertex_request_label_fields() else None
        return AudioTranscriptionRequestData(data={**request_body, "labels": labels} if labels else dict(request_body))

    def transform_audio_transcription_response(
        self,
        raw_response: Response,
    ) -> TranscriptionResponse:
        try:
            response_json: Final = _DECODED_JSON.validate_python(raw_response.json())
        except ValueError:
            raise VertexAIError(
                status_code=raw_response.status_code,
                message="Received non-JSON response from Vertex AI Gemini transcription",
            )
        parsed: Final = VertexGeminiTranscriptionResponse.model_validate(response_json)
        parts: Final = tuple(
            itertools.chain.from_iterable(
                candidate.content.parts for candidate in parsed.candidates if candidate.content is not None
            )
        )
        texts: Final = tuple(part.text for part in parts if part.text)
        response: Final = TranscriptionResponse(text=" ".join(texts))
        response["task"] = "transcribe"
        words: Final = tuple(itertools.chain.from_iterable(_part_words(part) for part in parts))
        if words:
            response["words"] = list(words)
            last_word_end: Final = words[-1].get("end")
            if last_word_end is not None:
                response["duration"] = last_word_end
        usage: Final = parsed.usageMetadata
        if usage is not None:
            audio_tokens: Final = sum(
                detail.tokenCount for detail in usage.promptTokensDetails if detail.modality == AUDIO_MODALITY
            )
            response.usage = TranscriptionUsageTokensObject(
                type="tokens",
                input_tokens=usage.promptTokenCount,
                output_tokens=usage.candidatesTokenCount,
                total_tokens=usage.totalTokenCount,
                input_token_details=TranscriptionUsageInputTokenDetailsObject(
                    audio_tokens=audio_tokens,
                    text_tokens=usage.promptTokenCount - audio_tokens,
                ),
            )
        return response


def _audio_mime_type(content_type: str) -> str:
    return (
        f"audio/{content_type.removeprefix(VIDEO_MIME_PREFIX)}"
        if content_type.startswith(VIDEO_MIME_PREFIX)
        else content_type
    )


def _custom_vocabulary(keywords: object) -> tuple[str, ...]:
    """The caller's keywords as Vertex takes them.

    Before keywords were sent, any value here returned a transcript, so nothing in it fails the
    call now: entries that are not text are left out, and so is every term past Vertex's limit
    or past the size the vocabulary is held to.
    """
    entries: Final = (
        (keywords,)
        if isinstance(keywords, str)
        else _KEYWORD_ENTRIES.validate_python(keywords)
        if isinstance(keywords, (list, tuple))
        else ()
    )
    terms: Final = tuple(
        itertools.islice(
            (entry for entry in entries if isinstance(entry, str) and entry.strip()),
            _VERTEX_MAX_CUSTOM_VOCABULARY_TERMS,
        )
    )
    sizes: Final = itertools.accumulate(len(term) for term in terms)
    return tuple(term for term, size in zip(terms, sizes) if size <= _MAX_CUSTOM_VOCABULARY_CHARACTERS)


def _keywords_for_audio(keywords: object, audio: bytes) -> object:
    """The caller's keywords, or None for audio measured as longer than Vertex transcribes in full with them.

    Audio whose length cannot be read keeps its keywords, and audio sent without any is not measured.
    """
    if not _custom_vocabulary(keywords):
        return None
    duration: Final = audio_bytes_duration_seconds(audio)
    longest_with_keywords: Final = _MAX_CUSTOM_VOCABULARY_AUDIO_SECONDS + _ENCODER_PADDING_SECONDS
    return None if duration is not None and duration > longest_with_keywords else keywords


def _audio_transcription_config(
    model: str, language: object, keywords: object, word_timestamps: bool, diarize: bool
) -> VertexGeminiTranscriptionAudioConfig:
    custom_vocabulary: Final = _custom_vocabulary(keywords)
    language_config: Final = (
        VertexGeminiTranscriptionAudioConfig(languageCodes=(normalize_transcription_language_to_bcp47(language),))
        if isinstance(language, str) and language
        else VertexGeminiTranscriptionAudioConfig()
    )
    vocabulary_config: Final[VertexGeminiTranscriptionAudioConfig] = (
        {**language_config, "customVocabulary": custom_vocabulary} if custom_vocabulary else language_config
    )
    if not word_timestamps:
        return vocabulary_config
    if diarize:
        diarized_config: Final[VertexGeminiTranscriptionAudioConfig] = {
            # Vertex returns no speaker labels from some models once customVocabulary is set, so the
            # vocabulary goes out with diarization only where both come back.
            **(vocabulary_config if vertex_ai_keeps_speaker_labels_with_custom_vocabulary(model) else language_config),
            "wordTimestamp": True,
            "diarization": True,
        }
        return diarized_config
    word_timestamp_config: Final[VertexGeminiTranscriptionAudioConfig] = {**vocabulary_config, "wordTimestamp": True}
    return word_timestamp_config


def _part_words(part: VertexGeminiTranscriptionResponsePart) -> tuple[Mapping[str, str | float], ...]:
    transcription: Final = part.audioTranscription
    if transcription is None:
        return ()
    return tuple(
        {
            key: value
            for key, value in (
                ("word", word.word),
                ("start", parse_google_duration_seconds(word.startOffset)),
                ("end", parse_google_duration_seconds(word.endOffset)),
                ("speaker", transcription.speakerLabel),
            )
            if value is not None
        }
        for word in transcription.words
        if word.word is not None
    )
