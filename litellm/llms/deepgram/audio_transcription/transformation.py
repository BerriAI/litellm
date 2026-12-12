"""
Translates from OpenAI's `/v1/audio/transcriptions` to Deepgram's `/v1/listen`
"""

from collections.abc import Iterable, Mapping, Sequence
from typing import Final, Protocol, cast
from urllib.parse import parse_qs, urlencode, urlsplit

from httpx import Headers, Response
from pydantic import ConfigDict, InstanceOf, TypeAdapter
from typing_extensions import NotRequired, ReadOnly, TypedDict

from litellm.litellm_core_utils.audio_utils.utils import process_audio_file
from litellm.litellm_core_utils.url_utils import join_api_base
from litellm.llms.base_llm.chat.transformation import BaseLLMException
from litellm.secret_managers.main import get_secret_str
from litellm.types.llms.openai import (
    AllMessageValues,
    OpenAIAudioTranscriptionOptionalParams,
)
from litellm.types.utils import FileTypes, TranscriptionResponse

from ...base_llm.audio_transcription.transformation import (
    AudioTranscriptionRequestData,
    BaseAudioTranscriptionConfig,
)
from ..common_utils import DeepgramException

_JSON_OBJECT: Final = TypeAdapter(Mapping[str, object], config=ConfigDict(hide_input_in_errors=True))
_JSON_OBJECTS: Final = TypeAdapter(Iterable[Mapping[str, object]], config=ConfigDict(hide_input_in_errors=True))
_RESPONSE_BODY: Final = TypeAdapter(InstanceOf[dict[str, object]], config=ConfigDict(hide_input_in_errors=True))
_WORD_LIST: Final = TypeAdapter(InstanceOf[list[object]], config=ConfigDict(hide_input_in_errors=True))


class _JsonResponse(Protocol):
    def json(self) -> object: ...


def _json_body(response: _JsonResponse) -> object:
    return response.json()


class _DeepgramAlternative(TypedDict):
    transcript: ReadOnly[str]
    words: ReadOnly[Sequence[Mapping[str, object]]]
    paragraphs: ReadOnly[NotRequired[Mapping[str, str]]]


class _DeepgramChannel(TypedDict):
    alternatives: ReadOnly[Sequence[_DeepgramAlternative]]


class _DeepgramResponse(TypedDict):
    results: ReadOnly[Mapping[str, Sequence[_DeepgramChannel]]]
    metadata: ReadOnly[Mapping[str, float]]


class DeepgramAudioTranscriptionConfig(BaseAudioTranscriptionConfig):
    def get_supported_openai_params(self, model: str) -> list[OpenAIAudioTranscriptionOptionalParams]:
        return ["language"]

    def map_openai_params(
        self,
        non_default_params: Mapping[str, object],
        optional_params: dict[str, object],
        model: str,
        drop_params: bool,
    ) -> dict[str, object]:
        supported_params: Final = self.get_supported_openai_params(model)
        for k, v in non_default_params.items():
            if k in supported_params:
                optional_params[k] = v
        return optional_params

    def get_error_class(
        self, error_message: str, status_code: int, headers: dict[str, object] | Headers
    ) -> BaseLLMException:
        return DeepgramException(message=error_message, status_code=status_code, headers=headers)

    def transform_audio_transcription_request(
        self,
        model: str,
        audio_file: FileTypes,
        optional_params: Mapping[str, object],
        litellm_params: Mapping[str, object],
    ) -> AudioTranscriptionRequestData:
        """
        Processes the audio file input based on its type and returns AudioTranscriptionRequestData.

        For Deepgram, the binary audio data is sent directly as the request body.

        Args:
            audio_file: Can be a file path (str), a tuple (filename, file_content), or binary data (bytes).

        Returns:
            AudioTranscriptionRequestData with binary data and no files.
        """
        # Use common utility to process the audio file
        processed_audio: Final = process_audio_file(audio_file)

        # Return structured data with binary content and no files
        # For Deepgram, we send binary data directly as request body
        return AudioTranscriptionRequestData(data=processed_audio.file_content, files=None)

    def transform_audio_transcription_response(
        self,
        raw_response: Response,
    ) -> TranscriptionResponse:
        """
        Transforms the raw response from Deepgram to the TranscriptionResponse format
        """
        try:
            body: Final = _json_body(raw_response)
            response_json: Final = cast(  # cast-ok: the body passes through unvalidated, as before it was typed
                _DeepgramResponse, body
            )

            # Get the first alternative from the first channel
            first_channel: Final = response_json["results"]["channels"][0]
            first_alternative: Final = first_channel["alternatives"][0]

            # Detect if diarization is active by checking if words have 'speaker' field
            has_diarization = False
            if "words" in first_alternative and len(first_alternative["words"]) > 0:
                has_diarization = "speaker" in first_alternative["words"][0]

            # Extract the transcript based on diarization mode
            if not has_diarization:
                # No diarization: use the standard transcript
                text = first_alternative["transcript"]
            elif "paragraphs" in first_alternative:
                # Diarization with paragraphs: use the pre-formatted diarized transcript
                text = first_alternative["paragraphs"]["transcript"]
            else:
                # Diarization without paragraphs: reconstruct from words
                text = self._reconstruct_diarized_transcript(_WORD_LIST.validate_python(first_alternative["words"]))

            # Create TranscriptionResponse object
            response: Final = TranscriptionResponse(text=text)

            # Add additional metadata matching OpenAI format
            response["task"] = "transcribe"

            # Use detected_language if available, otherwise default to "en"
            detected_language: Final = _JSON_OBJECT.validate_python(first_channel).get("detected_language")
            response["language"] = detected_language if detected_language else "en"

            response["duration"] = response_json["metadata"]["duration"]

            # Transform words to match OpenAI format
            if "words" in first_alternative:
                response["words"] = [
                    {"word": word["word"], "start": word["start"], "end": word["end"]}
                    for word in _JSON_OBJECTS.validate_python(first_alternative["words"])
                ]

            # Store full response in hidden params
            response.hidden_params = _RESPONSE_BODY.validate_python(body)

            return response

        except Exception as e:
            raise ValueError(f"Error transforming Deepgram response: {e}") from None

    def _reconstruct_diarized_transcript(self, words: list) -> str:
        """
        Reconstructs a diarized transcript from words with speaker information.

        Args:
            words: List of word objects with speaker, word, and optionally punctuated_word

        Returns:
            Formatted transcript with speaker labels
        """
        if not words:
            return ""

        segments: Final[list[str]] = []
        current_speaker = None
        current_words: list[str] = []

        for word_obj in words:
            speaker = word_obj.get("speaker")
            # Use punctuated_word if available, otherwise fall back to word
            word_text = word_obj.get("punctuated_word", word_obj.get("word", ""))

            if speaker != current_speaker:
                # New speaker: save previous segment and start new one
                if current_words:
                    segments.append(f"Speaker {current_speaker}: {' '.join(current_words)}")
                current_speaker = speaker
                current_words = [word_text]
            else:
                # Same speaker: add word to current segment
                current_words.append(word_text)

        # Add the last segment
        if current_words:
            segments.append(f"\nSpeaker {current_speaker}: {' '.join(current_words)}\n")

        return "\n".join(segments)

    def get_complete_url(
        self,
        api_base: str | None,
        api_key: str | None,
        model: str,
        optional_params: dict[str, object],
        litellm_params: Mapping[str, object],
        stream: bool | None = None,
    ) -> str:
        if api_base is None:
            api_base = get_secret_str("DEEPGRAM_API_BASE") or "https://api.deepgram.com/v1"

        # Build query parameters including the model
        all_query_params: Final = {"model": model}

        # Add filtered optional parameters
        api_base_query: Final = parse_qs(urlsplit(api_base).query)
        additional_params: Final = self._build_query_params(optional_params, model)
        all_query_params.update({key: value for key, value in additional_params.items() if key not in api_base_query})

        # Construct URL with proper query string encoding
        base_url: Final = join_api_base(api_base, "listen")
        query_string: Final = urlencode(all_query_params)
        url: Final = f"{base_url}?{query_string}"

        return url

    def _format_param_value(self, value: object) -> str:
        """
        Formats a parameter value for use in query string.

        Args:
            value: The parameter value to format

        Returns:
            Formatted string value
        """
        if isinstance(value, bool):
            return str(value).lower()
        return str(value)

    def _build_query_params(self, optional_params: Mapping[str, object], model: str) -> dict[str, str]:
        """
        Builds a dictionary of query parameters from optional_params.

        Args:
            optional_params: Dictionary of optional parameters
            model: Model name

        Returns:
            Dictionary of filtered and formatted query parameters
        """
        openai_params: Final = self.get_supported_openai_params(model)
        forwarded_openai_params: Final = {
            key: optional_params[key] for key in openai_params if optional_params.get(key) not in (None, "")
        }
        provider_specific_params: Final = self.get_provider_specific_params(
            optional_params=optional_params,
            model=model,
            openai_params=openai_params,
        )
        return {
            key: self._format_param_value(value)
            for key, value in {**forwarded_openai_params, **provider_specific_params}.items()
        }

    def validate_environment(
        self,
        headers: Mapping[str, object],
        model: str,
        messages: list[AllMessageValues],
        optional_params: Mapping[str, object],
        litellm_params: Mapping[str, object],
        api_key: str | None = None,
        api_base: str | None = None,
    ) -> dict[str, str]:
        api_key = api_key or get_secret_str("DEEPGRAM_API_KEY")
        return {
            "Authorization": f"Token {api_key}",
        }
