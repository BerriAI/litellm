from collections.abc import Mapping
from types import MappingProxyType
from typing import TYPE_CHECKING, Final, cast

from typing_extensions import NotRequired, ReadOnly, TypedDict

from litellm.constants import OPENAI_CHAT_COMPLETION_PARAMS
from litellm.litellm_core_utils.audio_utils.utils import speech_media_type_from_audio_bytes
from litellm.litellm_core_utils.core_helpers import drops_unsupported_params
from litellm.litellm_core_utils.hidden_params import get_hidden_params, served_from_cache, set_hidden_param
from litellm.types.files import FILE_MIME_TYPES, FileType

if TYPE_CHECKING:
    from litellm import Logging as LiteLLMLoggingObj
    from litellm.llms.vertex_ai.common_utils import SpeechMetadataRejected
    from litellm.types.llms.openai import (
        ChatCompletionTextObject,
        ChatCompletionUserMessage,
        HttpxBinaryResponseContent,
    )
    from litellm.types.utils import ModelResponse, Usage


def _completion_response_cost(model_response: "ModelResponse") -> float | None:
    hidden_params: Final = getattr(model_response, "_hidden_params", None)
    if not isinstance(hidden_params, dict):
        return None
    response_cost: Final = hidden_params.get("response_cost")
    return response_cost if isinstance(response_cost, float) else None


def _completion_usage(model_response: "ModelResponse") -> "Usage | None":
    from litellm.types.utils import Usage

    usage: Final = getattr(model_response, "usage", None)
    return usage if isinstance(usage, Usage) else None


GEMINI_TTS_CHAT_AUDIO_FORMAT: Final = "pcm16"
GEMINI_TTS_RAW_RESPONSE_FORMAT: Final = "pcm"
GEMINI_TTS_SUPPORTED_RESPONSE_FORMATS: Final = frozenset({"wav", GEMINI_TTS_RAW_RESPONSE_FORMAT})


class ChatAudioParam(TypedDict):
    voice: ReadOnly[str]
    format: ReadOnly[NotRequired[str]]


class ChatSpeechConfigAudioParam(TypedDict):
    speech_config: ReadOnly[Mapping[str, object]]
    format: ReadOnly[str]


class SpeechToCompletionBridgeTransformationHandler:
    def _validate_response_format(
        self, model: str, custom_llm_provider: str, optional_params: Mapping[str, object]
    ) -> None:
        if not self._is_gemini_tts_model(model):
            return
        response_format: Final = optional_params.get("response_format")
        if not isinstance(response_format, str) or response_format in GEMINI_TTS_SUPPORTED_RESPONSE_FORMATS:
            return
        from litellm.exceptions import BadRequestError

        if custom_llm_provider.startswith("vertex_ai"):
            from litellm.llms.vertex_ai.text_to_speech.transformation import VertexAITextToSpeechConfig

            vertex_supported: Final = ", ".join(
                sorted({*GEMINI_TTS_SUPPORTED_RESPONSE_FORMATS, *VertexAITextToSpeechConfig.GEMINI_FORMAT_MAPPINGS})
            )
            raise BadRequestError(
                message=(
                    f"Vertex AI Gemini TTS does not support response_format='{response_format}'."
                    f" Supported response formats: {vertex_supported}."
                ),
                model=model,
                llm_provider=custom_llm_provider,
            )
        supported: Final = ", ".join(sorted(GEMINI_TTS_SUPPORTED_RESPONSE_FORMATS))
        raise BadRequestError(
            message=(
                f"Gemini TTS only produces raw PCM16 audio, so response_format='{response_format}'"
                f" is not supported. Supported response formats: {supported}."
            ),
            model=model,
            llm_provider=custom_llm_provider,
        )

    def _chat_completion_params(self, optional_params: Mapping[str, object]) -> Mapping[str, object]:
        return MappingProxyType(
            {
                param: value
                for param, value in optional_params.items()
                if param in OPENAI_CHAT_COMPLETION_PARAMS and param != "response_format"
            }
        )

    def _chat_audio_format(self, model: str, optional_params: Mapping[str, object]) -> str | None:
        if self._is_gemini_tts_model(model):
            return GEMINI_TTS_CHAT_AUDIO_FORMAT
        response_format: Final = optional_params.get("response_format")
        return response_format if isinstance(response_format, str) else None

    def _chat_audio_param(
        self,
        model: str,
        voice: str | Mapping[str, object] | None,
        optional_params: Mapping[str, object],
        drop_params: bool,
        custom_llm_provider: str,
    ) -> ChatAudioParam | ChatSpeechConfigAudioParam | None:
        import litellm

        if isinstance(voice, Mapping) and self._is_gemini_tts_model(litellm.model_alias_map.get(model, model)):
            from litellm.llms.vertex_ai.gemini.vertex_and_google_ai_studio_gemini import (
                normalize_gemini_speech_config,
                reject_unknown_gemini_tts_voice_keys,
            )

            reject_unknown_gemini_tts_voice_keys(model, voice, drop_params, custom_llm_provider)
            speech_audio: Final[ChatSpeechConfigAudioParam] = {
                "speech_config": normalize_gemini_speech_config(voice, drops_unsupported_params(drop_params)),
                "format": GEMINI_TTS_CHAT_AUDIO_FORMAT,
            }
            return speech_audio
        if not isinstance(voice, str):
            return None
        audio_format: Final = self._chat_audio_format(model, optional_params)
        if audio_format is None:
            voice_only: Final[ChatAudioParam] = {"voice": voice}
            return voice_only
        audio: Final[ChatAudioParam] = {"voice": voice, "format": audio_format}
        return audio

    def _speech_style(
        self,
        model: str,
        custom_llm_provider: str,
        instructions: object,
        voice: str | Mapping[str, object] | None,
        drop_params: bool,
    ) -> "str | SpeechMetadataRejected | None":
        import litellm

        tts_model: Final = litellm.model_alias_map.get(model, model)
        if instructions is None or instructions == "" or not self._is_gemini_tts_model(tts_model):
            return None
        from litellm.llms.vertex_ai.common_utils import SpeechMetadataRejected, gemini_takes_speech_metadata
        from litellm.llms.vertex_ai.gemini.vertex_and_google_ai_studio_gemini import mapped_gemini_speech_config

        if not isinstance(instructions, str):
            return (
                None
                if drop_params
                else SpeechMetadataRejected(
                    f"{model} needs instructions to be a string. Send one, or set drop_params to ignore it."
                )
            )
        if isinstance(voice, Mapping) and "multiSpeakerVoiceConfig" in mapped_gemini_speech_config(voice):
            return (
                None
                if drop_params
                else SpeechMetadataRejected(
                    "/v1/audio/speech cannot send instructions with a multi-speaker voice, since "
                    f"{model} needs a speaker on each text part. Use /v1/chat/completions with one text block "
                    "per speaker carrying speech_metadata, or set drop_params to ignore them."
                )
            )
        catalog_provider: Final = "gemini" if custom_llm_provider == "gemini" else "vertex_ai"
        if gemini_takes_speech_metadata(tts_model, catalog_provider, drop_params):
            return instructions
        return (
            None
            if drop_params
            else SpeechMetadataRejected(
                f"{model} on {custom_llm_provider} does not support instructions. "
                "Remove them, or set drop_params to ignore them."
            )
        )

    def _user_message(self, input: str, style: str | None) -> "ChatCompletionUserMessage":
        if style is None:
            plain_message: Final[ChatCompletionUserMessage] = {"role": "user", "content": input}
            return plain_message
        text_part: Final[ChatCompletionTextObject] = {
            "type": "text",
            "text": input,
            "speech_metadata": {"style": style},
        }
        styled_message: Final[ChatCompletionUserMessage] = {"role": "user", "content": [text_part]}
        return styled_message

    def transform_request(
        self,
        model: str,
        input: str,
        voice: str | Mapping[str, object] | None,
        optional_params: Mapping[str, object],
        litellm_params: Mapping[str, object],
        headers: object,
        litellm_logging_obj: "LiteLLMLoggingObj",
        custom_llm_provider: str,
    ) -> dict[str, object]:
        self._validate_response_format(model, custom_llm_provider, optional_params)
        drop_params: Final = drops_unsupported_params(litellm_params.get("drop_params"))
        style: Final = self._speech_style(
            model, custom_llm_provider, optional_params.get("instructions"), voice, drop_params
        )
        from litellm.llms.vertex_ai.common_utils import SpeechMetadataRejected, raise_speech_metadata_rejected

        if isinstance(style, SpeechMetadataRejected):
            raise_speech_metadata_rejected(style, model, custom_llm_provider)
        return_kwargs: Final = {
            "model": model,
            "messages": [self._user_message(input, style)],
            "modalities": ["audio"],
            **self._chat_completion_params(optional_params),
            "audio": self._chat_audio_param(model, voice, optional_params, drop_params, custom_llm_provider),
            **litellm_params,
            "headers": headers,
            "litellm_logging_obj": litellm_logging_obj,
            "custom_llm_provider": custom_llm_provider,
        }
        return {k: v for k, v in return_kwargs.items() if v is not None}

    def _convert_pcm16_to_wav(self, pcm_data: bytes, sample_rate: int = 24000, channels: int = 1) -> bytes:
        """
        Convert raw PCM16 data to WAV format.

        Args:
            pcm_data: Raw PCM16 audio data
            sample_rate: Sample rate in Hz (Gemini TTS typically uses 24000)
            channels: Number of audio channels (1 for mono)

        Returns:
            bytes: WAV formatted audio data
        """
        import struct

        # WAV header parameters
        byte_rate: Final = sample_rate * channels * 2  # 2 bytes per sample (16-bit)
        block_align: Final = channels * 2
        data_size: Final = len(pcm_data)
        file_size: Final = 36 + data_size

        # Create WAV header
        wav_header: Final = struct.pack(
            "<4sI4s4sIHHIIHH4sI",
            b"RIFF",  # Chunk ID
            file_size,  # Chunk Size
            b"WAVE",  # Format
            b"fmt ",  # Subchunk1 ID
            16,  # Subchunk1 Size (PCM)
            1,  # Audio Format (PCM)
            channels,  # Number of Channels
            sample_rate,  # Sample Rate
            byte_rate,  # Byte Rate
            block_align,  # Block Align
            16,  # Bits per Sample
            b"data",  # Subchunk2 ID
            data_size,  # Subchunk2 Size
        )

        return wav_header + pcm_data

    def _is_gemini_tts_model(self, model: str) -> bool:
        from litellm.utils import is_gemini_tts_model

        return is_gemini_tts_model(model)

    def _gemini_tts_response_body(self, decoded_audio: bytes, response_format: str | None) -> tuple[bytes, str]:
        if response_format == GEMINI_TTS_RAW_RESPONSE_FORMAT:
            return decoded_audio, "audio/pcm"
        wav_media_type: Final = FILE_MIME_TYPES[FileType.WAV]
        if speech_media_type_from_audio_bytes(decoded_audio) == wav_media_type:
            return decoded_audio, wav_media_type
        return self._convert_pcm16_to_wav(decoded_audio), wav_media_type

    def transform_response(
        self, model_response: "ModelResponse", model: str, response_format: str | None
    ) -> "HttpxBinaryResponseContent":
        import base64

        import httpx

        from litellm.types.llms.openai import HttpxBinaryResponseContent
        from litellm.types.utils import Choices

        message: Final = cast(Choices, model_response.choices[0]).message
        audio_part: Final = getattr(message, "audio", None)
        if audio_part is None:
            raise ValueError("No audio part found in the response")
        decoded_audio: Final = base64.b64decode(audio_part.data)

        content, content_type = (
            self._gemini_tts_response_body(decoded_audio, response_format)
            if self._is_gemini_tts_model(model) or self._is_gemini_tts_model(model_response.model or "")
            else (decoded_audio, "audio/mpeg")
        )
        response: Final = httpx.Response(
            status_code=200, content=content, headers=MappingProxyType({"Content-Type": content_type})
        )
        binary_response: Final = HttpxBinaryResponseContent(response)
        binary_response.set_response_cost(_completion_response_cost(model_response))
        binary_response.usage = _completion_usage(model_response)
        cached_hidden_params: Final = get_hidden_params(model_response) if served_from_cache(model_response) else None
        if cached_hidden_params is not None:
            set_hidden_param(binary_response, "cache_hit", True)
            set_hidden_param(binary_response, "cache_key", cached_hidden_params.get("cache_key"))
        return binary_response
