import base64
from collections.abc import Mapping
from types import MappingProxyType
from typing import Final

import httpx
from pydantic import BaseModel, ConfigDict

from litellm.exceptions import AuthenticationError, BadRequestError, UnsupportedParamsError
from litellm.litellm_core_utils.audio_utils.utils import speech_media_type_from_audio_bytes
from litellm.litellm_core_utils.core_helpers import as_str_mapping
from litellm.litellm_core_utils.litellm_logging import Logging
from litellm.litellm_core_utils.url_utils import ensure_api_route
from litellm.llms.base_llm.chat.transformation import BaseLLMException
from litellm.llms.base_llm.text_to_speech.transformation import BaseTextToSpeechConfig, TextToSpeechRequestData
from litellm.secret_managers.main import get_secret_str
from litellm.types.llms.openai import HttpxBinaryResponseContent

_AUTH: Final = "api-subscription-key"
_NATIVE: Final = (
    "language_code",
    "speech_sample_rate",
    "pitch",
    "loudness",
    "temperature",
    "enable_preprocessing",
    "dict_id",
)
_MEDIA: Final = MappingProxyType(
    {
        "mp3": "audio/mpeg",
        "wav": "audio/wav",
        "aac": "audio/aac",
        "flac": "audio/flac",
        "opus": "audio/opus",
        "linear16": "audio/pcm",
        "mulaw": "audio/basic",
        "alaw": "audio/PCMA",
    }
)


class _Audio(BaseModel):
    model_config = ConfigDict(frozen=True, hide_input_in_errors=True)
    audios: tuple[str]


class _Sent(BaseModel):
    model_config = ConfigDict(frozen=True, hide_input_in_errors=True)
    text: str
    output_audio_codec: str


def _fields(params: Mapping[str, object]) -> Mapping[str, object]:
    return {**params, **(as_str_mapping(params.get("extra_body")) or {})}


class SarvamTextToSpeechConfig(BaseTextToSpeechConfig):
    def get_supported_openai_params(self, model: str) -> list[str]:  # mutable-ok: public capability API returns a list
        return ["voice", "response_format", "speed"]

    def map_openai_params(
        self,
        model: str,
        optional_params: Mapping[str, object],
        voice: str | Mapping[str, object] | None = None,
        drop_params: bool = False,
        kwargs: Mapping[str, object] | None = None,
    ) -> tuple[str | None, dict[str, object]]:  # mutable-ok: shared handler accepts a mutable parameter dictionary
        import litellm

        params: Final = kwargs or {}
        fields: Final = _fields(params)
        drops: Final = drop_params or fields.get("drop_params") is True or litellm.drop_params is True
        if optional_params.get("instructions") is not None and not drops:
            raise UnsupportedParamsError(
                message="Bulbul does not accept instructions", model=model, llm_provider="sarvam"
            )
        if voice is not None and not isinstance(voice, str):
            raise BadRequestError(message="Use a Bulbul speaker name for voice", model=model, llm_provider="sarvam")
        language: Final = fields.get("language_code")
        if language is not None and (not isinstance(language, str) or not language.strip()):
            raise BadRequestError(
                message="Set language_code on this request or its deployment", model=model, llm_provider="sarvam"
            )
        requested: Final = fields.get("output_audio_codec", optional_params.get("response_format", "mp3"))
        codec: Final = "linear16" if requested == "pcm" else requested
        if (not isinstance(codec, str) or codec not in _MEDIA) and not drops:
            raise UnsupportedParamsError(
                message="Unsupported Bulbul output audio codec", model=model, llm_provider="sarvam"
            )
        selected: Final = codec if isinstance(codec, str) and codec in _MEDIA else "mp3"
        proxy_request: Final = as_str_mapping(params.get("proxy_server_request")) or {}
        client_body: Final = _fields(as_str_mapping(proxy_request.get("body")) or {})
        if client_body.get("dict_id") is not None:
            raise BadRequestError(
                message="Select a deployment configured with the pronunciation dictionary",
                model=model,
                llm_provider="sarvam",
            )
        speaker: Final = fields.get("speaker", voice)
        if speaker is not None and not isinstance(speaker, str):
            raise BadRequestError(message="speaker must be a Bulbul voice name", model=model, llm_provider="sarvam")
        pace: Final = fields.get("pace", optional_params.get("speed"))
        return speaker, {
            **({"speech_sample_rate": 24000} if selected in ("opus", "linear16") else {}),
            **{key: fields[key] for key in _NATIVE if fields.get(key) is not None},
            **({"pace": pace} if pace is not None else {}),
            "output_audio_codec": selected,
        }

    def validate_environment(
        self,
        headers: Mapping[str, str],
        model: str,
        api_key: str | None = None,
        api_base: str | None = None,
    ) -> dict[str, str]:  # mutable-ok: shared HTTP handler updates outgoing headers
        key: Final = api_key or get_secret_str("SARVAM_API_KEY")
        if not key:
            raise AuthenticationError(message="Set SARVAM_API_KEY or pass api_key", llm_provider="sarvam", model=model)
        return {**headers, _AUTH: key, "Content-Type": "application/json"}

    def get_complete_url(self, model: str, api_base: str | None, litellm_params: Mapping[str, object]) -> str:
        return ensure_api_route(api_base or "https://api.sarvam.ai", "text-to-speech")

    def transform_text_to_speech_request(
        self,
        model: str,
        input: str,
        voice: str | None,
        optional_params: Mapping[str, object],
        litellm_params: Mapping[str, object],
        headers: Mapping[str, object],
    ) -> TextToSpeechRequestData:
        return TextToSpeechRequestData(
            dict_body={
                **optional_params,
                "model": model,
                "text": input,
                **({"speaker": voice} if voice is not None else {}),
            }
        )

    def transform_text_to_speech_response(
        self, model: str, raw_response: httpx.Response, logging_obj: Logging
    ) -> HttpxBinaryResponseContent:
        try:
            (encoded,) = _Audio.model_validate_json(raw_response.content).audios
            audio: Final = base64.b64decode(encoded, validate=True)
        except ValueError:
            raise BaseLLMException(502, "Invalid Sarvam audio response", headers=raw_response.headers) from None
        if not audio:
            raise BaseLLMException(502, "Sarvam returned empty audio", headers=raw_response.headers)
        sent: Final = _Sent.model_validate_json(raw_response.request.content)
        media: Final = speech_media_type_from_audio_bytes(audio) or _MEDIA[sent.output_audio_codec]
        result: Final = HttpxBinaryResponseContent(
            httpx.Response(
                raw_response.status_code,
                request=raw_response.request,
                headers={"Content-Type": media},
                content=audio,
            )
        )
        result.hidden_params = {"billed_characters": len(sent.text)}
        return result
