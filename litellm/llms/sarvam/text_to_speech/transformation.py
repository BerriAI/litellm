"""Translates OpenAI's `/v1/audio/speech` to Sarvam's `/text-to-speech`.

Sarvam serves Bulbul for speech synthesis across Indian languages. The endpoint
takes JSON and returns base64-encoded audio inside an `audios` array, so the
response needs decoding before it can be handed back as binary content.
"""

import base64
import json
from collections.abc import Mapping
from typing import TYPE_CHECKING, Final

import httpx
from pydantic import TypeAdapter

import litellm
from litellm.llms.base_llm.text_to_speech.transformation import (
    BaseTextToSpeechConfig,
    TextToSpeechRequestData,
)
from litellm.secret_managers.main import get_secret_str

if TYPE_CHECKING:
    from litellm.types.llms.openai import HttpxBinaryResponseContent
else:
    HttpxBinaryResponseContent = object

SARVAM_API_BASE: Final = "https://api.sarvam.ai"
SARVAM_TTS_PATH: Final = "/text-to-speech"
SARVAM_DEFAULT_TTS_MODEL: Final = "bulbul:v3"
SARVAM_DEFAULT_SPEAKER: Final = "meera"
SARVAM_DEFAULT_LANGUAGE: Final = "hi-IN"

# OpenAI's `voice` maps to Sarvam's `speaker`, and `language` is required by the
# API, so both are exposed as OpenAI parameters.
_SUPPORTED_OPENAI_PARAMS: Final = ("voice", "language")

_JSON_OBJECT: Final = TypeAdapter(dict[str, object])


class SarvamTextToSpeechError(litellm.exceptions.APIError):
    pass


def _first_audio(body: Mapping[str, object]) -> str | None:
    audios: Final = body.get("audios")
    if isinstance(audios, list) and audios and isinstance(audios[0], str):
        return audios[0]
    single: Final = body.get("audio")
    return single if isinstance(single, str) else None


class SarvamTextToSpeechConfig(BaseTextToSpeechConfig):
    """Sarvam Bulbul text-to-speech."""

    def get_supported_openai_params(self, model: str) -> list[str]:
        return list(_SUPPORTED_OPENAI_PARAMS)

    def map_openai_params(
        self,
        model: str,
        optional_params: dict[str, object],
        voice: str | dict | None = None,
        drop_params: bool = False,
        kwargs: dict = {},
    ) -> tuple[str | None, dict]:
        mapped: Final = dict(optional_params)
        language: Final = mapped.pop("language", None)
        if isinstance(language, str) and language.strip():
            mapped["target_language_code"] = language.strip()
        elif not drop_params:
            mapped["target_language_code"] = SARVAM_DEFAULT_LANGUAGE
        speaker: Final = voice if isinstance(voice, str) and voice.strip() else None
        return speaker, mapped

    def validate_environment(
        self,
        headers: dict,
        model: str,
        api_key: str | None = None,
        api_base: str | None = None,
    ) -> dict:
        resolved_key: Final = api_key or get_secret_str("SARVAM_API_KEY")
        if resolved_key is None:
            raise ValueError("SARVAM_API_KEY is not set. Set it or pass api_key=...")
        return {
            **headers,
            # Sarvam authenticates with this header, not `Authorization`.
            "api-subscription-key": resolved_key,
            "Content-Type": "application/json",
        }

    def get_complete_url(
        self,
        model: str,
        api_base: str | None,
        litellm_params: dict[str, object],
    ) -> str:
        base: Final = (api_base or SARVAM_API_BASE).rstrip("/")
        if base.endswith(SARVAM_TTS_PATH):
            return base
        return f"{base}{SARVAM_TTS_PATH}"

    def transform_text_to_speech_request(
        self,
        model: str,
        input: str,
        voice: str | None,
        optional_params: dict[str, object],
        litellm_params: dict[str, object],
        headers: dict,
    ) -> TextToSpeechRequestData:
        body: Final[dict[str, object]] = {
            "text": input,
            "model": model or SARVAM_DEFAULT_TTS_MODEL,
            "speaker": voice or SARVAM_DEFAULT_SPEAKER,
            "target_language_code": optional_params.get("target_language_code") or SARVAM_DEFAULT_LANGUAGE,
        }
        return TextToSpeechRequestData(dict_body=body, headers={})

    def transform_text_to_speech_response(
        self,
        model: str,
        raw_response: httpx.Response,
        logging_obj: object,
    ) -> "HttpxBinaryResponseContent":
        from litellm.types.llms.openai import HttpxBinaryResponseContent as _Binary

        try:
            body: Final = _JSON_OBJECT.validate_python(raw_response.json())
        except (json.JSONDecodeError, ValueError):
            return _Binary(raw_response)

        encoded: Final = _first_audio(body)
        if encoded is None:
            raise SarvamTextToSpeechError(
                status_code=raw_response.status_code,
                message=f"Sarvam response contained no audio: {raw_response.text[:300]}",
                llm_provider="sarvam",
                model=model,
            )

        audio_bytes: Final = base64.b64decode(encoded)
        return _Binary(
            httpx.Response(
                status_code=200,
                content=audio_bytes,
                headers={"content-type": "audio/wav"},
            )
        )
