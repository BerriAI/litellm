"""
Elevenlabs Text-to-Speech transformation

Maps OpenAI TTS spec to Elevenlabs TTS API
"""

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, Final
from urllib.parse import urlencode

import httpx
from httpx import Headers

import litellm
from litellm.litellm_core_utils.core_helpers import as_str_mapping, float_of
from litellm.litellm_core_utils.url_utils import encode_url_path_segment, join_api_base
from litellm.llms.base_llm.chat.transformation import BaseLLMException
from litellm.llms.base_llm.text_to_speech.transformation import (
    BaseTextToSpeechConfig,
    TextToSpeechRequestData,
)
from litellm.secret_managers.main import get_secret_str
from litellm.types.utils import is_litellm_owned_kwarg

from ..common_utils import ElevenLabsException, enable_logging_query

if TYPE_CHECKING:
    from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj
    from litellm.types.llms.openai import HttpxBinaryResponseContent
else:
    LiteLLMLoggingObj = Any
    HttpxBinaryResponseContent = Any


class ElevenLabsTextToSpeechConfig(BaseTextToSpeechConfig):
    """
    Configuration for ElevenLabs Text-to-Speech

    Reference: https://elevenlabs.io/docs/api-reference/text-to-speech/convert
    """

    supports_streaming = True

    TTS_BASE_URL = "https://api.elevenlabs.io"
    TTS_ENDPOINT_PATH = "/v1/text-to-speech"
    TTS_STREAM_PATH_SUFFIX = "/stream"
    DEFAULT_OUTPUT_FORMAT = "pcm_44100"
    VOICE_MAPPINGS = {
        "alloy": "21m00Tcm4TlvDq8ikWAM",  # Rachel
        "amber": "5Q0t7uMcjvnagumLfvZi",  # Paul
        "ash": "AZnzlk1XvdvUeBnXmlld",  # Domi
        "august": "D38z5RcWu1voky8WS1ja",  # Fin
        "blue": "2EiwWnXFnvU5JabPnv8n",  # Clyde
        "coral": "9BWtsMINqrJLrRacOk9x",  # Aria
        "lily": "EXAVITQu4vr4xnSDxMaL",  # Sarah
        "onyx": "29vD33N1CtxCmqQRPOHJ",  # Drew
        "sage": "CwhRBWXzGAHq8TQ4Fs17",  # Roger
        "verse": "CYw3kZ02Hs0563khs1Fj",  # Dave
    }

    # Response format mappings from OpenAI to ElevenLabs
    FORMAT_MAPPINGS = {
        "mp3": "mp3_44100_128",
        "pcm": "pcm_24000",
        "opus": "opus_48000_128",
        "wav": "wav_24000",
    }

    ELEVENLABS_QUERY_PARAMS_KEY = "__elevenlabs_query_params__"
    ELEVENLABS_VOICE_ID_KEY = "__elevenlabs_voice_id__"
    ELEVENLABS_STREAM_KEY = "__elevenlabs_stream__"

    def get_supported_openai_params(self, model: str) -> list[str]:
        """
        ElevenLabs TTS supports these OpenAI parameters
        """
        return ["voice", "response_format", "speed"]

    def _extract_voice_id(self, voice: str) -> str:
        """
        Normalize the provided voice information into an ElevenLabs voice_id.
        """
        normalized_voice: Final = voice.strip()
        mapped_voice: Final = self.VOICE_MAPPINGS.get(normalized_voice.lower())
        return mapped_voice or normalized_voice

    def _resolve_voice_id(
        self,
        voice: str | Mapping[str, object] | None,
        params: dict[str, object],
    ) -> str:
        """
        Determine the ElevenLabs voice_id based on provided voice input or parameters.
        """
        mapped_voice: str | None = None

        if isinstance(voice, str) and voice.strip():
            mapped_voice = self._extract_voice_id(voice)
        elif isinstance(voice, dict):
            for key in ("voice_id", "id", "name"):
                candidate = voice.get(key)
                if isinstance(candidate, str) and candidate.strip():
                    mapped_voice = self._extract_voice_id(candidate)
                    break
        elif voice is not None:
            mapped_voice = self._extract_voice_id(str(voice))

        if mapped_voice is None:
            voice_override: Final = params.pop("voice_id", None)
            if isinstance(voice_override, str) and voice_override.strip():
                mapped_voice = self._extract_voice_id(voice_override)

        if mapped_voice is None:
            raise ValueError("ElevenLabs voice_id is required. Pass `voice` when calling `litellm.speech()`.")

        return mapped_voice

    def map_openai_params(
        self,
        model: str,
        optional_params: Mapping[str, object],
        voice: str | Mapping[str, object] | None = None,
        drop_params: bool = False,
        kwargs: dict[str, object] | None = None,
    ) -> tuple[str | None, dict[str, object]]:
        """
        Map OpenAI parameters to ElevenLabs TTS parameters
        """
        mapped_params: Final[dict[str, object]] = {}
        query_params: Final[dict[str, object]] = {}

        # Work on a copy so we don't mutate the caller's dictionary
        params: Final = dict(optional_params) if optional_params else {}
        passthrough_kwargs: Final[dict[str, object]] = kwargs if kwargs is not None else {}
        logging_flag: Final = passthrough_kwargs.pop("enable_logging", params.get("enable_logging"))
        logging_extra_body: Final = passthrough_kwargs.get("extra_body", params.get("extra_body"))
        query_params.update(enable_logging_query(logging_flag, logging_extra_body))
        params.pop("enable_logging", None)

        # Extract voice identifier
        mapped_voice: Final = self._resolve_voice_id(voice, params)

        # Response/output format → query parameter
        response_format: Final = params.pop("response_format", None)
        if isinstance(response_format, str):
            mapped_format: Final = self.FORMAT_MAPPINGS.get(response_format, response_format)
            query_params["output_format"] = mapped_format

        # ElevenLabs does not support OpenAI speed directly.
        # Drop it to avoid sending unsupported keys unless caller already provided voice_settings.
        speed: Final = params.pop("speed", None)
        if speed is not None:
            speed_value: float | None
            try:
                speed_value = float_of(speed)
            except (TypeError, ValueError):
                speed_value = None
            if speed_value is not None:
                voice_settings: Final = as_str_mapping(params.get("voice_settings"))
                params["voice_settings"] = {**(voice_settings or {}), "speed": speed_value}

        # Instructions parameter is OpenAI-specific; omit to prevent API errors.
        params.pop("instructions", None)
        self._add_elevenlabs_specific_params(
            mapped_voice=mapped_voice,
            query_params=query_params,
            mapped_params=mapped_params,
            kwargs=passthrough_kwargs,
            remaining_params=params,
        )

        return mapped_voice, mapped_params

    def validate_environment(
        self,
        headers: dict[str, object],
        model: str,
        api_key: str | None = None,
        api_base: str | None = None,
    ) -> dict[str, object]:
        """
        Validate Azure environment and set up authentication headers
        """
        api_key = api_key or litellm.api_key or litellm.openai_key or get_secret_str("ELEVENLABS_API_KEY")

        if api_key is None:
            raise ValueError("ElevenLabs API key is required. Set ELEVENLABS_API_KEY environment variable.")

        headers.update(
            {
                "xi-api-key": api_key,
                "Content-Type": "application/json",
            }
        )

        return headers

    def get_error_class(
        self, error_message: str, status_code: int, headers: dict[str, object] | Headers
    ) -> BaseLLMException:
        return ElevenLabsException(message=error_message, status_code=status_code, headers=headers)

    def transform_text_to_speech_request(
        self,
        model: str,
        input: str,
        voice: str | None,
        optional_params: Mapping[str, object],
        litellm_params: Mapping[str, object],
        headers: Mapping[str, object],
    ) -> TextToSpeechRequestData:
        """
        Build the ElevenLabs TTS request payload.
        """
        params: Final = dict(optional_params) if optional_params else {}
        extra_body: Final = params.pop("extra_body", None)

        request_body: Final[dict[str, object]] = {
            "text": input,
            "model_id": model,
        }

        for key, value in params.items():
            if value is None:
                continue
            request_body[key] = value

        if isinstance(extra_body, dict):
            for key, value in extra_body.items():
                if key == "enable_logging" or value is None:
                    continue
                request_body[key] = value

        return TextToSpeechRequestData(
            dict_body=request_body,
            headers={"Content-Type": "application/json"},
        )

    def _add_elevenlabs_specific_params(
        self,
        mapped_voice: str,
        query_params: dict[str, object],
        mapped_params: dict[str, object],
        kwargs: dict[str, object] | None,
        remaining_params: dict[str, object],
    ) -> None:
        if kwargs is None:
            kwargs = {}
        for key, value in remaining_params.items():
            if value is None:
                continue
            mapped_params[key] = value

        reserved_kwarg_keys: Final = {
            self.ELEVENLABS_QUERY_PARAMS_KEY,
            self.ELEVENLABS_VOICE_ID_KEY,
            "voice",
            "model",
            "response_format",
            "output_format",
            "extra_body",
            "user",
        }

        extra_body_from_kwargs: Final = kwargs.pop("extra_body", None)
        if isinstance(extra_body_from_kwargs, dict):
            for key, value in extra_body_from_kwargs.items():
                if key == "enable_logging" or value is None:
                    continue
                mapped_params[key] = value

        for key in list(kwargs.keys()):
            if key in reserved_kwarg_keys or is_litellm_owned_kwarg(key):
                continue
            value = kwargs[key]
            if value is None:
                continue
            mapped_params[key] = value
            kwargs.pop(key, None)

        if query_params:
            kwargs[self.ELEVENLABS_QUERY_PARAMS_KEY] = query_params
        else:
            kwargs.pop(self.ELEVENLABS_QUERY_PARAMS_KEY, None)

        kwargs[self.ELEVENLABS_VOICE_ID_KEY] = mapped_voice

    def transform_text_to_speech_response(
        self,
        model: str,
        raw_response: httpx.Response,
        logging_obj: LiteLLMLoggingObj,
    ) -> "HttpxBinaryResponseContent":
        """
        Wrap ElevenLabs binary audio response.
        """
        from litellm.types.llms.openai import HttpxBinaryResponseContent

        return HttpxBinaryResponseContent(raw_response)

    def get_complete_url(
        self,
        model: str,
        api_base: str | None,
        litellm_params: dict,
    ) -> str:
        """
        Construct the ElevenLabs endpoint URL, including path voice_id and query params.
        """
        base_url: Final = api_base or get_secret_str("ELEVENLABS_API_BASE") or self.TTS_BASE_URL

        voice_id: Final = litellm_params.get(self.ELEVENLABS_VOICE_ID_KEY)
        if not isinstance(voice_id, str) or not voice_id.strip():
            raise ValueError("ElevenLabs voice_id is required. Pass `voice` when calling `litellm.speech()`.")

        encoded_voice_id: Final = encode_url_path_segment(voice_id, field_name="voice_id")
        stream_suffix: Final = self.TTS_STREAM_PATH_SUFFIX if self.ELEVENLABS_STREAM_KEY in litellm_params else ""
        url = join_api_base(base_url, f"{self.TTS_ENDPOINT_PATH}/{encoded_voice_id}{stream_suffix}")

        query_params: Final = litellm_params.get(self.ELEVENLABS_QUERY_PARAMS_KEY, {})
        if query_params:
            url = f"{url}?{urlencode(query_params)}"

        return url
