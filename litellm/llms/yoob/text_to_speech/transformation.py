"""
Yoob expressive text-to-speech on its OpenAI-compatible `/v1/audio/speech` endpoint.

Inline tags such as `[laughing]`, `[sigh]` or `[whisper] ... [/whisper]` are performed, not read out.
"""

from collections.abc import Mapping
from typing import TYPE_CHECKING, ClassVar, Final, TypeAlias

import httpx
from httpx import Headers
from pydantic import TypeAdapter

import litellm
from litellm.litellm_core_utils.core_helpers import drops_unsupported_params
from litellm.llms.base_llm.chat.transformation import BaseLLMException
from litellm.llms.base_llm.text_to_speech.transformation import (
    BaseTextToSpeechConfig,
    TextToSpeechRequestData,
)

from ..common_utils import YoobException, resolve_yoob_api_base, resolve_yoob_api_key

if TYPE_CHECKING:
    from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj
    from litellm.types.llms.openai import HttpxBinaryResponseContent
else:
    LiteLLMLoggingObj: TypeAlias = object
    HttpxBinaryResponseContent: TypeAlias = object

_REQUEST_FIELDS: Final = TypeAdapter(dict[str, object])


class YoobTextToSpeechConfig(BaseTextToSpeechConfig):
    supports_streaming = True

    DEFAULT_VOICE: ClassVar[str] = "w1243"
    RESPONSE_FORMATS: ClassVar[frozenset[str]] = frozenset({"mp3", "wav", "pcm", "flac", "opus", "aac"})
    # Yoob-specific body fields a caller can pass through, e.g. `quality="fast"` for a quicker first sound.
    CALLER_REQUEST_FIELDS: ClassVar[frozenset[str]] = frozenset({"quality", "seed"})

    def get_supported_openai_params(self, model: str) -> list[str]:  # mutable-ok: BaseTextToSpeechConfig declares list
        return ["voice", "response_format", "speed", "instructions"]

    def _caller_request_fields(
        self, kwargs: Mapping[str, object]
    ) -> dict[str, object]:  # mutable-ok: merged into dict_body
        extra_body: Final = kwargs.get("extra_body")
        extra_fields: Final = _REQUEST_FIELDS.validate_python(extra_body) if isinstance(extra_body, Mapping) else {}
        merged: Final = {**kwargs, **extra_fields}
        return {key: merged[key] for key in self.CALLER_REQUEST_FIELDS if merged.get(key) is not None}

    def map_openai_params(
        self,
        model: str,
        optional_params: dict[str, object],  # mutable-ok: signature fixed by BaseTextToSpeechConfig
        voice: str | dict[str, object] | None = None,  # mutable-ok: signature fixed by BaseTextToSpeechConfig
        drop_params: bool = False,
        kwargs: dict[str, object] | None = None,  # mutable-ok: signature fixed by BaseTextToSpeechConfig
    ) -> tuple[str | None, dict[str, object]]:  # mutable-ok: callers mutate the returned params downstream
        caller_kwargs: Final = kwargs or {}
        voice_id: Final = (
            voice.strip()
            if isinstance(voice, str) and voice.strip()
            else next(
                (
                    value
                    for value in ((voice.get("voice_id"), voice.get("id")) if isinstance(voice, dict) else ())
                    if isinstance(value, str) and value
                ),
                self.DEFAULT_VOICE,
            )
        )

        response_format: Final = optional_params.get("response_format")
        if isinstance(response_format, str) and response_format not in self.RESPONSE_FORMATS:
            if not (drop_params or drops_unsupported_params(caller_kwargs.get("drop_params"))):
                raise litellm.UnsupportedParamsError(
                    status_code=400,
                    message=(
                        f"Yoob TTS does not support response_format={response_format!r}. "
                        f"Supported values: {sorted(self.RESPONSE_FORMATS)}. Set drop_params to true to drop it."
                    ),
                )

        mapped: Final[dict[str, object]] = {  # mutable-ok: returned to the caller as optional_params
            key: value
            for key, value in optional_params.items()
            if key in ("speed", "instructions") and value is not None
        }
        if isinstance(response_format, str) and response_format in self.RESPONSE_FORMATS:
            mapped["response_format"] = response_format
        return voice_id, {**mapped, **self._caller_request_fields(caller_kwargs)}

    def validate_environment(
        self,
        headers: dict[str, str],  # mutable-ok: signature fixed by BaseTextToSpeechConfig
        model: str,
        api_key: str | None = None,
        api_base: str | None = None,
    ) -> dict[str, str]:  # mutable-ok: signature fixed by BaseTextToSpeechConfig
        key: Final = resolve_yoob_api_key(api_key)
        if not key:
            raise litellm.AuthenticationError(
                message="Yoob API key is required. Pass `api_key=...` or set the YOOB_API_KEY environment variable.",
                llm_provider="yoob",
                model=model,
            )
        return {**headers, "Authorization": f"Bearer {key}", "Content-Type": "application/json"}

    def get_error_class(
        self,
        error_message: str,
        status_code: int,
        headers: dict[str, str] | Headers,  # mutable-ok: signature fixed by BaseTextToSpeechConfig
    ) -> BaseLLMException:
        return YoobException(message=error_message, status_code=status_code, headers=headers)

    def get_complete_url(
        self,
        model: str,
        api_base: str | None,
        litellm_params: dict[str, object],  # mutable-ok: signature fixed by BaseTextToSpeechConfig
    ) -> str:
        return f"{resolve_yoob_api_base(api_base)}/audio/speech"

    def transform_text_to_speech_request(
        self,
        model: str,
        input: str,
        voice: str | None,
        optional_params: dict[str, object],  # mutable-ok: signature fixed by BaseTextToSpeechConfig
        litellm_params: dict[str, object],  # mutable-ok: signature fixed by BaseTextToSpeechConfig
        headers: dict[str, str],  # mutable-ok: signature fixed by BaseTextToSpeechConfig
    ) -> TextToSpeechRequestData:
        request_body: Final[dict[str, object]] = {  # mutable-ok: TextToSpeechRequestData.dict_body is dict
            "model": model,
            "voice": voice or self.DEFAULT_VOICE,
            "input": input,
            "response_format": "mp3",
            **optional_params,
        }
        return TextToSpeechRequestData(dict_body=request_body, headers={"Content-Type": "application/json"})

    def transform_text_to_speech_response(
        self,
        model: str,
        raw_response: httpx.Response,
        logging_obj: LiteLLMLoggingObj,
    ) -> "HttpxBinaryResponseContent":
        if raw_response.status_code >= 400:
            raw_response.close()
            raise YoobException(
                message=raw_response.text, status_code=raw_response.status_code, headers=raw_response.headers
            )
        return self._audio_content(raw_response)

    async def async_transform_text_to_speech_response(
        self,
        model: str,
        raw_response: httpx.Response,
        logging_obj: LiteLLMLoggingObj,
    ) -> "HttpxBinaryResponseContent":
        if raw_response.status_code >= 400:
            await raw_response.aclose()
            raise YoobException(
                message=raw_response.text, status_code=raw_response.status_code, headers=raw_response.headers
            )
        return self._audio_content(raw_response)

    @staticmethod
    def _audio_content(raw_response: httpx.Response) -> "HttpxBinaryResponseContent":
        from litellm.types.llms.openai import HttpxBinaryResponseContent

        return HttpxBinaryResponseContent(raw_response)
