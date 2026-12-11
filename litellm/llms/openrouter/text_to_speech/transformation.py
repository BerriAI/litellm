from collections.abc import Mapping
from typing import TYPE_CHECKING, Final

import httpx

import litellm
from litellm.litellm_core_utils.core_helpers import drops_unsupported_params
from litellm.litellm_core_utils.url_utils import join_api_base
from litellm.llms.base_llm.chat.transformation import BaseLLMException
from litellm.llms.base_llm.text_to_speech.transformation import (
    BaseTextToSpeechConfig,
    TextToSpeechRequestData,
)

from ..common_utils import OpenRouterException, OpenRouterModelInfo

if TYPE_CHECKING:
    from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj
    from litellm.types.llms.openai import HttpxBinaryResponseContent


class OpenRouterTextToSpeechConfig(BaseTextToSpeechConfig):
    SUPPORTED_OPENAI_PARAMS: Final = ("voice", "response_format", "speed", "instructions")

    def get_supported_openai_params(
        self, model: str
    ) -> list[str]:  # mutable-ok: base class contract returns a plain list
        return list(self.SUPPORTED_OPENAI_PARAMS)

    def map_openai_params(
        self,
        model: str,
        optional_params: Mapping[str, object],
        voice: object = None,
        drop_params: bool = False,
        kwargs: Mapping[str, object] | None = None,
    ) -> tuple[str | None, dict[str, object]]:  # mutable-ok: base class contract returns a plain dict
        if voice is None or isinstance(voice, str):
            return voice, {**optional_params}
        if drop_params or drops_unsupported_params((kwargs or {}).get("drop_params")):
            return None, {**optional_params}
        raise litellm.BadRequestError(
            message="OpenRouter TTS takes `voice` as a voice id string. Set drop_params to true to drop it.",
            model=model,
            llm_provider="openrouter",
        )

    def validate_environment(
        self,
        headers: Mapping[str, str],
        model: str,
        api_key: str | None = None,
        api_base: str | None = None,
    ) -> dict[str, str]:  # mutable-ok: base class contract returns a plain dict
        resolved_key: Final = OpenRouterModelInfo.get_api_key(api_key)
        if resolved_key is None:
            raise OpenRouterException(
                status_code=401,
                message="OpenRouter API key is required. Set OPENROUTER_API_KEY or pass api_key.",
            )
        return {
            **headers,
            "Authorization": f"Bearer {resolved_key}",
            "Content-Type": "application/json",
        }

    def get_complete_url(
        self,
        model: str,
        api_base: str | None,
        litellm_params: Mapping[str, object],
    ) -> str:
        return join_api_base(OpenRouterModelInfo.get_api_base(api_base), "audio/speech")

    def transform_text_to_speech_request(
        self,
        model: str,
        input: str,
        voice: str | None,
        optional_params: Mapping[str, object],
        litellm_params: Mapping[str, object],
        headers: Mapping[str, str],
    ) -> TextToSpeechRequestData:
        return TextToSpeechRequestData(
            dict_body={
                "model": model,
                "input": input,
                **({"voice": voice} if voice else {}),
                **optional_params,
            }
        )

    def transform_text_to_speech_response(
        self,
        model: str,
        raw_response: httpx.Response,
        logging_obj: "LiteLLMLoggingObj",
    ) -> "HttpxBinaryResponseContent":
        from litellm.types.llms.openai import HttpxBinaryResponseContent

        return HttpxBinaryResponseContent(raw_response)

    def get_error_class(
        self,
        error_message: str,
        status_code: int,
        headers: dict[str, object] | httpx.Headers,  # mutable-ok: BaseLLMException takes a plain dict or httpx.Headers
    ) -> BaseLLMException:
        return OpenRouterException(message=error_message, status_code=status_code, headers=headers)
