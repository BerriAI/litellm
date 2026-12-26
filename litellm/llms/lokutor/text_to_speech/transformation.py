from typing import TYPE_CHECKING, Final, TypeAlias

import httpx
from httpx import Headers
from pydantic import BaseModel, ConfigDict

from litellm.exceptions import AuthenticationError, BadRequestError, UnsupportedParamsError
from litellm.litellm_core_utils.core_helpers import drops_unsupported_params
from litellm.litellm_core_utils.url_utils import join_api_base
from litellm.llms.base_llm.chat.transformation import BaseLLMException
from litellm.llms.base_llm.text_to_speech.transformation import BaseTextToSpeechConfig, TextToSpeechRequestData
from litellm.secret_managers.main import get_secret_str

from ..common_utils import LokutorException

if TYPE_CHECKING:
    from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj
    from litellm.types.llms.openai import HttpxBinaryResponseContent
else:
    LiteLLMLoggingObj: TypeAlias = object
    HttpxBinaryResponseContent: TypeAlias = object

_DEFAULT_API_BASE: Final = "https://api.lokutor.com/v1"
_RESPONSE_FORMATS: Final = ("mp3", "opus", "wav", "pcm")


class _LokutorSpeechRequest(BaseModel):
    model_config = ConfigDict(frozen=True)

    input: str


class LokutorTextToSpeechConfig(BaseTextToSpeechConfig):
    def get_supported_openai_params(self, model: str) -> list[str]:  # mutable-ok: BaseTextToSpeechConfig declares list
        return ["voice", "response_format", "speed"]

    def map_openai_params(
        self,
        model: str,
        optional_params: dict[str, object],  # mutable-ok: signature fixed by BaseTextToSpeechConfig
        voice: str | dict[str, object] | None = None,  # mutable-ok: signature fixed by BaseTextToSpeechConfig
        drop_params: bool = False,
        kwargs: dict[str, object] | None = None,  # mutable-ok: signature fixed by BaseTextToSpeechConfig
    ) -> tuple[str | None, dict[str, object]]:  # mutable-ok: callers mutate the returned params downstream
        if not isinstance(voice, str) or not voice.strip():
            raise BadRequestError(
                message="Lokutor needs voice set to a voice name, e.g. alloy, F1 or a cloned voice id",
                model=model,
                llm_provider="lokutor",
            )
        response_format: Final = optional_params.get("response_format")
        supported_format: Final = response_format is None or response_format in _RESPONSE_FORMATS
        if not supported_format and not (drop_params or drops_unsupported_params((kwargs or {}).get("drop_params"))):
            raise UnsupportedParamsError(
                message=(
                    f"Lokutor TTS does not support response_format={response_format!r}. "
                    f"Supported response_format values: {', '.join(_RESPONSE_FORMATS)}. "
                    "Set drop_params to true to drop it."
                ),
                model=model,
                llm_provider="lokutor",
            )
        forwarded: Final = ("response_format", "speed") if supported_format else ("speed",)
        return voice, {key: optional_params[key] for key in forwarded if optional_params.get(key) is not None}

    def validate_environment(
        self,
        headers: dict[str, str],  # mutable-ok: signature fixed by BaseTextToSpeechConfig
        model: str,
        api_key: str | None = None,
        api_base: str | None = None,
    ) -> dict[str, str]:  # mutable-ok: the HTTP handler updates the returned headers
        key: Final = api_key or get_secret_str("LOKUTOR_API_KEY")
        if not key:
            raise AuthenticationError(
                message="Set LOKUTOR_API_KEY or pass api_key for Lokutor speech", llm_provider="lokutor", model=model
            )
        return {**headers, "Authorization": f"Bearer {key}", "Content-Type": "application/json"}

    def get_error_class(
        self,
        error_message: str,
        status_code: int,
        headers: dict[str, str] | Headers,  # mutable-ok: signature fixed by BaseTextToSpeechConfig
    ) -> BaseLLMException:
        return LokutorException(message=error_message, status_code=status_code, headers=headers)

    def get_complete_url(
        self,
        model: str,
        api_base: str | None,
        litellm_params: dict[str, object],  # mutable-ok: signature fixed by BaseTextToSpeechConfig
    ) -> str:
        return join_api_base(api_base or get_secret_str("LOKUTOR_API_BASE") or _DEFAULT_API_BASE, "audio/speech")

    def transform_text_to_speech_request(
        self,
        model: str,
        input: str,
        voice: str | None,
        optional_params: dict[str, object],  # mutable-ok: signature fixed by BaseTextToSpeechConfig
        litellm_params: dict[str, object],  # mutable-ok: signature fixed by BaseTextToSpeechConfig
        headers: dict[str, str],  # mutable-ok: signature fixed by BaseTextToSpeechConfig
    ) -> TextToSpeechRequestData:
        return TextToSpeechRequestData(dict_body={**optional_params, "model": model, "input": input, "voice": voice})

    def transform_text_to_speech_response(
        self,
        model: str,
        raw_response: httpx.Response,
        logging_obj: LiteLLMLoggingObj,
    ) -> "HttpxBinaryResponseContent":
        from litellm.types.llms.openai import HttpxBinaryResponseContent

        sent: Final = _LokutorSpeechRequest.model_validate_json(raw_response.request.content)
        speech: Final = HttpxBinaryResponseContent(raw_response)
        speech.hidden_params = {**speech.hidden_params, "billed_characters": len(sent.input)}
        return speech
