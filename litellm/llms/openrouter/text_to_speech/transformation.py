from collections.abc import Mapping
from types import MappingProxyType
from typing import TYPE_CHECKING, Final, TypeVar

import httpx
from pydantic import ConfigDict, TypeAdapter

import litellm
from litellm.litellm_core_utils.dot_notation_indexing import delete_nested_values
from litellm.litellm_core_utils.tool_fields import drop_policy
from litellm.litellm_core_utils.url_utils import join_api_base
from litellm.llms.base_llm.chat.transformation import BaseLLMException
from litellm.llms.base_llm.text_to_speech.transformation import (
    BaseTextToSpeechConfig,
    TextToSpeechRequestData,
)
from litellm.secret_managers.main import get_secret_str
from litellm.types.utils import is_litellm_owned_kwarg

from ..common_utils import OpenRouterException, OpenRouterModelInfo

if TYPE_CHECKING:
    from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj
    from litellm.types.llms.openai import HttpxBinaryResponseContent

_HeaderValue = TypeVar("_HeaderValue")

_CALLER_FIELDS: Final = TypeAdapter(Mapping[str, object], config=ConfigDict(hide_input_in_errors=True))
_OPENROUTER_ONLY_FIELDS: Final = frozenset(
    (
        "input_references",
        "output_delivery",
        "provider",
        "separate_tracks",
        "session_id",
        "stream_format",
        "timestamp_granularities",
        "trace",
    )
)
_NOT_REQUEST_FIELDS: Final = frozenset(
    (
        "drop_params",
        "additional_drop_params",
        "extra_body",
        "extra_headers",
        "model",
        "input",
        "voice",
    )
)
_PROVIDER_SET_HEADERS: Final = frozenset(("authorization", "content-type"))


def _extra_body_fields(extra_body: object) -> Mapping[str, object]:
    if not isinstance(extra_body, Mapping):
        return MappingProxyType({})
    return MappingProxyType(
        {
            key: value
            for key, value in _CALLER_FIELDS.validate_python(extra_body).items()
            if value is not None and key not in _NOT_REQUEST_FIELDS and not is_litellm_owned_kwarg(key)
        }
    )


def _openrouter_request_fields(kwargs: Mapping[str, object] | None) -> Mapping[str, object]:
    caller_kwargs: Final = kwargs or {}
    top_level: Final = {
        key: value for key, value in caller_kwargs.items() if key in _OPENROUTER_ONLY_FIELDS and value is not None
    }
    return MappingProxyType({**top_level, **_extra_body_fields(caller_kwargs.get("extra_body"))})


def _without_provider_set_headers(headers: Mapping[str, _HeaderValue]) -> Mapping[str, _HeaderValue]:
    return MappingProxyType(
        {name: value for name, value in headers.items() if name.lower() not in _PROVIDER_SET_HEADERS}
    )


def _attribution_headers(caller_headers: Mapping[str, str]) -> Mapping[str, str]:
    caller_names: Final = frozenset(name.lower() for name in caller_headers)
    defaults: Final = (
        ("HTTP-Referer", get_secret_str("OR_SITE_URL") or "https://litellm.ai"),
        ("X-Title", get_secret_str("OR_APP_NAME") or "liteLLM"),
    )
    return MappingProxyType({name: value for name, value in defaults if name.lower() not in caller_names})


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
        policy: Final = drop_policy(kwargs or {})
        request_params: Final = dict(
            delete_nested_values(
                {"response_format": "mp3", **_openrouter_request_fields(kwargs), **optional_params},
                policy.additional_drop_params,
            )
        )
        if voice is None or isinstance(voice, str):
            return voice, request_params
        if drop_params or policy.drop_params:
            return None, request_params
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
            **_attribution_headers(headers),
            **_without_provider_set_headers(headers),
            "Authorization": f"Bearer {resolved_key}",
            "Content-Type": "application/json",
        }

    def transform_caller_headers(self, headers: Mapping[str, object]) -> Mapping[str, object]:
        return _without_provider_set_headers(headers)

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
        input: object,
        voice: str | None,
        optional_params: Mapping[str, object],
        litellm_params: Mapping[str, object],
        headers: Mapping[str, str],
    ) -> TextToSpeechRequestData:
        if not isinstance(input, str):
            raise litellm.BadRequestError(
                message="LiteLLM sends OpenRouter TTS `input` only as a string, not as a list of speaker turns.",
                model=model,
                llm_provider="openrouter",
            )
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
