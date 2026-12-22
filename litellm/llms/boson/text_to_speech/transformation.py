from collections.abc import Mapping
from types import MappingProxyType
from typing import TYPE_CHECKING, Final, TypeAlias

import httpx
from httpx import Headers
from pydantic import TypeAdapter

import litellm
from litellm.litellm_core_utils.core_helpers import drops_unsupported_params
from litellm.litellm_core_utils.url_utils import join_api_base
from litellm.llms.base_llm.chat.transformation import BaseLLMException
from litellm.llms.base_llm.text_to_speech.transformation import (
    BaseTextToSpeechConfig,
    TextToSpeechRequestData,
)

from ..common_utils import BosonException, boson_api_base, boson_api_key, boson_billed_characters

if TYPE_CHECKING:
    from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj
    from litellm.types.llms.openai import HttpxBinaryResponseContent
else:
    LiteLLMLoggingObj: TypeAlias = object
    HttpxBinaryResponseContent: TypeAlias = object


_REQUEST_FIELDS: Final = TypeAdapter(dict[str, object])
_PROVIDER_FIELDS: Final = frozenset({"ref_audio", "ref_text", "normalize", "language", "pronunciation_dictionary"})
_UNSUPPORTED_OPENAI_PARAMS: Final = frozenset({"speed", "instructions"})
_NO_OP_VALUES: Final[Mapping[str, object]] = MappingProxyType({"speed": 1.0})


def _provider_fields(source: Mapping[str, object]) -> dict[str, object]:  # mutable-ok: merged into dict_body
    return {key: source[key] for key in _PROVIDER_FIELDS if source.get(key) is not None}


def _voice_id(voice: str | dict[str, object] | None) -> str | None:  # mutable-ok: mirrors the base class voice type
    candidate: Final = voice.get("id") if isinstance(voice, dict) else voice
    return candidate if isinstance(candidate, str) and candidate else None


class BosonTextToSpeechConfig(BaseTextToSpeechConfig):
    def get_supported_openai_params(self, model: str) -> list[str]:  # mutable-ok: BaseTextToSpeechConfig declares list
        return ["voice", "response_format"]

    def map_openai_params(
        self,
        model: str,
        optional_params: dict[str, object],  # mutable-ok: signature fixed by BaseTextToSpeechConfig
        voice: str | dict[str, object] | None = None,  # mutable-ok: signature fixed by BaseTextToSpeechConfig
        drop_params: bool = False,
        kwargs: dict[str, object] | None = None,  # mutable-ok: signature fixed by BaseTextToSpeechConfig
    ) -> tuple[str | None, dict[str, object]]:  # mutable-ok: callers mutate the returned params downstream
        caller_kwargs: Final = kwargs or {}
        unsupported: Final = tuple(
            f"{key}={value!r}"
            for key, value in optional_params.items()
            if key in _UNSUPPORTED_OPENAI_PARAMS and value not in (None, _NO_OP_VALUES.get(key))
        )
        if unsupported and not (drop_params or drops_unsupported_params(caller_kwargs.get("drop_params"))):
            raise litellm.UnsupportedParamsError(
                status_code=400,
                message=f"Boson AI TTS does not support {', '.join(unsupported)}. Set drop_params to true to drop them.",
            )

        extra_body: Final = caller_kwargs.get("extra_body")
        extra_fields: Final = _REQUEST_FIELDS.validate_python(extra_body) if isinstance(extra_body, Mapping) else {}
        response_format: Final = optional_params.get("response_format")
        return _voice_id(voice), {
            **_provider_fields(caller_kwargs),
            **_provider_fields(extra_fields),
            **({"response_format": response_format} if response_format is not None else {}),
        }

    def validate_environment(
        self,
        headers: dict[str, str],  # mutable-ok: signature fixed by BaseTextToSpeechConfig
        model: str,
        api_key: str | None = None,
        api_base: str | None = None,
    ) -> dict[str, str]:  # mutable-ok: signature fixed by BaseTextToSpeechConfig
        resolved_key: Final = boson_api_key(api_key)
        if not resolved_key:
            raise litellm.AuthenticationError(
                message="Boson AI API key is required. Set BOSON_API_KEY or pass api_key.",
                llm_provider="boson",
                model=model,
            )
        return {**headers, "Authorization": f"Bearer {resolved_key}", "Content-Type": "application/json"}

    def get_complete_url(
        self,
        model: str,
        api_base: str | None,
        litellm_params: dict[str, object],  # mutable-ok: signature fixed by BaseTextToSpeechConfig
    ) -> str:
        return join_api_base(boson_api_base(api_base), "audio/speech")

    def transform_text_to_speech_request(
        self,
        model: str,
        input: str,
        voice: str | None,
        optional_params: dict[str, object],  # mutable-ok: signature fixed by BaseTextToSpeechConfig
        litellm_params: dict[str, object],  # mutable-ok: signature fixed by BaseTextToSpeechConfig
        headers: dict[str, str],  # mutable-ok: signature fixed by BaseTextToSpeechConfig
    ) -> TextToSpeechRequestData:
        return TextToSpeechRequestData(
            dict_body={**optional_params, "model": model, "input": input, **({"voice": voice} if voice else {})},
            headers={"Content-Type": "application/json"},
        )

    def transform_text_to_speech_response(
        self,
        model: str,
        raw_response: httpx.Response,
        logging_obj: LiteLLMLoggingObj,
    ) -> "HttpxBinaryResponseContent":
        from litellm.types.llms.openai import HttpxBinaryResponseContent

        sent: Final = _REQUEST_FIELDS.validate_json(raw_response.request.content)
        speech: Final = HttpxBinaryResponseContent(raw_response)
        speech.hidden_params = {
            **speech.hidden_params,
            "billed_characters": boson_billed_characters(str(sent["input"])),
        }
        return speech

    def get_error_class(
        self,
        error_message: str,
        status_code: int,
        headers: dict[str, str] | Headers,  # mutable-ok: signature fixed by BaseTextToSpeechConfig
    ) -> BaseLLMException:
        return BosonException(message=error_message, status_code=status_code, headers=headers)
