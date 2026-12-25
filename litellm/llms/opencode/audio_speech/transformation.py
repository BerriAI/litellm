from collections.abc import Mapping
from typing import TYPE_CHECKING, ClassVar, Final

import httpx
from pydantic import TypeAdapter

from litellm.litellm_core_utils.provider_affinity import add_provider_affinity_header
from litellm.litellm_core_utils.url_utils import ensure_api_route
from litellm.llms.base_llm.chat.transformation import BaseLLMException
from litellm.llms.base_llm.text_to_speech.transformation import (
    BaseTextToSpeechConfig,
    TextToSpeechRequestData,
)
from litellm.llms.opencode.common_utils import (
    OPENCODE_PROVIDER,
    OpenCodeError,
    opencode_api_base,
    opencode_api_base_without_version,
    opencode_api_key,
)

if TYPE_CHECKING:
    from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj
    from litellm.types.llms.openai import HttpxBinaryResponseContent

_STRING_HEADERS: Final = TypeAdapter(dict[str, str])


class OpenCodeTextToSpeechConfig(BaseTextToSpeechConfig):
    llm_provider: ClassVar[str] = OPENCODE_PROVIDER
    SUPPORTED_OPENAI_PARAMS: Final = ("voice", "response_format", "speed", "instructions", "language", "stream_format")

    def get_supported_openai_params(self, model: str) -> list[str]:  # mutable-ok: base class contract returns a list
        return list(self.SUPPORTED_OPENAI_PARAMS)

    def map_openai_params(
        self,
        model: str,
        optional_params: Mapping[str, object],
        voice: str | Mapping[str, object] | None = None,
        drop_params: bool = False,
        kwargs: Mapping[str, object] | None = None,
    ) -> tuple[str | None, dict[str, object]]:  # mutable-ok: base class contract returns a dict
        extra: Final = {
            key: value
            for key, value in (kwargs or {}).items()
            if key in ("language", "stream_format") and value is not None
        }
        return (voice if isinstance(voice, str) else None), {**extra, **optional_params}

    def validate_environment(
        self,
        headers: Mapping[str, str],
        model: str,
        api_key: str | None = None,
        api_base: str | None = None,
    ) -> dict[str, str]:  # mutable-ok: base class contract returns a plain dict
        import litellm

        resolved_key: Final = opencode_api_key(api_key, self.llm_provider)
        if not resolved_key:
            raise litellm.AuthenticationError(
                message="Set OPENCODE_API_KEY or pass api_key for OpenCode audio speech.",
                llm_provider=self.llm_provider,
                model=model,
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
        return ensure_api_route(
            opencode_api_base_without_version(opencode_api_base(api_base, model=model, provider=self.llm_provider)),
            "v1/audio/speech",
        )

    def transform_text_to_speech_request(
        self,
        model: str,
        input: str,
        voice: str | None,
        optional_params: Mapping[str, object],
        litellm_params: Mapping[str, object],
        headers: Mapping[str, str],
    ) -> TextToSpeechRequestData:
        request_headers: Final = _STRING_HEADERS.validate_python(
            add_provider_affinity_header(
                headers,
                litellm_params,
                "x-opencode-session",
                generate_session_id=False,
            )
        )
        return TextToSpeechRequestData(
            dict_body={
                "model": model.removeprefix(f"{self.llm_provider}/"),
                "input": input,
                **({"voice": voice} if voice else {}),
                **optional_params,
            },
            headers=request_headers,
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
        headers: Mapping[str, object] | httpx.Headers,
    ) -> BaseLLMException:
        return OpenCodeError(
            status_code=status_code,
            message=error_message,
            headers=headers if isinstance(headers, httpx.Headers) else dict(headers),
        )
