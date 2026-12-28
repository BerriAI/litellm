from collections.abc import Mapping
from typing import ClassVar, Final

from litellm.llms.gemini.google_genai.transformation import GoogleGenAIConfig
from litellm.llms.opencode.chat.transformation import OpenCodeGeminiChatConfig, OpenCodeGoGeminiChatConfig
from litellm.llms.opencode.common_utils import OPENCODE_GO_PROVIDER, OPENCODE_PROVIDER, opencode_headers
from litellm.types.router import GenericLiteLLMParams


class OpenCodeGoogleGenAIConfig(GoogleGenAIConfig):
    llm_provider: ClassVar[str] = OPENCODE_PROVIDER
    _chat_config: ClassVar[type[OpenCodeGeminiChatConfig]] = OpenCodeGeminiChatConfig

    def map_generate_content_optional_params(
        self,
        generate_content_config_dict: Mapping[str, object],
        model: str,
    ) -> dict[str, object]:  # mutable-ok: mirrors override contract
        return dict(generate_content_config_dict)

    def validate_environment(
        self,
        api_key: str | None,
        headers: dict[str, object] | None,  # mutable-ok: mirrors override contract
        model: str,
        litellm_params: GenericLiteLLMParams | dict[str, object] | None,  # mutable-ok: mirrors override contract
    ) -> dict[str, object]:  # mutable-ok: the handler adds the caller's headers to the returned mapping
        return opencode_headers(headers or {}, litellm_params, api_key, model, self.llm_provider)

    def _headers_and_url(
        self, api_base: str | None, model: str, litellm_params: Mapping[str, object], stream: bool
    ) -> tuple[dict[str, object], str]:  # mutable-ok: the handler adds the caller's headers to the returned mapping
        api_key: Final = litellm_params.get("api_key")
        resolved_key: Final = api_key if isinstance(api_key, str) else None
        return (
            self.validate_environment(resolved_key, None, model, dict(litellm_params)),
            self._chat_config().get_complete_url(api_base, resolved_key, model, {}, litellm_params, stream),
        )

    def sync_get_auth_token_and_url(
        self,
        api_base: str | None,
        model: str,
        litellm_params: dict[str, object],  # mutable-ok: mirrors override contract
        stream: bool,
    ) -> tuple[dict[str, object], str]:  # mutable-ok: mirrors override contract
        return self._headers_and_url(api_base, model, litellm_params, stream)

    async def get_auth_token_and_url(
        self,
        api_base: str | None,
        model: str,
        litellm_params: dict[str, object],  # mutable-ok: mirrors override contract
        stream: bool,
    ) -> tuple[dict[str, object], str]:  # mutable-ok: mirrors override contract
        return self._headers_and_url(api_base, model, litellm_params, stream)

    def transform_generate_content_request(
        self,
        model: str,
        contents: object,
        tools: object | None,
        generate_content_config_dict: dict[str, object],  # mutable-ok: mirrors override contract
        system_instruction: object | None = None,
    ) -> dict[str, object]:  # mutable-ok: the handler adds the caller's top level fields to the returned body
        optional_fields: Final = {
            "tools": tools,
            "systemInstruction": system_instruction,
            "generationConfig": generate_content_config_dict,
        }
        return {"contents": contents, **{name: value for name, value in optional_fields.items() if value}}


class OpenCodeGoGoogleGenAIConfig(OpenCodeGoogleGenAIConfig):
    llm_provider: ClassVar[str] = OPENCODE_GO_PROVIDER
    _chat_config: ClassVar[type[OpenCodeGeminiChatConfig]] = OpenCodeGoGeminiChatConfig
