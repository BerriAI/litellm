"""
Anthropic Token Counter implementation using the CountTokens API.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import partial
from types import MappingProxyType
from typing import TYPE_CHECKING, Final, Protocol

from pydantic import JsonValue

import litellm
from litellm._logging import verbose_logger
from litellm.exceptions import AuthenticationError
from litellm.litellm_core_utils.asyncify import asyncify
from litellm.litellm_core_utils.core_helpers import drops_unsupported_params
from litellm.llms.anthropic.count_tokens.handler import AnthropicCountTokensHandler
from litellm.llms.anthropic.count_tokens.transformation import (
    AnthropicCountFields,
    ChatCountTranslationError,
    anthropic_count_fields,
    malformed_message_error,
    messages_count_options,
)
from litellm.llms.base_llm.base_utils import (
    BaseTokenCounter,
    deployment_litellm_params,
    deployment_timeout,
    optional_str,
)
from litellm.types.utils import CountContextManagement, LlmProviders, TokenCountMessagesFormat, TokenCountResponse

if TYPE_CHECKING:
    from litellm.llms.anthropic.chat.transformation import AnthropicConfig
    from litellm.llms.anthropic.messages.native.transformation import AnthropicMessagesConfig

# Global handler instance - reuse across all token counting requests
anthropic_count_tokens_handler: Final = AnthropicCountTokensHandler()


class AnthropicCountUpstream(Protocol):
    @property
    def provider(self) -> str: ...

    async def auth_header_and_api_base(
        self, litellm_params: Mapping[str, object], model: str, client_oauth_token: str | None
    ) -> tuple[Mapping[str, str] | None, str | None]: ...

    async def prepare_count_request(
        self, litellm_params: Mapping[str, object], url: str, headers: Mapping[str, str], body: Mapping[str, JsonValue]
    ) -> tuple[Mapping[str, str], Mapping[str, JsonValue] | bytes]: ...


@dataclass(frozen=True, slots=True)
class AnthropicApiCountUpstream:
    @property
    def provider(self) -> str:
        return LlmProviders.ANTHROPIC.value

    async def auth_header_and_api_base(
        self, litellm_params: Mapping[str, object], model: str, client_oauth_token: str | None
    ) -> tuple[Mapping[str, str] | None, str | None]:
        from litellm.llms.anthropic.common_utils import AnthropicModelInfo

        api_base: Final = optional_str(litellm_params.get("api_base"))
        configured_auth_header: Final = await AnthropicModelInfo.aget_auth_header(
            api_key=optional_str(litellm_params.get("api_key")) or litellm.anthropic_key or litellm.api_key,
            api_base=api_base,
            litellm_params=litellm_params,
            allow_workload_identity=True,
        )
        if configured_auth_header is not None or client_oauth_token is None:
            return configured_auth_header, api_base
        return AnthropicModelInfo.get_auth_header(api_key=client_oauth_token, api_base=api_base), api_base

    async def prepare_count_request(
        self, litellm_params: Mapping[str, object], url: str, headers: Mapping[str, str], body: Mapping[str, JsonValue]
    ) -> tuple[Mapping[str, str], Mapping[str, JsonValue] | bytes]:
        return headers, body


ANTHROPIC_API_COUNT_UPSTREAM: Final = AnthropicApiCountUpstream()


class AnthropicTokenCounter(BaseTokenCounter):
    """Token counter implementation for Anthropic provider using the CountTokens API."""

    def __init__(
        self,
        client_oauth_token: str | None = None,
        upstream: AnthropicCountUpstream = ANTHROPIC_API_COUNT_UPSTREAM,
        chat_translator: "AnthropicConfig | None" = None,
        messages_translator: "AnthropicMessagesConfig | None" = None,
    ) -> None:
        self.client_oauth_token: Final = client_oauth_token
        self._upstream: Final = upstream
        self._chat_translator: Final = chat_translator
        self._messages_translator: Final = messages_translator

    def with_client_oauth_token(self, client_oauth_token: str) -> "AnthropicTokenCounter":
        return AnthropicTokenCounter(
            client_oauth_token=client_oauth_token,
            upstream=self._upstream,
            chat_translator=self._chat_translator,
            messages_translator=self._messages_translator,
        )

    def should_use_token_counting_api(
        self,
        custom_llm_provider: str | None = None,
    ) -> bool:
        return custom_llm_provider == self._upstream.provider

    async def count_tokens(
        self,
        model_to_use: str,
        messages: Sequence[Mapping[str, JsonValue]] | None,
        contents: Sequence[Mapping[str, object]] | None,
        deployment: Mapping[str, object] | None = None,
        request_model: str = "",
        tools: Sequence[Mapping[str, JsonValue]] | None = None,
        system: JsonValue = None,
        messages_format: TokenCountMessagesFormat = "anthropic",
        output_format: JsonValue = None,
        context_management: CountContextManagement | None = None,
        chat_params: Mapping[str, JsonValue] = MappingProxyType({}),
        count_options: Mapping[str, JsonValue] = MappingProxyType({}),
    ) -> TokenCountResponse | None:
        """
        Count tokens using Anthropic's CountTokens API.

        Args:
            model_to_use: The model identifier
            messages: The messages to count tokens for
            contents: Alternative content format (not used for Anthropic)
            deployment: Deployment configuration containing litellm_params
            request_model: The original request model name

        Returns:
            TokenCountResponse with token count, or None if counting fails
        """
        if not messages:
            return None

        from litellm.llms.anthropic.chat.transformation import AnthropicConfig
        from litellm.llms.anthropic.messages.native.transformation import AnthropicMessagesConfig

        litellm_params: Final = deployment_litellm_params(deployment)
        counts_on_own_chat_path: Final = self._chat_translator is not None
        match translated := await anthropic_count_fields(
            model_to_use,
            messages,
            system,
            tools,
            messages_format,
            self._chat_translator or AnthropicConfig(),
            chat_params,
            translate_every_chat_request=counts_on_own_chat_path,
            chat_litellm_params=litellm_params if counts_on_own_chat_path else MappingProxyType({}),
        ):
            case ChatCountTranslationError():
                return translated.response(request_model, model_to_use, "anthropic_api")
            case AnthropicCountFields():
                return await self._count(
                    model_to_use=model_to_use,
                    messages=translated.messages,
                    litellm_params=litellm_params,
                    request_model=request_model,
                    tools=translated.tools,
                    system=translated.system,
                    count_options=translated.options,
                    context_management=context_management,
                )
            case None:
                pass

        if (malformed := malformed_message_error(messages)) is not None:
            return malformed.response(request_model, model_to_use, "anthropic_api")

        match options := await asyncify(messages_count_options)(
            self._messages_translator or AnthropicMessagesConfig(),
            model_to_use,
            messages,
            count_options,
            litellm_params,
        ):
            case ChatCountTranslationError():
                return options.response(request_model, model_to_use, "anthropic_api")
            case _:
                return await self._count(
                    model_to_use=model_to_use,
                    messages=messages,
                    litellm_params=litellm_params,
                    request_model=request_model,
                    tools=tools,
                    system=system,
                    count_options=options,
                    context_management=context_management,
                )

    async def _count(
        self,
        model_to_use: str,
        messages: Sequence[Mapping[str, JsonValue]],
        litellm_params: Mapping[str, object],
        request_model: str,
        tools: Sequence[Mapping[str, JsonValue]] | None,
        system: JsonValue,
        count_options: Mapping[str, JsonValue],
        context_management: CountContextManagement | None,
    ) -> TokenCountResponse | None:
        from litellm.llms.anthropic.common_utils import AnthropicError

        try:
            auth_header, api_base = await self._upstream.auth_header_and_api_base(
                litellm_params, model_to_use, self.client_oauth_token
            )
            if auth_header is None:
                return TokenCountResponse(
                    total_tokens=0,
                    request_model=request_model,
                    model_used=model_to_use,
                    tokenizer_type="anthropic_api",
                    error=True,
                    error_message=(
                        f"No Anthropic API key is set for model {request_model or model_to_use}, so tokens can't be "
                        "counted. Set api_key on the deployment or ANTHROPIC_API_KEY in the proxy environment."
                    ),
                    status_code=401,
                )

            result: Final = await anthropic_count_tokens_handler.handle_count_tokens_request(
                model=model_to_use,
                messages=[dict(message) for message in messages],
                auth_header=auth_header,
                api_base=api_base,
                tools=None if tools is None else [dict(tool) for tool in tools],
                system=system,
                optional_params=count_options,
                context_management=context_management.spec if context_management is not None else None,
                drop_params=drops_unsupported_params(litellm_params.get("drop_params")),
                timeout=deployment_timeout(litellm_params),
                prepare_request=partial(self._upstream.prepare_count_request, litellm_params),
            )

            if result is not None:
                return TokenCountResponse(
                    total_tokens=result.get("input_tokens", 0),
                    request_model=request_model,
                    model_used=model_to_use,
                    tokenizer_type="anthropic_api",
                    original_response=result,
                )
        except (AnthropicError, AuthenticationError) as e:
            verbose_logger.warning("Anthropic CountTokens error: status=%s, message=%s", e.status_code, e.message)
            return TokenCountResponse(
                total_tokens=0,
                request_model=request_model,
                model_used=model_to_use,
                tokenizer_type="anthropic_api",
                error=True,
                error_message=e.message,
                status_code=e.status_code,
            )
        except Exception as e:
            verbose_logger.warning("Error calling Anthropic CountTokens API: %s", e)
            return TokenCountResponse(
                total_tokens=0,
                request_model=request_model,
                model_used=model_to_use,
                tokenizer_type="anthropic_api",
                error=True,
                error_message=str(e),
                status_code=500,
            )

        return None
