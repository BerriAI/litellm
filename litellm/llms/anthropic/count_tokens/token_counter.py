"""
Anthropic Token Counter implementation using the CountTokens API.
"""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Final, Protocol

from pydantic import JsonValue

import litellm
from litellm._logging import verbose_logger
from litellm.exceptions import AuthenticationError
from litellm.llms.anthropic.count_tokens.handler import AnthropicCountTokensHandler
from litellm.llms.base_llm.base_utils import BaseTokenCounter
from litellm.rust_bridge.public_call import optional_str
from litellm.types.utils import CountContextManagement, LlmProviders, TokenCountMessagesFormat, TokenCountResponse

# Global handler instance - reuse across all token counting requests
anthropic_count_tokens_handler: Final = AnthropicCountTokensHandler()


class AnthropicCountUpstream(Protocol):
    @property
    def provider(self) -> str: ...

    async def auth_header_and_api_base(
        self, litellm_params: Mapping[str, object], model: str
    ) -> tuple[Mapping[str, str] | None, str | None]: ...


@dataclass(frozen=True, slots=True)
class AnthropicApiCountUpstream:
    @property
    def provider(self) -> str:
        return LlmProviders.ANTHROPIC.value

    async def auth_header_and_api_base(
        self, litellm_params: Mapping[str, object], model: str
    ) -> tuple[Mapping[str, str] | None, str | None]:
        from litellm.llms.anthropic.common_utils import AnthropicModelInfo

        api_base: Final = optional_str(litellm_params.get("api_base"))
        auth_header: Final = await AnthropicModelInfo.aget_auth_header(
            api_key=optional_str(litellm_params.get("api_key")) or litellm.anthropic_key or litellm.api_key,
            api_base=api_base,
            litellm_params=litellm_params,
            allow_workload_identity=True,
        )
        return auth_header, api_base


ANTHROPIC_API_COUNT_UPSTREAM: Final = AnthropicApiCountUpstream()


class AnthropicTokenCounter(BaseTokenCounter):
    """Token counter implementation for Anthropic provider using the CountTokens API."""

    def __init__(self, upstream: AnthropicCountUpstream = ANTHROPIC_API_COUNT_UPSTREAM) -> None:
        self._upstream: Final = upstream

    def should_use_token_counting_api(
        self,
        custom_llm_provider: str | None = None,
    ) -> bool:
        return custom_llm_provider == self._upstream.provider

    async def count_tokens(
        self,
        model_to_use: str,
        messages: list[dict[str, JsonValue]] | None,
        contents: list[dict[str, object]] | None,
        deployment: dict[str, Any] | None = None,
        request_model: str = "",
        tools: list[dict[str, JsonValue]] | None = None,
        system: JsonValue = None,
        messages_format: TokenCountMessagesFormat = "anthropic",
        output_format: JsonValue = None,
        context_management: CountContextManagement | None = None,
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
        from litellm.llms.anthropic.common_utils import AnthropicError

        if not messages:
            return None

        deployment = deployment or {}
        litellm_params: Final = deployment.get("litellm_params", {})

        try:
            auth_header, api_base = await self._upstream.auth_header_and_api_base(litellm_params, model_to_use)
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
                messages=messages,
                auth_header=auth_header,
                api_base=api_base,
                tools=tools,
                system=system,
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
