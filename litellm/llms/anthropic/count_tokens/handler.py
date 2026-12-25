"""
Anthropic CountTokens API handler.

Uses httpx for HTTP requests instead of the Anthropic SDK.
"""

from collections.abc import Awaitable, Callable, Mapping
from typing import Final

import httpx
from pydantic import JsonValue, TypeAdapter
from typing_extensions import TypeAliasType

import litellm
from litellm._logging import verbose_logger
from litellm.litellm_core_utils.asyncify import asyncify
from litellm.llms.anthropic.common_utils import AnthropicError
from litellm.llms.anthropic.count_tokens.transformation import (
    AnthropicCountTokensConfig,
)
from litellm.llms.custom_httpx.http_handler import get_async_httpx_client

_COUNT_RESPONSE: Final = TypeAdapter(dict[str, JsonValue])

CountRequestPreparer = TypeAliasType(
    "CountRequestPreparer",
    Callable[
        [str, Mapping[str, str], Mapping[str, JsonValue]],
        Awaitable[tuple[Mapping[str, str], Mapping[str, JsonValue] | bytes]],
    ],
)


class AnthropicCountTokensHandler(AnthropicCountTokensConfig):
    """
    Handler for Anthropic CountTokens API requests.

    Uses httpx for HTTP requests, following the same pattern as BedrockCountTokensHandler.
    """

    async def handle_count_tokens_request(
        self,
        model: str,
        messages: list[dict[str, JsonValue]],
        auth_header: Mapping[str, str],
        api_base: str | None = None,
        timeout: float | httpx.Timeout | None = None,
        tools: list[dict[str, JsonValue]] | None = None,
        system: JsonValue = None,
        optional_params: Mapping[str, JsonValue] | None = None,
        context_management: JsonValue = None,
        drop_params: bool = False,
        prepare_request: CountRequestPreparer | None = None,
    ) -> dict[str, JsonValue]:
        """
        Handle a CountTokens request using httpx.

        Args:
            model: The model identifier (e.g., "claude-3-5-sonnet-20241022")
            messages: The messages to count tokens for
            auth_header: The resolved Anthropic auth header (``AnthropicModelInfo.get_auth_header``)
            api_base: Optional deployment api_base the count-tokens path is appended to
            timeout: Optional timeout for the request (defaults to litellm.request_timeout)

        Returns:
            Dictionary containing token count response

        Raises:
            AnthropicError: If the API request fails
        """
        try:
            # Validate the request
            self.validate_request(model, messages, system=system, tools=tools)

            verbose_logger.debug("Processing Anthropic CountTokens request for model: %s", model)

            # Transform request to Anthropic format
            request_body: Final = await asyncify(self.transform_request_to_count_tokens)(
                model=model,
                messages=messages,
                tools=tools,
                system=system,
                optional_params=optional_params,
                context_management=context_management,
                drop_params=drop_params,
                api_base=api_base,
            )

            verbose_logger.debug("Transformed request: %s", request_body)

            # Get endpoint URL
            endpoint_url: Final = self.get_anthropic_count_tokens_endpoint(api_base)

            verbose_logger.debug("Making request to: %s", endpoint_url)

            # Get required headers
            headers: Final = self.get_count_tokens_headers(
                auth_header, messages, context_management, request_body.get("thinking")
            )
            sent_headers, sent_body = (
                (headers, request_body)
                if prepare_request is None
                else await prepare_request(endpoint_url, headers, request_body)
            )

            # Use LiteLLM's async httpx client
            async_client: Final = get_async_httpx_client(llm_provider=litellm.LlmProviders.ANTHROPIC)

            # Use provided timeout or fall back to litellm.request_timeout
            request_timeout: Final = timeout if timeout is not None else litellm.request_timeout

            response: Final = (
                await async_client.post(
                    endpoint_url, headers=dict(sent_headers), content=sent_body, timeout=request_timeout
                )
                if isinstance(sent_body, bytes)
                else await async_client.post(
                    endpoint_url, headers=dict(sent_headers), json=sent_body, timeout=request_timeout
                )
            )

            verbose_logger.debug("Response status: %s", response.status_code)

            if response.status_code != 200:
                error_text: Final = response.text
                verbose_logger.error("Anthropic API error: %s", error_text)
                raise AnthropicError(
                    status_code=response.status_code,
                    message=error_text,
                )

            anthropic_response: Final = _COUNT_RESPONSE.validate_json(response.content)

            verbose_logger.debug("Anthropic response: %s", anthropic_response)

            # Return Anthropic response directly - no transformation needed
            return anthropic_response

        except AnthropicError:
            # Re-raise Anthropic exceptions as-is
            raise
        except httpx.HTTPStatusError as e:
            # HTTP errors - preserve the actual status code
            verbose_logger.error("HTTP error in CountTokens handler: %s", e)
            raise AnthropicError(
                status_code=e.response.status_code,
                message=e.response.text,
            )
        except litellm.Timeout as e:
            raise AnthropicError(status_code=e.status_code, message=str(e)) from e
        except Exception as e:
            verbose_logger.error("Error in CountTokens handler: %s", e)
            raise AnthropicError(
                status_code=500,
                message=f"CountTokens processing error: {e}",
            )
