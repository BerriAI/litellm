"""
OpenAI Token Counter implementation using the Responses API /input_tokens endpoint.
"""

from collections.abc import Mapping, Sequence
from types import MappingProxyType
from typing import Any, Final

import openai
from pydantic import JsonValue, TypeAdapter
from typing_extensions import assert_never

from litellm._logging import verbose_logger
from litellm.litellm_core_utils.asyncify import asyncify
from litellm.litellm_core_utils.core_helpers import as_str_mapping
from litellm.llms.anthropic.count_tokens.transformation import ChatCountTranslationError, counted_tool_choice
from litellm.llms.anthropic.pass_through.convertible_blocks import deployment_drops_params, unconvertible_blocks_error
from litellm.llms.anthropic.pass_through.responses_adapters.handler import preserves_system_instructions
from litellm.llms.anthropic.pass_through.responses_adapters.transformation import (
    LiteLLMAnthropicToResponsesAPIAdapter,
)
from litellm.llms.base_llm.base_utils import BaseTokenCounter
from litellm.llms.openai.common_utils import OpenAIError, get_openai_credentials
from litellm.llms.openai.responses.count_tokens.handler import (
    OpenAICountTokensHandler,
)
from litellm.llms.openai.responses.count_tokens.transformation import (
    OpenAICountTokensConfig,
    ResponsesCountRequestParts,
)
from litellm.llms.openai.workload_identity import (
    OpenAIWorkloadIdentityConfig,
    get_workload_identity_bearer_token,
    openai_static_api_key,
    resolve_openai_workload_identity_config,
)
from litellm.types.utils import CountContextManagement, LlmProviders, TokenCountMessagesFormat, TokenCountResponse
from litellm.utils import responses_input_without_foreign_thought_signatures

# Global handler instance - reuse across all token counting requests
openai_count_tokens_handler: Final = OpenAICountTokensHandler()
_RESPONSES_TOOL_CHOICE: Final[TypeAdapter[JsonValue]] = TypeAdapter(JsonValue)


def _responses_tool_choice(
    messages_format: TokenCountMessagesFormat, count_options: Mapping[str, JsonValue], drops_params: bool
) -> JsonValue | ChatCountTranslationError:
    match messages_format:
        case "anthropic":
            match counted_tool_choice(count_options.get("tool_choice"), drops_params):
                case ChatCountTranslationError() | None as unsent:
                    return unsent
                case anthropic_choice:
                    return _RESPONSES_TOOL_CHOICE.validate_python(
                        LiteLLMAnthropicToResponsesAPIAdapter.translate_tool_choice_to_responses_api(anthropic_choice)
                    )
        case "openai":
            return None
        case _:
            assert_never(messages_format)


def _workload_identity_config(
    litellm_params: Mapping[str, object],
) -> OpenAIWorkloadIdentityConfig | OpenAIError | None:
    api_base: Final = litellm_params.get("api_base")
    try:
        return resolve_openai_workload_identity_config(
            api_key=None,
            api_base=api_base if isinstance(api_base, str) else None,
            litellm_params=litellm_params,
        )
    except OpenAIError as e:
        return e


class OpenAITokenCounter(BaseTokenCounter):
    """Token counter implementation for OpenAI provider using the Responses API."""

    def should_use_token_counting_api(
        self,
        custom_llm_provider: str | None = None,
    ) -> bool:
        return custom_llm_provider == LlmProviders.OPENAI.value

    @staticmethod
    def _system_instructions(system: object) -> str | None:
        if system is None or isinstance(system, str):
            return system
        return LiteLLMAnthropicToResponsesAPIAdapter.system_blocks_to_instructions(system) or None

    @staticmethod
    def _responses_request_parts(
        model_to_use: str,
        messages: Sequence[Mapping[str, object]],
        tools: Sequence[Mapping[str, object]] | None,
        system: object,
        messages_format: TokenCountMessagesFormat,
        output_format: JsonValue,
        request_params: Mapping[str, object],
    ) -> ResponsesCountRequestParts:
        match messages_format:
            case "anthropic":
                return OpenAICountTokensConfig.anthropic_messages_to_responses_input(
                    model=model_to_use,
                    messages=messages,
                    system=system,
                    tools=tools,
                    output_format=output_format,
                    preserve_system_instructions=preserves_system_instructions(request_params),
                )
            case "openai":
                input_items, instructions = OpenAICountTokensConfig.messages_to_responses_input(
                    [dict(message) for message in messages]
                )
                fallback_instructions: Final = OpenAITokenCounter._system_instructions(system)
                return OpenAICountTokensConfig.count_request_parts(
                    responses_input_without_foreign_thought_signatures(
                        input_items, model_to_use, LlmProviders.OPENAI.value
                    ),
                    instructions if instructions is not None else fallback_instructions,
                    tools,
                )
            case _:
                assert_never(messages_format)

    async def count_tokens(
        self,
        model_to_use: str,
        messages: list[dict[str, object]] | None,
        contents: list[dict[str, object]] | None,
        deployment: dict[str, Any] | None = None,
        request_model: str = "",
        tools: list[dict[str, object]] | None = None,
        system: object = None,
        messages_format: TokenCountMessagesFormat = "openai",
        output_format: JsonValue = None,
        context_management: CountContextManagement | None = None,
        count_options: Mapping[str, JsonValue] = MappingProxyType({}),
    ) -> TokenCountResponse | None:
        """
        Count tokens using OpenAI's Responses API /input_tokens endpoint.
        """
        if not messages:
            return None

        drops_params: Final = deployment_drops_params(deployment)
        malformed_error: Final = (
            OpenAICountTokensConfig.malformed_anthropic_messages_error(messages)
            if messages_format == "anthropic"
            else None
        )
        request_error: Final = malformed_error or unconvertible_blocks_error(messages, messages_format)
        if request_error is not None:
            return TokenCountResponse(
                total_tokens=0,
                request_model=request_model,
                model_used=model_to_use,
                tokenizer_type="openai_api",
                error=True,
                error_message=request_error,
                status_code=400,
                rejected_before_provider_call=True,
            )
        tool_choice: Final = _responses_tool_choice(messages_format, count_options, drops_params)
        if isinstance(tool_choice, ChatCountTranslationError):
            return tool_choice.response(request_model, model_to_use, "openai_api")

        deployment = deployment or {}
        litellm_params: Final = deployment.get("litellm_params", {})

        credentials: Final = get_openai_credentials(
            api_base=litellm_params.get("api_base"), api_key=litellm_params.get("api_key")
        )
        credential: Final = openai_static_api_key(credentials.api_key) or _workload_identity_config(litellm_params)

        if isinstance(credential, OpenAIError):
            return TokenCountResponse(
                total_tokens=0,
                request_model=request_model,
                model_used=model_to_use,
                tokenizer_type="openai_api",
                error=True,
                error_message=credential.message,
                status_code=credential.status_code,
            )

        if credential is None:
            return TokenCountResponse(
                total_tokens=0,
                request_model=request_model,
                model_used=model_to_use,
                tokenizer_type="openai_api",
                error=True,
                error_message=(
                    f"No OpenAI API key is set for model {request_model or model_to_use}, so tokens can't be "
                    "counted. Set api_key or workload identity on the deployment, or OPENAI_API_KEY in the proxy "
                    "environment."
                ),
                status_code=401,
            )

        api_base: Final = credentials.api_base

        input_items, instructions, counted_tools, text = self._responses_request_parts(
            model_to_use=model_to_use,
            messages=messages,
            tools=tools,
            system=system,
            messages_format=messages_format,
            output_format=output_format,
            request_params=as_str_mapping(litellm_params) or {},
        )

        # If no input items were produced (e.g., system-only messages), fall back to local counting
        if not input_items:
            return None

        try:
            api_key: Final = (
                credential
                if isinstance(credential, str)
                else await asyncify(get_workload_identity_bearer_token)(credential)
            )
            result: Final = await openai_count_tokens_handler.handle_count_tokens_request(
                model=model_to_use,
                input=input_items,
                api_key=api_key,
                api_base=api_base,
                tools=counted_tools,
                instructions=instructions,
                text=text,
                tool_choice=tool_choice if counted_tools or not drops_params else None,
            )

            if result is not None:
                return TokenCountResponse.model_validate(
                    {
                        "total_tokens": result.get("input_tokens", 0),
                        "request_model": request_model,
                        "model_used": model_to_use,
                        "tokenizer_type": "openai_api",
                        "original_response": result,
                    }
                )
        except OpenAIError as e:
            verbose_logger.warning("OpenAI CountTokens API error: status=%s, message=%s", e.status_code, e.message)
            return TokenCountResponse(
                total_tokens=0,
                request_model=request_model,
                model_used=model_to_use,
                tokenizer_type="openai_api",
                error=True,
                error_message=e.message,
                status_code=e.status_code,
            )
        except openai.AuthenticationError as e:
            verbose_logger.warning("OpenAI workload identity token exchange failed: %s", e.message)
            return TokenCountResponse(
                total_tokens=0,
                request_model=request_model,
                model_used=model_to_use,
                tokenizer_type="openai_api",
                error=True,
                error_message=e.message,
                status_code=401,
            )
        except Exception as e:
            verbose_logger.warning("Error calling OpenAI CountTokens API: %s", e)
            return TokenCountResponse(
                total_tokens=0,
                request_model=request_model,
                model_used=model_to_use,
                tokenizer_type="openai_api",
                error=True,
                error_message=str(e),
                status_code=500,
            )

        return None
