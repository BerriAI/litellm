"""
Bedrock Token Counter implementation using the CountTokens API.
"""

import sys
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import TYPE_CHECKING, Final

from pydantic import JsonValue, TypeAdapter
from typing_extensions import assert_never

import litellm
from litellm._logging import CALLER_ERROR_LOG_EXTRA, verbose_logger
from litellm.exceptions import BadRequestError
from litellm.litellm_core_utils.asyncify import asyncify
from litellm.litellm_core_utils.core_helpers import drops_unsupported_params
from litellm.litellm_core_utils.tool_fields import tool_params_without_hosted_mcp
from litellm.llms.anthropic.chat.transformation import AnthropicConfig
from litellm.llms.anthropic.common_utils import (
    without_unrendered_blocks,
)
from litellm.llms.anthropic.count_tokens.transformation import (
    ChatCountTranslationError,
    anthropic_count_fields,
    messages_count_options,
)
from litellm.llms.base_llm.base_utils import BaseTokenCounter, deployment_litellm_params
from litellm.llms.base_llm.chat.transformation import BaseConfig
from litellm.llms.bedrock.common_utils import (
    BedrockError,
    bedrock_capability_model,
    get_bedrock_base_model,
    is_bedrock_mantle_route,
    strip_bedrock_routing_prefix,
)
from litellm.llms.bedrock.count_tokens.handler import (
    BedrockCountTokensCredentialsError,
    BedrockCountTokensHandler,
    BedrockCountTokensRequestError,
    is_caller_refusal,
)
from litellm.llms.bedrock.count_tokens.mantle_handler import BedrockMantleCountTokensHandler
from litellm.llms.bedrock.count_tokens.transformation import invoke_context_management
from litellm.llms.bedrock_mantle.common_utils import is_bedrock_mantle_deployment, is_mantle_claude_model
from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler
from litellm.responses.mcp.tool_precheck import names_gateway_explicitly, proxy_path_mcp_name
from litellm.types.utils import (
    CountContextManagement,
    LiteLLMPydanticObjectBase,
    LlmProviders,
    TokenCountMessagesFormat,
    TokenCountResponse,
)

if TYPE_CHECKING:
    from litellm.llms.anthropic.messages.native.transformation import AnthropicMessagesConfig

RUNTIME_TOKENIZER_TYPE: Final = "bedrock_api"
MANTLE_TOKENIZER_TYPE: Final = "bedrock_mantle_api"
_RUNTIME_FALLBACK_STATUSES: Final = frozenset({400, 404})
_MODEL_INFO: Final = TypeAdapter(dict[str, object])
_NO_OPTIONS: Final[Mapping[str, JsonValue]] = MappingProxyType({})
_COUNTED_MESSAGES: Final = TypeAdapter(list[dict[str, JsonValue]])
_SENT_TOOL_PARAMS: Final = TypeAdapter(dict[str, object])
_SENT_TOOLS: Final = TypeAdapter(tuple[Mapping[str, object], ...])
_SENT_CHAT_PARAMS: Final = TypeAdapter(Mapping[str, JsonValue])


class _CountTokensReply(LiteLLMPydanticObjectBase):
    input_tokens: int


@dataclass(frozen=True, slots=True)
class CountedTokens:
    input_tokens: int
    original_response: Mapping[str, object]
    tokenizer_type: str


@dataclass(frozen=True, slots=True)
class CountTokensFailure:
    status_code: int
    message: str
    tokenizer_type: str
    rejected_before_provider_call: bool = False
    invalid_request: bool = False


CountTokensOutcome = CountedTokens | CountTokensFailure


@dataclass(frozen=True, slots=True)
class _InferenceToolParams:
    tools: Sequence[Mapping[str, object]] | None
    chat_params: Mapping[str, JsonValue]


def _deployment_route(litellm_params: Mapping[str, object]) -> tuple[str, LlmProviders] | None:
    deployment_model: Final = litellm_params.get("model")
    if not isinstance(deployment_model, str):
        return None
    provider_hint: Final = litellm_params.get("custom_llm_provider")
    model, provider, _, _ = litellm.get_llm_provider(
        model=deployment_model, custom_llm_provider=provider_hint if isinstance(provider_hint, str) else None
    )
    return model, LlmProviders(provider)


def _deployment_chat_config(litellm_params: Mapping[str, object]) -> BaseConfig | None:
    route: Final = _deployment_route(litellm_params)
    return None if route is None else litellm.ProviderConfigManager.get_provider_chat_config(*route)


def _claude_messages_translator(litellm_params: Mapping[str, object]) -> "AnthropicMessagesConfig":
    from litellm.llms.anthropic.messages.native.transformation import AnthropicMessagesConfig
    from litellm.llms.bedrock.messages.invoke_transformations.anthropic_claude_transformation import (
        AmazonAnthropicClaudeMessagesConfig,
    )

    route: Final = _deployment_route(litellm_params)
    messages_config: Final = (
        None if route is None else litellm.ProviderConfigManager.get_provider_anthropic_messages_config(*route)
    )
    return (
        messages_config
        if isinstance(messages_config, AnthropicMessagesConfig)
        else AmazonAnthropicClaudeMessagesConfig()
    )


def _inference_capability_model(litellm_params: Mapping[str, object], counted_model: str) -> str:
    deployment_model: Final = litellm_params.get("model")
    return bedrock_capability_model(
        strip_bedrock_routing_prefix(deployment_model) if isinstance(deployment_model, str) else counted_model,
        litellm_params.get("base_model"),
    )


def _is_hosted_mcp(value: object) -> bool:
    match value:
        case {"type": "mcp"}:
            return True
        case _:
            return False


def _sends_hosted_mcp(tools: Sequence[Mapping[str, object]] | None, chat_params: Mapping[str, JsonValue]) -> bool:
    return any(map(_is_hosted_mcp, tools or ())) or _is_hosted_mcp(chat_params.get("tool_choice"))


def _tool_params_inference_sends(
    tools: Sequence[Mapping[str, object]] | None,
    chat_params: Mapping[str, JsonValue],
    litellm_params: Mapping[str, object],
    counted_model: str,
) -> _InferenceToolParams | ChatCountTranslationError:
    route: Final = _deployment_route(litellm_params)
    model, provider = (counted_model, LlmProviders.BEDROCK) if route is None else route
    chat_config: Final = None if route is None else litellm.ProviderConfigManager.get_provider_chat_config(*route)
    sent: Final = _SENT_TOOL_PARAMS.validate_python({**chat_params, "tools": list(tools or ())})
    try:
        kept: Final = tool_params_without_hosted_mcp(
            sent,
            model=model,
            route=provider.value,
            drop_params=drops_unsupported_params(chat_params.get("drop_params"))
            or drops_unsupported_params(litellm_params.get("drop_params")),
            handling="drops" if chat_config is None else chat_config.hosted_mcp_tool_handling(model),
        )
    except BadRequestError as e:
        return ChatCountTranslationError(message=e.message)
    if kept is sent:
        return _InferenceToolParams(tools=tools, chat_params=chat_params)
    return _InferenceToolParams(
        tools=_SENT_TOOLS.validate_python(kept.get("tools") or ()) or None,
        chat_params=_SENT_CHAT_PARAMS.validate_python({name: value for name, value in kept.items() if name != "tools"}),
    )


async def _served_gateway_routes(tools: Sequence[Mapping[str, object]]) -> tuple[bool, ...] | None:
    if "litellm.proxy.proxy_server" not in sys.modules:
        return tuple(map(names_gateway_explicitly, tools))
    from fastapi import HTTPException

    from litellm.responses.mcp.litellm_proxy_mcp_handler import LiteLLM_Proxy_MCP_Handler

    try:
        return await LiteLLM_Proxy_MCP_Handler.routes_through_gateway(tools)
    except HTTPException as e:
        verbose_logger.warning(
            "Token count could not read the MCP gateway catalog, so it refuses its path tools: %s", e
        )
        return None


async def mcp_gateway_routes(
    tools: Sequence[Mapping[str, object]],
    served_routes: Callable[
        [Sequence[Mapping[str, object]]], Awaitable[tuple[bool, ...] | None]
    ] = _served_gateway_routes,
) -> tuple[bool, ...]:
    explicit: Final = tuple(map(names_gateway_explicitly, tools))
    path_names: Final = tuple(proxy_path_mcp_name(tool) is not None for tool in tools)
    if not any(path_names):
        return explicit
    served: Final = await served_routes(tools)
    if served is None:
        return tuple(gateway or path for gateway, path in zip(explicit, path_names))
    return served


def _mcp_gateway_count_refusal(
    tools: Sequence[Mapping[str, object]], routes: Sequence[bool]
) -> ChatCountTranslationError | None:
    servers: Final = tuple(
        f"`{tool.get('server_label') or 'unlabeled'}`" for tool, routed in zip(tools, routes) if routed
    )
    if not servers:
        return None
    return ChatCountTranslationError(
        message=(
            f"LiteLLM cannot count a request that sends the MCP gateway tool {', '.join(servers)} yet, since "
            "counting does not turn a gateway server into the tools inference sends."
        )
    )


def _runtime_count_refusal(tools: Sequence[Mapping[str, object]] | None) -> ChatCountTranslationError | None:
    servers: Final = tuple(
        f"`{tool.get('server_label') or 'unlabeled'}`" for tool in tools or () if _is_hosted_mcp(tool)
    )
    if not servers:
        return None
    return ChatCountTranslationError(
        message=(
            f"LiteLLM cannot count the hosted MCP tool {', '.join(servers)} for this model, since Bedrock's count API "
            "takes no hosted MCP tools."
        )
    )


def _has_role(message: Mapping[str, object]) -> bool:
    return isinstance(message.get("role"), str)


def _deployment_model_info(deployment: Mapping[str, object] | None) -> Mapping[str, object] | None:
    model_info: Final = (deployment or {}).get("model_info")
    return _MODEL_INFO.validate_python(model_info) if isinstance(model_info, dict) else None


def _converse_messages_as_sent(
    converse_config: "litellm.AmazonConverseConfig",
    messages: Sequence[Mapping[str, object]],
    tools: Sequence[Mapping[str, object]] | None,
    chat_params: Mapping[str, JsonValue],
    model: str,
    model_info: Mapping[str, object] | None,
    litellm_params: Mapping[str, object],
) -> tuple[Mapping[str, object], ...] | ChatCountTranslationError:
    try:
        return converse_config.chat_messages_as_sent(messages, tools, chat_params, model, model_info, litellm_params)
    except (AttributeError, KeyError, TypeError, ValueError) as e:
        return ChatCountTranslationError(message=f"Invalid request for token counting: {e}")


def _runtime_rejected_claude_model(outcome: CountTokensOutcome, resolved_model: str) -> bool:
    return (
        isinstance(outcome, CountTokensFailure)
        and not outcome.rejected_before_provider_call
        and outcome.status_code in _RUNTIME_FALLBACK_STATUSES
        and is_mantle_claude_model(resolved_model)
    )


def _mantle_retry_outcome(
    runtime: CountTokensOutcome, mantle: CountTokensOutcome, carried_edits: bool
) -> CountTokensOutcome:
    match runtime, mantle:
        case CountTokensFailure(status_code=400), CountTokensFailure(status_code=404) if carried_edits:
            return runtime
        case _:
            return mantle


def _request_data(
    model: str, messages: Sequence[Mapping[str, object]], tools: Sequence[Mapping[str, object]] | None, system: object
) -> Mapping[str, object]:
    return {
        "model": model,
        "messages": [dict(message) for message in messages],
        **({"tools": [dict(tool) for tool in tools]} if tools else {}),
        **({"system": system} if system else {}),
    }


def _mantle_endpoint_param(litellm_params: Mapping[str, object]) -> str | None:
    deployment_model: Final = litellm_params.get("model")
    if not isinstance(deployment_model, str) or not is_mantle_claude_model(deployment_model):
        return None
    if is_bedrock_mantle_deployment(litellm_params):
        return "api_base"
    if not is_bedrock_mantle_route(deployment_model):
        return None
    return "api_base" if litellm_params.get("api_base") else "aws_bedrock_runtime_endpoint"


def _runtime_count_params(litellm_params: Mapping[str, object]) -> Mapping[str, object]:
    mantle_endpoint: Final = _mantle_endpoint_param(litellm_params)
    if mantle_endpoint is None:
        return litellm_params
    return MappingProxyType({name: value for name, value in litellm_params.items() if name != mantle_endpoint})


def _counts_on_mantle(model_to_use: str, litellm_params: Mapping[str, object]) -> bool:
    if model_to_use.startswith("bedrock_mantle/"):
        return True
    if not is_mantle_claude_model(model_to_use):
        return False
    return is_bedrock_mantle_route(model_to_use) or (
        is_bedrock_mantle_deployment(litellm_params) and not model_to_use.startswith("bedrock/")
    )


def _invoke_model_message(message: Mapping[str, object]) -> Mapping[str, object]:
    content: Final = message.get("content")
    return (
        {**message, "content": [{"type": "text", "text": content}]} if isinstance(content, str) and content else message
    )


class BedrockTokenCounter(BaseTokenCounter):
    """Counts on the configured Bedrock endpoint, with Mantle retry when Runtime rejects a Claude model"""

    def __init__(
        self,
        runtime_handler: BedrockCountTokensHandler | None = None,
        mantle_handler: BedrockMantleCountTokensHandler | None = None,
        client: AsyncHTTPHandler | None = None,
        gateway_routes: Callable[[Sequence[Mapping[str, object]]], Awaitable[tuple[bool, ...]]] = mcp_gateway_routes,
    ) -> None:
        self._runtime_handler: Final = runtime_handler or BedrockCountTokensHandler()
        self._mantle_handler: Final = mantle_handler or BedrockMantleCountTokensHandler()
        self._client: Final = client
        self._gateway_routes: Final = gateway_routes

    def should_use_token_counting_api(
        self,
        custom_llm_provider: str | None = None,
    ) -> bool:
        return custom_llm_provider in (LlmProviders.BEDROCK.value, LlmProviders.BEDROCK_MANTLE.value)

    async def _count_with(
        self,
        handler: BedrockCountTokensHandler | BedrockMantleCountTokensHandler,
        tokenizer_type: str,
        request_data: Mapping[str, object],
        litellm_params: Mapping[str, object],
        resolved_model: str,
    ) -> CountTokensOutcome:
        try:
            result: Final = await handler.handle_count_tokens_request(
                request_data=dict(request_data),
                litellm_params=dict(litellm_params),
                resolved_model=resolved_model,
                client=self._client,
            )
            reply: Final = _CountTokensReply.model_validate(result)
        except (BedrockCountTokensRequestError, BedrockCountTokensCredentialsError) as e:
            return CountTokensFailure(
                status_code=e.status_code,
                message=e.message,
                tokenizer_type=tokenizer_type,
                rejected_before_provider_call=True,
                invalid_request=isinstance(e, BedrockCountTokensRequestError),
            )
        except BedrockError as e:
            verbose_logger.debug(
                "%s CountTokens API error: status=%s, message=%s", tokenizer_type, e.status_code, e.message
            )
            return CountTokensFailure(status_code=e.status_code, message=e.message, tokenizer_type=tokenizer_type)
        except Exception as e:
            verbose_logger.debug("Error calling %s CountTokens API: %s", tokenizer_type, e)
            return CountTokensFailure(status_code=500, message=str(e), tokenizer_type=tokenizer_type)
        return CountedTokens(input_tokens=reply.input_tokens, original_response=result, tokenizer_type=tokenizer_type)

    async def count_tokens(
        self,
        model_to_use: str,
        messages: Sequence[Mapping[str, object]] | None,
        contents: Sequence[Mapping[str, object]] | None,
        deployment: Mapping[str, object] | None = None,
        request_model: str = "",
        tools: Sequence[Mapping[str, object]] | None = None,
        system: object | None = None,
        messages_format: TokenCountMessagesFormat = "anthropic",
        output_format: JsonValue = None,
        context_management: CountContextManagement | None = None,
        chat_params: Mapping[str, JsonValue] = MappingProxyType({}),
        count_options: Mapping[str, JsonValue] = MappingProxyType({}),
    ) -> TokenCountResponse | None:
        if not messages:
            return None
        rendered_messages: Final = without_unrendered_blocks(messages)

        litellm_params: Final = dict(deployment_litellm_params(deployment))
        use_mantle: Final = _counts_on_mantle(model_to_use, litellm_params)
        counted_model: Final = model_to_use.removeprefix("bedrock_mantle/")
        resolved_model: Final = get_bedrock_base_model(counted_model)
        primary_tokenizer: Final = MANTLE_TOKENIZER_TYPE if use_mantle else RUNTIME_TOKENIZER_TYPE
        gateway_refusal: Final = (
            _mcp_gateway_count_refusal(tools, await self._gateway_routes(tools))
            if messages_format == "openai" and tools
            else None
        )
        if gateway_refusal is not None:
            return gateway_refusal.response(request_model, model_to_use, primary_tokenizer)
        sent: Final = (
            await asyncify(_tool_params_inference_sends)(tools, chat_params, litellm_params, counted_model)
            if messages_format == "openai" and _sends_hosted_mcp(tools, chat_params)
            else _InferenceToolParams(tools=tools, chat_params=chat_params)
        )
        if isinstance(sent, ChatCountTranslationError):
            return sent.response(request_model, model_to_use, primary_tokenizer)
        claude: Final = is_mantle_claude_model(resolved_model)
        runtime_refusal: Final = (
            _runtime_count_refusal(sent.tools)
            if messages_format == "openai" and not use_mantle and not claude
            else None
        )
        if runtime_refusal is not None:
            return runtime_refusal.response(request_model, model_to_use, primary_tokenizer)
        deployment_config: Final = _deployment_chat_config(litellm_params) if claude else None
        chat_config: Final = deployment_config if isinstance(deployment_config, AnthropicConfig) else None
        converse_config: Final = (
            deployment_config
            if messages_format == "openai"
            and isinstance(deployment_config, litellm.AmazonConverseConfig)
            and all(map(_has_role, rendered_messages))
            else None
        )
        counted_input: Final = (
            rendered_messages
            if converse_config is None
            else _converse_messages_as_sent(
                converse_config,
                rendered_messages,
                sent.tools,
                sent.chat_params,
                _inference_capability_model(litellm_params, counted_model),
                _deployment_model_info(deployment),
                litellm_params,
            )
        )
        if isinstance(counted_input, ChatCountTranslationError):
            return counted_input.response(request_model, model_to_use, primary_tokenizer)
        translated: Final = (
            await anthropic_count_fields(
                counted_model,
                counted_input,
                system,
                sent.tools,
                messages_format,
                chat_config or AnthropicConfig(),
                sent.chat_params,
                messages_are_converse_turns=converse_config is not None,
                translate_contentless_turns=chat_config is not None,
            )
            if claude
            else None
        )
        if isinstance(translated, ChatCountTranslationError):
            return translated.response(request_model, model_to_use, primary_tokenizer)
        options: Final[Mapping[str, JsonValue] | ChatCountTranslationError] = (
            translated.options
            if translated is not None
            else await asyncify(messages_count_options)(
                _claude_messages_translator(litellm_params),
                counted_model,
                _COUNTED_MESSAGES.validate_python(rendered_messages),
                count_options,
                litellm_params,
            )
            if claude
            else _NO_OPTIONS
        )
        if isinstance(options, ChatCountTranslationError):
            return options.response(request_model, model_to_use, primary_tokenizer)
        native_context_management: Final = invoke_context_management(
            context_management.spec if claude and context_management is not None else None
        )
        counted_messages: Final = counted_input if translated is None else translated.messages
        runtime_request: Final = {
            **_request_data(
                model_to_use,
                tuple(map(_invoke_model_message, counted_messages)) if native_context_management else counted_messages,
                sent.tools if translated is None else translated.tools,
                system if translated is None else translated.system,
            ),
            **native_context_management,
        }
        mantle_request: Final = {**runtime_request, **options}

        primary: Final = (
            await self._count_with(
                self._mantle_handler, primary_tokenizer, mantle_request, litellm_params, resolved_model
            )
            if use_mantle
            else await self._count_with(
                self._runtime_handler,
                primary_tokenizer,
                runtime_request,
                _runtime_count_params(litellm_params),
                resolved_model,
            )
        )
        outcome: Final = (
            _mantle_retry_outcome(
                primary,
                await self._count_with(
                    self._mantle_handler, MANTLE_TOKENIZER_TYPE, mantle_request, litellm_params, resolved_model
                ),
                carried_edits=bool(native_context_management),
            )
            if not use_mantle and _runtime_rejected_claude_model(primary, resolved_model)
            else primary
        )
        match outcome:
            case CountedTokens():
                return TokenCountResponse(
                    total_tokens=outcome.input_tokens,
                    request_model=request_model,
                    model_used=model_to_use,
                    tokenizer_type=outcome.tokenizer_type,
                    original_response=dict(outcome.original_response),
                )
            case CountTokensFailure():
                refused_for_caller: Final = is_caller_refusal(
                    outcome.status_code, outcome.message, outcome.invalid_request
                )
                verbose_logger.warning(
                    "%s CountTokens API error: status=%s, message=%s",
                    outcome.tokenizer_type,
                    outcome.status_code,
                    outcome.message,
                    extra=CALLER_ERROR_LOG_EXTRA if refused_for_caller else None,
                )
                return TokenCountResponse(
                    total_tokens=0,
                    request_model=request_model,
                    model_used=model_to_use,
                    tokenizer_type=outcome.tokenizer_type,
                    error=True,
                    error_message=outcome.message,
                    status_code=outcome.status_code,
                    rejected_before_provider_call=outcome.rejected_before_provider_call,
                )
            case _:
                assert_never(outcome)
