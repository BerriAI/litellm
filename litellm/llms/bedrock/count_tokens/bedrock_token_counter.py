"""
Bedrock Token Counter implementation using the CountTokens API.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from itertools import chain
from types import MappingProxyType
from typing import TYPE_CHECKING, Final, TypeAlias

from pydantic import JsonValue, TypeAdapter
from typing_extensions import assert_never

import litellm
from litellm._logging import CALLER_ERROR_LOG_EXTRA, verbose_logger
from litellm.constants import RESPONSE_FORMAT_TOOL_NAME
from litellm.litellm_core_utils.asyncify import asyncify
from litellm.litellm_core_utils.core_helpers import as_str_mapping, drops_unsupported_params
from litellm.litellm_core_utils.prompt_templates.factory import bedrock_tool_blocks
from litellm.litellm_core_utils.tool_fields import drop_policy
from litellm.llms.anthropic.chat.transformation import AnthropicConfig
from litellm.llms.anthropic.common_utils import (
    AnthropicModelInfo,
    is_claude_strict_tools_rejection,
    tools_without_strict,
    without_unrendered_blocks,
)
from litellm.llms.anthropic.count_tokens.transformation import (
    ChatCountTranslationError,
    anthropic_count_fields,
    max_output_tokens,
    messages_count_options,
)
from litellm.llms.anthropic.messages.utils import anthropic_tool_choice_to_send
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
from litellm.types.llms.anthropic import ANTHROPIC_EFFORT_BETA_HEADER
from litellm.types.utils import (
    CountContextManagement,
    LiteLLMPydanticObjectBase,
    LlmProviders,
    TokenCountMessagesFormat,
    TokenCountResponse,
)
from litellm.utils import thinking_param_needs_replayed_thinking_blocks

if TYPE_CHECKING:
    from litellm.llms.anthropic.messages.native.transformation import AnthropicMessagesConfig

RUNTIME_TOKENIZER_TYPE: Final = "bedrock_api"
MANTLE_TOKENIZER_TYPE: Final = "bedrock_mantle_api"
_RUNTIME_FALLBACK_STATUSES: Final = frozenset({400, 404})
_MODEL_INFO: Final = TypeAdapter(dict[str, object])
_NO_OPTIONS: Final[Mapping[str, JsonValue]] = MappingProxyType({})
_COUNTED_MESSAGES: Final = TypeAdapter(list[dict[str, JsonValue]])
_JSON_OBJECT: Final = TypeAdapter(dict[str, JsonValue])
_TOOLS: Final = TypeAdapter(tuple[dict[str, object], ...])
_CHAT_TURNS: Final = TypeAdapter(tuple[dict[str, object], ...])
_FORCED_JSON_TOOL_CHOICE: Final[Mapping[str, JsonValue]] = MappingProxyType(
    {"type": "tool", "name": RESPONSE_FORMAT_TOOL_NAME}
)
_CONVERSE_FORCED_JSON_TOOL_CHOICE: Final[Mapping[str, JsonValue]] = MappingProxyType(
    {"tool": {"name": RESPONSE_FORMAT_TOOL_NAME}}
)
_CONVERSE_COUNTED_PARAMS: Final = ("response_format", "tool_choice", "reasoning_effort", "thinking", "output_config")
_CONVERSE_COUNTED_FIELDS: Final = ("thinking", "output_config", "anthropic_beta")
_RUNTIME_COUNTED_THINKING_KEYS: Final = frozenset({"type", "budget_tokens"})
_RUNTIME_COUNTED_BETAS: Final = frozenset({ANTHROPIC_EFFORT_BETA_HEADER})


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
    answered_by_provider: bool = False


CountTokensOutcome = CountedTokens | CountTokensFailure


@dataclass(frozen=True, slots=True)
class _ConverseBridge:
    model: str
    config: "litellm.AmazonConverseConfig"


@dataclass(frozen=True, slots=True)
class _NativeOutput:
    format: Mapping[str, JsonValue]


@dataclass(frozen=True, slots=True)
class _JsonTool:
    tool: Mapping[str, JsonValue]
    forced: bool


_ConverseStructuredOutput: TypeAlias = _NativeOutput | _JsonTool | None


@dataclass(frozen=True, slots=True)
class _ConverseSends:
    structured_output: _ConverseStructuredOutput
    tool_choice: Mapping[str, JsonValue] | None
    fields: Mapping[str, JsonValue]


@dataclass(frozen=True, slots=True)
class _CountRequests:
    runtime: Mapping[str, object]
    mantle: Mapping[str, object]
    carries_fields: bool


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


def _messages_bridged_through_converse(litellm_params: Mapping[str, object]) -> _ConverseBridge | None:
    route: Final = _deployment_route(litellm_params)
    if route is None or litellm.ProviderConfigManager.get_provider_anthropic_messages_config(*route) is not None:
        return None
    chat_config: Final = litellm.ProviderConfigManager.get_provider_chat_config(*route)
    return (
        _ConverseBridge(model=route[0], config=chat_config)
        if isinstance(chat_config, litellm.AmazonConverseConfig)
        else None
    )


def _inference_capability_model(litellm_params: Mapping[str, object], counted_model: str) -> str:
    deployment_model: Final = litellm_params.get("model")
    return bedrock_capability_model(
        strip_bedrock_routing_prefix(deployment_model) if isinstance(deployment_model, str) else counted_model,
        litellm_params.get("base_model"),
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


def _structured_output_converse_sends(mapped: Mapping[str, object], model: str) -> _ConverseStructuredOutput:
    tools: Final = mapped.get("tools")
    converse_tools: Final = bedrock_tool_blocks(_TOOLS.validate_python(tools), model) if tools else ()
    match mapped, converse_tools:
        case {"outputConfig": {"textFormat": {"structure": {"jsonSchema": {"schema": str(schema)}}}}}, _:
            return _NativeOutput(format={"type": "json_schema", "schema": _JSON_OBJECT.validate_json(schema)})
        case _, ({"toolSpec": {"name": str(name), "description": str(description), "inputSchema": {"json": schema}}},):
            return _JsonTool(
                tool={"name": name, "description": description, "input_schema": _JSON_OBJECT.validate_python(schema)},
                forced=mapped.get("tool_choice") == _CONVERSE_FORCED_JSON_TOOL_CHOICE,
            )
        case _:
            return None


def _anthropic_tool_choice(tool_choice: object) -> Mapping[str, JsonValue] | None:
    match tool_choice:
        case {"auto": dict()}:
            return MappingProxyType({"type": "auto"})
        case {"any": dict()}:
            return MappingProxyType({"type": "any"})
        case {"tool": {"name": str(name)}} if name != RESPONSE_FORMAT_TOOL_NAME:
            return MappingProxyType({"type": "tool", "name": name})
        case _:
            return None


def _bridge_params(
    bridge: _ConverseBridge, model_info: Mapping[str, object] | None, litellm_params: Mapping[str, object]
) -> Mapping[str, object]:
    return MappingProxyType(
        {
            **litellm_params,
            "model": bridge.model,
            "custom_llm_provider": LlmProviders.BEDROCK.value,
            "model_info": model_info,
        }
    )


def _inference_chat_turns(
    bridge_params: Mapping[str, object],
    messages: Sequence[Mapping[str, object]],
    count_options: Mapping[str, JsonValue],
    output_format: Mapping[str, JsonValue] | None,
) -> Sequence[Mapping[str, object]] | None:
    from litellm.llms.anthropic.messages.adapters.handler import LiteLLMMessagesToCompletionTransformationHandler

    chat_request: Final = LiteLLMMessagesToCompletionTransformationHandler.chat_completion_kwargs(
        bridge_params, None, count_options, output_format, messages=messages
    )
    return None if chat_request is None else _CHAT_TURNS.validate_python(chat_request.get("messages"))


def _translated_converse_sends(
    bridge: _ConverseBridge,
    capability_model: str,
    messages: Sequence[Mapping[str, object]],
    count_options: Mapping[str, JsonValue],
    output_format: JsonValue,
    model_info: Mapping[str, object] | None,
    litellm_params: Mapping[str, object],
    drop_params: bool,
) -> _ConverseSends | ChatCountTranslationError:
    from litellm.llms.anthropic.messages.adapters.handler import LiteLLMMessagesToCompletionTransformationHandler

    bridge_params: Final = _bridge_params(bridge, model_info, litellm_params)
    requested_format: Final = output_format if isinstance(output_format, dict) else None
    dropped: Final = drop_policy(litellm_params).additional_drop_params
    counted_params: Final = tuple(name for name in _CONVERSE_COUNTED_PARAMS if name not in dropped)
    try:
        anthropic_tool_choice_to_send(
            as_str_mapping(count_options.get("tool_choice")),
            dropped="tool_choice" in dropped,
            model=capability_model,
            llm_provider=LlmProviders.BEDROCK.value,
        )
        chat_request: Final = LiteLLMMessagesToCompletionTransformationHandler.chat_completion_kwargs(
            bridge_params, None, count_options, requested_format
        )
        if chat_request is None:
            return ChatCountTranslationError(message="Invalid request for token counting")
        mapped: Final = bridge.config.map_openai_params(  # pyright: ignore[reportUnknownMemberType]  # BaseConfig types non_default_params as a bare dict
            non_default_params={name: chat_request[name] for name in counted_params if name in chat_request},
            optional_params={},
            model=capability_model,
            drop_params=drop_params,
            model_info=model_info,
        )
        additional_fields: Final = _JSON_OBJECT.validate_python(
            bridge.config.additional_model_request_fields(
                mapped,
                capability_model,
                bridge.model,
                model_info,
                litellm_params,
                drop_params,
                (
                    _inference_chat_turns(bridge_params, messages, count_options, requested_format)
                    if litellm.modify_params and thinking_param_needs_replayed_thinking_blocks(mapped.get("thinking"))
                    else None
                ),
            )
        )
        return _ConverseSends(
            structured_output=_structured_output_converse_sends(mapped, capability_model),
            tool_choice=_anthropic_tool_choice(mapped.get("tool_choice")),
            fields=MappingProxyType(
                {name: additional_fields[name] for name in _CONVERSE_COUNTED_FIELDS if name in additional_fields}
            ),
        )
    except (AttributeError, KeyError, TypeError, ValueError, litellm.BadRequestError) as e:
        return ChatCountTranslationError(message=f"Invalid request for token counting: {e}")


def _anthropic_tool(block: Mapping[str, object]) -> Mapping[str, JsonValue] | None:
    match _JSON_OBJECT.validate_python(block):
        case {"toolSpec": {"name": str(name), "inputSchema": {"json": schema}} as spec}:
            return MappingProxyType(
                {
                    "name": name,
                    **{field: spec[field] for field in ("description", "strict") if field in spec},
                    "input_schema": schema,
                }
            )
        case _:
            return None


def _converse_tools_as_sent(
    bridge: _ConverseBridge,
    capability_model: str,
    tools: Sequence[Mapping[str, object]],
    model_info: Mapping[str, object] | None,
    litellm_params: Mapping[str, object],
) -> tuple[Mapping[str, object], ...] | None:
    from litellm.llms.anthropic.messages.adapters.handler import LiteLLMMessagesToCompletionTransformationHandler

    try:
        chat_request: Final = LiteLLMMessagesToCompletionTransformationHandler.chat_completion_kwargs(
            _bridge_params(bridge, model_info, litellm_params), tools, _NO_OPTIONS, None
        )
        if chat_request is None:
            return None
        tool_blocks, computer_use_tools = bridge.config.tools_as_sent(
            _TOOLS.validate_python(chat_request.get("tools") or ()),
            capability_model,
            bridge.model,
            model_info,
            litellm_params,
            drops_unsupported_params(litellm_params.get("drop_params")),
        )
        counted_tool_blocks: Final = tuple(filter(None, map(_anthropic_tool, tool_blocks)))
        return (*counted_tool_blocks, *_TOOLS.validate_python(computer_use_tools))
    except (AttributeError, KeyError, TypeError, ValueError, litellm.BadRequestError):
        return None


def _converse_sends(
    bridge: _ConverseBridge,
    capability_model: str,
    messages: Sequence[Mapping[str, object]],
    count_options: Mapping[str, JsonValue],
    output_format: JsonValue,
    model_info: Mapping[str, object] | None,
    litellm_params: Mapping[str, object],
) -> _ConverseSends | ChatCountTranslationError | None:
    drop_params: Final = drops_unsupported_params(litellm_params.get("drop_params"))
    match _translated_converse_sends(
        bridge, capability_model, messages, count_options, output_format, model_info, litellm_params, drop_params
    ):
        case _ConverseSends() as sends:
            return sends
        case ChatCountTranslationError() as error if output_format is not None and not drop_params:
            return error
        case _ if output_format is not None:
            without_format: Final = _translated_converse_sends(
                bridge,
                capability_model,
                messages,
                _without_output_format(count_options),
                None,
                model_info,
                litellm_params,
                drop_params,
            )
            return without_format if isinstance(without_format, _ConverseSends) else None
        case _:
            return None


def _inference_output_format(output_format: JsonValue, options: Mapping[str, JsonValue]) -> JsonValue:
    if isinstance(output_format, dict):
        return output_format
    output_config: Final = options.get("output_config")
    return output_config.get("format") if isinstance(output_config, dict) else None


def _without_output_format(options: Mapping[str, JsonValue]) -> Mapping[str, JsonValue]:
    output_config: Final = options.get("output_config")
    if not isinstance(output_config, dict) or "format" not in output_config:
        return options
    kept_config: Final = {key: value for key, value in output_config.items() if key != "format"}
    other_options: Final = {key: value for key, value in options.items() if key != "output_config"}
    return MappingProxyType({**other_options, **({"output_config": kept_config} if kept_config else {})})


def _with_structured_output(
    options: Mapping[str, JsonValue], structured_output: _ConverseStructuredOutput
) -> Mapping[str, JsonValue]:
    match structured_output:
        case _NativeOutput(format=output_format):
            output_config: Final = options.get("output_config")
            return MappingProxyType(
                {
                    **options,
                    "output_config": {
                        **(output_config if isinstance(output_config, dict) else {}),
                        "format": dict(output_format),
                    },
                }
            )
        case _JsonTool(forced=True):
            return MappingProxyType({**options, "tool_choice": dict(_FORCED_JSON_TOOL_CHOICE)})
        case _JsonTool() | None:
            return options


def _with_json_tool(
    tools: Sequence[Mapping[str, object]] | None, structured_output: _ConverseStructuredOutput
) -> Sequence[Mapping[str, object]] | None:
    match structured_output:
        case _JsonTool(tool=tool):
            return (tool, *(tools or ()))
        case _NativeOutput() | None:
            return tools


def _bridged_mantle_options(
    options: Mapping[str, JsonValue], sends: _ConverseSends | None, tools: Sequence[Mapping[str, object]] | None
) -> Mapping[str, JsonValue]:
    if sends is None:
        return options
    sends_tool_choice: Final = any("type" not in tool for tool in tools or ())
    return MappingProxyType(
        {
            **{key: value for key, value in options.items() if key not in ("thinking", "tool_choice")},
            **({"tool_choice": dict(sends.tool_choice)} if sends.tool_choice is not None and sends_tool_choice else {}),
        }
    )


def _betas(fields: Mapping[str, JsonValue]) -> tuple[str, ...]:
    betas: Final = fields.get("anthropic_beta")
    return tuple(beta for beta in betas if isinstance(beta, str)) if isinstance(betas, list) else ()


def _with_merged_betas(*field_sets: Mapping[str, JsonValue]) -> Mapping[str, JsonValue]:
    betas: Final = tuple(dict.fromkeys(chain.from_iterable(map(_betas, field_sets))))
    merged: Final = dict(chain.from_iterable(fields.items() for fields in field_sets))
    return MappingProxyType({**merged, "anthropic_beta": list(betas)} if betas else merged)


def _thinking_budget(thinking: JsonValue) -> int:
    match thinking:
        case {"budget_tokens": int(budget)}:
            return budget
        case _:
            return 0


def _runtime_max_tokens(fields: Mapping[str, JsonValue], capability_model: str) -> Mapping[str, JsonValue]:
    if "thinking" not in fields:
        return _NO_OPTIONS
    return MappingProxyType(
        {
            "max_tokens": max(
                max_output_tokens(capability_model, LlmProviders.BEDROCK.value),
                _thinking_budget(fields["thinking"]) + 1,
            )
        }
    )


def _runtime_thinking(thinking: JsonValue) -> JsonValue:
    match thinking:
        case {"type": "adaptive"}:
            return None
        case dict():
            return {key: value for key, value in thinking.items() if key in _RUNTIME_COUNTED_THINKING_KEYS}
        case _:
            return thinking


def _supports_between_tools_thinking(model: str) -> bool:
    return AnthropicModelInfo.supports_model_capability(
        model, "supports_between_tools_thinking", LlmProviders.BEDROCK.value
    )


def _with_count_model_thinking(
    fields: Mapping[str, JsonValue], count_model: str, inference_model: str
) -> Mapping[str, JsonValue]:
    match fields.get("thinking"):
        case {"type": "between_tools"} if _supports_between_tools_thinking(
            inference_model
        ) and not _supports_between_tools_thinking(count_model):
            return MappingProxyType({**fields, "thinking": {"type": "disabled"}})
        case _:
            return fields


def _runtime_counted_fields(fields: Mapping[str, JsonValue]) -> Mapping[str, JsonValue]:
    betas: Final = tuple(beta for beta in _betas(fields) if beta in _RUNTIME_COUNTED_BETAS)
    thinking: Final = _runtime_thinking(fields.get("thinking"))
    output_config: Final = fields.get("output_config")
    kept_config: Final = (
        {key: value for key, value in output_config.items() if key != "effort"}
        if isinstance(output_config, dict) and ANTHROPIC_EFFORT_BETA_HEADER not in betas
        else output_config
    )
    return MappingProxyType(
        {
            **({"thinking": thinking} if thinking is not None else {}),
            **({"output_config": kept_config} if kept_config else {}),
            **({"anthropic_beta": list(betas)} if betas else {}),
        }
    )


def _provider_failed_to_count(outcome: CountTokensOutcome) -> bool:
    return isinstance(outcome, CountTokensFailure) and outcome.answered_by_provider and outcome.status_code == 500


def _is_strict_tools_rejection(outcome: CountTokensOutcome) -> bool:
    return isinstance(outcome, CountTokensFailure) and is_claude_strict_tools_rejection(
        outcome.status_code, outcome.message
    )


def _runtime_rejected_claude_model(outcome: CountTokensOutcome, resolved_model: str) -> bool:
    return (
        isinstance(outcome, CountTokensFailure)
        and not outcome.rejected_before_provider_call
        and outcome.status_code in _RUNTIME_FALLBACK_STATUSES
        and is_mantle_claude_model(resolved_model)
    )


def _mantle_retry_outcome(
    runtime: CountTokensOutcome, mantle: CountTokensOutcome, carried_fields: bool
) -> CountTokensOutcome:
    match runtime, mantle:
        case CountTokensFailure(status_code=400), CountTokensFailure(status_code=404) if carried_fields:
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
    ) -> None:
        self._runtime_handler: Final = runtime_handler or BedrockCountTokensHandler()
        self._mantle_handler: Final = mantle_handler or BedrockMantleCountTokensHandler()
        self._client: Final = client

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
            return CountTokensFailure(
                status_code=e.status_code,
                message=e.message,
                tokenizer_type=tokenizer_type,
                answered_by_provider=not e.status_code_is_synthesized,
            )
        except Exception as e:
            verbose_logger.debug("Error calling %s CountTokens API: %s", tokenizer_type, e)
            return CountTokensFailure(status_code=500, message=str(e), tokenizer_type=tokenizer_type)
        return CountedTokens(input_tokens=reply.input_tokens, original_response=result, tokenizer_type=tokenizer_type)

    async def _count_primary(
        self,
        use_mantle: bool,
        requests: _CountRequests,
        litellm_params: Mapping[str, object],
        resolved_model: str,
    ) -> CountTokensOutcome:
        return (
            await self._count_with(
                self._mantle_handler, MANTLE_TOKENIZER_TYPE, requests.mantle, litellm_params, resolved_model
            )
            if use_mantle
            else await self._count_with(
                self._runtime_handler,
                RUNTIME_TOKENIZER_TYPE,
                requests.runtime,
                _runtime_count_params(litellm_params),
                resolved_model,
            )
        )

    async def _with_mantle_retry(
        self,
        use_mantle: bool,
        requests: _CountRequests,
        primary: CountTokensOutcome,
        litellm_params: Mapping[str, object],
        resolved_model: str,
    ) -> CountTokensOutcome:
        if use_mantle or not _runtime_rejected_claude_model(primary, resolved_model):
            return primary
        return _mantle_retry_outcome(
            primary,
            await self._count_with(
                self._mantle_handler, MANTLE_TOKENIZER_TYPE, requests.mantle, litellm_params, resolved_model
            ),
            carried_fields=requests.carries_fields,
        )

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
        claude: Final = is_mantle_claude_model(resolved_model)
        capability_model: Final = _inference_capability_model(litellm_params, counted_model)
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
                tools,
                chat_params,
                capability_model,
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
                tools,
                messages_format,
                chat_config or AnthropicConfig(),
                chat_params,
                messages_are_converse_turns=converse_config is not None,
                translate_contentless_turns=chat_config is not None,
            )
            if claude
            else None
        )
        if isinstance(translated, ChatCountTranslationError):
            return translated.response(request_model, model_to_use, primary_tokenizer)
        converse_bridge: Final = (
            _messages_bridged_through_converse(litellm_params) if claude and messages_format == "anthropic" else None
        )
        converse_sends: Final = (
            await asyncify(_converse_sends)(
                converse_bridge,
                capability_model,
                rendered_messages,
                count_options,
                _inference_output_format(output_format, count_options),
                _deployment_model_info(deployment),
                litellm_params,
            )
            if converse_bridge is not None
            else None
        )
        if isinstance(converse_sends, ChatCountTranslationError):
            return converse_sends.response(request_model, model_to_use, primary_tokenizer)
        structured_output: Final = None if converse_sends is None else converse_sends.structured_output
        converse_fields: Final = _NO_OPTIONS if converse_sends is None else converse_sends.fields
        options: Final[Mapping[str, JsonValue] | ChatCountTranslationError] = (
            translated.options
            if translated is not None
            else await asyncify(messages_count_options)(
                _claude_messages_translator(litellm_params),
                counted_model,
                _COUNTED_MESSAGES.validate_python(rendered_messages),
                count_options if converse_bridge is None else _without_output_format(count_options),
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
        bridged_tools: Final = (
            await asyncify(_converse_tools_as_sent)(
                converse_bridge, capability_model, tools, _deployment_model_info(deployment), litellm_params
            )
            if converse_bridge is not None and converse_sends is not None and tools
            else None
        )
        counted_tools: Final = (
            (tools if translated is None else translated.tools) if bridged_tools is None else bridged_tools
        )
        counted_system: Final = system if translated is None else translated.system
        counts_anthropic_tool_types: Final = bridged_tools is not None and any("type" in tool for tool in bridged_tools)

        runtime_fields: Final = _runtime_counted_fields(
            _with_count_model_thinking(converse_fields, resolved_model, capability_model)
        )

        def count_requests(
            sent_output: _ConverseStructuredOutput, tools: Sequence[Mapping[str, object]] | None
        ) -> _CountRequests:
            sent_tools: Final = _with_json_tool(tools, sent_output)
            invoke_fields: Final = _with_merged_betas(
                native_context_management,
                _with_structured_output(runtime_fields, sent_output),
                _runtime_max_tokens(runtime_fields, capability_model),
            )
            runtime_request: Final = {
                **_request_data(
                    model_to_use,
                    (
                        tuple(map(_invoke_model_message, counted_messages))
                        if invoke_fields or counts_anthropic_tool_types
                        else counted_messages
                    ),
                    sent_tools,
                    counted_system,
                ),
                **invoke_fields,
            }
            return _CountRequests(
                runtime=runtime_request,
                mantle={
                    **runtime_request,
                    **_with_structured_output(
                        _with_count_model_thinking(
                            {**_bridged_mantle_options(options, converse_sends, sent_tools), **converse_fields},
                            resolved_model,
                            capability_model,
                        ),
                        sent_output,
                    ),
                },
                carries_fields=bool(invoke_fields) or counts_anthropic_tool_types,
            )

        requests: Final = count_requests(structured_output, counted_tools)
        counted_with_output: Final = await self._count_primary(use_mantle, requests, litellm_params, resolved_model)
        output_failed: Final = structured_output is not None and _provider_failed_to_count(counted_with_output)
        if output_failed:
            verbose_logger.warning(
                "Bedrock could not count the structured output for %s, so the count leaves it out", resolved_model
            )
        sent_output: Final = None if output_failed else structured_output
        sent: Final = count_requests(sent_output, counted_tools) if output_failed else requests
        primary: Final = (
            await self._count_primary(use_mantle, sent, litellm_params, resolved_model)
            if output_failed
            else counted_with_output
        )
        strict_free_tools: Final = (
            tools_without_strict(counted_tools)
            if converse_bridge is not None and drops_unsupported_params(litellm_params.get("drop_params"))
            else None
        )
        strict_free: Final = None if strict_free_tools is None else count_requests(sent_output, strict_free_tools.tools)
        recounted: Final = (
            await self._count_primary(use_mantle, strict_free, litellm_params, resolved_model)
            if strict_free is not None and _is_strict_tools_rejection(primary)
            else None
        )
        counted: Final = (
            await self._with_mantle_retry(use_mantle, sent, primary, litellm_params, resolved_model)
            if recounted is None or strict_free is None
            else await self._with_mantle_retry(use_mantle, strict_free, recounted, litellm_params, resolved_model)
        )
        outcome: Final = (
            await self._with_mantle_retry(
                use_mantle,
                strict_free,
                await self._count_primary(use_mantle, strict_free, litellm_params, resolved_model),
                litellm_params,
                resolved_model,
            )
            if strict_free is not None and recounted is None and _is_strict_tools_rejection(counted)
            else counted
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
