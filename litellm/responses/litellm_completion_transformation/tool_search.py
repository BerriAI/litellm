import hashlib
import json
from collections.abc import Iterable, Iterator, Mapping, Sequence, Set
from dataclasses import dataclass
from itertools import chain
from typing import TYPE_CHECKING, Final, Literal, TypeAlias

from pydantic import ConfigDict, TypeAdapter, ValidationError

from litellm.litellm_core_utils.prompt_templates.mid_conversation_system import is_anthropic_tool_search_use
from litellm.types.llms.anthropic import ANTHROPIC_TOOL_SEARCH_TOOL_TYPES, AnthropicToolSearchToolRegex
from litellm.types.llms.base import LiteLLMBaseModel
from litellm.types.llms.openai import ALL_RESPONSES_API_TOOL_PARAMS, OpenAIToolSearchToolParam, ResponseInputParam
from litellm.types.responses.main import OutputToolSearchCall
from litellm.types.utils import LlmProviders, Message

from .custom_tools import openai_shaped_tool_call_item_id

if TYPE_CHECKING:
    from litellm.llms.base_llm.chat.transformation import BaseConfig

__all__ = [
    "ANTHROPIC_TOOL_SEARCH_TOOL_NAME",
    "ANTHROPIC_TOOL_SEARCH_TOOL_TYPE",
    "CLIENT_TOOL_SEARCH_FUNCTION_NAME",
    "CompletionRoute",
    "ToolSearchCallStatus",
    "ToolSearchExecution",
    "ToolSearchRouting",
    "answers_tool_search",
    "anthropic_tool_search_chat_tool",
    "build_tool_search_call",
    "chat_config_builds_anthropic_request",
    "chat_messages_without_tool_search_calls",
    "chat_route_rejects_unanswered_tool_calls",
    "has_client_tool_search",
    "has_server_tool_search",
    "holds_tool_search_use",
    "input_without_unanswered_anthropic_tool_search_calls",
    "is_anthropic_tool_search_chat_tool",
    "is_anthropic_tool_search_use",
    "is_client_tool_search_tool",
    "is_openai_tool_search_tool",
    "is_server_tool_search_tool",
    "provider_builds_anthropic_request",
    "provider_chat_config",
    "request_runs_tool_search",
    "route_runs_tool_search",
    "runs_tool_search_on_the_server",
    "tool_search_call_ids",
    "tool_search_routing",
    "tools_with_anthropic_tool_search_mapped",
    "tools_without_anthropic_tool_search",
    "unanswered_tool_search_call_ids",
    "without_tool_search_calls",
    "without_tool_search_uses",
]

ANTHROPIC_TOOL_SEARCH_TOOL_TYPE: Final = "tool_search_tool_regex_20251119"
ANTHROPIC_TOOL_SEARCH_TOOL_NAME: Final = "tool_search_tool_regex"
CLIENT_TOOL_SEARCH_FUNCTION_NAME: Final = "tool_search"
ToolSearchCallStatus: TypeAlias = Literal["in_progress", "completed", "incomplete"]
ToolSearchExecution: TypeAlias = Literal["server", "client"]

_ARGUMENTS_ADAPTER: Final = TypeAdapter(dict[str, object])
_MESSAGE_FIELDS_ADAPTER: Final = TypeAdapter(Mapping[str, object])


class _ToolSearchFields(LiteLLMBaseModel):
    model_config = ConfigDict(frozen=True)

    type: str = ""
    execution: object = None


def is_server_tool_search_tool(tool: object) -> bool:
    try:
        parsed: Final = _ToolSearchFields.model_validate(tool)
    except ValidationError:
        return False
    return parsed.type == "tool_search" and parsed.execution != "client"


def runs_tool_search_on_the_server(tool: object) -> bool:
    try:
        parsed: Final = _ToolSearchFields.model_validate(tool)
    except ValidationError:
        return False
    return parsed.type == "tool_search" and parsed.execution in (None, "server")


def has_server_tool_search(tools: Sequence[object] | None) -> bool:
    return any(is_server_tool_search_tool(tool) for tool in tools or ())


def is_client_tool_search_tool(tool: object) -> bool:
    try:
        parsed: Final = _ToolSearchFields.model_validate(tool)
    except ValidationError:
        return False
    return parsed.type == "tool_search" and parsed.execution == "client"


def has_client_tool_search(tools: Sequence[object] | None) -> bool:
    return any(is_client_tool_search_tool(tool) for tool in tools or ())


@dataclass(frozen=True, slots=True)
class ToolSearchRouting:
    server: bool
    client: bool

    def execution_of(self, tool_id: str, tool_name: str) -> ToolSearchExecution | None:
        if self.server and is_anthropic_tool_search_use(tool_id, tool_name):
            return "server"
        if self.client and tool_name == CLIENT_TOOL_SEARCH_FUNCTION_NAME:
            return "client"
        return None


def tool_search_routing(tools: Sequence[object] | None) -> ToolSearchRouting:
    return ToolSearchRouting(server=has_server_tool_search(tools), client=has_client_tool_search(tools))


def anthropic_tool_search_chat_tool() -> AnthropicToolSearchToolRegex:
    return AnthropicToolSearchToolRegex(type=ANTHROPIC_TOOL_SEARCH_TOOL_TYPE, name=ANTHROPIC_TOOL_SEARCH_TOOL_NAME)


def _tool_type(tool: object) -> str:
    try:
        return _ToolSearchFields.model_validate(tool).type
    except ValidationError:
        return ""


def is_anthropic_tool_search_chat_tool(tool: object) -> bool:
    tool_type: Final = _tool_type(tool)
    return tool_type in ANTHROPIC_TOOL_SEARCH_TOOL_TYPES


def is_openai_tool_search_tool(tool: object) -> bool:
    return _tool_type(tool) == "tool_search"


def tools_with_anthropic_tool_search_mapped(
    tools: Sequence[ALL_RESPONSES_API_TOOL_PARAMS] | None,
) -> Sequence[ALL_RESPONSES_API_TOOL_PARAMS] | None:
    if tools is None or not any(is_anthropic_tool_search_chat_tool(tool) for tool in tools):
        return tools
    if any(is_openai_tool_search_tool(tool) for tool in tools):
        return tools_without_anthropic_tool_search(tools)
    first_search_index: Final = next(
        index for index, tool in enumerate(tools) if is_anthropic_tool_search_chat_tool(tool)
    )
    server_tool_search: Final[OpenAIToolSearchToolParam] = {"type": "tool_search", "execution": "server"}
    return tuple(
        server_tool_search if index == first_search_index else tool
        for index, tool in enumerate(tools)
        if index == first_search_index or not is_anthropic_tool_search_chat_tool(tool)
    )


def tools_without_anthropic_tool_search(
    tools: Sequence[ALL_RESPONSES_API_TOOL_PARAMS],
) -> tuple[ALL_RESPONSES_API_TOOL_PARAMS, ...]:
    return tuple(tool for tool in tools if not is_anthropic_tool_search_chat_tool(tool))


class _FunctionCallItemFields(LiteLLMBaseModel):
    model_config = ConfigDict(frozen=True)

    type: str = ""
    call_id: str = ""
    name: str = ""


def _function_call_fields(item: object) -> _FunctionCallItemFields:
    try:
        return _FunctionCallItemFields.model_validate(item)
    except ValidationError:
        return _FunctionCallItemFields()


def _is_unanswered_anthropic_tool_search_call(fields: _FunctionCallItemFields, answered_call_ids: Set[str]) -> bool:
    return (
        fields.type == "function_call"
        and is_anthropic_tool_search_use(fields.call_id, fields.name)
        and fields.call_id not in answered_call_ids
    )


def input_without_unanswered_anthropic_tool_search_calls(
    input: str | ResponseInputParam,
) -> str | ResponseInputParam:
    if isinstance(input, str):
        return input
    item_fields: Final = tuple(map(_function_call_fields, input))
    answered_call_ids: Final = frozenset(
        fields.call_id for fields in item_fields if fields.type == "function_call_output"
    )
    kept: Final = [
        item
        for item, fields in zip(input, item_fields)
        if not _is_unanswered_anthropic_tool_search_call(fields, answered_call_ids)
    ]
    return input if len(kept) == len(input) else kept


def provider_chat_config(model: str, custom_llm_provider: str | None) -> "BaseConfig | None":
    from litellm.litellm_core_utils.get_llm_provider_logic import resolve_model_and_provider_for_metadata
    from litellm.utils import ProviderConfigManager

    _, provider = resolve_model_and_provider_for_metadata(model, custom_llm_provider)
    try:
        llm_provider: Final = LlmProviders(provider)
    except ValueError:
        return None
    return ProviderConfigManager.get_provider_chat_config(model=model, provider=llm_provider)


def resolved_llm_provider(model: str, custom_llm_provider: str | None) -> str | None:
    from litellm.exceptions import BadRequestError
    from litellm.litellm_core_utils.get_llm_provider_logic import resolve_model_and_provider_for_metadata

    try:
        return resolve_model_and_provider_for_metadata(model, custom_llm_provider)[1]
    except BadRequestError:
        return None


def _str_kwarg(request_kwargs: Mapping[str, object], name: str) -> str | None:
    value: Final = request_kwargs.get(name)
    return value if isinstance(value, str) else None


def _forwarded_anthropic_oauth_tokens(request_kwargs: Mapping[str, object]) -> tuple[str, ...]:
    from litellm.llms.anthropic.common_utils import anthropic_oauth_token_from_header
    from litellm.responses.bridge_check import str_keyed_mapping

    header_sets: Final = tuple(
        filter(None, (str_keyed_mapping(request_kwargs.get(name)) for name in ("headers", "extra_headers")))
    )
    authorization_values: Final = (
        value
        for header, value in chain.from_iterable(headers.items() for headers in header_sets)
        if header.lower() == "authorization"
    )
    return tuple(filter(None, map(anthropic_oauth_token_from_header, authorization_values)))


def _anthropic_account(request_kwargs: Mapping[str, object]) -> tuple[object, ...]:
    from litellm.llms.anthropic.common_utils import AnthropicModelInfo
    from litellm.llms.anthropic.wif import anthropic_federation_account

    return (
        AnthropicModelInfo.get_api_key(_str_kwarg(request_kwargs, "api_key")),
        AnthropicModelInfo.get_auth_token(),
        _forwarded_anthropic_oauth_tokens(request_kwargs),
        anthropic_federation_account(request_kwargs),
    )


def _deployment_scope(provider: str, model: str, request_kwargs: Mapping[str, object]) -> tuple[object, ...]:
    from litellm.llms.anthropic.common_utils import AnthropicModelInfo
    from litellm.llms.anthropic_google_cloud.common_utils import GoogleCloudDeployment
    from litellm.llms.azure_ai.common_utils import AzureFoundryModelInfo
    from litellm.llms.bedrock.claude_platform.common_utils import BedrockClaudePlatformMixin
    from litellm.llms.bedrock.common_utils import BedrockModelInfo
    from litellm.llms.vertex_ai.vertex_llm_base import VertexBase

    api_base: Final = _str_kwarg(request_kwargs, "api_base")
    match provider:
        case LlmProviders.ANTHROPIC.value:
            return (AnthropicModelInfo.get_api_base(api_base), *_anthropic_account(request_kwargs))
        case LlmProviders.ANTHROPIC_GOOGLE_CLOUD.value:
            google_cloud: Final = GoogleCloudDeployment.from_params(request_kwargs)
            return (
                google_cloud.configured_api_base(api_base),
                google_cloud.project,
                google_cloud.workspace_id,
                google_cloud.credentials,
                _str_kwarg(request_kwargs, "api_key"),
            )
        case LlmProviders.AZURE_AI.value:
            return (AzureFoundryModelInfo.get_api_base(api_base),)
        case LlmProviders.VERTEX_AI.value:
            return (
                api_base,
                VertexBase.safe_get_vertex_ai_project(dict(request_kwargs)),  # pyright: ignore[reportUnknownMemberType]  # untyped bag
                VertexBase.safe_get_vertex_ai_location(request_kwargs),
                VertexBase.safe_get_vertex_ai_credentials(dict(request_kwargs)),  # pyright: ignore[reportUnknownMemberType]  # untyped bag
            )
        case LlmProviders.BEDROCK.value:
            return (
                BedrockModelInfo.get_bedrock_route(model),
                BedrockClaudePlatformMixin.configured_api_base(api_base),
                BedrockClaudePlatformMixin.configured_aws_region_name(request_kwargs),
                BedrockClaudePlatformMixin.workspace_id(request_kwargs),
            )
        case _:
            return (api_base, _str_kwarg(request_kwargs, "api_key"))


def search_result_origin(
    model: str, custom_llm_provider: str | None, request_kwargs: Mapping[str, object]
) -> str | None:
    """
    Claude rejects a search result another project, platform, or endpoint
    encrypted, so a result names the deployment scope that returned it, as the
    provider resolves it, hashed since the client sees it.
    """
    provider: Final = resolved_llm_provider(model, custom_llm_provider)
    if provider is None:
        return None
    scope: Final = json.dumps(
        _deployment_scope(provider, model, request_kwargs),
        default=str,
        sort_keys=True,
    )
    return f"{provider}:{hashlib.sha256(scope.encode()).hexdigest()[:16]}"


def provider_builds_anthropic_request(model: str, custom_llm_provider: str | None) -> bool:
    return chat_config_builds_anthropic_request(provider_chat_config(model, custom_llm_provider))


def route_runs_tool_search(model: str, custom_llm_provider: str | None) -> bool:
    from litellm.utils import supports_tool_search

    return supports_tool_search(
        model=model, custom_llm_provider=custom_llm_provider
    ) and provider_builds_anthropic_request(model, custom_llm_provider)


def request_runs_tool_search(tools: Sequence[object], model: str, custom_llm_provider: str | None) -> bool:
    if any(is_anthropic_tool_search_chat_tool(tool) for tool in tools):
        return provider_builds_anthropic_request(model, custom_llm_provider)
    return has_server_tool_search(tools) and route_runs_tool_search(model, custom_llm_provider)


def chat_config_builds_anthropic_request(chat_config: object) -> bool:
    from litellm.llms.anthropic.chat.transformation import AnthropicConfig
    from litellm.llms.openai.chat.gpt_transformation import OpenAIGPTConfig

    return isinstance(chat_config, AnthropicConfig) and not isinstance(chat_config, OpenAIGPTConfig)


_PROVIDERS_REJECTING_UNANSWERED_TOOL_CALLS: Final = frozenset({LlmProviders.OPENAI.value, LlmProviders.AZURE.value})


def chat_route_rejects_unanswered_tool_calls(custom_llm_provider: str | None, chat_config: object) -> bool:
    from litellm.llms.bedrock.chat.converse_transformation import AmazonConverseConfig

    return custom_llm_provider in _PROVIDERS_REJECTING_UNANSWERED_TOOL_CALLS or isinstance(
        chat_config, AmazonConverseConfig
    )


class CompletionRoute(LiteLLMBaseModel):
    model_config = ConfigDict(frozen=True)

    model: str
    custom_llm_provider: str | None = None


class _ToolCallFunctionFields(LiteLLMBaseModel):
    model_config = ConfigDict(frozen=True, from_attributes=True)

    name: str | None = None


class _ToolCallFields(LiteLLMBaseModel):
    model_config = ConfigDict(frozen=True, from_attributes=True)

    id: str | None = None
    function: _ToolCallFunctionFields | None = None


class _SessionMessageFields(LiteLLMBaseModel):
    model_config = ConfigDict(frozen=True, from_attributes=True)

    role: str | None = None
    tool_calls: tuple[object, ...] | None = None
    tool_call_id: str | None = None


def _session_message_fields(message: object) -> _SessionMessageFields:
    try:
        return _SessionMessageFields.model_validate(message)
    except ValidationError:
        return _SessionMessageFields()


def _tool_search_call_id(tool_call: object) -> str | None:
    try:
        parsed: Final = _ToolCallFields.model_validate(tool_call)
    except ValidationError:
        return None
    tool_id: Final = parsed.id or ""
    tool_name: Final = (parsed.function.name if parsed.function is not None else None) or ""
    return tool_id if is_anthropic_tool_search_use(tool_id, tool_name) else None


def _is_tool_search_call(tool_call: object) -> bool:
    return _tool_search_call_id(tool_call) is not None


def _assistant_tool_calls(message: object) -> tuple[object, ...]:
    fields: Final = _session_message_fields(message)
    return (fields.tool_calls or ()) if fields.role == "assistant" else ()


def holds_tool_search_use(message: object) -> bool:
    return any(_is_tool_search_call(tool_call) for tool_call in _assistant_tool_calls(message))


def _tool_search_call_ids_of(messages: Iterable[object]) -> Iterator[str]:
    for message in messages:
        for tool_call in _assistant_tool_calls(message):
            if (tool_id := _tool_search_call_id(tool_call)) is not None:
                yield tool_id


def tool_search_call_ids(messages: Iterable[object]) -> frozenset[str]:
    return frozenset(_tool_search_call_ids_of(messages))


def answers_tool_search(message: object, search_call_ids: Set[str]) -> bool:
    fields: Final = _session_message_fields(message)
    return fields.role == "tool" and fields.tool_call_id in search_call_ids


def without_tool_search_calls(message: object) -> tuple[object, ...]:
    return tuple(tool_call for tool_call in _assistant_tool_calls(message) if not _is_tool_search_call(tool_call))


def without_tool_search_uses(message: Message) -> Message | None:
    tool_calls: Final = message.tool_calls or []
    kept: Final = tuple(tool_call for tool_call in tool_calls if not _is_tool_search_call(tool_call))
    if len(kept) == len(tool_calls):
        return message
    if not kept and not message.content:
        return None
    return message.model_copy(update={"tool_calls": list(kept) or None})


def _is_assistant_message(message: object) -> bool:
    match message:
        case {"role": "assistant"}:
            return True
        case Mapping():
            return False
        case _:
            return _session_message_fields(message).role == "assistant"


def _tool_result_ids(messages: Iterable[object]) -> frozenset[str]:
    return frozenset(
        tool_call_id
        for message in messages
        if (tool_call_id := _session_message_fields(message).tool_call_id) is not None
    )


def unanswered_tool_search_call_ids(messages: Sequence[object]) -> frozenset[str]:
    search_call_ids: Final = tool_search_call_ids(message for message in messages if _is_assistant_message(message))
    if not search_call_ids:
        return search_call_ids
    return search_call_ids - _tool_result_ids(messages)


def _assistant_mapping_with_tool_calls(
    message: Mapping[str, object], tool_calls: tuple[object, ...]
) -> Mapping[str, object] | None:
    if not tool_calls and not message.get("content"):
        return None
    without_calls: Final = {key: value for key, value in message.items() if key != "tool_calls"}
    return {**without_calls, "tool_calls": list(tool_calls)} if tool_calls else without_calls


def _without_tool_search_calls(message: object, call_ids: Set[str]) -> object | None:
    tool_calls: Final = _assistant_tool_calls(message)
    kept_calls: Final = tuple(tool_call for tool_call in tool_calls if _tool_search_call_id(tool_call) not in call_ids)
    if len(kept_calls) == len(tool_calls):
        return message
    match message:
        case Message():
            if not kept_calls and not message.content:
                return None
            return message.model_copy(update={"tool_calls": list(kept_calls) or None})
        case Mapping():
            return _assistant_mapping_with_tool_calls(_MESSAGE_FIELDS_ADAPTER.validate_python(message), kept_calls)
        case _:
            return message


def chat_messages_without_tool_search_calls(messages: Sequence[object], call_ids: Set[str]) -> tuple[object, ...]:
    return tuple(kept for message in messages if (kept := _without_tool_search_calls(message, call_ids)) is not None)


def _parsed_arguments(arguments_json: str) -> Mapping[str, object] | None:
    try:
        return _ARGUMENTS_ADAPTER.validate_json(arguments_json or "{}")
    except ValidationError:
        return None


def build_tool_search_call(
    tool_id: str,
    arguments_json: str,
    status: ToolSearchCallStatus,
    execution: ToolSearchExecution = "server",
) -> OutputToolSearchCall:
    arguments: Final = _parsed_arguments(arguments_json)
    return OutputToolSearchCall(
        id=openai_shaped_tool_call_item_id("tool_search_call", tool_id),
        call_id=tool_id,
        arguments={} if arguments is None else arguments,
        execution=execution,
        status="incomplete" if arguments is None else status,
        type="tool_search_call",
    )
