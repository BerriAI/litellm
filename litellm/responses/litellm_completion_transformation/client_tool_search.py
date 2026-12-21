import json
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from itertools import chain
from types import MappingProxyType
from typing import Final, cast  # noqa: TID251  # loaded tool specs are forwarded as the client sent them

from openai.types.responses.response_input_param import (
    FunctionCallOutput,
    ResponseFunctionToolCallParam,
    ResponseInputItemParam,
)
from pydantic import ConfigDict, TypeAdapter, ValidationError

from litellm.litellm_core_utils.core_helpers import as_str_mapping
from litellm.litellm_core_utils.tool_fields import chat_member_name
from litellm.types.llms.base import LiteLLMBaseModel
from litellm.types.llms.openai import (
    ALL_RESPONSES_API_TOOL_PARAMS,
    ChatCompletionToolParam,
    ChatCompletionToolParamFunctionChunk,
    ResponseInputParam,
)

from .custom_tools import function_chat_tool
from .tool_search import CLIENT_TOOL_SEARCH_FUNCTION_NAME, has_client_tool_search

__all__ = [
    "ClientToolSearchBridge",
    "bridge_client_tool_search",
    "bridged_client_tool_search_input",
    "client_tool_search_chat_tool",
    "client_tool_search_loaded_tools",
    "tools_loaded_by_client_tool_search",
]

_DEFAULT_SEARCH_DESCRIPTION: Final = (
    "Search the deferred tools by keyword. The matching tools are loaded and become callable on the next turn."
)
_DEFAULT_SEARCH_PARAMETERS: Final = MappingProxyType(
    {
        "type": "object",
        "properties": {
            "query": {"type": "string", "description": "Search query for deferred tools."},
            "limit": {"type": "integer", "description": "Maximum number of tools to return. Defaults to 8."},
        },
        "required": ["query"],
        "additionalProperties": False,
    }
)


_SEARCH_ITEM_TYPES: Final = frozenset(("tool_search_call", "tool_search_output"))


class _ClientToolSearchItem(LiteLLMBaseModel):
    model_config = ConfigDict(frozen=True)

    type: str = ""
    execution: str | None = None
    call_id: str | None = None
    arguments: object = None
    tools: tuple[Mapping[str, object], ...] = ()


class _ToolSpec(LiteLLMBaseModel):
    model_config = ConfigDict(frozen=True)

    type: str = ""
    name: str = ""
    description: str = ""
    defer_loading: object = None
    tools: tuple[Mapping[str, object], ...] = ()


class _ClientToolSearchTool(LiteLLMBaseModel):
    model_config = ConfigDict(frozen=True)

    description: str = ""
    parameters: Mapping[str, object] | None = None


@dataclass(frozen=True, slots=True)
class _LoadedTool:
    namespace: str | None
    namespace_description: str
    spec: Mapping[str, object]
    callable_name: str


@dataclass(frozen=True, slots=True)
class ClientToolSearchBridge:
    input: str | ResponseInputParam
    tools: tuple[ALL_RESPONSES_API_TOOL_PARAMS, ...]
    bridged: bool


def client_tool_search_chat_tool(tool: Mapping[str, object]) -> ChatCompletionToolParam:
    spec: Final = _ClientToolSearchTool.model_validate(tool)
    function: Final = ChatCompletionToolParamFunctionChunk(
        name=CLIENT_TOOL_SEARCH_FUNCTION_NAME,
        description=spec.description or _DEFAULT_SEARCH_DESCRIPTION,
        parameters=dict(spec.parameters or _DEFAULT_SEARCH_PARAMETERS),
    )
    return function_chat_tool(function, None, False)


def _client_tool_search_item(item: object) -> _ClientToolSearchItem | None:
    fields: Final = as_str_mapping(item)
    if fields is not None and not (isinstance(kind := fields.get("type"), str) and kind in _SEARCH_ITEM_TYPES):
        return None
    try:
        parsed: Final = _ClientToolSearchItem.model_validate(item)
    except ValidationError:
        return None
    if parsed.type not in _SEARCH_ITEM_TYPES or parsed.execution != "client":
        return None
    return parsed


_INPUT_ITEMS: Final = TypeAdapter(tuple[object, ...])


def _searched_tools(item: object) -> tuple[Mapping[str, object], ...]:
    parsed: Final = _client_tool_search_item(item)
    if parsed is None or parsed.type != "tool_search_output" or not parsed.call_id:
        return ()
    return parsed.tools


def client_tool_search_loaded_tools(input: object) -> tuple[Mapping[str, object], ...]:
    if not isinstance(input, (list, tuple)):
        return ()
    return tuple(chain.from_iterable(map(_searched_tools, _INPUT_ITEMS.validate_python(input))))


def _tool_spec(tool: object) -> _ToolSpec | None:
    try:
        return _ToolSpec.model_validate(tool)
    except ValidationError:
        return None


def _as_tool_param(spec: Mapping[str, object]) -> ALL_RESPONSES_API_TOOL_PARAMS:
    return cast("ALL_RESPONSES_API_TOOL_PARAMS", spec)  # cast-ok: client tool specs are forwarded as sent


def _without_deferral(spec: Mapping[str, object]) -> Mapping[str, object]:
    return {key: value for key, value in spec.items() if key != "defer_loading"}


def _loaded_tools(tool: Mapping[str, object], deferred_names: frozenset[str] = frozenset()) -> tuple[_LoadedTool, ...]:
    spec: Final = _tool_spec(tool)
    if spec is None:
        return ()
    if spec.type != "namespace":
        # A loaded deferred tool keeps its deferral so its calls read back as namespace == name
        deferred: Final = spec.defer_loading is True or spec.name in deferred_names
        loaded_spec: Final = {**_without_deferral(tool), "defer_loading": True} if deferred else _without_deferral(tool)
        return (_LoadedTool(namespace=None, namespace_description="", spec=loaded_spec, callable_name=spec.name),)
    return tuple(
        _LoadedTool(
            namespace=spec.name,
            namespace_description=spec.description,
            spec=_without_deferral(member),
            callable_name=chat_member_name(spec.name, str(member.get("name") or "")),
        )
        for member in spec.tools
    )


def _all_loaded_tools(
    tools: Iterable[Mapping[str, object]], deferred_names: frozenset[str] = frozenset()
) -> tuple[_LoadedTool, ...]:
    return tuple(chain.from_iterable(_loaded_tools(tool, deferred_names) for tool in tools))


def _deferred_top_level_names(tools: Iterable[Mapping[str, object]]) -> frozenset[str]:
    return frozenset(
        spec.name
        for tool in tools
        if (spec := _tool_spec(tool)) is not None and spec.type != "namespace" and _is_deferred(tool)
    )


def _callable_names(tool: object) -> tuple[str, ...]:
    spec: Final = _tool_spec(tool)
    if spec is None:
        return ()
    if spec.type != "namespace":
        return (spec.name,)
    return tuple(chat_member_name(spec.name, str(member.get("name") or "")) for member in spec.tools)


def _first_occurrences(loaded: Sequence[_LoadedTool], taken: frozenset[str]) -> tuple[_LoadedTool, ...]:
    first_index: Final = {tool.callable_name: index for index, tool in reversed(tuple(enumerate(loaded)))}
    return tuple(
        tool
        for index, tool in enumerate(loaded)
        if first_index[tool.callable_name] == index and tool.callable_name not in taken
    )


def _regrouped(loaded: Sequence[_LoadedTool]) -> tuple[ALL_RESPONSES_API_TOOL_PARAMS, ...]:
    namespaces: Final = {tool.namespace: tool.namespace_description for tool in reversed(loaded) if tool.namespace}
    ordered_namespaces: Final = tuple(dict.fromkeys(tool.namespace for tool in loaded if tool.namespace))
    top_level: Final = tuple(tool.spec for tool in loaded if tool.namespace is None)
    grouped: Final = tuple(
        {
            "type": "namespace",
            "name": namespace,
            "description": namespaces[namespace],
            "tools": tuple(tool.spec for tool in loaded if tool.namespace == namespace),
        }
        for namespace in ordered_namespaces
    )
    return tuple(_as_tool_param(tool) for tool in (*top_level, *grouped))


def _is_deferred(tool: object) -> bool:
    spec: Final = _tool_spec(tool)
    return spec is not None and spec.defer_loading is True


def _forced_tool_names(tool_choice: object) -> frozenset[str]:
    choice: Final = as_str_mapping(tool_choice)
    if choice is None:
        return frozenset()
    choice_type: Final = choice.get("type")
    if choice_type in ("function", "custom"):
        chosen_name: Final = choice.get("name")
        return frozenset((chosen_name,)) if isinstance(chosen_name, str) and chosen_name else frozenset()
    if choice_type == "allowed_tools":
        allowed: Final = choice.get("tools")
        if not isinstance(allowed, (list, tuple)):
            return frozenset()
        return frozenset(
            entry_name
            for raw_entry in _INPUT_ITEMS.validate_python(allowed)
            if (entry := as_str_mapping(raw_entry)) is not None
            and entry.get("type") in ("function", "custom")
            and isinstance(entry_name := entry.get("name"), str)
            and entry_name
        )
    return frozenset()


def _without_deferred(
    tool: ALL_RESPONSES_API_TOOL_PARAMS, forced_names: frozenset[str] = frozenset()
) -> ALL_RESPONSES_API_TOOL_PARAMS | None:
    spec: Final = _tool_spec(tool)
    if spec is None:
        return tool
    if spec.type != "namespace":
        return None if spec.defer_loading is True and spec.name not in forced_names else tool
    eager_members: Final = tuple(
        member
        for member in spec.tools
        if not _is_deferred(member)
        or str(member.get("name") or "") in forced_names
        or chat_member_name(spec.name, str(member.get("name") or "")) in forced_names
        or f"{spec.name}.{member.get('name') or ''}" in forced_names
    )
    if len(eager_members) == len(spec.tools):
        return tool
    if not eager_members:
        return None
    return _as_tool_param({**tool, "tools": eager_members})


def _search_output_text(loaded_names: Sequence[str]) -> str:
    if not loaded_names:
        return "No tools matched the search."
    return "Loaded these tools, which are now callable: " + ", ".join(loaded_names)


def _search_arguments_json(arguments: object) -> str:
    return arguments if isinstance(arguments, str) else json.dumps(arguments or {})


def _bridged_item(item: ResponseInputItemParam) -> ResponseInputItemParam | None:
    parsed: Final = _client_tool_search_item(item)
    if parsed is None:
        return item
    if not parsed.call_id:
        return None
    if parsed.type == "tool_search_call":
        return ResponseFunctionToolCallParam(
            type="function_call",
            call_id=parsed.call_id,
            name=CLIENT_TOOL_SEARCH_FUNCTION_NAME,
            arguments=_search_arguments_json(parsed.arguments),
        )
    return FunctionCallOutput(
        type="function_call_output",
        call_id=parsed.call_id,
        output=_search_output_text(tuple(chain.from_iterable(map(_callable_names, parsed.tools)))),
    )


def bridged_client_tool_search_input(input: str | ResponseInputParam) -> str | ResponseInputParam:
    return (
        input if isinstance(input, str) else [bridged for item in input if (bridged := _bridged_item(item)) is not None]
    )


def tools_loaded_by_client_tool_search(input: object) -> tuple[ALL_RESPONSES_API_TOOL_PARAMS, ...]:
    return _regrouped(_first_occurrences(_all_loaded_tools(client_tool_search_loaded_tools(input)), frozenset()))


def bridge_client_tool_search(
    input: str | ResponseInputParam,
    tools: Sequence[ALL_RESPONSES_API_TOOL_PARAMS] | None,
    loaded_earlier: Sequence[Mapping[str, object]] = (),
    tool_choice: object = None,
) -> ClientToolSearchBridge:
    existing: Final = tuple(tools or ())
    searches_on_client: Final = has_client_tool_search(existing)
    items: Final = () if isinstance(input, str) else tuple(input)
    search_items: Final = tuple(parsed for item in items if (parsed := _client_tool_search_item(item)) is not None)
    if not searches_on_client and not search_items:
        return ClientToolSearchBridge(input=input, tools=existing, bridged=False)
    forced_names: Final = _forced_tool_names(tool_choice)
    eager: Final = (
        tuple(kept for tool in existing if (kept := _without_deferred(tool, forced_names)) is not None)
        if searches_on_client
        else existing
    )
    loaded: Final = _all_loaded_tools(
        (*loaded_earlier, *client_tool_search_loaded_tools(input)), _deferred_top_level_names(existing)
    )
    taken: Final = frozenset(chain.from_iterable(map(_callable_names, eager)))
    return ClientToolSearchBridge(
        input=bridged_client_tool_search_input(input),
        tools=(*eager, *_regrouped(_first_occurrences(loaded, taken))),
        bridged=True,
    )
