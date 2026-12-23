"""Gateway tool search: a client adds `{"type": "litellm_tool_search"}` to `tools`, and LiteLLM keeps every other
function tool out of the prompt until the model searches for it.

The model starts with one function, `litellm_tool_search`. When it calls it, LiteLLM ranks the request's tools by
keyword, loads the matches with their full schemas, and asks the model again. Those search rounds stay inside the
gateway, so the client gets back an ordinary chat completion whose tool calls name its own tools."""

import json
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass
from itertools import chain
from types import MappingProxyType
from typing import Final, TypeAlias

from pydantic import BaseModel, ConfigDict, TypeAdapter, ValidationError

from litellm._internal_context import internal_sub_call
from litellm.litellm_core_utils.core_helpers import as_str_mapping
from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj
from litellm.litellm_core_utils.tool_fields import declared_function_name
from litellm.types.utils import ChatCompletionMessageToolCall, Choices, CostBreakdown, ModelResponse

LITELLM_TOOL_SEARCH_TYPE: Final = "litellm_tool_search"
SEARCH_FUNCTION_NAME: Final = "litellm_tool_search"
DEFAULT_TOP_K: Final = 5
MAX_SEARCH_ROUNDS: Final = 4

_SEARCH_FUNCTION: Final[Mapping[str, object]] = MappingProxyType(
    {
        "type": "function",
        "function": {
            "name": SEARCH_FUNCTION_NAME,
            "description": (
                "Search the tools you can use. You start with only this one. Each search loads the matching tools "
                "with their full schemas, so you can call them directly on your next step. Search with a few words "
                "that would appear in the tool's name or description, such as 'create github issue'."
            ),
            "parameters": {
                "type": "object",
                "properties": {"query": {"type": "string", "description": "Words describing the tool you need."}},
                "required": ["query"],
            },
        },
    }
)


class _CalledFunction(BaseModel):
    model_config = ConfigDict(from_attributes=True, frozen=True)
    name: str | None = None


class _ToolCall(BaseModel):
    model_config = ConfigDict(from_attributes=True, frozen=True)
    function: _CalledFunction | None = None


class _HistoryMessage(BaseModel):
    model_config = ConfigDict(from_attributes=True, frozen=True)
    tool_calls: tuple[_ToolCall, ...] | None = None


class _SearchArguments(BaseModel):
    model_config = ConfigDict(frozen=True)
    query: str = ""


class _Marker(BaseModel):
    model_config = ConfigDict(frozen=True, extra="ignore")
    top_k: int = DEFAULT_TOP_K


_JSON_OBJECT: Final = TypeAdapter(Mapping[str, object])
_OBJECTS: Final = TypeAdapter(tuple[object, ...])

Completer: TypeAlias = Callable[..., Awaitable[object]]
"""litellm.acompletion, injected so tests can script each round."""


def is_litellm_tool_search(tool: object) -> bool:
    return (as_str_mapping(tool) or {}).get("type") == LITELLM_TOOL_SEARCH_TYPE


def has_litellm_tool_search(tools: Sequence[object] | None) -> bool:
    return any(map(is_litellm_tool_search, tools or ()))


@dataclass(frozen=True, slots=True)
class SearchableTools:
    """The request's tools split into the ones search can load and the ones the model always sees."""

    top_k: int
    deferred: tuple[Mapping[str, object], ...]
    always: tuple[Mapping[str, object], ...]


def _is_function_tool(tool: Mapping[str, object]) -> bool:
    return tool.get("type") == "function" and declared_function_name(tool) is not None


def _without_defer_flag(tool: Mapping[str, object]) -> Mapping[str, object]:
    return MappingProxyType({key: value for key, value in tool.items() if key != "defer_loading"})


def _top_k(marker: object) -> int:
    if marker is None:
        return DEFAULT_TOP_K
    try:
        return max(1, _Marker.model_validate(marker).top_k)
    except ValidationError:
        return DEFAULT_TOP_K


def searchable_tools(tools: Sequence[object]) -> SearchableTools:
    markers: Final = tuple(tool for tool in tools if is_litellm_tool_search(tool))
    others: Final = tuple(
        mapping for tool in tools if not is_litellm_tool_search(tool) and (mapping := as_str_mapping(tool)) is not None
    )
    return SearchableTools(
        top_k=_top_k(markers[0] if markers else None),
        deferred=tuple(
            _without_defer_flag(tool)
            for tool in others
            if _is_function_tool(tool) and tool.get("defer_loading") is not False
        ),
        always=tuple(
            _without_defer_flag(tool)
            for tool in others
            if not _is_function_tool(tool) or tool.get("defer_loading") is False
        ),
    )


def _tool_text(tool: Mapping[str, object]) -> str:
    function: Final = as_str_mapping(tool.get("function")) or {}
    description: Final = function.get("description")
    return f"{declared_function_name(tool)}\n{description if isinstance(description, str) else ''}".lower()


def _keyword_score(words: Sequence[str], tool: Mapping[str, object]) -> int:
    text: Final = _tool_text(tool)
    return sum(1 for word in words if word in text)


def rank_tools(query: str, tools: Sequence[Mapping[str, object]], top_k: int) -> tuple[Mapping[str, object], ...]:
    """One point per query word found in the tool's name or description, the same ranking as /mcp/proxy keyword."""
    words: Final = tuple(query.lower().split())
    scored: Final = ((score, tool) for tool in tools if (score := _keyword_score(words, tool)) > 0)
    return tuple(tool for _, tool in sorted(scored, key=lambda hit: hit[0], reverse=True)[:top_k])


def _history_call_names(messages: Sequence[object]) -> frozenset[str]:
    def names(message: object) -> tuple[str, ...]:
        try:
            calls: Final = _HistoryMessage.model_validate(message).tool_calls or ()
        except ValidationError:
            return ()
        return tuple(call.function.name for call in calls if call.function is not None and call.function.name)

    return frozenset(chain.from_iterable(map(names, messages)))


def _forced_function_name(tool_choice: object) -> str | None:
    function: Final = as_str_mapping((as_str_mapping(tool_choice) or {}).get("function")) or {}
    name: Final = function.get("name")
    return name if isinstance(name, str) else None


def preloaded_tools(
    tools: SearchableTools, messages: Sequence[object], tool_choice: object
) -> tuple[Mapping[str, object], ...]:
    """Tools the conversation already called, or that tool_choice forces, so the provider sees their definitions."""
    wanted: Final = _history_call_names(messages) | frozenset(filter(None, (_forced_function_name(tool_choice),)))
    return tuple(tool for tool in tools.deferred if declared_function_name(tool) in wanted)


def _tool_calls(response: ModelResponse) -> tuple[ChatCompletionMessageToolCall, ...]:
    choice: Final = response.choices[0] if response.choices else None
    if not isinstance(choice, Choices):
        return ()
    return tuple(call for call in choice.message.tool_calls or () if isinstance(call, ChatCompletionMessageToolCall))


def _search_query(call: ChatCompletionMessageToolCall) -> str:
    try:
        return _SearchArguments.model_validate(_JSON_OBJECT.validate_json(call.function.arguments or "{}")).query
    except ValidationError:
        return ""


def _search_result(hits: Sequence[Mapping[str, object]]) -> str:
    if not hits:
        return "No tools matched. Search again with different words."
    found: Final = tuple(
        {
            "name": declared_function_name(tool),
            "description": (as_str_mapping(tool.get("function")) or {}).get("description", ""),
        }
        for tool in hits
    )
    return json.dumps({"loaded": found, "note": "These tools are loaded. Call the one you need directly."})


def _merged(
    loaded: Sequence[Mapping[str, object]], hits: Sequence[Mapping[str, object]]
) -> tuple[Mapping[str, object], ...]:
    known: Final = frozenset(declared_function_name(tool) for tool in loaded)
    return (*loaded, *(tool for tool in hits if declared_function_name(tool) not in known))


def _without_search_calls(response: ModelResponse) -> ModelResponse:
    choice: Final = response.choices[0]
    kept: Final = [call for call in _tool_calls(response) if call.function.name != SEARCH_FUNCTION_NAME]
    message: Final = choice.message.model_copy(update={"tool_calls": kept or None})
    return response.model_copy(
        update={"choices": [choice.model_copy(update={"message": message}), *response.choices[1:]]}
    )


@dataclass(frozen=True, slots=True)
class _Billed:
    response: ModelResponse
    breakdown: CostBreakdown | None


def _billed(previous: _Billed | None, response: ModelResponse, breakdown: CostBreakdown | None) -> _Billed:
    from litellm.responses.mcp.round_billing import billed_for_every_round, summed_cost_breakdown

    if previous is None:
        return _Billed(response, breakdown)
    return _Billed(
        billed_for_every_round(previous.response, previous.breakdown, response, breakdown),
        summed_cost_breakdown(previous.response, previous.breakdown, response, breakdown),
    )


@dataclass(frozen=True, slots=True)
class _Round:
    messages: Sequence[BaseModel | Mapping[str, object]]
    loaded: tuple[Mapping[str, object], ...]
    number: int
    billed: _Billed | None


async def _run_round(
    complete: Completer, call_args: Mapping[str, object], tools: SearchableTools, state: _Round
) -> object:
    from litellm.responses.mcp.litellm_proxy_mcp_handler import LiteLLM_Proxy_MCP_Handler

    can_search: Final = state.number < MAX_SEARCH_ROUNDS
    logging_obj: Final = call_args.get("litellm_logging_obj")
    call_id: Final = logging_obj.litellm_call_id if isinstance(logging_obj, LiteLLMLoggingObj) else None
    with internal_sub_call(call_id):
        response: Final = await complete(
            **{
                **call_args,
                "messages": list(state.messages),
                "tools": [
                    dict(tool) for tool in (*tools.always, *state.loaded, *((_SEARCH_FUNCTION,) if can_search else ()))
                ],
                "stream": False,
                "_skip_tool_search": True,
            }
        )
    if not isinstance(response, ModelResponse):
        return response
    billed: Final = _billed(
        state.billed, response, logging_obj.cost_breakdown if isinstance(logging_obj, LiteLLMLoggingObj) else None
    )
    calls: Final = _tool_calls(response)
    searches: Final = tuple(call for call in calls if call.function.name == SEARCH_FUNCTION_NAME)
    if not searches or len(searches) < len(calls):
        if isinstance(logging_obj, LiteLLMLoggingObj):
            logging_obj.cost_breakdown = billed.breakdown
        return _without_search_calls(billed.response) if searches else billed.response
    hits: Final = tuple(rank_tools(_search_query(call), tools.deferred, tools.top_k) for call in searches)
    loaded: Final = _merged(state.loaded, tuple(chain.from_iterable(hits)))
    return await _run_round(
        complete,
        call_args,
        tools,
        _Round(
            messages=LiteLLM_Proxy_MCP_Handler.create_follow_up_messages_for_chat(
                original_messages=state.messages,
                response=response,
                tool_results=[
                    {"tool_call_id": call.id, "name": SEARCH_FUNCTION_NAME, "result": _search_result(found)}
                    for call, found in zip(searches, hits, strict=True)
                ],
            ),
            loaded=loaded,
            number=state.number + 1,
            billed=billed,
        ),
    )


def _message(value: object) -> BaseModel | Mapping[str, object] | None:
    return value if isinstance(value, BaseModel) else as_str_mapping(value)


async def acompletion_with_tool_search(call_args: Mapping[str, object], complete: Completer | None = None) -> object:
    """Answer a chat completion whose tools include the litellm_tool_search marker, searching inside the gateway."""
    from litellm import acompletion
    from litellm.main import (
        _replayed_stream,  # pyright: ignore[reportPrivateUsage]  # main's replay is how a finished answer becomes a stream
    )

    raw_tools: Final = call_args.get("tools")
    raw_messages: Final = call_args.get("messages")
    tools: Final = searchable_tools(_OBJECTS.validate_python(raw_tools) if isinstance(raw_tools, list) else ())
    messages: Final = tuple(
        filter(None, map(_message, _OBJECTS.validate_python(raw_messages) if isinstance(raw_messages, list) else ()))
    )
    answer: Final = await _run_round(
        acompletion if complete is None else complete,
        call_args,
        tools,
        _Round(
            messages=messages,
            loaded=preloaded_tools(tools, messages, call_args.get("tool_choice")),
            number=0,
            billed=None,
        ),
    )
    logging_obj: Final = call_args.get("litellm_logging_obj")
    if call_args.get("stream") is not True or not isinstance(answer, ModelResponse):
        return answer
    if not isinstance(logging_obj, LiteLLMLoggingObj):
        return answer
    stream_options: Final = as_str_mapping(call_args.get("stream_options"))
    return _replayed_stream(answer, logging_obj, stream_options)
