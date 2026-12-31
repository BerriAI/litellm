import asyncio
from collections.abc import Awaitable, Iterable, Mapping
from dataclasses import dataclass
from itertools import chain
from types import MappingProxyType
from typing import Final

from litellm._logging import verbose_logger
from litellm.litellm_core_utils.core_helpers import as_str_mapping
from litellm.litellm_core_utils.hidden_params import get_hidden_params, set_hidden_params
from litellm.litellm_core_utils.prompt_templates.mid_conversation_system import message_field, parts_of
from litellm.types.integrations.custom_logger import (
    AgenticLoopLimitError,
    AgenticLoopSafetyError,
    AgenticLoopToolChoiceError,
)
from litellm.types.llms.openai import ResponsesAPIResponse
from litellm.types.utils import (
    ChatCompletionMessageCustomToolCall,
    ChatCompletionMessageToolCall,
    Choices,
    ModelResponse,
)


def _strings(values: Iterable[object]) -> frozenset[str]:
    return frozenset(value for value in values if isinstance(value, str))


def _claimed_calls(tool_calls: object) -> tuple[object, ...]:
    wrapped: Final = message_field(tool_calls, "tool_calls")
    return parts_of(tool_calls if wrapped is None else wrapped)


async def _calls_a_gate_claims(gate: Awaitable[tuple[bool, object]]) -> tuple[object, ...]:
    try:
        should_run, tool_calls = await gate
    except Exception as e:
        verbose_logger.debug("LiteLLM.AgenticLoopRefused: skipping a gate that failed with %s", type(e).__name__)
        return ()
    return _claimed_calls(tool_calls) if should_run else ()


async def every_claimed_tool_call(
    refused_tool_calls: object, other_gates: Iterable[Awaitable[tuple[bool, object]]]
) -> Mapping[str, tuple[object, ...]]:
    claims: Final = await asyncio.gather(*(_calls_a_gate_claims(gate) for gate in other_gates))
    return MappingProxyType({"tool_calls": (*_claimed_calls(refused_tool_calls), *chain.from_iterable(claims))})


_TOOL_CALL_ITEM_TYPES: Final = frozenset({"function_call", "custom_tool_call", "tool_use"})


def called_tool_names(response: object) -> frozenset[str]:
    items: Final = (*parts_of(message_field(response, "output")), *parts_of(message_field(response, "content")))
    return _strings(
        message_field(item, "name") for item in items if message_field(item, "type") in _TOOL_CALL_ITEM_TYPES
    )


def _call_ids(call: object) -> frozenset[str]:
    return _strings((message_field(call, "id"), message_field(call, "call_id")))


def refused_tool_call_identifiers(tool_calls: object) -> tuple[frozenset[str], frozenset[str]]:
    calls: Final = _claimed_calls(tool_calls)
    ids: Final = frozenset(chain.from_iterable(_call_ids(call) for call in calls))
    names: Final = _strings(message_field(call, "name") for call in calls if not _call_ids(call))
    return ids, names


def is_refused_call(call_id: object, name: object, refused_ids: frozenset[str], refused_names: frozenset[str]) -> bool:
    return (isinstance(call_id, str) and call_id in refused_ids) or name in refused_names


def is_refused_item(
    item: object, item_type: str, id_field: str, refused_ids: frozenset[str], refused_names: frozenset[str]
) -> bool:
    if message_field(item, "type") != item_type:
        return False
    return is_refused_call(message_field(item, id_field), message_field(item, "name"), refused_ids, refused_names)


@dataclass(frozen=True, slots=True)
class AgenticLoopRefusal:
    rail: str
    reason: str
    refused_tools: tuple[str, ...]


_REFUSAL_HIDDEN_PARAM: Final = "agentic_loop_refusal"


def finalize_refused_responses_turn(response: ResponsesAPIResponse, tool_calls: object) -> ResponsesAPIResponse:
    refused_ids, refused_names = refused_tool_call_identifiers(tool_calls)
    kept: Final = [
        item
        for item in parts_of(message_field(response, "output"))
        if not is_refused_item(item, "function_call", "call_id", refused_ids, refused_names)
    ]
    return response.model_copy(update={"output": kept})


def _plain_reason(rail: Exception) -> str:
    match rail:
        case AgenticLoopLimitError():
            return "the turn reached its max_agentic_loops limit"
        case AgenticLoopToolChoiceError():
            return "the request's allowed_tools tool_choice excludes a tool the model called"
        case _ if type(rail) is AgenticLoopSafetyError:
            return "the model repeated the same tool calls"
        case _:
            return "an agentic loop safety check stopped it"


def with_agentic_loop_refusal(turn: object, rail: Exception, tool_calls: object) -> object:
    if not isinstance(turn, ResponsesAPIResponse):
        return turn
    refusal: Final = AgenticLoopRefusal(
        rail=type(rail).__name__,
        reason=_plain_reason(rail),
        refused_tools=tuple(sorted(_strings(message_field(call, "name") for call in _claimed_calls(tool_calls)))),
    )
    recorded: Final = turn.model_copy()
    as_logged: Final = {"rail": refusal.rail, "reason": refusal.reason, "refused_tools": refusal.refused_tools}
    set_hidden_params(recorded, {**(get_hidden_params(turn) or {}), _REFUSAL_HIDDEN_PARAM: as_logged})
    return recorded


def recorded_agentic_loop_refusal(response: object) -> AgenticLoopRefusal | None:
    recorded: Final = as_str_mapping((get_hidden_params(response) or {}).get(_REFUSAL_HIDDEN_PARAM))
    if recorded is None:
        return None
    rail: Final = recorded.get("rail")
    reason: Final = recorded.get("reason")
    if not isinstance(rail, str) or not isinstance(reason, str):
        return None
    tools: Final = parts_of(recorded.get("refused_tools"))
    return AgenticLoopRefusal(rail=rail, reason=reason, refused_tools=tuple(t for t in tools if isinstance(t, str)))


_ANSWERING_ITEM_TYPES: Final = frozenset(
    {"function_call", "custom_tool_call", "apply_patch_call", "tool_search_call", "tool_search_output"}
)


def _holds_an_answer(item: object) -> bool:
    item_type: Final = message_field(item, "type")
    if item_type in _ANSWERING_ITEM_TYPES:
        return True
    return item_type == "message" and any(
        message_field(part, "text") for part in parts_of(message_field(item, "content"))
    )


def refused_without_an_answer(response: ResponsesAPIResponse) -> bool:
    return recorded_agentic_loop_refusal(response) is not None and not any(
        map(_holds_an_answer, parts_of(message_field(response, "output")))
    )


def _is_refused_chat_tool_call(call: object, refused_ids: frozenset[str], refused_names: frozenset[str]) -> bool:
    name: Final = message_field(message_field(call, "function"), "name")
    return is_refused_call(message_field(call, "id"), name, refused_ids, refused_names)


def _at_position(
    call: ChatCompletionMessageToolCall | ChatCompletionMessageCustomToolCall, position: int
) -> ChatCompletionMessageToolCall | ChatCompletionMessageCustomToolCall:
    return call if message_field(call, "index") is None else call.model_copy(update={"index": position})


def _finalized_choice(choice: object, refused_ids: frozenset[str], refused_names: frozenset[str]) -> object:
    if not isinstance(choice, Choices) or not choice.message.tool_calls:
        return choice
    surviving: Final = (
        call for call in choice.message.tool_calls if not _is_refused_chat_tool_call(call, refused_ids, refused_names)
    )
    kept: Final = [_at_position(call, position) for position, call in enumerate(surviving)]
    finish_reason: Final = "stop" if not kept and choice.finish_reason == "tool_calls" else choice.finish_reason
    return choice.model_copy(
        update={
            "message": choice.message.model_copy(update={"tool_calls": kept or None}),
            "finish_reason": finish_reason,
        }
    )


def finalize_refused_chat_turn(response: ModelResponse, tool_calls: object) -> ModelResponse:
    refused_ids, refused_names = refused_tool_call_identifiers(tool_calls)
    return response.model_copy(
        update={"choices": [_finalized_choice(choice, refused_ids, refused_names) for choice in response.choices]}
    )
