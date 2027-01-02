import asyncio
import json
import sys
from bisect import bisect_left
from collections.abc import Awaitable, Callable, Container, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from functools import partial, reduce
from itertools import accumulate, chain, filterfalse, repeat
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Final, Protocol, cast

from pydantic import TypeAdapter, ValidationError

import litellm
from litellm._logging import verbose_proxy_logger
from litellm.constants import (
    DEFAULT_MAX_RECURSE_DEPTH,
    LITELLM_TRUNCATED_PAYLOAD_FIELD,
    PREVIOUS_RESPONSE_IDS_METADATA_KEY,
    REDACTED_BY_LITELLM,
    REDACTED_TOOL_CALL_ARGUMENTS_PLACEHOLDER,
)
from litellm.litellm_core_utils.cold_storage_handler import ColdStorageHandler
from litellm.litellm_core_utils.core_helpers import (
    as_object_list,
    as_str_mapping,
    attribute_or_none,
    require_attributes,
)
from litellm.litellm_core_utils.prompt_templates.factory import text_split_at_thinking_blocks
from litellm.litellm_core_utils.prompt_templates.mid_conversation_system import parts_of
from litellm.litellm_core_utils.tool_fields import (
    SentToolNames,
    chat_member_name,
    declared_function_names,
    truncate_tool_name,
    with_renamed_tool_calls,
    with_tool_calls_named_as_declared,
)
from litellm.llms.anthropic.common_utils import carries_anthropic_server_state
from litellm.responses.additional_tools import with_additional_tools_hoisted
from litellm.responses.litellm_completion_transformation.client_tool_search import (
    bridge_client_tool_search,
    bridged_client_tool_search_input,
    client_tool_search_loaded_tools,
    tools_loaded_by_client_tool_search,
)
from litellm.responses.litellm_completion_transformation.code_execution_containers import (
    IssuedContainer,
    containers_of_stored_turn,
    deployment,
)
from litellm.responses.litellm_completion_transformation.code_execution_steps import (
    code_execution_blocks,
    is_code_execution_result,
)
from litellm.responses.litellm_completion_transformation.compaction_items import (
    holds_compaction_summary,
    input_items,
    instruction_items,
    response_holds_compaction_block,
)
from litellm.responses.litellm_completion_transformation.custom_tools import extract_custom_tool_names
from litellm.responses.litellm_completion_transformation.reasoning_items import (
    decode_late_hosted_tool_results,
    encode_thinking_blocks,
)
from litellm.responses.utils import ResponsesAPIRequestUtils
from litellm.types.llms.anthropic import ANTHROPIC_CODE_EXECUTION_TOOL_NAMES, CODE_EXECUTION_POSITIONS_FIELD
from litellm.types.llms.openai import (
    ALL_RESPONSES_API_TOOL_PARAMS,
    AllMessageValues,
    ChatCompletionResponseMessage,
    GenericChatCompletionMessage,
    ResponseInputParam,
)
from litellm.types.utils import CallTypes, ChatCompletionMessageToolCall, Message, ModelResponse

if TYPE_CHECKING:
    from litellm.proxy._types import SpendLogsMetadata
    from litellm.responses.litellm_completion_transformation.transformation import (
        ChatCompletionSession,
        SessionMessage,
    )
else:
    ChatCompletionSession = Any

########################################################
# Cold Storage Handler
########################################################
COLD_STORAGE_HANDLER: Final = ColdStorageHandler()
########################################################


class _CarriesArguments(Protocol):
    arguments: object


def _replayable_arguments(arguments: object, name: object, custom_tool_names: frozenset[str]) -> object:
    if arguments in ("", None) and name in custom_tool_names:
        return json.dumps({"content": ""})
    if arguments in (REDACTED_BY_LITELLM, "", None):
        return REDACTED_TOOL_CALL_ARGUMENTS_PLACEHOLDER
    return arguments


def _normalize_redacted_function_arguments(tool_call: object, custom_tool_names: frozenset[str]) -> None:
    function: Final = attribute_or_none(tool_call, "function")
    if function is None:
        return
    carrier: Final = require_attributes(function, _CarriesArguments, "arguments")
    carrier.arguments = _replayable_arguments(carrier.arguments, attribute_or_none(function, "name"), custom_tool_names)


def _without_unplaceable_thinking(message: Message) -> Message:
    """
    A stored answer with plain text, no tool calls or Claude server tool state,
    and more than one signed thinking block with no recorded text offsets
    replays without them, since its text parts were joined and
    Claude rejects a block put back after text it was not written after.
    """
    if attribute_or_none(message, "tool_calls") or carries_anthropic_server_state(message):
        return message
    thinking_blocks: Final = parts_of(attribute_or_none(message, "thinking_blocks"))
    if not isinstance(message.content, str) or len(thinking_blocks) < 2:
        return message
    if text_split_at_thinking_blocks(message.content, thinking_blocks) is not None:
        return message
    provider_fields: Final = as_str_mapping(attribute_or_none(message, "provider_specific_fields"))
    return message.model_copy(
        update={
            "thinking_blocks": None,
            **(
                {"provider_specific_fields": {k: v for k, v in provider_fields.items() if k != "thinking_blocks"}}
                if provider_fields is not None and "thinking_blocks" in provider_fields
                else {}
            ),
        }
    )


def _normalize_redacted_tool_call_arguments(message: Message, custom_tool_names: frozenset[str] = frozenset()) -> None:
    """Redaction stores the bare sentinel in tool-call arguments, and a call without arguments is stored with an
    empty string. Neither is JSON, so normalize replayed history to "{}" for providers that parse it, or to an empty
    content wrapper for a custom tool, whose bridged schema requires ``content``."""
    for tool_call in message.tool_calls or []:
        _normalize_redacted_function_arguments(tool_call, custom_tool_names)
    function_call: Final = message.function_call
    if function_call is not None and function_call.arguments in (REDACTED_BY_LITELLM, "", None):
        function_call.arguments = REDACTED_TOOL_CALL_ARGUMENTS_PLACEHOLDER


def _custom_tool_names_loaded_in(proxy_server_request: Mapping[str, object] | None) -> frozenset[str]:
    if proxy_server_request is None:
        return frozenset()
    return frozenset(extract_custom_tool_names(client_tool_search_loaded_tools(proxy_server_request.get("input"))))


def _custom_tool_names_declared_in(proxy_server_request: Mapping[str, object] | None) -> frozenset[str]:
    """A custom tool reaches a turn in its tools, in an additional_tools input item, or as a client tool search load."""
    if proxy_server_request is None:
        return frozenset()
    hoisted: Final = with_additional_tools_hoisted(proxy_server_request, drop_params=False)
    return frozenset(extract_custom_tool_names(as_object_list(hoisted.get("tools")))) | _custom_tool_names_loaded_in(
        proxy_server_request
    )


def _offers_remote_mcp(proxy_server_request: Mapping[str, object] | None) -> bool:
    if proxy_server_request is None:
        return False
    hoisted: Final = with_additional_tools_hoisted(proxy_server_request, drop_params=False)
    tools: Final = as_object_list(hoisted.get("tools")) or ()
    return any((as_str_mapping(tool) or {}).get("type") == "mcp" for tool in tools)


def _ran_on_a_model_that_binds_thinking_blocks(spend_log: Mapping[str, object]) -> bool:
    from litellm.responses.litellm_completion_transformation.transformation import target_binds_thinking_blocks

    fields: Final = as_str_mapping(spend_log) or {}
    model: Final = fields.get("model")
    provider: Final = fields.get("custom_llm_provider")
    return target_binds_thinking_blocks(
        model if isinstance(model, str) else "", provider if isinstance(provider, str) else None
    )


def _ran_on_a_route_reading_a_whole_tool_turn_as_one_with_a_remote_mcp_step(spend_log: Mapping[str, object]) -> bool:
    from litellm.responses.litellm_completion_transformation.transformation import (
        target_reads_a_whole_tool_turn_as_one_with_a_remote_mcp_step,
    )

    fields: Final = as_str_mapping(spend_log) or {}
    model: Final = fields.get("model")
    provider: Final = fields.get("custom_llm_provider")
    return target_reads_a_whole_tool_turn_as_one_with_a_remote_mcp_step(
        model if isinstance(model, str) else "", provider if isinstance(provider, str) else None
    )


def _with_only_the_newest_thinking_block(message: Message) -> Message:
    """Claude rejects thinking blocks resent side by side once the remote MCP step between them is gone."""
    blocks: Final = as_object_list(getattr(message, "thinking_blocks", None)) or ()
    if len(blocks) < 2 or not message.tool_calls:
        return message
    provider_fields: Final = as_str_mapping(getattr(message, "provider_specific_fields", None))
    return message.model_copy(
        update={
            "thinking_blocks": list(blocks[-1:]),
            **(
                {"provider_specific_fields": {**provider_fields, "thinking_blocks": list(blocks[-1:])}}
                if provider_fields is not None and provider_fields.get("thinking_blocks")
                else {}
            ),
        }
    )


_CODE_RUN_FIELDS: Final = frozenset((CODE_EXECUTION_POSITIONS_FIELD, "code_interpreter_results"))


def _is_code_call(call: object) -> bool:
    function: Final = as_str_mapping((as_str_mapping(call) or {}).get("function")) or {}
    return function.get("name") in ANTHROPIC_CODE_EXECUTION_TOOL_NAMES


def _is_code_result(result: object) -> bool:
    fields: Final = as_str_mapping(result)
    return fields is not None and is_code_execution_result(fields)


def _without_code_runs(message: Message) -> Message:
    """A stored reply that goes back without its code runs, as a resent one does when the request cannot run them."""
    fields: Final = as_str_mapping(message.provider_specific_fields) or {}
    calls: Final = as_object_list(fields.get("server_tool_calls")) or ()
    results: Final = as_object_list(fields.get("tool_results")) or ()
    if not any(map(_is_code_call, calls)) and not any(map(_is_code_result, results)):
        return message
    kept: Final = {
        **{key: value for key, value in fields.items() if key not in _CODE_RUN_FIELDS},
        **({"server_tool_calls": list(filterfalse(_is_code_call, calls))} if calls else {}),
        **({"tool_results": list(filterfalse(_is_code_result, results))} if results else {}),
    }
    return _with_only_the_newest_thinking_block(message.model_copy(update={"provider_specific_fields": kept}))


def _replayed_stored_message(message: Message, replay_code_execution: bool, request_has_remote_mcp: bool) -> Message:
    """The Anthropic request builder puts a reply's recorded code steps back where Claude wrote them."""
    if not replay_code_execution:
        return _without_code_runs(_with_only_the_newest_thinking_block(message) if request_has_remote_mcp else message)
    keeps_every_block: Final = bool(code_execution_blocks(message.provider_specific_fields))
    return (
        _with_only_the_newest_thinking_block(message) if request_has_remote_mcp and not keeps_every_block else message
    )


def _containers_of_turn(
    spend_log: Mapping[str, object], proxy_server_request: Mapping[str, object] | None
) -> tuple[IssuedContainer, ...]:
    stored_response: Final = _stored_response(spend_log)
    return containers_of_stored_turn(
        () if proxy_server_request is None else input_items(_stored_input(proxy_server_request)),
        _stored_responses_api_output(stored_response),
        stored_response,
        deployment(spend_log.get("custom_llm_provider"), spend_log.get("model_id")),
    )


def _custom_tool_names_by_turn(
    proxy_server_requests: Sequence[Mapping[str, object] | None],
) -> tuple[frozenset[str], ...]:
    """Tools loaded by client tool search stay available to the turns after the one that loaded them."""
    loaded_so_far: Final = accumulate(map(_custom_tool_names_loaded_in, proxy_server_requests), frozenset[str].union)
    return tuple(
        _custom_tool_names_declared_in(request) | loaded
        for request, loaded in zip(proxy_server_requests, loaded_so_far, strict=True)
    )


_MCP_TOOL_CALL_TYPES: Final = frozenset((CallTypes.list_mcp_tools.value, CallTypes.call_mcp_tool.value))


_FAILED_TURN_STATUS: Final = "failure"


def _is_a_failed_turn(spend_log: Mapping[str, object]) -> bool:
    return "status" in spend_log and spend_log["status"] == _FAILED_TURN_STATUS


def _is_a_silent_model_copy(spend_log: Mapping[str, object]) -> bool:
    """A silent_model copy is logged under the caller's session, but the caller never saw its answer."""
    metadata: Final = spend_log.get("metadata")
    try:
        parsed: Final[object] = json.loads(metadata) if isinstance(metadata, str) and metadata else metadata
    except json.JSONDecodeError:
        return False
    match parsed:
        case {"is_silent_experiment": True}:
            return True
        case _:
            return False


def _is_a_conversation_turn(spend_log: Mapping[str, object], shown_to_the_caller: Container[object] = ()) -> bool:
    return (
        spend_log.get("call_type") not in _MCP_TOOL_CALL_TYPES
        and not _is_a_failed_turn(spend_log)
        and (not _is_a_silent_model_copy(spend_log) or spend_log.get("request_id") in shown_to_the_caller)
    )


_RESPONSE_READ_CALL_TYPES: Final = frozenset(("aget_responses", "acancel_responses"))


def _output_item_id(item: object) -> str | None:
    match item:
        case {"id": str() as item_id}:
            return item_id
        case _:
            return None


def _is_a_response_read(spend_log: Mapping[str, object]) -> bool:
    return "call_type" in spend_log and spend_log["call_type"] in _RESPONSE_READ_CALL_TYPES


def _stored_response(spend_log: Mapping[str, object]) -> object:
    return spend_log.get("response")


def _stored_model_map_key(metadata: object) -> str | None:
    match json.loads(metadata) if isinstance(metadata, str) and metadata else metadata:
        case {"model_map_information": {"model_map_key": str() as model_map_key}}:
            return model_map_key
        case _:
            return None


def _stored_turn_fills_empty_user_turns(spend_log: Mapping[str, object]) -> bool:
    from litellm.responses.litellm_completion_transformation.transformation import target_fills_empty_user_turns

    fields: Final = as_str_mapping(spend_log) or {}
    model: Final = fields.get("model")
    provider: Final = fields.get("custom_llm_provider")
    return target_fills_empty_user_turns(
        model if isinstance(model, str) else "",
        provider if isinstance(provider, str) else None,
        _stored_model_map_key(fields.get("metadata")),
    )


def _output_items(spend_log: Mapping[str, object]) -> Iterator[tuple[str | None, object]]:
    output: Final = _stored_responses_api_output(_stored_response(spend_log)) or []
    return zip(map(_output_item_id, output), output)


def _identified_output_items(spend_log: Mapping[str, object]) -> Iterator[tuple[str, object]]:
    return ((item_id, item) for item_id, item in _output_items(spend_log) if item_id is not None)


def _output_item_ids(spend_log: Mapping[str, object]) -> frozenset[str]:
    return frozenset(item_id for item_id, _ in _identified_output_items(spend_log))


def _first_index_holding_each_item(indexed_turns: Iterable[tuple[int, Mapping[str, object]]]) -> Mapping[str, int]:
    return dict(
        chain.from_iterable(
            ((item_id, index) for item_id in _output_item_ids(turn)) for index, turn in reversed(tuple(indexed_turns))
        )
    )


def _turn_replaying_each_item(turns: Sequence[Mapping[str, object]]) -> Mapping[str, int]:
    indexed_turns: Final = tuple(enumerate(turns))
    first_read_holding: Final = _first_index_holding_each_item(
        (index, turn) for index, turn in indexed_turns if _is_a_response_read(turn)
    )
    first_other_turn_holding: Final = _first_index_holding_each_item(
        (index, turn) for index, turn in indexed_turns if not _is_a_response_read(turn)
    )
    return MappingProxyType({**first_read_holding, **first_other_turn_holding})


def _latest_read_copy_of_each_item(turns: Sequence[Mapping[str, object]]) -> Mapping[str, object]:
    return MappingProxyType(
        dict(chain.from_iterable(_identified_output_items(turn) for turn in turns if _is_a_response_read(turn)))
    )


def _with_only_new_output(
    index: int, turn: Mapping[str, object], turn_replaying: Mapping[str, int], latest_copy: Mapping[str, object]
) -> Mapping[str, object] | None:
    if not _is_a_response_read(turn):
        return turn
    stored_response: Final = as_str_mapping(_stored_response(turn))
    new_output: Final = [
        item if item_id is None else latest_copy[item_id]
        for item_id, item in _output_items(turn)
        if item_id is None or turn_replaying.get(item_id) == index
    ]
    if stored_response is None or not new_output:
        return None
    replayed_turn: Final[Mapping[str, object]] = {**turn, "response": {**stored_response, "output": new_output}}
    return replayed_turn


def _request_ids_shown_to_the_caller(
    spend_logs: Sequence[Mapping[str, object]], referenced_request_ids: Iterable[str]
) -> frozenset[object]:
    """A response cache hit serves a silent_model copy's answer under that copy's id, so a follow-up can name it."""
    return frozenset(
        chain(referenced_request_ids, *(path for path in map(_stored_previous_response_ids, spend_logs) if path))
    )


def _mirrored_call_id(spend_log: Mapping[str, object]) -> object:
    """A silent_model copy stores the request it mirrors, so it carries that request's call id."""
    stored_request: Final = spend_log.get("proxy_server_request")
    try:
        parsed: Final[object] = json.loads(stored_request) if isinstance(stored_request, str) else stored_request
    except json.JSONDecodeError:
        return None
    request: Final = as_str_mapping(parsed)
    return None if request is None else request.get("litellm_call_id")


def _is_a_cache_hit(spend_log: Mapping[str, object]) -> bool:
    return spend_log.get("cache_hit") in (True, "True")


def _repeats_a_shown_copy(
    spend_log: Mapping[str, object], mirrored_call_ids: Container[object], served_cache_keys: Container[object]
) -> bool:
    """The answer a shown silent_model copy mirrored, or a cache hit that served that copy's answer again."""
    return _mirrored_call_id(spend_log) in mirrored_call_ids or (
        _is_a_cache_hit(spend_log) and spend_log.get("cache_key") in served_cache_keys
    )


def _stored_answer(spend_log: Mapping[str, object]) -> object:
    """What identifies the answer a row holds: its output item ids, or its choices when it stored a chat completion."""
    stored_response: Final = as_str_mapping(_stored_response(spend_log))
    return _output_item_ids(spend_log) or (None if stored_response is None else stored_response.get("choices"))


def _served_the_answer_of(cache_hit: Mapping[str, object], silent_copy: Mapping[str, object]) -> bool:
    """A cache key can hold another answer once its entry expires, so the served answer must be the copy's own."""
    answer: Final = _stored_answer(silent_copy)
    return (
        bool(answer)
        and cache_hit.get("cache_key") == silent_copy.get("cache_key")
        and (_stored_answer(cache_hit) == answer)
    )


def _continues_from(spend_log: Mapping[str, object], request_id: object) -> bool:
    return request_id in (_stored_previous_response_ids(spend_log) or ())


def _in_the_order_the_caller_saw(spend_logs: Sequence[Mapping[str, object]]) -> Sequence[Mapping[str, object]]:
    """A silent_model copy ran when the request it mirrors did, but the caller saw its answer when a cache hit served
    it, so it replays at the last such hit before a turn continued from it, after the turns sent in between."""
    cache_hits: Final = tuple(
        (index, spend_log) for index, spend_log in enumerate(spend_logs) if _is_a_cache_hit(spend_log)
    )

    def seen_at(index: int, silent_copy: Mapping[str, object]) -> int:
        first_continuation: Final = next(
            (
                later
                for later, spend_log in enumerate(spend_logs)
                if later > index and _continues_from(spend_log, silent_copy.get("request_id"))
            ),
            len(spend_logs),
        )
        served_before_it: Final = (
            served_at
            for served_at, cache_hit in cache_hits
            if served_at < first_continuation and _served_the_answer_of(cache_hit, silent_copy)
        )
        return max((index, *served_before_it))

    positions: Final = (
        seen_at(index, spend_log) if _is_a_silent_model_copy(spend_log) else index
        for index, spend_log in enumerate(spend_logs)
    )
    return [spend_log for _, spend_log in sorted(zip(positions, spend_logs), key=lambda placed: placed[0])]


def _conversation_turns(
    spend_logs: Sequence[Mapping[str, object]], referenced_request_ids: Iterable[str] = ()
) -> tuple[Mapping[str, object], ...]:
    shown_to_the_caller: Final = _request_ids_shown_to_the_caller(spend_logs, referenced_request_ids)
    shown_turns: Final = tuple(
        spend_log
        for spend_log in _in_the_order_the_caller_saw(spend_logs)
        if _is_a_conversation_turn(spend_log, shown_to_the_caller)
    )
    shown_copies: Final = tuple(filter(_is_a_silent_model_copy, shown_turns))
    mirrored_call_ids: Final = frozenset(map(_mirrored_call_id, shown_copies)) - {None}
    served_cache_keys: Final = frozenset(copy.get("cache_key") for copy in shown_copies) - {None, ""}
    turns: Final = tuple(
        turn
        for turn in shown_turns
        if _is_a_silent_model_copy(turn)
        or turn.get("request_id") in shown_to_the_caller
        or not _repeats_a_shown_copy(turn, mirrored_call_ids, served_cache_keys)
    )
    turn_replaying: Final = _turn_replaying_each_item(turns)
    latest_copy: Final = _latest_read_copy_of_each_item(turns)
    replayed: Final = (
        _with_only_new_output(index, turn, turn_replaying, latest_copy) for index, turn in enumerate(turns)
    )
    return tuple(turn for turn in replayed if turn is not None)


_MCP_AUTO_EXECUTE_OUTPUT_TYPES: Final = frozenset(("mcp_tools_fetched", "tool_execution_results"))


def _is_model_output(item: object) -> bool:
    return not (isinstance(item, Mapping) and item.get("type") in _MCP_AUTO_EXECUTE_OUTPUT_TYPES)


def _stored_responses_api_output(stored_response: object) -> ResponseInputParam | None:
    match stored_response:
        case {"object": "response", "output": list() as output}:
            return [item for item in output if _is_model_output(item)]
        case {"object": "response"}:
            return []
        case _:
            return None


@dataclass(frozen=True, slots=True)
class _ReplayStart:
    index: int
    at_output: bool
    resent_replies: int = 0


@dataclass(frozen=True, slots=True)
class StoredTurns:
    spend_logs: tuple[Mapping[str, object], ...]
    proxy_server_requests: tuple[Mapping[str, object] | None, ...]


def _compaction_point(
    index: int, spend_log: Mapping[str, object], proxy_server_request: Mapping[str, object] | None
) -> _ReplayStart | None:
    if response_holds_compaction_block(_stored_response(spend_log)):
        return _ReplayStart(index=index, at_output=True)
    if proxy_server_request is not None and holds_compaction_summary(proxy_server_request.get("input")):
        return _ReplayStart(index=index, at_output=False)
    return None


def _stored_input_key(proxy_server_request: Mapping[str, object]) -> str:
    return "messages" if proxy_server_request.get("input") is None else "input"


def _stored_input(proxy_server_request: Mapping[str, object]) -> object:
    return proxy_server_request.get(_stored_input_key(proxy_server_request))


def _replies_through(start: _ReplayStart, turn: int) -> int:
    return start.resent_replies + turn - start.index


def _resend_point(
    index: int,
    proxy_server_requests: Sequence[Mapping[str, object] | None],
    start: _ReplayStart,
    resent_reply_count: Callable[[object], int | None],
) -> _ReplayStart | None:
    request: Final = proxy_server_requests[index]
    if request is None or not any(map(_is_redacted_request, proxy_server_requests[start.index : index])):
        return None
    resent_replies: Final = resent_reply_count(_stored_input(request))
    if resent_replies is None or resent_replies < _replies_through(start, index):
        return None
    return _ReplayStart(index=index, at_output=False, resent_replies=resent_replies)


def _opening_start(
    proxy_server_requests: Sequence[Mapping[str, object] | None],
    resent_reply_count: Callable[[object], int | None],
) -> _ReplayStart:
    first_request: Final = proxy_server_requests[0] if proxy_server_requests else None
    resent_replies: Final = None if first_request is None else resent_reply_count(_stored_input(first_request))
    return _ReplayStart(index=0, at_output=False, resent_replies=resent_replies or 0)


def _replay_start(
    spend_logs: Sequence[Mapping[str, object]],
    proxy_server_requests: Sequence[Mapping[str, object] | None],
    resent_reply_count: Callable[[object], int | None],
) -> _ReplayStart:
    return reduce(
        lambda start, index: (
            _compaction_point(index, spend_logs[index], proxy_server_requests[index])
            or _resend_point(index, proxy_server_requests, start, resent_reply_count)
            or start
        ),
        range(len(spend_logs)),
        _opening_start(proxy_server_requests, resent_reply_count),
    )


def _holds_compaction_point(
    spend_logs: Sequence[Mapping[str, object]], proxy_server_requests: Sequence[Mapping[str, object] | None]
) -> bool:
    return any(
        _compaction_point(index, spend_log, proxy_server_request) is not None
        for index, (spend_log, proxy_server_request) in enumerate(zip(spend_logs, proxy_server_requests, strict=True))
    )


def _referenced_request_ids(previous_response_id: str, client_response_ids: tuple[str, ...]) -> tuple[str, ...]:
    decoded_response_id: Final = ResponsesAPIRequestUtils.decode_responses_api_response_id(previous_response_id)
    response_id: Final = decoded_response_id.get("response_id", previous_response_id)
    return tuple(dict.fromkeys((response_id, previous_response_id, *client_response_ids)))


def _stored_previous_response_ids(spend_log: Mapping[str, object]) -> tuple[str, ...] | None:
    """The path to the root a turn stored on its row, None for a row written before paths were stored."""
    metadata: Final = spend_log.get("metadata")
    try:
        parsed: Final = (
            _STORED_METADATA_ADAPTER.validate_json(metadata)
            if isinstance(metadata, str)
            else _STORED_METADATA_ADAPTER.validate_python(metadata)
        )
    except ValidationError:
        return None
    try:
        return tuple(_REQUEST_IDS_ADAPTER.validate_python(parsed.get(PREVIOUS_RESPONSE_IDS_METADATA_KEY)))
    except ValidationError:
        return None


def _path_through_referenced_rows(
    referenced_rows: Sequence[Mapping[str, object]], request_ids: Sequence[str]
) -> tuple[str, ...] | None:
    """The request ids to replay, root first, ending at the referenced response, or None without a stored path."""
    stored_path: Final = next(
        (path for path in map(_stored_previous_response_ids, referenced_rows) if path is not None), None
    )
    if stored_path is None:
        return None
    return tuple(dict.fromkeys((*stored_path, *request_ids)))


def _in_path_order(spend_logs: Sequence[Mapping[str, object]], path: Sequence[str]) -> Sequence[Mapping[str, object]]:
    position: Final[Mapping[object, int]] = {request_id: index for index, request_id in enumerate(path)}
    return sorted(spend_logs, key=lambda spend_log: position.get(spend_log.get("request_id"), len(path)))


def _turns_through_referenced_response(
    spend_logs: Sequence[Mapping[str, object]], referenced_request_ids: tuple[str, ...]
) -> int:
    return next(
        (
            index + 1
            for index in range(len(spend_logs) - 1, -1, -1)
            if spend_logs[index].get("request_id") in referenced_request_ids
        ),
        len(spend_logs),
    )


def _replayed_request(
    index: int,
    proxy_server_request: Mapping[str, object] | None,
    start: _ReplayStart,
    earlier_instructions: tuple[object, ...],
) -> Mapping[str, object] | None:
    if proxy_server_request is None or index != start.index:
        return proxy_server_request
    stored_input: Final = _stored_input(proxy_server_request)
    input_key: Final = _stored_input_key(proxy_server_request)
    if start.at_output:
        return {**proxy_server_request, input_key: [*earlier_instructions, *instruction_items(stored_input)]}
    if not earlier_instructions:
        return proxy_server_request
    return {**proxy_server_request, input_key: [*earlier_instructions, *input_items(stored_input)]}


def _instruction_items_before(
    proxy_server_requests: Sequence[Mapping[str, object] | None], start: _ReplayStart
) -> tuple[object, ...]:
    return tuple(
        chain.from_iterable(
            instruction_items(_stored_input(request))
            for request in proxy_server_requests[: start.index]
            if request is not None
        )
    )


_NO_TOOL_NAMES: Final = SentToolNames(
    member_chat_names=MappingProxyType({}), self_named_namespace_members=frozenset[str]()
)


@dataclass(frozen=True, slots=True)
class _FirstLoads:
    turn_by_name: Mapping[str, int]
    sorted_turns: tuple[int, ...]

    def loaded_before(self, name: str, turn: int) -> bool:
        first_turn: Final = self.turn_by_name.get(name)
        return first_turn is not None and first_turn < turn

    def count_before(self, turn: int) -> int:
        return bisect_left(self.sorted_turns, turn)


def _first_loads(names_by_turn: Iterable[Iterable[str]]) -> _FirstLoads:
    turn_by_name: Final = MappingProxyType(
        dict(reversed(tuple(chain.from_iterable(zip(names, repeat(turn)) for turn, names in enumerate(names_by_turn)))))
    )
    return _FirstLoads(turn_by_name=turn_by_name, sorted_turns=tuple(sorted(turn_by_name.values())))


@dataclass(frozen=True, slots=True)
class _SessionLoads:
    chat_names: Mapping[str, str]
    chat_name_loads: _FirstLoads
    self_named_loads: _FirstLoads


@dataclass(frozen=True, slots=True, eq=False)
class _ChatNamesSentWith(Mapping[str, str]):
    own: Mapping[str, str]
    loads: _SessionLoads
    turn: int

    def _loaded_before(self, name: str) -> bool:
        return self.loads.chat_name_loads.loaded_before(name, self.turn)

    def __getitem__(self, name: str) -> str:
        if name in self.own:
            return self.own[name]
        if self._loaded_before(name):
            return self.loads.chat_names[name]
        raise KeyError(name)

    def __iter__(self) -> Iterator[str]:
        return chain(
            self.own, (name for name in self.loads.chat_names if name not in self.own and self._loaded_before(name))
        )

    def __len__(self) -> int:
        loaded_before_turn: Final = self.loads.chat_name_loads.count_before(self.turn)
        return len(self.own) + loaded_before_turn - sum(1 for name in self.own if self._loaded_before(name))


@dataclass(frozen=True, slots=True)
class _SelfNamedSentWith(Container[str]):
    own: Container[str]
    loads: _FirstLoads
    turn: int

    def __contains__(self, name: object) -> bool:
        return isinstance(name, str) and (name in self.own or self.loads.loaded_before(name, self.turn))


def _tool_names(tools: object) -> SentToolNames:
    from litellm.responses.litellm_completion_transformation.transformation import (
        LiteLLMCompletionResponsesConfig,
    )

    return LiteLLMCompletionResponsesConfig.sent_tool_names(
        LiteLLMCompletionResponsesConfig.request_tools({"tools": tools})
    )


def _tools_loaded_in(proxy_server_request: Mapping[str, object] | None) -> tuple[ALL_RESPONSES_API_TOOL_PARAMS, ...]:
    return () if proxy_server_request is None else tools_loaded_by_client_tool_search(proxy_server_request.get("input"))


def _session_loads(proxy_server_requests: Sequence[Mapping[str, object] | None]) -> _SessionLoads:
    from litellm.responses.litellm_completion_transformation.transformation import (
        LiteLLMCompletionResponsesConfig,
    )

    loaded_tools: Final = tuple(
        LiteLLMCompletionResponsesConfig.request_tools({"tools": list(_tools_loaded_in(request))})
        for request in proxy_server_requests
    )
    chat_names_by_turn: Final = tuple(map(LiteLLMCompletionResponsesConfig.member_chat_names, loaded_tools))
    return _SessionLoads(
        chat_names=MappingProxyType(dict(chain.from_iterable(names.items() for names in chat_names_by_turn))),
        chat_name_loads=_first_loads(chat_names_by_turn),
        self_named_loads=_first_loads(map(LiteLLMCompletionResponsesConfig.self_named_namespace_members, loaded_tools)),
    )


def _tool_names_sent_with(
    proxy_server_request: Mapping[str, object] | None, loads: _SessionLoads, turn: int
) -> SentToolNames:
    """The tool names a stored turn was sent with, so its calls replay under the names the provider saw."""
    if proxy_server_request is None:
        return _NO_TOOL_NAMES
    hoisted: Final = with_additional_tools_hoisted(proxy_server_request, drop_params=False)
    request_input: Final = hoisted.get("input")
    tools: Final = hoisted.get("tools")
    if not isinstance(request_input, (str, list)) or not (tools is None or isinstance(tools, list)):
        return _tool_names(tools)
    searched: Final = bridge_client_tool_search(
        cast(ResponseInputParam, request_input),  # cast-ok: forwarded as sent, as inference does
        cast("list[ALL_RESPONSES_API_TOOL_PARAMS] | None", tools),  # cast-ok: forwarded as sent
    )
    own: Final = _tool_names(list(searched.tools))
    if not searched.bridged:
        return own
    return SentToolNames(
        member_chat_names=_ChatNamesSentWith(own.member_chat_names, loads, turn),
        self_named_namespace_members=_SelfNamedSentWith(own.self_named_namespace_members, loads.self_named_loads, turn),
    )


def _tool_names_by_turn(proxy_server_requests: Sequence[Mapping[str, object] | None]) -> tuple[SentToolNames, ...]:
    loads: Final = _session_loads(proxy_server_requests)
    return tuple(_tool_names_sent_with(request, loads, turn) for turn, request in enumerate(proxy_server_requests))


def _rebuilt_from_cold_storage(spend_log: Mapping[str, object], proxy_server_request: Mapping[str, object]) -> bool:
    stored_request: Final = str(spend_log.get("proxy_server_request") or "{}")
    return "input" not in proxy_server_request and (
        stored_request == "{}" or LITELLM_TRUNCATED_PAYLOAD_FIELD in stored_request
    )


def _declared_tool_names(
    spend_log: Mapping[str, object], proxy_server_request: Mapping[str, object] | None
) -> frozenset[str]:
    if proxy_server_request is None or not _rebuilt_from_cold_storage(spend_log, proxy_server_request):
        return frozenset()
    model_parameters: Final = as_str_mapping(proxy_server_request.get("model_parameters"))
    return frozenset() if model_parameters is None else declared_function_names(model_parameters.get("tools"))


def _sent_name(name: str, namespace: object) -> str | None:
    if not namespace:
        return truncate_tool_name(name)
    return chat_member_name(name, name) if namespace == name else None


def _input_item_named_as_declared(item: object, declared_names: frozenset[str]) -> object:
    fields: Final = as_str_mapping(item)
    if fields is None or fields.get("type") != "function_call":
        return item
    name: Final = fields.get("name")
    if not isinstance(name, str) or name in declared_names:
        return item
    sent_name: Final = _sent_name(name, fields.get("namespace"))
    if sent_name is None or sent_name not in declared_names:
        return item
    return {**{key: value for key, value in fields.items() if key != "namespace"}, "name": sent_name}


def _input_named_as_declared(stored_input: object, declared_names: frozenset[str]) -> object:
    items: Final = as_object_list(stored_input)
    if not declared_names or items is None:
        return stored_input
    return [_input_item_named_as_declared(item, declared_names) for item in items]


def _is_reasoning_cut_for_spend_logs(item: object) -> bool:
    fields: Final = as_str_mapping(item) or {}
    return fields.get("type") == "reasoning" and LITELLM_TRUNCATED_PAYLOAD_FIELD in str(
        fields.get("encrypted_content") or ""
    )


def _with_only_hosted_tool_results(reasoning_item: Mapping[str, object]) -> Mapping[str, object]:
    encrypted_content: Final = reasoning_item.get("encrypted_content")
    hosted_tool_results: Final = encode_thinking_blocks(
        (),
        decode_late_hosted_tool_results(
            ResponsesAPIRequestUtils.unwrap_encrypted_content_with_model_id(encrypted_content)[1]
            if isinstance(encrypted_content, str)
            else encrypted_content
        ),
    )
    return {
        **{key: value for key, value in reasoning_item.items() if key != "encrypted_content"},
        **({} if hosted_tool_results is None else {"encrypted_content": hosted_tool_results}),
    }


def _without_thinking_when_an_item_was_cut(stored_input: str | ResponseInputParam) -> str | ResponseInputParam:
    """
    A reasoning item cut for the spend log lost blocks, so the blocks left are not the ones the answer was
    bound to. Claude takes the history with no thinking, and rejects it with other blocks than it saw.
    """
    items: Final = as_object_list(stored_input)
    if items is None or not any(map(_is_reasoning_cut_for_spend_logs, items)):
        return stored_input
    return cast(  # cast-ok: the stored items with the thinking removed
        ResponseInputParam,
        [
            _with_only_hosted_tool_results(fields)
            if (fields := as_str_mapping(item)) is not None and fields.get("type") == "reasoning"
            else item
            for item in items
        ],
    )


def _stored_instructions(proxy_server_request: Mapping[str, object] | None) -> str | None:
    instructions: Final = None if proxy_server_request is None else proxy_server_request.get("instructions")
    return instructions if isinstance(instructions, str) and instructions else None


def _latest_replayable_instructions(proxy_server_requests: Sequence[Mapping[str, object] | None]) -> str | None:
    latest: Final = next(
        (instructions for instructions in map(_stored_instructions, reversed(proxy_server_requests)) if instructions),
        None,
    )
    return None if latest == REDACTED_BY_LITELLM else latest


def _is_redacted_request(proxy_server_request: Mapping[str, object] | None) -> bool:
    return (
        proxy_server_request is not None
        and proxy_server_request.get("messages") == [{"role": "user", "content": REDACTED_BY_LITELLM}]
        and not proxy_server_request.get("input")
        and not proxy_server_request.get("prompt")
    )


_STORED_METADATA_ADAPTER: Final = TypeAdapter(dict[str, object])
_REQUEST_IDS_ADAPTER: Final = TypeAdapter(list[str])

_REFERENCED_ROWS_QUERY: Final = """
    SELECT *
    FROM "LiteLLM_SpendLogs"
    WHERE request_id = ANY($1::text[]);
"""

_SAME_OWNER_AS_REFERENCED: Final = """
    EXISTS (
        SELECT 1
        FROM matching_session
        WHERE {same_conversation}
          AND (
              matching_session."user" = logs."user"
              OR (matching_session."user" IS NULL AND logs."user" IS NULL)
          )
          AND (
              matching_session.team_id = logs.team_id
              OR (matching_session.team_id IS NULL AND logs.team_id IS NULL)
          )
          AND (
              COALESCE(matching_session."user", '') <> ''
              OR COALESCE(matching_session.team_id, '') <> ''
              OR (
                  COALESCE(matching_session.api_key, '') <> ''
                  AND matching_session.api_key = logs.api_key
              )
          )
    )
"""

_OWNER_SCOPED_QUERY: Final = """
    WITH matching_session AS (
        SELECT session_id, api_key, "user", team_id, "endTime"
        FROM "LiteLLM_SpendLogs"
        WHERE request_id = ANY($1::text[])
    )
    SELECT *
    FROM "LiteLLM_SpendLogs" AS logs
    WHERE {same_owner}
    ORDER BY "endTime" ASC;
"""


class _ReadSpendLogs(Protocol):
    def __call__(self, query: str, *args: object) -> Awaitable[Sequence[Mapping[str, object]]]: ...


_SESSION_ID_INDEX_LOOKUP: Final = "logs.session_id IN (SELECT session_id FROM matching_session) AND"

_SESSION_QUERY: Final = _OWNER_SCOPED_QUERY.format(
    same_owner=_SESSION_ID_INDEX_LOOKUP
    + _SAME_OWNER_AS_REFERENCED.format(same_conversation="matching_session.session_id = logs.session_id")
)

_PATH_QUERY: Final = _OWNER_SCOPED_QUERY.format(
    same_owner=_SAME_OWNER_AS_REFERENCED.format(same_conversation="logs.request_id = ANY($2::text[])")
)

_SESSION_BEFORE_QUERY: Final = _OWNER_SCOPED_QUERY.format(
    same_owner=_SESSION_ID_INDEX_LOOKUP
    + _SAME_OWNER_AS_REFERENCED.format(
        same_conversation='matching_session.session_id = logs.session_id AND logs."endTime" < matching_session."endTime"'
    )
)


async def _spend_logs_along(
    read_spend_logs: _ReadSpendLogs, request_ids: Sequence[str], path: tuple[str, ...]
) -> Sequence[Mapping[str, object]]:
    return _in_path_order(await read_spend_logs(_PATH_QUERY, list(request_ids), list(path)), path)


async def _with_session_turns_before(
    read_spend_logs: _ReadSpendLogs, spend_logs: Sequence[Mapping[str, object]]
) -> Sequence[Mapping[str, object]]:
    in_hand: Final = frozenset(spend_log.get("request_id") for spend_log in spend_logs)
    session_turns_before: Final = await read_spend_logs(_SESSION_BEFORE_QUERY, [spend_logs[0].get("request_id")])
    return (*(turn for turn in session_turns_before if turn.get("request_id") not in in_hand), *spend_logs)


async def _with_turns_before_missed_lookups(
    read_spend_logs: _ReadSpendLogs,
    request_ids: Sequence[str],
    path: tuple[str, ...],
    spend_logs: Sequence[Mapping[str, object]],
    depth: int = 0,
) -> Sequence[Mapping[str, object]]:
    """A turn whose lookup missed stored only the turn it continued, so the turns before that one come from its path,
    or from its session when the walk reaches a turn logged before paths were stored."""
    if not spend_logs:
        return spend_logs
    read_ids: Final = frozenset(path)
    first_turns_path: Final = _stored_previous_response_ids(spend_logs[0])
    unread_path: Final = tuple(request_id for request_id in first_turns_path or () if request_id not in read_ids)
    if unread_path and depth < DEFAULT_MAX_RECURSE_DEPTH:
        return await _with_turns_before_missed_lookups(
            read_spend_logs,
            request_ids,
            (*unread_path, *path),
            (*await _spend_logs_along(read_spend_logs, request_ids, unread_path), *spend_logs),
            depth + 1,
        )
    if first_turns_path is not None:
        return spend_logs
    return await _with_session_turns_before(read_spend_logs, spend_logs)


class ResponsesSessionHandler:
    @staticmethod
    async def get_chat_completion_message_history_for_previous_response_id(
        previous_response_id: str,
        item_cache_control: bool = False,
        client_response_ids: tuple[str, ...] = (),
        tool_call_provider_fields: bool = False,
        stored_turns: StoredTurns | None = None,
        empty_user_turn_text: str | None = None,
        keep_tool_references: bool = False,
        replay_code_execution: bool = False,
    ) -> ChatCompletionSession:
        """
        Return the chat completion message history for a previous response id
        """
        from litellm.responses.litellm_completion_transformation.transformation import (
            ChatCompletionSession,
            resent_reply_count,
            with_stored_calls_the_input_answers,
        )

        verbose_proxy_logger.debug("inside get_chat_completion_message_history_for_previous_response_id")
        turns: Final = (
            stored_turns
            if stored_turns is not None
            else await ResponsesSessionHandler.get_stored_turns_for_previous_response_id(
                previous_response_id, client_response_ids
            )
        )
        all_spend_logs: Final = turns.spend_logs
        verbose_proxy_logger.debug("found %s spend logs for this response id", len(all_spend_logs))

        proxy_server_requests: Final = turns.proxy_server_requests
        replayable_turns: Final = _turns_through_referenced_response(
            all_spend_logs, _referenced_request_ids(previous_response_id, client_response_ids)
        )
        referenced_turn: Final = all_spend_logs[replayable_turns - 1] if all_spend_logs else None
        start: Final = _replay_start(
            all_spend_logs[:replayable_turns], proxy_server_requests[:replayable_turns], resent_reply_count
        )
        replayed_turns: Final = (
            replayable_turns if _holds_compaction_point(all_spend_logs, proxy_server_requests) else len(all_spend_logs)
        )
        earlier_instructions: Final = _instruction_items_before(proxy_server_requests, start)
        names_by_turn: Final = _tool_names_by_turn(proxy_server_requests)
        custom_names_by_turn: Final = _custom_tool_names_by_turn(proxy_server_requests)
        replayed_history: Final = ResponsesSessionHandler._history_of_turns(
            all_spend_logs[start.index : replayed_turns],
            [
                _replayed_request(index, proxy_server_requests[index], start, earlier_instructions)
                for index in range(start.index, replayed_turns)
            ],
            names_by_turn[start.index : replayed_turns],
            item_cache_control,
            tool_call_provider_fields,
            empty_user_turn_text,
            keep_tool_references,
            replay_code_execution,
            custom_tool_names=custom_names_by_turn[start.index : replayed_turns],
        )
        history_before_replay: Final = ResponsesSessionHandler._history_of_turns(
            all_spend_logs[: start.index],
            proxy_server_requests[: start.index],
            names_by_turn[: start.index],
            item_cache_control,
            tool_call_provider_fields,
            empty_user_turn_text,
            keep_tool_references,
            replay_code_execution,
            custom_tool_names=custom_names_by_turn[: start.index],
        )
        chat_completion_message_history: Final = (
            list(with_stored_calls_the_input_answers(replayed_history, history_before_replay))
            if history_before_replay
            else replayed_history
        )

        verbose_proxy_logger.debug(
            "chat_completion_message_history %s",
            json.dumps(chat_completion_message_history, indent=4, default=str),
        )
        return ChatCompletionSession(
            messages=chat_completion_message_history,
            litellm_session_id=None if referenced_turn is None else referenced_turn.get("session_id"),
            instructions=_latest_replayable_instructions(proxy_server_requests),
            replays_redacted_turns=any(map(_is_redacted_request, proxy_server_requests[start.index : replayed_turns])),
            replayed_replies=_replies_through(start, replayed_turns),
            previous_response_ids=(
                tuple(
                    _REQUEST_IDS_ADAPTER.validate_python(
                        [spend_log["request_id"] for spend_log in all_spend_logs[:replayed_turns]]
                    )
                )
                if all_spend_logs
                else _referenced_request_ids(previous_response_id, client_response_ids)
            ),
            issued_containers=tuple(
                chain.from_iterable(
                    map(_containers_of_turn, all_spend_logs[:replayed_turns], proxy_server_requests[:replayed_turns])
                )
            ),
        )

    @staticmethod
    async def get_stored_turns_for_previous_response_id(
        previous_response_id: str,
        client_response_ids: tuple[str, ...] = (),
    ) -> StoredTurns:
        spend_logs: Final = _conversation_turns(
            await ResponsesSessionHandler.get_all_spend_logs_for_previous_response_id(
                previous_response_id, client_response_ids
            ),
            _referenced_request_ids(previous_response_id, client_response_ids),
        )
        return StoredTurns(
            spend_logs=spend_logs,
            proxy_server_requests=tuple(
                [
                    await ResponsesSessionHandler.get_proxy_server_request_from_spend_log(spend_log=spend_log)
                    for spend_log in spend_logs
                ]
            ),
        )

    @staticmethod
    def client_tool_search_tools_loaded_before(
        stored_turns: StoredTurns,
        previous_response_id: str,
        client_response_ids: tuple[str, ...] = (),
    ) -> tuple[Mapping[str, object], ...]:
        turns: Final = _turns_through_referenced_response(
            stored_turns.spend_logs, _referenced_request_ids(previous_response_id, client_response_ids)
        )
        return tuple(
            chain.from_iterable(
                client_tool_search_loaded_tools(request.get("input"))
                for request in stored_turns.proxy_server_requests[:turns]
                if request is not None
            )
        )

    @staticmethod
    def _history_of_turns(
        spend_logs: Sequence[Mapping[str, object]],
        proxy_server_requests: Sequence[Mapping[str, object] | None],
        sent_tool_names: Sequence[SentToolNames],
        item_cache_control: bool,
        tool_call_provider_fields: bool,
        empty_user_turn_text: str | None = None,
        keep_tool_references: bool = False,
        replay_code_execution: bool = False,
        *,
        custom_tool_names: Sequence[frozenset[str]],
    ) -> list["SessionMessage"]:
        return reduce(
            lambda history, turn: ResponsesSessionHandler.extend_chat_completion_message_with_spend_log_payload(
                spend_log=turn[0],
                proxy_server_request_dict=turn[1],
                chat_completion_message_history=history,
                item_cache_control=item_cache_control,
                tool_call_provider_fields=tool_call_provider_fields,
                empty_user_turn_text=empty_user_turn_text,
                tool_names=turn[2],
                keep_tool_references=keep_tool_references,
                replay_code_execution=replay_code_execution,
                custom_tool_names=turn[3],
            ),
            zip(spend_logs, proxy_server_requests, sent_tool_names, custom_tool_names, strict=True),
            [],
        )

    @staticmethod
    def extend_chat_completion_message_with_spend_log_payload(
        spend_log: Mapping[str, object],
        proxy_server_request_dict: Mapping[str, object] | None,
        chat_completion_message_history: list[
            AllMessageValues
            | GenericChatCompletionMessage
            | ChatCompletionMessageToolCall
            | ChatCompletionResponseMessage
            | Message
        ],
        item_cache_control: bool = False,
        tool_call_provider_fields: bool = False,
        empty_user_turn_text: str | None = None,
        keep_tool_references: bool = False,
        replay_code_execution: bool = False,
        *,
        tool_names: SentToolNames = _NO_TOOL_NAMES,
        custom_tool_names: frozenset[str] | None = None,
    ):
        """
        Extend the chat completion message history with the spend log payload
        """
        from litellm.responses.litellm_completion_transformation.transformation import (
            LiteLLMCompletionResponsesConfig,
            restored_empty_user_turn,
            without_blank_user_tail,
        )

        response_input_param: str | ResponseInputParam | None = None
        declared_tool_names: Final = _declared_tool_names(spend_log, proxy_server_request_dict)

        ############################################################
        # Add Input messages for this Spend Log
        ############################################################
        if proxy_server_request_dict:
            _response_input_param: Final = _input_named_as_declared(
                _stored_input(proxy_server_request_dict), declared_tool_names
            )
            if isinstance(_response_input_param, (str, list)):
                response_input_param = _response_input_param
            elif isinstance(_response_input_param, dict):
                response_input_param = cast(
                    ResponseInputParam,
                    [_response_input_param],
                )

        offered_remote_mcp: Final = _offers_remote_mcp(proxy_server_request_dict)
        ran_on_a_model_that_binds_thinking_blocks: Final = (
            offered_remote_mcp and _ran_on_a_model_that_binds_thinking_blocks(spend_log)
        )
        output_messages: Final = ResponsesSessionHandler._stored_output_messages(
            _stored_response(spend_log),
            tool_names,
            declared_tool_names,
            item_cache_control,
            tool_call_provider_fields,
            _custom_tool_names_declared_in(proxy_server_request_dict)
            if custom_tool_names is None
            else custom_tool_names,
            offered_remote_mcp and not ran_on_a_model_that_binds_thinking_blocks,
            replay_code_execution,
        )
        if response_input_param is not None:
            stored_input: Final = LiteLLMCompletionResponsesConfig.transform_responses_api_input_to_messages(
                input=bridged_client_tool_search_input(
                    _without_thinking_when_an_item_was_cut(response_input_param)
                    if ran_on_a_model_that_binds_thinking_blocks
                    and _ran_on_a_route_reading_a_whole_tool_turn_as_one_with_a_remote_mcp_step(spend_log)
                    else response_input_param
                ),
                responses_api_request={},
                replay_reasoning=True,
                item_cache_control=item_cache_control,
                tool_call_provider_fields=tool_call_provider_fields,
                only_since_compaction=True,
                replay_tool_search=True,
                tool_names=tool_names,
                keep_tool_references=keep_tool_references,
                replay_code_execution=replay_code_execution,
                request_has_remote_mcp=offered_remote_mcp,
                target_binds_thinking_blocks=ran_on_a_model_that_binds_thinking_blocks,
                target_reads_a_whole_tool_turn_as_one_with_a_remote_mcp_step=(
                    ran_on_a_model_that_binds_thinking_blocks
                    and _ran_on_a_route_reading_a_whole_tool_turn_as_one_with_a_remote_mcp_step(spend_log)
                ),
            )
            input_before_blank_tail: Final = without_blank_user_tail(stored_input)
            inference_continues_the_blank_tail: Final = empty_user_turn_text == "" and len(
                input_before_blank_tail
            ) < len(stored_input)
            restored_turn: Final = (
                restored_empty_user_turn(
                    response_input_param,
                    (*chat_completion_message_history, *input_before_blank_tail),
                    item_cache_control,
                    partial(_stored_turn_fills_empty_user_turns, spend_log),
                    text=empty_user_turn_text,
                )
                if empty_user_turn_text is not None and output_messages and not inference_continues_the_blank_tail
                else ()
            )
            chat_completion_message_history.extend(input_before_blank_tail if restored_turn else stored_input)
            chat_completion_message_history.extend(restored_turn)

        chat_completion_message_history.extend(output_messages)
        return chat_completion_message_history

    @staticmethod
    def _stored_output_messages(
        stored_response: object,
        tool_names: SentToolNames,
        declared_tool_names: frozenset[str],
        item_cache_control: bool,
        tool_call_provider_fields: bool,
        custom_tool_names: frozenset[str] = frozenset(),
        request_has_remote_mcp: bool = False,
        replay_code_execution: bool = False,
    ) -> Sequence[
        AllMessageValues
        | GenericChatCompletionMessage
        | ChatCompletionMessageToolCall
        | ChatCompletionResponseMessage
        | Message
    ]:
        from litellm.responses.litellm_completion_transformation.transformation import (
            LiteLLMCompletionResponsesConfig,
        )

        if (responses_api_output := _stored_responses_api_output(stored_response)) is not None:
            return LiteLLMCompletionResponsesConfig.transform_responses_api_input_to_messages(
                input=bridged_client_tool_search_input(responses_api_output),
                responses_api_request={},
                replay_reasoning=True,
                item_cache_control=item_cache_control,
                tool_call_provider_fields=tool_call_provider_fields,
                only_since_compaction=True,
                replay_tool_search=True,
                tool_names=tool_names,
                replay_code_execution=replay_code_execution,
                request_has_remote_mcp=request_has_remote_mcp,
            )
        if not isinstance(stored_response, dict) or not stored_response:
            return ()
        model_response: Final = with_tool_calls_named_as_declared(
            with_renamed_tool_calls(ModelResponse(**stored_response), tool_names.member_chat_names),
            declared_tool_names,
        )
        chat_completion_messages: Final = tuple(
            choice.message for choice in model_response.choices if hasattr(choice, "message")
        )
        for message in chat_completion_messages:
            _normalize_redacted_tool_call_arguments(message, custom_tool_names)
        return tuple(
            _replayed_stored_message(message, replay_code_execution, request_has_remote_mcp)
            for message in map(_without_unplaceable_thinking, chat_completion_messages)
        )

    @staticmethod
    async def get_proxy_server_request_from_spend_log(
        spend_log: Mapping[str, object],
    ) -> dict[str, object] | None:
        """
        Get the parsed proxy server request from the spend log
        """
        proxy_server_request: Final = spend_log.get("proxy_server_request") or "{}"
        stored_request_mapping: Final = as_str_mapping(proxy_server_request)
        proxy_server_request_dict: dict[str, object] | None = None
        if isinstance(stored_request_mapping, dict):
            proxy_server_request_dict = stored_request_mapping
        else:
            proxy_server_request_dict = json.loads(
                proxy_server_request  # pyright: ignore[reportArgumentType]  # loads raises its own TypeError
            )

        ############################################################
        # Check if user has setup cold storage for session handling
        ############################################################
        if ResponsesSessionHandler._should_check_cold_storage_for_full_payload(proxy_server_request_dict):
            # Try to get cold storage object key from spend log metadata
            _proxy_server_request_dict: dict[str, object] | None = None
            cold_storage_object_key = ResponsesSessionHandler._get_cold_storage_object_key_from_spend_log(spend_log)
            if cold_storage_object_key:
                # Use the object key directly from metadata
                _proxy_server_request_dict = (
                    await ResponsesSessionHandler.get_proxy_server_request_from_cold_storage_with_object_key(
                        object_key=cold_storage_object_key,
                    )
                )
            if _proxy_server_request_dict:
                proxy_server_request_dict = _proxy_server_request_dict

        return proxy_server_request_dict

    @staticmethod
    def _get_cold_storage_object_key_from_spend_log(
        spend_log: Mapping[str, object],
    ) -> str | None:
        """
        Extract the cold storage object key from spend log metadata.

        Args:
            spend_log: The spend log payload containing metadata

        Returns:
            Optional[str]: The cold storage object key if found, None otherwise
        """
        try:
            metadata_str: Final = spend_log.get("metadata", "{}")
            if isinstance(metadata_str, str):
                metadata_dict: Final[SpendLogsMetadata] = json.loads(metadata_str)
                return metadata_dict.get("cold_storage_object_key")
            elif isinstance(metadata_str, dict):
                return metadata_str.get("cold_storage_object_key")
            return None
        except (json.JSONDecodeError, TypeError, AttributeError):
            verbose_proxy_logger.debug("Failed to parse metadata from spend log to extract cold storage object key")
            return None

    @staticmethod
    async def get_proxy_server_request_from_cold_storage_with_object_key(
        object_key: str,
    ) -> dict[str, object] | None:
        """
        Get the proxy server request from cold storage using the object key directly.

        Args:
            object_key: The S3/GCS object key to retrieve

        Returns:
            Optional[dict]: The proxy server request dict or None if not found
        """
        verbose_proxy_logger.debug("inside get_proxy_server_request_from_cold_storage_with_object_key...")

        proxy_server_request_dict: Final = (
            await COLD_STORAGE_HANDLER.get_proxy_server_request_from_cold_storage_with_object_key(
                object_key=object_key,
            )
        )

        return proxy_server_request_dict

    @staticmethod
    def _should_check_cold_storage_for_full_payload(
        proxy_server_request_dict: Mapping[str, object] | None,
    ) -> bool:
        """
        Only check cold storage when both are true
        1. `LITELLM_TRUNCATED_PAYLOAD_FIELD` is in the proxy server request dict
        2. `litellm.cold_storage_custom_logger` is not None
        """
        configured_cold_storage_custom_logger: Final = litellm.cold_storage_custom_logger
        if configured_cold_storage_custom_logger is None:
            return False
        if proxy_server_request_dict is None:
            return True
        if len(proxy_server_request_dict) == 0:
            return True
        if LITELLM_TRUNCATED_PAYLOAD_FIELD in str(proxy_server_request_dict):
            return True
        return False

    @staticmethod
    async def get_all_spend_logs_for_previous_response_id(
        previous_response_id: str,
        client_response_ids: tuple[str, ...] = (),
    ) -> Sequence[Mapping[str, object]]:
        """
        Get all spend logs for a previous response id

        The referenced response's row is read first. A row written with a path to the root
        (``litellm_previous_response_ids`` in its metadata) names every earlier turn it continues, so
        only those rows plus the referenced one are read, which keeps a fork from replaying its
        siblings and the turns sent after the referenced response. A row written before paths were
        stored falls back to its whole session:

        SELECT session_id, api_key, "user", team_id FROM spend_logs WHERE request_id = previous_response_id, then
        SELECT * FROM spend_logs with that session_id and the same owner

        Only rows with the referenced response's owner are returned: the same user and team, and for a key with
        neither, the same key. The session id can be caller supplied, so matching on it alone would mix owners. A
        user's or team's regenerated or second key keeps the history; a key with neither does not, and turns written
        by another owner (an admin continuing the chain) are not replayed.

        A just-finished turn gets a short second chance: the worker that served it may
        still be writing its spend log when the follow-up arrives, and an empty result
        drops the whole conversation instead of erroring. Deployments that write no spend
        logs at all have nothing to wait for, so they keep the single original query.
        """
        from litellm.constants import (
            RESPONSES_SESSION_LOOKUP_MAX_ATTEMPTS,
            RESPONSES_SESSION_LOOKUP_RETRY_INTERVAL,
        )

        if "litellm.proxy.proxy_server" not in sys.modules:
            return []
        from litellm.proxy.proxy_server import disable_spend_logs, prisma_client
        from litellm.proxy.utils import query_raw_rows

        verbose_proxy_logger.debug("decoding response id=%s", previous_response_id)

        request_ids: Final = list(_referenced_request_ids(previous_response_id, client_response_ids))
        response_id: Final = request_ids[0]
        if prisma_client is None:
            return []

        max_attempts: Final = 1 if disable_spend_logs else RESPONSES_SESSION_LOOKUP_MAX_ATTEMPTS
        for attempt in range(max_attempts):
            if attempt:
                await asyncio.sleep(RESPONSES_SESSION_LOOKUP_RETRY_INTERVAL)
            read_spend_logs = partial(query_raw_rows, prisma_client.db)
            referenced_rows = await read_spend_logs(_REFERENCED_ROWS_QUERY, request_ids)
            if not referenced_rows:
                continue
            path = _path_through_referenced_rows(referenced_rows, request_ids)
            spend_logs = (
                await _with_turns_before_missed_lookups(
                    read_spend_logs, request_ids, path, await _spend_logs_along(read_spend_logs, request_ids, path)
                )
                if path is not None
                else await read_spend_logs(_SESSION_QUERY, request_ids)
            )
            verbose_proxy_logger.debug(
                "Found the following spend logs for previous response id %s: %s",
                response_id,
                json.dumps(spend_logs, indent=4, default=str),
            )
            return spend_logs

        verbose_proxy_logger.debug("Found no spend logs for previous response id %s", response_id)
        return []
