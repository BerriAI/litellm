import asyncio
import json
import sys
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from functools import reduce
from itertools import chain
from typing import TYPE_CHECKING, Any, Final, cast

import litellm
from litellm._logging import verbose_proxy_logger
from litellm.constants import (
    LITELLM_TRUNCATED_PAYLOAD_FIELD,
    REDACTED_BY_LITELLM,
    REDACTED_TOOL_CALL_ARGUMENTS_PLACEHOLDER,
)
from litellm.litellm_core_utils.cold_storage_handler import ColdStorageHandler
from litellm.litellm_core_utils.core_helpers import as_object_list, as_str_mapping
from litellm.litellm_core_utils.thinking_text_layout import replay_messages
from litellm.litellm_core_utils.tool_fields import (
    declared_function_names,
    truncate_tool_name,
    with_renamed_tool_calls,
    with_tool_calls_named_as_declared,
)
from litellm.responses.additional_tools import hoist_additional_tools
from litellm.responses.litellm_completion_transformation.client_tool_search import (
    bridge_client_tool_search,
    client_tool_search_loaded_tools,
)
from litellm.responses.utils import ResponsesAPIRequestUtils
from litellm.types.llms.openai import (
    AllMessageValues,
    ChatCompletionResponseMessage,
    GenericChatCompletionMessage,
    ResponseInputParam,
)
from litellm.types.utils import ChatCompletionMessageToolCall, Message, ModelResponse

if TYPE_CHECKING:
    from litellm.proxy._types import SpendLogsMetadata, SpendLogsPayload
    from litellm.responses.litellm_completion_transformation.transformation import (
        ChatCompletionSession,
    )
else:
    ChatCompletionSession = Any

########################################################
# Cold Storage Handler
########################################################
COLD_STORAGE_HANDLER: Final = ColdStorageHandler()
########################################################


def _normalize_redacted_tool_call_arguments(message: Message) -> None:
    """Redaction stores the bare sentinel (invalid JSON) in tool-call arguments;
    normalize replayed history to "{}" so provider converters can parse it."""
    for tool_call in message.tool_calls or []:
        if (function := getattr(tool_call, "function", None)) is not None and function.arguments == REDACTED_BY_LITELLM:
            function.arguments = REDACTED_TOOL_CALL_ARGUMENTS_PLACEHOLDER
    function_call: Final = message.function_call
    if function_call is not None and function_call.arguments == REDACTED_BY_LITELLM:
        function_call.arguments = REDACTED_TOOL_CALL_ARGUMENTS_PLACEHOLDER


_FAILED_TURN_STATUS: Final = "failure"


def _is_a_failed_turn(spend_log: "SpendLogsPayload") -> bool:
    return "status" in spend_log and spend_log["status"] == _FAILED_TURN_STATUS


def _stored_request_tools(proxy_server_request: Mapping[str, object] | None) -> Mapping[str, object] | None:
    """The stored turn's ``tools`` with its ``additional_tools`` items hoisted, as the bridge sent them."""
    if proxy_server_request is None:
        return None
    request_input: Final = proxy_server_request.get("input")
    if not isinstance(request_input, list):
        return proxy_server_request
    top_level_tools: Final = proxy_server_request.get("tools")
    stored_input: Final = cast(ResponseInputParam, request_input)  # cast-ok: forwarded as sent, as the bridge does
    hoisted: Final = hoist_additional_tools(stored_input, None).hoisted
    return {"tools": [*(top_level_tools if isinstance(top_level_tools, list) else ()), *hoisted]}


def _rebuilt_from_cold_storage(spend_log: "SpendLogsPayload", proxy_server_request: Mapping[str, object]) -> bool:
    stored_request: Final = str(spend_log.get("proxy_server_request") or "{}")
    return "input" not in proxy_server_request and (
        stored_request == "{}" or LITELLM_TRUNCATED_PAYLOAD_FIELD in stored_request
    )


def _declared_tool_names(
    spend_log: "SpendLogsPayload", proxy_server_request: Mapping[str, object] | None
) -> frozenset[str]:
    if proxy_server_request is None or not _rebuilt_from_cold_storage(spend_log, proxy_server_request):
        return frozenset()
    model_parameters: Final = as_str_mapping(proxy_server_request.get("model_parameters"))
    return frozenset() if model_parameters is None else declared_function_names(model_parameters.get("tools"))


def _input_item_named_as_declared(item: object, declared_names: frozenset[str]) -> object:
    fields: Final = as_str_mapping(item)
    if fields is None or fields.get("type") != "function_call" or fields.get("namespace"):
        return item
    name: Final = fields.get("name")
    if not isinstance(name, str) or name in declared_names or truncate_tool_name(name) not in declared_names:
        return item
    return {**fields, "name": truncate_tool_name(name)}


def _input_named_as_declared(stored_input: object, declared_names: frozenset[str]) -> object:
    items: Final = as_object_list(stored_input)
    if not declared_names or items is None:
        return stored_input
    return [_input_item_named_as_declared(item, declared_names) for item in items]


def _stored_instructions(proxy_server_request: Mapping[str, object] | None) -> str | None:
    instructions: Final = None if proxy_server_request is None else proxy_server_request.get("instructions")
    return instructions if isinstance(instructions, str) and instructions else None


def _is_redacted_request(proxy_server_request: Mapping[str, object] | None) -> bool:
    return (
        proxy_server_request is not None
        and proxy_server_request.get("messages") == [{"role": "user", "content": REDACTED_BY_LITELLM}]
        and not proxy_server_request.get("input")
        and not proxy_server_request.get("prompt")
    )


_MCP_AUTO_EXECUTE_OUTPUT_TYPES: Final = frozenset(("mcp_tools_fetched", "tool_execution_results"))


def _is_model_output(item: object) -> bool:
    match item:
        case {"type": str() as item_type}:
            return item_type not in _MCP_AUTO_EXECUTE_OUTPUT_TYPES
        case _:
            return True


def _stored_responses_api_output(stored_response: object) -> ResponseInputParam | None:
    match stored_response:
        case {"object": "response", "output": list() as output}:
            return [item for item in output if _is_model_output(item)]
        case {"object": "response"}:
            return []
        case _:
            return None


def _stored_input_key(proxy_server_request: Mapping[str, object]) -> str:
    return "input" if proxy_server_request.get("input") else "messages"


def _stored_input(proxy_server_request: Mapping[str, object]) -> object:
    return proxy_server_request.get(_stored_input_key(proxy_server_request))


def _replies_through(
    start: int,
    turn: int,
    proxy_server_requests: Sequence[Mapping[str, object] | None],
    resent_reply_count: Callable[[object], int | None],
) -> int:
    start_request: Final = proxy_server_requests[start] if start < len(proxy_server_requests) else None
    resent_replies: Final = None if start_request is None else resent_reply_count(_stored_input(start_request))
    return (resent_replies or 0) + turn - start


def _resends_over_redacted_turns(
    index: int,
    start: int,
    proxy_server_requests: Sequence[Mapping[str, object] | None],
    resent_reply_count: Callable[[object], int | None],
) -> bool:
    request: Final = proxy_server_requests[index]
    if request is None or not any(map(_is_redacted_request, proxy_server_requests[start:index])):
        return False
    resent_replies: Final = resent_reply_count(_stored_input(request))
    return resent_replies is not None and resent_replies >= _replies_through(
        start, index, proxy_server_requests, resent_reply_count
    )


@dataclass(frozen=True, slots=True)
class StoredTurns:
    spend_logs: tuple["SpendLogsPayload", ...]
    proxy_server_requests: tuple[Mapping[str, object] | None, ...]


def _replay_start(
    proxy_server_requests: Sequence[Mapping[str, object] | None],
    resent_reply_count: Callable[[object], int | None],
) -> int:
    return reduce(
        lambda start, index: (
            index if _resends_over_redacted_turns(index, start, proxy_server_requests, resent_reply_count) else start
        ),
        range(len(proxy_server_requests)),
        0,
    )


_INSTRUCTION_ROLES: Final = ("system", "developer")


def _is_instruction_item(item: object) -> bool:
    fields: Final = as_str_mapping(item)
    return (
        fields is not None and fields.get("type", "message") == "message" and fields.get("role") in _INSTRUCTION_ROLES
    )


def _instruction_items(proxy_server_request: Mapping[str, object] | None) -> tuple[object, ...]:
    stored_input: Final = None if proxy_server_request is None else as_object_list(_stored_input(proxy_server_request))
    return tuple(filter(_is_instruction_item, stored_input or ()))


def _replayed_request(
    index: int,
    proxy_server_request: Mapping[str, object] | None,
    start: int,
    earlier_instructions: tuple[object, ...],
) -> Mapping[str, object] | None:
    if proxy_server_request is None or index != start or not earlier_instructions:
        return proxy_server_request
    stored_input: Final = as_object_list(_stored_input(proxy_server_request))
    if stored_input is None:
        return proxy_server_request
    return {**proxy_server_request, _stored_input_key(proxy_server_request): [*earlier_instructions, *stored_input]}


class ResponsesSessionHandler:
    @staticmethod
    async def get_chat_completion_message_history_for_previous_response_id(
        previous_response_id: str,
        item_cache_control: bool = False,
        client_response_ids: tuple[str, ...] = (),
        stored_turns: StoredTurns | None = None,
        replays_runs_in_order: bool = False,
        keeps_assistant_block_order: bool = False,
        replays_claude_code_runs: bool = False,
    ) -> ChatCompletionSession:
        """
        Return the chat completion message history for a previous response id
        """
        from litellm.responses.litellm_completion_transformation.transformation import (
            ChatCompletionSession,
            resent_reply_count,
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

        litellm_session_id: str | None = None
        if len(all_spend_logs) > 0:
            litellm_session_id = all_spend_logs[0].get("session_id")

        chat_completion_message_history: list[
            AllMessageValues
            | GenericChatCompletionMessage
            | ChatCompletionMessageToolCall
            | ChatCompletionResponseMessage
            | Message
        ] = []
        proxy_server_requests: Final = turns.proxy_server_requests
        start: Final = _replay_start(proxy_server_requests, resent_reply_count)
        earlier_instructions: Final = tuple(chain.from_iterable(map(_instruction_items, proxy_server_requests[:start])))
        replayed_requests: Final = [
            _replayed_request(index, proxy_server_requests[index], start, earlier_instructions)
            for index in range(start, len(proxy_server_requests))
        ]
        for spend_log, proxy_server_request_dict in zip(all_spend_logs[start:], replayed_requests):
            chat_completion_message_history = (
                ResponsesSessionHandler.extend_chat_completion_message_with_spend_log_payload(
                    spend_log=spend_log,
                    proxy_server_request_dict=proxy_server_request_dict,
                    chat_completion_message_history=chat_completion_message_history,
                    item_cache_control=item_cache_control,
                    replays_runs_in_order=replays_runs_in_order,
                    keeps_assistant_block_order=keeps_assistant_block_order,
                    replays_claude_code_runs=replays_claude_code_runs,
                )
            )

        verbose_proxy_logger.debug(
            "chat_completion_message_history %s",
            json.dumps(chat_completion_message_history, indent=4, default=str),
        )
        return ChatCompletionSession(
            messages=chat_completion_message_history,
            litellm_session_id=litellm_session_id,
            instructions=next(
                (
                    instructions
                    for instructions in map(_stored_instructions, reversed(proxy_server_requests))
                    if instructions
                ),
                None,
            ),
            replays_redacted_turns=any(map(_is_redacted_request, proxy_server_requests[start:])),
            replayed_replies=_replies_through(
                start, len(proxy_server_requests), proxy_server_requests, resent_reply_count
            ),
        )

    @staticmethod
    async def get_stored_turns_for_previous_response_id(
        previous_response_id: str,
        client_response_ids: tuple[str, ...] = (),
    ) -> StoredTurns:
        spend_logs: Final = tuple(
            spend_log
            for spend_log in await ResponsesSessionHandler.get_all_spend_logs_for_previous_response_id(
                previous_response_id, client_response_ids
            )
            if not _is_a_failed_turn(spend_log)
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
    def client_tool_search_tools_loaded_before(stored_turns: StoredTurns) -> tuple[Mapping[str, object], ...]:
        return tuple(
            chain.from_iterable(
                client_tool_search_loaded_tools(request.get("input"))
                for request in stored_turns.proxy_server_requests
                if request is not None
            )
        )

    @staticmethod
    def extend_chat_completion_message_with_spend_log_payload(
        spend_log: "SpendLogsPayload",
        proxy_server_request_dict: Mapping[str, object] | None,
        chat_completion_message_history: list[
            AllMessageValues
            | GenericChatCompletionMessage
            | ChatCompletionMessageToolCall
            | ChatCompletionResponseMessage
            | Message
        ],
        item_cache_control: bool = False,
        replays_runs_in_order: bool = False,
        keeps_assistant_block_order: bool = False,
        replays_claude_code_runs: bool = False,
    ):
        """
        Extend the chat completion message history with the spend log payload
        """
        from litellm.responses.litellm_completion_transformation.transformation import (
            LiteLLMCompletionResponsesConfig,
        )

        response_input_param: str | ResponseInputParam | None = None
        declared_tool_names: Final = _declared_tool_names(spend_log, proxy_server_request_dict)

        ############################################################
        # Add Input messages for this Spend Log
        ############################################################
        if proxy_server_request_dict:
            _response_input_param: Final = _input_named_as_declared(
                _stored_input(proxy_server_request_dict),
                declared_tool_names,
            )
            if isinstance(_response_input_param, (str, list)):
                response_input_param = _response_input_param
            elif isinstance(_response_input_param, dict):
                response_input_param = cast(
                    ResponseInputParam,
                    [_response_input_param],
                )

        if response_input_param:
            chat_completion_message_history.extend(
                LiteLLMCompletionResponsesConfig.transform_responses_api_input_to_messages(
                    input=bridge_client_tool_search(response_input_param, None).input,
                    responses_api_request={
                        "tools": LiteLLMCompletionResponsesConfig.request_tools(
                            _stored_request_tools(proxy_server_request_dict)
                        )
                    },
                    replay_reasoning=True,
                    item_cache_control=item_cache_control,
                    replay_tool_search=True,
                    replay_claude_code_runs=replays_claude_code_runs,
                    keeps_assistant_block_order=keeps_assistant_block_order,
                )
            )

        ############################################################
        # Add Output messages for this Spend Log
        ############################################################
        _response_output: Final = spend_log.get("response", "{}")
        stored_responses_api_output: Final = _stored_responses_api_output(_response_output)
        if stored_responses_api_output is not None:
            chat_completion_message_history.extend(
                LiteLLMCompletionResponsesConfig.transform_responses_api_input_to_messages(
                    input=bridge_client_tool_search(stored_responses_api_output, None).input,
                    responses_api_request={},
                    replay_reasoning=True,
                    item_cache_control=item_cache_control,
                    replay_tool_search=True,
                    replay_claude_code_runs=replays_claude_code_runs,
                    keeps_assistant_block_order=keeps_assistant_block_order,
                )
            )
        elif isinstance(_response_output, dict) and _response_output and _response_output != {}:
            # transform `ChatCompletion Response` to `ResponsesAPIResponse`
            model_response: Final = with_tool_calls_named_as_declared(
                with_renamed_tool_calls(
                    ModelResponse(**_response_output),
                    LiteLLMCompletionResponsesConfig.member_chat_names(
                        LiteLLMCompletionResponsesConfig.request_tools(_stored_request_tools(proxy_server_request_dict))
                    ),
                ),
                declared_tool_names,
            )
            replayed_messages: Final = tuple(
                chain.from_iterable(
                    replay_messages(choice.message) if replays_runs_in_order else (choice.message,)
                    for choice in model_response.choices
                    if hasattr(choice, "message")
                )
            )
            for message in replayed_messages:
                _normalize_redacted_tool_call_arguments(message)
            chat_completion_message_history.extend(replayed_messages)
        return chat_completion_message_history

    @staticmethod
    async def get_proxy_server_request_from_spend_log(
        spend_log: "SpendLogsPayload",
    ) -> dict[str, object] | None:
        """
        Get the parsed proxy server request from the spend log
        """
        proxy_server_request: Final[str | dict] = spend_log.get("proxy_server_request") or "{}"
        proxy_server_request_dict: dict[str, object] | None = None
        if isinstance(proxy_server_request, dict):
            proxy_server_request_dict = proxy_server_request
        else:
            proxy_server_request_dict = json.loads(proxy_server_request)

        ############################################################
        # Check if user has setup cold storage for session handling
        ############################################################
        if ResponsesSessionHandler._should_check_cold_storage_for_full_payload(proxy_server_request_dict):
            # Try to get cold storage object key from spend log metadata
            _proxy_server_request_dict: dict | None = None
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
        spend_log: "SpendLogsPayload",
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
    ) -> dict | None:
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
    ) -> "list[SpendLogsPayload]":
        """
        Get all spend logs for a previous response id


        SQL query

        SELECT session_id FROM spend_logs WHERE response_id = previous_response_id, SELECT * FROM spend_logs WHERE session_id = session_id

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

        verbose_proxy_logger.debug("decoding response id=%s", previous_response_id)

        decoded_response_id: Final = ResponsesAPIRequestUtils.decode_responses_api_response_id(previous_response_id)
        response_id: Final = decoded_response_id.get("response_id", previous_response_id)
        request_ids: Final = list(dict.fromkeys((response_id, previous_response_id, *client_response_ids)))
        if prisma_client is None:
            return []

        query: Final = """
            WITH matching_session AS (
                SELECT session_id
                FROM "LiteLLM_SpendLogs"
                WHERE request_id = ANY($1::text[])
            )
            SELECT *
            FROM "LiteLLM_SpendLogs"
            WHERE session_id IN (SELECT session_id FROM matching_session)
            ORDER BY "endTime" ASC;
        """

        max_attempts: Final = 1 if disable_spend_logs else RESPONSES_SESSION_LOOKUP_MAX_ATTEMPTS
        for attempt in range(max_attempts):
            if attempt:
                await asyncio.sleep(RESPONSES_SESSION_LOOKUP_RETRY_INTERVAL)
            if spend_logs := await prisma_client.db.query_raw(query, request_ids):
                verbose_proxy_logger.debug(
                    "Found the following spend logs for previous response id %s: %s",
                    response_id,
                    json.dumps(spend_logs, indent=4, default=str),
                )
                return spend_logs

        verbose_proxy_logger.debug("Found no spend logs for previous response id %s", response_id)
        return []
