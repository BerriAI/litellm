from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any, Final, TypedDict, cast

import httpx
from openai.types.responses import ResponseFunctionWebSearch
from typing_extensions import ReadOnly
from typing_extensions import TypedDict as ExtraItemsTypedDict

from litellm._logging import verbose_logger
from litellm._uuid import uuid
from litellm.litellm_core_utils.agentic_loop_settings import validated_max_agentic_loops
from litellm.litellm_core_utils.allowed_tools_tool_choice import (
    NO_GATEWAY_TOOLS,
    GatewayTools,
    allowed_tools_tool_choice_in_auto_mode,
    is_allowed_tools_tool_choice,
)
from litellm.responses.litellm_completion_transformation.streaming_iterator import LiteLLMCompletionStreamingIterator
from litellm.responses.mcp.request_context import MCPRequestContext
from litellm.responses.mcp.stream_round_billing import StreamedRoundBilling
from litellm.responses.streaming_iterator import (
    BaseResponsesAPIStreamingIterator,
    partial_responses_incomplete_event_on_disconnect,
    provider_request_id_headers_of_responses_stream,
)
from litellm.responses.utils import ResponsesAPIRequestUtils
from litellm.types.llms.openai import (
    BaseLiteLLMOpenAIResponseObject,
    ErrorEvent,
    ErrorEventError,
    MCPCallArgumentsDeltaEvent,
    MCPCallArgumentsDoneEvent,
    MCPCallCompletedEvent,
    MCPCallFailedEvent,
    MCPCallInProgressEvent,
    MCPListToolsCompletedEvent,
    MCPListToolsFailedEvent,
    MCPListToolsInProgressEvent,
    ResponseAPIUsage,
    ResponseIncompleteEvent,
    ResponseInputParam,
    ResponsesAPIResponse,
    ResponsesAPIStreamEvents,
    ResponsesAPIStreamingResponse,
)

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Iterator

    from mcp.types import Tool as MCPTool

    from litellm.responses.mcp.litellm_proxy_mcp_handler import MCPToolResult
    from litellm.types.proxy.auth.user_api_key_auth import UserAPIKeyAuth
else:
    MCPTool = Any

MAX_MCP_TOOL_CALL_ROUNDS: Final = 5
ROUND_CAP_NOTE: Final = (
    "Automated notice from the gateway, not part of the tool result and not written by the user. "
    "It applies to the next reply only. "
    "The tool call limit for that reply has been reached, so no more tools can run in it. "
    "Do not call tools and do not write tool calls as text. "
    "Answer now, using only the tool results above, and keep any output format the earlier instructions asked for. "
    "If any requested step was not run, say that the tool call limit was reached, "
    "report what each completed tool call returned, including anything it created or changed "
    "and any call that failed, and name the requested steps that were not run. "
    "If every requested step was completed, give the same answer you would have given without this notice "
    "and do not mention the limit."
)


class _FollowUpRequest(ExtraItemsTypedDict, total=False, extra_items=object):
    input: ReadOnly[str | ResponseInputParam]
    model: ReadOnly[str]


class _KeptToolChoice(TypedDict, total=False):
    tool_choice: ReadOnly[object]


def _with_round_cap_note(history: ResponseInputParam) -> ResponseInputParam:
    """
    The follow-up input with the cap note at the end of the last tool result.

    The note rides in the tool result and never in a message of its own, so a guardrail that scans the
    last user message still scans what the user wrote.
    """
    last_item: Final = history[-1] if history else None
    if not isinstance(last_item, dict) or last_item.get("type") != "function_call_output":
        return history
    return cast(  # cast-ok: the last item is rebuilt with the same keys
        "ResponseInputParam", [*history[:-1], {**last_item, "output": f"{last_item.get('output')}\n\n{ROUND_CAP_NOTE}"}]
    )


def _output_items(response: ResponsesAPIResponse) -> Sequence[object]:
    """Read a response's output items as plain objects; the field is a wide union of item models."""
    return tuple(cast("Sequence[object]", response.output))  # cast-ok: items are only carried, never inspected


def _item_field(item: object, name: str) -> object:
    """One field of a response item, which is either a dict or a model."""
    return item.get(name) if isinstance(item, dict) else getattr(item, name, None)


def _function_call_id(item: object) -> str | None:
    """The call id of a function_call item, None for every other item kind."""
    item_type: Final = _item_field(item, "type")
    if item_type != "function_call":
        return None
    call_id: Final = _item_field(item, "call_id") or _item_field(item, "id")
    return call_id if isinstance(call_id, str) else None


def _set_event_field(event: ResponsesAPIStreamingResponse, name: str, value: object) -> None:
    """Events are pydantic models with extra fields allowed, so any event type can carry the field."""
    setattr(event, name, value)


async def create_mcp_list_tools_events(
    mcp_tools_with_litellm_proxy: Sequence[Mapping[str, object]],
    user_api_key_auth: "UserAPIKeyAuth | None",
    base_item_id: str,
    pre_processed_mcp_tools: list[MCPTool],
) -> list[ResponsesAPIStreamingResponse]:
    """Create MCP discovery events using pre-processed tools from the parent"""

    events: Final[list[ResponsesAPIStreamingResponse]] = []

    try:
        # Extract MCP server names
        _mcp_servers: Final = [
            server_url.split("/")[-1]
            for tool in mcp_tools_with_litellm_proxy
            if isinstance(tool, dict)
            and "server_url" in tool
            and isinstance(server_url := tool.get("server_url"), str)
            and server_url.startswith("litellm_proxy/mcp/")
        ]

        # Emit list tools in progress event
        in_progress_event: Final = MCPListToolsInProgressEvent(
            type=ResponsesAPIStreamEvents.MCP_LIST_TOOLS_IN_PROGRESS,
            sequence_number=1,
            output_index=0,
            item_id=base_item_id,
        )
        events.append(in_progress_event)

        # Use the pre-processed MCP tools that were already fetched, filtered, and deduplicated by the parent
        filtered_mcp_tools: Final = pre_processed_mcp_tools

        # Emit list tools completed event
        completed_event: Final = MCPListToolsCompletedEvent(
            type=ResponsesAPIStreamEvents.MCP_LIST_TOOLS_COMPLETED,
            sequence_number=2,
            output_index=0,
            item_id=base_item_id,
        )
        events.append(completed_event)

        # Add output_item.done event with the actual tools list (matching OpenAI format)
        from litellm.types.llms.openai import OutputItemDoneEvent

        # Extract server label from the first MCP tool config
        server_label = ""
        if mcp_tools_with_litellm_proxy:
            first_tool: Final = mcp_tools_with_litellm_proxy[0]
            if isinstance(first_tool, dict):
                server_label_value: Final = first_tool.get("server_label", "")
                server_label = str(server_label_value) if server_label_value is not None else ""

        # Format tools for OpenAI output_item.done format
        formatted_tools: Final = [
            {
                "name": getattr(tool, "name", "unknown"),
                "description": getattr(tool, "description", ""),
                "annotations": {"read_only": False},
                **dict.fromkeys(
                    ("input_schema",) if hasattr(tool, "input_schema") else (),
                    getattr(tool, "input_schema", None),
                ),
            }
            for tool in filtered_mcp_tools
        ]

        # Create the output_item.done event with MCP tools list
        output_item_done_event = OutputItemDoneEvent(
            type=ResponsesAPIStreamEvents.OUTPUT_ITEM_DONE,
            output_index=0,
            item=BaseLiteLLMOpenAIResponseObject(
                **{
                    "id": base_item_id,
                    "type": "mcp_list_tools",
                    "server_label": server_label,
                    "tools": formatted_tools,
                }
            ),
        )
        events.append(output_item_done_event)

        verbose_logger.debug("Created %s MCP discovery events", len(events))

    except Exception as e:
        verbose_logger.exception("Error creating MCP list tools events: %s", e)

        # Emit failed event on error
        failed_event: Final = MCPListToolsFailedEvent(
            type=ResponsesAPIStreamEvents.MCP_LIST_TOOLS_FAILED,
            sequence_number=2,
            output_index=0,
            item_id=base_item_id,
        )
        events.append(failed_event)

        # Still emit output_item.done event even on failure (with empty tools list)
        from litellm.types.llms.openai import OutputItemDoneEvent

        output_item_done_event = OutputItemDoneEvent(
            type=ResponsesAPIStreamEvents.OUTPUT_ITEM_DONE,
            output_index=0,
            item=BaseLiteLLMOpenAIResponseObject(
                **{
                    "id": base_item_id,
                    "type": "mcp_list_tools",
                    "server_label": "",
                    "tools": [],
                }
            ),
        )
        events.append(output_item_done_event)

    return events


def create_mcp_call_events(
    tool_name: str,
    tool_call_id: str | None,
    arguments: str,
    result: str | None = None,
    base_item_id: str | None = None,
    sequence_start: int = 1,
    output_index: int = 0,
) -> list[ResponsesAPIStreamingResponse]:
    """Create MCP call events following OpenAI's specification"""
    events: Final[list[ResponsesAPIStreamingResponse]] = []
    item_id: Final = base_item_id or f"mcp_{uuid.uuid4().hex[:8]}"

    # MCP call in progress event
    in_progress_event: Final = MCPCallInProgressEvent(
        type=ResponsesAPIStreamEvents.MCP_CALL_IN_PROGRESS,
        sequence_number=sequence_start,
        output_index=output_index,
        item_id=item_id,
    )
    events.append(in_progress_event)

    # MCP call arguments delta event (streaming the arguments)
    arguments_delta_event: Final = MCPCallArgumentsDeltaEvent(
        type=ResponsesAPIStreamEvents.MCP_CALL_ARGUMENTS_DELTA,
        output_index=output_index,
        item_id=item_id,
        delta=arguments,  # JSON string with arguments
        sequence_number=sequence_start + 1,
    )
    events.append(arguments_delta_event)

    # MCP call arguments done event
    arguments_done_event: Final = MCPCallArgumentsDoneEvent(
        type=ResponsesAPIStreamEvents.MCP_CALL_ARGUMENTS_DONE,
        output_index=output_index,
        item_id=item_id,
        arguments=arguments,  # Complete JSON string with finalized arguments
        sequence_number=sequence_start + 2,
    )
    events.append(arguments_done_event)

    # MCP call completed event (or failed if result indicates failure)
    if result is not None:
        completed_event: Final = MCPCallCompletedEvent(
            type=ResponsesAPIStreamEvents.MCP_CALL_COMPLETED,
            sequence_number=sequence_start + 3,
            item_id=item_id,
            output_index=output_index,
        )
        events.append(completed_event)

        # Add output_item.done event with the tool call result
        from litellm.types.llms.openai import OutputItemDoneEvent

        output_item_done_event: Final = OutputItemDoneEvent(
            type=ResponsesAPIStreamEvents.OUTPUT_ITEM_DONE,
            output_index=output_index,
            item=BaseLiteLLMOpenAIResponseObject(
                **{
                    "id": item_id,
                    "type": "mcp_call",
                    "approval_request_id": f"mcpr_{uuid.uuid4().hex[:8]}",
                    "arguments": arguments,
                    "error": None,
                    "name": tool_name,
                    "output": result,
                    "server_label": "litellm",
                }
            ),
        )
        events.append(output_item_done_event)
    else:
        failed_event: Final = MCPCallFailedEvent(
            type=ResponsesAPIStreamEvents.MCP_CALL_FAILED,
            sequence_number=sequence_start + 3,
            item_id=item_id,
            output_index=output_index,
        )
        events.append(failed_event)

    return events


class MCPEnhancedStreamingIterator(BaseResponsesAPIStreamingIterator):
    """
    A complete MCP streaming iterator that handles the entire flow:
    1. Immediately emits MCP discovery events
    2. Makes the first LLM call and streams its response
    3. Handles tool execution and follow-up calls for auto-execute tools
    4. Emits tool execution events in the stream
    """

    model: str
    tool_results: "Sequence[MCPToolResult]"

    def __init__(
        self,
        base_iterator: "BaseResponsesAPIStreamingIterator | ResponsesAPIResponse | None",  # created internally when None
        mcp_events: list[ResponsesAPIStreamingResponse],
        tool_server_map: dict[str, str],
        mcp_tools_with_litellm_proxy: Sequence[Mapping[str, object]] | None = None,
        user_api_key_auth: "UserAPIKeyAuth | None" = None,
        original_request_params: dict[str, Any] | None = None,
        served_tools: Sequence[MCPTool] | None = None,
        tool_choice: object = None,
        gateway: GatewayTools = NO_GATEWAY_TOOLS,
    ):
        # MCP setup
        self.mcp_tools_with_litellm_proxy = mcp_tools_with_litellm_proxy or []
        self.user_api_key_auth = user_api_key_auth
        self.original_request_params = original_request_params or {}
        self._follow_up_history: str | ResponseInputParam | None = self.original_request_params.get("input")
        configured_rounds: Final = validated_max_agentic_loops(
            self.original_request_params.get("max_agentic_loops"), field="litellm_params.max_agentic_loops"
        )
        self.max_tool_call_rounds: int = MAX_MCP_TOOL_CALL_ROUNDS if configured_rounds is None else configured_rounds
        self.should_auto_execute = self._should_auto_execute_tools()

        # Streaming state management
        self.phase = "initial_response"  # initial_response -> mcp_discovery -> (continue_initial_response <-> tool_execution) -> finished
        self.finished = False

        # Event queues and generation flags
        self.mcp_discovery_events: list[ResponsesAPIStreamingResponse] = (
            mcp_events  # Pre-generated MCP discovery events
        )
        self.tool_execution_events: list[ResponsesAPIStreamingResponse] = []
        self.mcp_discovery_generated = True  # Events are already generated
        self.mcp_events = mcp_events  # Store the initial MCP events for backward compatibility
        self.tool_server_map = tool_server_map
        self.tool_choice: Final = tool_choice
        self.gateway: Final = gateway
        self.served_tools = tuple(served_tools) if served_tools is not None else None

        # Iterator references
        self.base_iterator: BaseResponsesAPIStreamingIterator | ResponsesAPIResponse | None = (
            base_iterator  # Will be created when needed
        )

        # Response collection for tool execution
        self.collected_response: ResponsesAPIResponse | None = None

        # Counts completed rounds of tool execution, so a model that keeps
        # calling tools (e.g. retrying after an error) can't loop forever.
        # Capped in _create_follow_up_iterator, which drops "tools" from the
        # request once the cap is hit so the model must answer in text.
        self.tool_call_round = 0
        # The collected_response that self.tool_results was computed from.
        # _create_follow_up_iterator only builds a follow-up when this is
        # still the current collected_response — otherwise a round whose
        # response had no tool calls (e.g. the model finally answered in
        # text) would incorrectly reuse tool_results left over from an
        # earlier round and keep looping instead of finishing.
        self._tool_results_for_response: ResponsesAPIResponse | None = None

        # Set up model metadata (will be updated when we get the real iterator)
        self.model = self.original_request_params.get("model", "unknown")
        self.litellm_metadata = {}
        self.custom_llm_provider = self.original_request_params.get("custom_llm_provider", None)
        self.litellm_call_id = self.original_request_params.get("litellm_call_id")
        self.litellm_trace_id = self.original_request_params.get("litellm_trace_id")

        self._extract_mcp_headers_from_params()

        # Mark as async iterator
        self.is_async = True

        # Track if we've emitted initial OpenAI lifecycle events
        self.initial_events_emitted = False

        # Cache the response ID to ensure consistency across all events
        self._cached_response_id: str | None = None

        self._initial_creation_error: Exception | None = None
        self._stream_error: Exception | None = None
        self._error_event_emitted = False
        self._last_sequence_number = 0

        self._round_index = 0
        self._output_index_offset = 0
        self._round_max_output_index = -1
        self._composed_output: list[object] = []  # mutable-ok: grows as each round finishes
        self._pending_mcp_call_items: list[dict[str, object]] = []  # mutable-ok: grows per executed tool
        self._iteration_started = False
        self._round_billing: StreamedRoundBilling | None = None
        self._bridged_round_billed: LiteLLMCompletionStreamingIterator | None = None

    def _extract_mcp_headers_from_params(self) -> None:
        """Extract MCP headers from original request params to pass to tool calls"""

        from starlette.datastructures import Headers

        from litellm.proxy.mcp_server.auth.user_api_key_auth_mcp import (
            MCPRequestHandler,
        )

        raw_headers_from_request: Final = ResponsesAPIRequestUtils.mcp_raw_headers(
            self.original_request_params.get("secret_fields"), self.user_api_key_auth
        )

        # Extract MCP-specific headers
        self.mcp_auth_header: str | None = None
        self.mcp_server_auth_headers: dict[str, dict[str, str]] | None = None
        self.oauth2_headers: dict[str, str] | None = None
        self.raw_headers: dict[str, str] | None = raw_headers_from_request

        if raw_headers_from_request:
            headers_obj: Final = Headers(raw_headers_from_request)
            self.mcp_auth_header = MCPRequestHandler.get_mcp_auth_header_from_headers(headers_obj)
            self.mcp_server_auth_headers = MCPRequestHandler.get_mcp_server_auth_headers_from_headers(headers_obj)
            self.oauth2_headers = MCPRequestHandler.get_oauth2_headers_from_headers(headers_obj)

        # Also check if headers are provided in tools array (from request body)
        tools: Final[Sequence[object] | None] = self.original_request_params.get("tools")
        if tools:
            for tool in tools:
                if isinstance(tool, dict) and tool.get("type") == "mcp":
                    tool_headers = tool.get("headers", {})
                    if tool_headers and isinstance(tool_headers, dict):
                        # Merge tool headers into mcp_server_auth_headers
                        headers_obj_from_tool = Headers(tool_headers)
                        tool_mcp_server_auth_headers = MCPRequestHandler.get_mcp_server_auth_headers_from_headers(
                            headers_obj_from_tool
                        )

                        if tool_mcp_server_auth_headers:
                            if self.mcp_server_auth_headers is None:
                                self.mcp_server_auth_headers = {}
                            # Merge the headers from tool into existing headers
                            for (
                                server_alias,
                                headers_dict,
                            ) in tool_mcp_server_auth_headers.items():
                                if server_alias not in self.mcp_server_auth_headers:
                                    self.mcp_server_auth_headers[server_alias] = {}
                                self.mcp_server_auth_headers[server_alias].update(headers_dict)

                        # Also merge raw headers
                        if self.raw_headers is None:
                            self.raw_headers = {}
                        self.raw_headers.update(tool_headers)

    def _should_auto_execute_tools(self) -> bool:
        """Check if tools should be auto-executed"""
        from litellm.responses.mcp.litellm_proxy_mcp_handler import (
            LiteLLM_Proxy_MCP_Handler,
        )

        return LiteLLM_Proxy_MCP_Handler.should_auto_execute_tools(self.mcp_tools_with_litellm_proxy)

    def _make_stream_error_event(self) -> ResponsesAPIStreamingResponse:
        err: Final = self._stream_error
        status_code: Final[object] = getattr(err, "status_code", None)
        return ErrorEvent(
            type=ResponsesAPIStreamEvents.ERROR,
            sequence_number=self._last_sequence_number + 1,
            error=ErrorEventError(
                type="mcp_gateway_error",
                code=str(status_code) if status_code is not None else "internal_error",
                message=str(err) if err is not None else "MCP gateway stream failed",
                param=None,
            ),
        )

    def __aiter__(self):
        return self

    async def __anext__(self) -> ResponsesAPIStreamingResponse:
        if not self._iteration_started:
            self._iteration_started = True
            self._round_billing = self._bill_rounds_on_one_row()
        try:
            chunk: Final = await self._anext_impl()
        except Exception:
            if self._round_billing is not None:
                self._round_billing.finish()
            raise
        sequence_number: Final = getattr(chunk, "sequence_number", None)
        if isinstance(sequence_number, int):
            if sequence_number <= self._last_sequence_number and self._last_sequence_number > 0:
                self._last_sequence_number += 1
                _set_event_field(chunk, "sequence_number", self._last_sequence_number)
            else:
                self._last_sequence_number = max(self._last_sequence_number, sequence_number)
        return chunk

    def __del__(self) -> None:
        round_billing: Final[object] = getattr(self, "_round_billing", None)
        if isinstance(round_billing, StreamedRoundBilling):
            round_billing.release_abandoned()

    def record_relayed_reasoning(self, reasoning: str) -> None:
        if isinstance(self.base_iterator, BaseResponsesAPIStreamingIterator):
            self.base_iterator.record_relayed_reasoning(reasoning)

    def record_relayed_web_search_call(self, call: ResponseFunctionWebSearch) -> None:
        if isinstance(self.base_iterator, BaseResponsesAPIStreamingIterator):
            self.base_iterator.record_relayed_web_search_call(call)

    def partial_response_on_disconnect(self) -> ResponseIncompleteEvent | None:
        return partial_responses_incomplete_event_on_disconnect(self.base_iterator)

    def _bill_rounds_on_one_row(self) -> StreamedRoundBilling | None:
        if not self.should_auto_execute:
            return None
        if isinstance(self.base_iterator, LiteLLMCompletionStreamingIterator):
            return StreamedRoundBilling(self.base_iterator.litellm_logging_obj)
        if isinstance(self.base_iterator, BaseResponsesAPIStreamingIterator):
            return StreamedRoundBilling(self.base_iterator.logging_obj)
        return None

    def _restore_round_headers(self, logged_event: ResponsesAPIStreamingResponse) -> None:
        if isinstance(self.base_iterator, LiteLLMCompletionStreamingIterator):
            return
        if isinstance(self.base_iterator, BaseResponsesAPIStreamingIterator):
            self.base_iterator._restore_provider_response_headers(logged_event)

    def usage_with_missing_counts_filled(self, usage: object) -> ResponseAPIUsage | None:
        base: Final = self.base_iterator
        return (
            base.usage_with_missing_counts_filled(usage)
            if isinstance(base, BaseResponsesAPIStreamingIterator)
            else None
        )

    def _with_billed_usage(self, response: ResponsesAPIResponse) -> ResponsesAPIResponse:
        filled: Final = self.usage_with_missing_counts_filled(response.usage)
        return response if filled is None else response.model_copy(update={"usage": filled})

    def _round_billed_early(self) -> bool:
        return self._bridged_round_billed is not None and self._bridged_round_billed is self.base_iterator

    def _bill_finished_bridged_round(self) -> None:
        base: Final = self.base_iterator
        if self._round_billing is None or not isinstance(base, LiteLLMCompletionStreamingIterator):
            return
        if self._round_billed_early():
            return
        finished: Final = base.finished_round_event()
        if finished is None:
            return
        self._bridged_round_billed = base
        round_output: Final = _output_items(finished.response)
        self._round_billing.complete_round(
            finished,
            finished.response,
            round_output
            if finished.type == ResponsesAPIStreamEvents.RESPONSE_INCOMPLETE
            else (*self._composed_output, *round_output),
            self._restore_round_headers,
        )

    async def _anext_impl(self) -> ResponsesAPIStreamingResponse:
        """
        Phase-based streaming:
        1. initial_response - Stream the first LLM response (includes response.created, response.in_progress, response.output_item.added)
        2. mcp_discovery - Emit MCP discovery events (after response.output_item.added)
        3. continue_initial_response - Stream the current round's response (initial or follow-up).
           On completion, if auto-execute is on and the response contains tool calls, loops back
           through tool_execution/follow-up instead of ending, up to self.max_tool_call_rounds.
        4. tool_execution - Emit tool execution events
        5. finished - End iteration
        """

        # Phase 1: Initial Response Stream (emit standard OpenAI events first)
        if self.phase == "initial_response":
            result: Final = await self._handle_initial_response_phase()
            if result is not None:
                return result

        # Phase 2: MCP Discovery Events (after response.output_item.added)
        if self.phase == "mcp_discovery":
            # Emit MCP discovery events
            if self.mcp_discovery_events:
                return self.mcp_discovery_events.pop(0)
            self.phase = "continue_initial_response"
            # Fall through to continue processing the initial response

        # Phase 3: Continue Initial Response (after MCP discovery events)
        if self.phase == "continue_initial_response":
            try:
                return await self._process_base_iterator_chunk()
            except StopAsyncIteration:
                # Initial response ended, move to next phase
                if self.should_auto_execute and self.collected_response:
                    self.phase = "tool_execution"
                    await self._generate_tool_execution_events()
                else:
                    self.phase = "finished"
                    raise

        # Phase 4: Tool Execution Events
        if self.phase == "tool_execution":
            if self._stream_error is not None:
                self.phase = "finished"
                return await self._anext_impl()
            # Emit any queued tool execution events
            if self.tool_execution_events:
                return self.tool_execution_events.pop(0)

            # Route the follow-up call back through continue_initial_response so
            # its completion is checked for further tool calls the same way the
            # initial response is — otherwise a model that needs a second round
            # of tool calls (e.g. retrying after an error) would have that round
            # silently dropped and the stream would end with no final text.
            await self._create_follow_up_iterator()
            if self.base_iterator is not None:
                self.phase = "continue_initial_response"
                return await self._anext_impl()
            self.phase = "finished"
            if self._stream_error is not None and not self._error_event_emitted:
                self._error_event_emitted = True
                return self._make_stream_error_event()
            raise StopAsyncIteration

        # Phase 6: Finished
        if self.phase == "finished":
            if self._stream_error is not None and not self._error_event_emitted:
                self._error_event_emitted = True
                return self._make_stream_error_event()
            raise StopAsyncIteration

        # Should not reach here
        raise StopAsyncIteration

    async def _handle_initial_response_phase(
        self,
    ) -> ResponsesAPIStreamingResponse | None:
        """
        Handle Phase 1: Initial Response Stream.

        Returns a chunk to emit, or None to fall through to the next phase.
        Raises StopAsyncIteration when the stream is exhausted with no auto-execution.
        """
        if self.base_iterator is None:
            await self._create_initial_response_iterator()

        if self.base_iterator is None:
            # LLM call failed — still emit MCP discovery events before finishing
            if self.mcp_discovery_events:
                self.phase = "mcp_discovery"
            else:
                self.phase = "finished"
                raise StopAsyncIteration
            return None

        if self.base_iterator:
            if hasattr(self.base_iterator, "__anext__"):
                try:
                    chunk: Final[ResponsesAPIStreamingResponse] = await cast(  # cast-ok: hasattr __anext__ checked
                        "AsyncIterator[ResponsesAPIStreamingResponse]", self.base_iterator
                    ).__anext__()

                    # Capture the response ID from the first event to ensure consistency
                    if self._cached_response_id is None and hasattr(chunk, "response"):
                        response_obj: ResponsesAPIResponse | None = getattr(chunk, "response", None)
                        if response_obj and hasattr(response_obj, "id"):
                            self._cached_response_id = response_obj.id
                            verbose_logger.debug("Cached response ID: %s", self._cached_response_id)

                    # After emitting response.output_item.added, transition to MCP discovery
                    if not self.initial_events_emitted and hasattr(chunk, "type"):
                        chunk_type: Final = getattr(chunk, "type", None)
                        if chunk_type == ResponsesAPIStreamEvents.OUTPUT_ITEM_ADDED:
                            self.initial_events_emitted = True
                            self.phase = "mcp_discovery"
                            return await self._compose_round_chunk(chunk)

                    return await self._compose_round_chunk(chunk)
                except StopAsyncIteration:
                    if self.should_auto_execute and self.collected_response:
                        self.phase = "tool_execution"
                        await self._generate_tool_execution_events()
                    else:
                        self.phase = "finished"
                        raise
            else:
                # base_iterator is not async iterable (likely a ResponsesAPIResponse)
                if self.should_auto_execute and isinstance(self.base_iterator, ResponsesAPIResponse):
                    self.collected_response = self.base_iterator
                    self.phase = "tool_execution"
                    await self._generate_tool_execution_events()
                else:
                    self.phase = "finished"
                    raise StopAsyncIteration
        return None

    def _is_response_completed(self, chunk: ResponsesAPIStreamingResponse) -> bool:
        """Check if this chunk indicates the response is completed"""
        from litellm.types.llms.openai import ResponsesAPIStreamEvents

        chunk_type: Final[object] = getattr(chunk, "type", None)
        return chunk_type == ResponsesAPIStreamEvents.RESPONSE_COMPLETED

    def _follow_up_pending(self) -> bool:
        """True when the current round's tool calls were executed and a follow-up round will run."""
        return self.collected_response is not None and self.collected_response is self._tool_results_for_response

    def _round_output_width(self, response: ResponsesAPIResponse) -> int:
        """How many output indexes this round used, counting items it streamed but never listed."""
        return max(len(_output_items(response)), self._round_max_output_index + 1)

    def _absorb_round(self, response: ResponsesAPIResponse) -> None:
        """Bank a finished round's items, each function_call the gateway answered replaced by its mcp_call."""
        width: Final = self._round_output_width(response)
        answered_call_ids: Final = frozenset(
            call_id for result in self.tool_results if (call_id := result.get("tool_call_id")) is not None
        )
        self._composed_output.extend(
            item for item in _output_items(response) if _function_call_id(item) not in answered_call_ids
        )
        self._composed_output.extend(self._pending_mcp_call_items)
        self._output_index_offset += width + len(self._pending_mcp_call_items)
        self._pending_mcp_call_items.clear()
        self._round_max_output_index = -1

    async def _compose_round_chunk(self, chunk: ResponsesAPIStreamingResponse) -> ResponsesAPIStreamingResponse | None:
        """
        Fold one round's event into the single public lifecycle.

        Returns None when the event must not reach the client: the lifecycle
        openers of a follow-up round, and the response.completed of a round
        whose tool calls the gateway executes itself. Shifts output_index on
        follow-up rounds past the items already emitted, and lists every
        round's items on the final response.completed.
        """
        self._bill_finished_bridged_round()
        chunk_type: Final[object] = getattr(chunk, "type", None)
        if self._round_index > 0 and chunk_type in (
            ResponsesAPIStreamEvents.RESPONSE_CREATED,
            ResponsesAPIStreamEvents.RESPONSE_IN_PROGRESS,
        ):
            return None

        output_index: Final[object] = getattr(chunk, "output_index", None)
        if isinstance(output_index, int):
            self._round_max_output_index = max(self._round_max_output_index, output_index)
            if self._output_index_offset:
                _set_event_field(chunk, "output_index", output_index + self._output_index_offset)

        if self.should_auto_execute and chunk_type == ResponsesAPIStreamEvents.RESPONSE_INCOMPLETE:
            return self._charge_incomplete_round(chunk)
        if not (self.should_auto_execute and self._is_response_completed(chunk)):
            return chunk

        response_obj: Final[object] = getattr(chunk, "response", None)
        if isinstance(response_obj, ResponsesAPIResponse):
            self.collected_response = response_obj
            if self._round_billing is not None and not self._round_billed_early():
                self._round_billing.complete_round(
                    chunk,
                    self._with_billed_usage(response_obj),
                    (*self._composed_output, *_output_items(response_obj)),
                    self._restore_round_headers,
                )
        # Move to tool execution phase after this chunk
        self.phase = "tool_execution"
        await self._generate_tool_execution_events()

        if self._stream_error is not None:
            return None
        if not isinstance(response_obj, ResponsesAPIResponse):
            return chunk
        if self._follow_up_pending():
            self._absorb_round(response_obj)
            return None
        merged_response: Final = (
            response_obj.model_copy(update={"output": [*self._composed_output, *_output_items(response_obj)]})
            if self._composed_output
            else response_obj
        )
        client_response: Final = (
            merged_response
            if self._round_billing is None
            else self._round_billing.charge_final_round(chunk, merged_response, self._restore_round_headers)
        )
        if client_response is not response_obj:
            _set_event_field(chunk, "response", client_response)
        return chunk

    def _charge_incomplete_round(self, chunk: ResponsesAPIStreamingResponse) -> ResponsesAPIStreamingResponse:
        response_obj: Final[object] = getattr(chunk, "response", None)
        if self._round_billing is None or not isinstance(response_obj, ResponsesAPIResponse):
            return chunk
        if not self._round_billed_early():
            self._round_billing.complete_round(
                chunk, self._with_billed_usage(response_obj), _output_items(response_obj), self._restore_round_headers
            )
        client_response: Final = self._round_billing.charge_final_round(
            chunk, response_obj, self._restore_round_headers
        )
        if client_response is not response_obj:
            _set_event_field(chunk, "response", client_response)
        return chunk

    async def _process_base_iterator_chunk(self) -> ResponsesAPIStreamingResponse:
        """
        Process a chunk from the base iterator with response ID consistency enforcement.
        """
        if not self.base_iterator or not hasattr(self.base_iterator, "__anext__"):
            raise StopAsyncIteration

        chunk: Final[ResponsesAPIStreamingResponse] = await cast(  # cast-ok: hasattr __anext__ checked above
            "AsyncIterator[ResponsesAPIStreamingResponse]", self.base_iterator
        ).__anext__()

        if self._cached_response_id is None and hasattr(chunk, "response"):
            new_response: Final[ResponsesAPIResponse | None] = getattr(chunk, "response", None)
            new_response_id: Final = getattr(new_response, "id", None) if new_response is not None else None
            if new_response_id:
                self._cached_response_id = new_response_id

        # Ensure response ID consistency - update chunk if needed
        if self._cached_response_id and hasattr(chunk, "response"):
            response_obj: ResponsesAPIResponse | None = getattr(chunk, "response", None)
            if response_obj and hasattr(response_obj, "id"):
                if response_obj.id != self._cached_response_id:
                    verbose_logger.debug(
                        "Updating response ID from %s to %s", response_obj.id, self._cached_response_id
                    )
                    response_obj.id = self._cached_response_id

        composed: Final = await self._compose_round_chunk(chunk)
        if composed is None:
            return await self._anext_impl()
        return composed

    async def _create_initial_response_iterator(self) -> None:
        """Create the initial response iterator by making the first LLM call"""
        try:
            # Import the core aresponses function that doesn't have MCP logic
            from litellm.responses.main import aresponses  # noqa: TID251  # core call without MCP logic

            # Make the initial response API call - but avoid the MCP wrapper
            params: Final[dict[str, object]] = self.original_request_params.copy()
            params["stream"] = True  # Ensure streaming

            # Use the pre-fetched all_tools from original_request_params (no re-processing needed)
            params_for_llm: Final = {}
            for key, value in params.items():
                params_for_llm[key] = value  # Copy all params as-is since tools are already processed

            tools_count: Final = len(params_for_llm.get("tools", [])) if params_for_llm.get("tools") else 0
            verbose_logger.debug("Making LLM call with %s tools", tools_count)
            response: Final = await aresponses(**params_for_llm)

            # Set the base iterator
            if hasattr(response, "__aiter__") or hasattr(response, "__iter__"):
                self.base_iterator = response
                # Copy metadata from the real iterator
                self.model = getattr(response, "model", self.model)
                self.litellm_metadata = getattr(response, "litellm_metadata", {})
                self.custom_llm_provider = getattr(response, "custom_llm_provider", self.custom_llm_provider)
                verbose_logger.debug("Created base iterator: %s", type(self.base_iterator))
            else:
                # Non-streaming response - this shouldn't happen but handle it
                verbose_logger.warning("Got non-streaming response: %s", type(response))
                self.base_iterator = None
                self.phase = "finished"

        except Exception as e:
            verbose_logger.exception("Error creating initial response iterator: %s", e)
            self.base_iterator = None
            self._initial_creation_error = e
            self._stream_error = e
            # Don't set phase to "finished" here — let __anext__ emit any
            # pre-generated MCP discovery events before ending the iteration.

    async def start_initial_response(self) -> None:
        await self._create_initial_response_iterator()
        if self._initial_creation_error is not None:
            raise self._initial_creation_error

    async def _generate_tool_execution_events(self) -> None:
        """Generate tool execution events and execute tools"""
        if not self.collected_response:
            return
        from litellm.responses.mcp.litellm_proxy_mcp_handler import (
            LiteLLM_Proxy_MCP_Handler,
        )

        try:
            # Extract tool calls from the response
            tool_calls: Final = (
                LiteLLM_Proxy_MCP_Handler.tool_calls_to_run(
                    LiteLLM_Proxy_MCP_Handler.extract_tool_calls_from_response(self.collected_response),
                    self.tool_choice,
                    self.gateway,
                )
                if self.collected_response is not None
                else ()
            )
            if not tool_calls:
                return
            self.tool_call_round += 1

            from litellm.types.llms.openai import OutputItemAddedEvent

            next_output_index = self._output_index_offset + self._round_output_width(  # rebind-ok: advances per item
                self.collected_response
            )
            call_items: Final[dict[str, tuple[str, int]]] = {}  # mutable-ok: filled per tool call as events queue
            for tool_call in tool_calls:
                (
                    tool_name,
                    tool_arguments,
                    tool_call_id,
                ) = LiteLLM_Proxy_MCP_Handler.extract_tool_call_details(tool_call)
                if tool_name and tool_call_id:
                    item_id = f"mcp_{uuid.uuid4().hex[:8]}"
                    output_index = next_output_index
                    next_output_index += 1
                    call_items[tool_call_id] = (item_id, output_index)
                    self.tool_execution_events.append(
                        OutputItemAddedEvent.model_validate(
                            {
                                "type": ResponsesAPIStreamEvents.OUTPUT_ITEM_ADDED,
                                "sequence_number": len(self.tool_execution_events) + 1,
                                "output_index": output_index,
                                "item": {
                                    "id": item_id,
                                    "type": "mcp_call",
                                    "status": "in_progress",
                                    "arguments": "",
                                    "name": tool_name,
                                    "server_label": "litellm",
                                },
                            }
                        )
                    )
                    # Create MCP call events for this tool execution
                    call_events = create_mcp_call_events(
                        tool_name=tool_name,
                        tool_call_id=tool_call_id,
                        arguments=tool_arguments or "{}",  # JSON string with arguments
                        result=None,  # Will be set after execution
                        base_item_id=item_id,
                        sequence_start=len(self.tool_execution_events) + 1,
                        output_index=output_index,
                    )
                    # Add the in_progress and arguments events (not the completed event yet)
                    self.tool_execution_events.extend(call_events[:-1])

            # Execute the tools
            tool_results: Final = await LiteLLM_Proxy_MCP_Handler.execute_tool_calls(
                tool_server_map=self.tool_server_map,
                served_tools=self.served_tools,
                tool_calls=tool_calls,
                user_api_key_auth=self.user_api_key_auth,
                mcp_auth_header=self.mcp_auth_header,
                mcp_server_auth_headers=self.mcp_server_auth_headers,
                oauth2_headers=self.oauth2_headers,
                raw_headers=self.raw_headers,
                litellm_call_id=self.litellm_call_id,
                litellm_trace_id=self.litellm_trace_id,
                request_tags=LiteLLM_Proxy_MCP_Handler.get_parent_request_tags(self.original_request_params),
                guardrail_context=MCPRequestContext.resolve_guardrail_context(self.original_request_params),
                request_logging_obj=self.original_request_params.get("litellm_logging_obj"),
            )

            # Create completion events and output_item.done events for tool execution
            for tool_result in tool_results:
                tool_call_id = tool_result.get("tool_call_id", "unknown")
                result_text = tool_result.get("result", "")

                # Find matching tool name and arguments
                tool_name = "unknown"
                tool_arguments = "{}"
                for tool_call in tool_calls:
                    (
                        name,
                        args,
                        call_id,
                    ) = LiteLLM_Proxy_MCP_Handler.extract_tool_call_details(tool_call)
                    if call_id == tool_call_id:
                        tool_name = name or "unknown"
                        tool_arguments = args or "{}"
                        break

                if tool_call_id in call_items:
                    item_id, output_index = call_items[tool_call_id]
                else:
                    item_id = f"mcp_{uuid.uuid4().hex[:8]}"
                    output_index = next_output_index
                    next_output_index += 1

                # Create the completion event
                completed_event = MCPCallCompletedEvent(
                    type=ResponsesAPIStreamEvents.MCP_CALL_COMPLETED,
                    sequence_number=len(self.tool_execution_events) + 1,
                    item_id=item_id,
                    output_index=output_index,
                )
                self.tool_execution_events.append(completed_event)

                # Create output_item.done event with the tool call result
                from litellm.types.llms.openai import OutputItemDoneEvent

                mcp_call_item = BaseLiteLLMOpenAIResponseObject(
                    **{
                        "id": item_id,
                        "type": "mcp_call",
                        "status": "completed",
                        "approval_request_id": f"mcpr_{uuid.uuid4().hex[:8]}",
                        "arguments": tool_arguments,
                        "error": None,
                        "name": tool_name,
                        "output": result_text,
                        "server_label": "litellm",  # or extract from tool config
                    }
                )
                output_item_done_event = OutputItemDoneEvent(
                    type=ResponsesAPIStreamEvents.OUTPUT_ITEM_DONE,
                    output_index=output_index,
                    item=mcp_call_item,
                )
                self.tool_execution_events.append(output_item_done_event)
                self._pending_mcp_call_items.append(mcp_call_item.model_dump())

            # Store tool results for follow-up call
            self.tool_results = tool_results
            self._tool_results_for_response = self.collected_response

        except Exception as e:
            is_guardrail_block: Final = LiteLLM_Proxy_MCP_Handler.should_raise_mcp_guardrail_block(e)
            verbose_logger.error("Error in tool execution: %s", e, exc_info=not is_guardrail_block)
            if is_guardrail_block:
                self._stream_error = e
                return
            self.tool_results = []
            self._tool_results_for_response = self.collected_response

    async def _create_follow_up_iterator(self) -> None:
        """Create the follow-up response iterator with tool results"""
        if self.collected_response is None or self.collected_response is not self._tool_results_for_response:
            # Either no response to follow up on, or the current round's
            # response had no tool calls (self.tool_results is stale from an
            # earlier round) — there is nothing to follow up with, so end
            # the stream instead of reusing stale tool results.
            self.base_iterator = None
            return

        from litellm.responses.litellm_completion_transformation.transformation import routes_to_snowflake
        from litellm.responses.main import aresponses  # noqa: TID251  # follow-up call without MCP logic
        from litellm.responses.mcp.litellm_proxy_mcp_handler import (
            LiteLLM_Proxy_MCP_Handler,
        )

        try:
            # Create follow-up input
            if self.collected_response is not None:
                persistence_disabled: Final = LiteLLM_Proxy_MCP_Handler.is_persistence_disabled(
                    self.original_request_params
                )
                requested_model: Final = self.original_request_params.get("model")
                provider_param: Final = self.original_request_params.get("custom_llm_provider")
                requested_provider: Final = provider_param if isinstance(provider_param, str) else None

                follow_up_input: Final = LiteLLM_Proxy_MCP_Handler.create_follow_up_input(
                    response=self.collected_response,
                    tool_results=self.tool_results,
                    original_input=self._follow_up_history,
                    preserve_reasoning=persistence_disabled,
                    text_before_reasoning=routes_to_snowflake(str(requested_model or ""), requested_provider),
                )
                self._follow_up_history = cast(  # cast-ok: helper returns valid input items
                    "ResponseInputParam", follow_up_input
                )
            else:
                return

            round_cap_reached: Final = self.tool_call_round >= self.max_tool_call_rounds
            if round_cap_reached:
                verbose_logger.warning(
                    "MCP auto-execute hit max_agentic_loops=%s; forcing a text-only follow-up.",
                    self.max_tool_call_rounds,
                )
            # At the round cap the tools are dropped so the model must answer in text instead of
            # emitting another (unexecuted) tool call that would otherwise end the stream in silence.
            replaced_params: Final = frozenset(("input", "stream", "tool_choice"))
            dropped_params: Final = replaced_params | {"tools"} if round_cap_reached else replaced_params
            follow_up_params: Final = {
                key: self.original_request_params[key] for key in self.original_request_params.keys() - dropped_params
            }
            kept_tool_choice: Final = (
                _KeptToolChoice(
                    tool_choice=allowed_tools_tool_choice_in_auto_mode(self.original_request_params.get("tool_choice"))
                )
                if not round_cap_reached
                and is_allowed_tools_tool_choice(self.original_request_params.get("tool_choice"))
                else _KeptToolChoice()
            )

            follow_up_response: Final = await aresponses(
                **_FollowUpRequest(
                    **follow_up_params,
                    **kept_tool_choice,
                    input=_with_round_cap_note(self._follow_up_history)
                    if round_cap_reached
                    else self._follow_up_history,
                    stream=True,
                )
            )

            # Route the follow-up through the same base_iterator machinery as
            # the initial call so its completion is checked for further tool
            # calls (see phase 4 in __anext__).
            if hasattr(follow_up_response, "__aiter__"):
                self.base_iterator = follow_up_response
                self.collected_response = None
                self._cached_response_id = None
                self._round_index += 1
                if self._round_billing is not None:
                    self._round_billing.record_billed_rounds(follow_up_response)

        except Exception as e:
            verbose_logger.exception("Error creating follow-up iterator: %s", e)
            self.base_iterator = None
            self._stream_error = e

    def provider_request_ids(self) -> httpx.Headers | None:
        return provider_request_id_headers_of_responses_stream(self.base_iterator)

    def __iter__(self):
        return self

    def __next__(self) -> ResponsesAPIStreamingResponse:
        # First, emit any queued MCP events
        if self.mcp_events:
            return self.mcp_events.pop(0)

        # Then delegate to the base iterator
        if not self.is_async:
            try:
                if self.base_iterator and hasattr(self.base_iterator, "__next__"):
                    return next(
                        cast("Iterator[ResponsesAPIStreamingResponse]", self.base_iterator)  # cast-ok: hasattr-checked
                    )
                else:
                    raise StopIteration
            except StopIteration:
                self.finished = True
                raise
        else:
            raise RuntimeError("Cannot use sync iteration on async iterator")
