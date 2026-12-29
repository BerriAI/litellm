import time
import uuid
from bisect import bisect_right
from collections.abc import Mapping, Sequence
from itertools import chain, filterfalse, groupby
from types import MappingProxyType
from typing import Final, Protocol, cast

from pydantic import BaseModel, TypeAdapter

import litellm
from litellm._logging import verbose_logger
from litellm.litellm_core_utils.core_helpers import as_str_mapping, attribute_items, require_attributes
from litellm.litellm_core_utils.hidden_params import (
    get_hidden_params,
    get_or_create_hidden_params,
    served_from_cache,
    set_hidden_params,
)
from litellm.litellm_core_utils.litellm_logging import BilledRoundsSpend
from litellm.litellm_core_utils.prompt_templates.mid_conversation_system import parts_of
from litellm.litellm_core_utils.streaming_chunk_builder_utils import (
    ChunkProcessor,
    _ThinkingChunk,  # pyright: ignore[reportPrivateUsage]  # the chunk shape get_combined_thinking_content reads
    should_skip_partial_stream_rebuild,
)
from litellm.llms.anthropic.common_utils import (
    anthropic_server_call_fields,
    anthropic_server_tool_calls,
    is_signed_or_visible_thinking_block,
)
from litellm.llms.anthropic.messages.native.utils import openai_chat_refusal_text
from litellm.llms.custom_httpx.stream_close import AsyncStreamCleanup, close_async_stream, first_output_arrived
from litellm.main import stream_chunk_builder
from litellm.responses.litellm_completion_transformation.code_execution_steps import (
    CodeExecutionBlock,
    at_text_offset,
    blocks_in_written_order,
    code_execution_blocks,
    code_execution_positions,
)
from litellm.responses.litellm_completion_transformation.compaction_items import compaction_output_item
from litellm.responses.litellm_completion_transformation.compaction_trigger import CompactionSummaryStream
from litellm.responses.litellm_completion_transformation.custom_tools import (
    build_tool_call_item_kwargs,
    extract_custom_tool_names,
    is_custom_tool_call,
    serialize_tool_call_arguments,
)
from litellm.responses.litellm_completion_transformation.reasoning_items import (
    encode_thinking_blocks,
    mint_reasoning_item_id,
)
from litellm.responses.litellm_completion_transformation.tool_search import (
    ToolSearchExecution,
    build_tool_search_call,
    tool_search_routing,
)
from litellm.responses.litellm_completion_transformation.tool_search_results import (
    build_tool_search_output,
    tool_search_results_by_call_id,
)
from litellm.responses.litellm_completion_transformation.transformation import (
    LiteLLMCompletionResponsesConfig,
    annotations_within_text,
    echoed_reasoning,
    hosted_tool_results_of,
)
from litellm.responses.streaming_iterator import (
    SEQUENCE_NUMBER_STAMPED_ON_EMISSION,
    ResponsesAPIStreamingIterator,
    stamp_responses_usage_cost,
)
from litellm.responses.utils import ResponsesAPIRequestUtils
from litellm.types.llms.anthropic import CODE_EXECUTION_POSITIONS_FIELD
from litellm.types.llms.openai import (
    PART_UNION_TYPES,
    BaseLiteLLMOpenAIResponseObject,
    ChatCompletionAnnotation,
    ContentPartAddedEvent,
    ContentPartDoneEvent,
    ContentPartDonePartOutputText,
    ContentPartDonePartRefusal,
    FunctionCallArgumentsDeltaEvent,
    FunctionCallArgumentsDoneEvent,
    GenericEvent,
    OutputItemAddedEvent,
    OutputItemDoneEvent,
    OutputTextAnnotationAddedEvent,
    OutputTextDeltaEvent,
    OutputTextDoneEvent,
    ReasoningSummaryPartDoneEvent,
    ReasoningSummaryTextDeltaEvent,
    ReasoningSummaryTextDoneEvent,
    RefusalDeltaEvent,
    RefusalDoneEvent,
    ResponseCompletedEvent,
    ResponseCreatedEvent,
    ResponseIncompleteEvent,
    ResponseInProgressEvent,
    ResponseInputParam,
    ResponsesAPIOptionalRequestParams,
    ResponsesAPIResponse,
    ResponsesAPIStreamEvents,
    ResponsesAPIStreamingResponse,
    WebSearchCallCompletedEvent,
    WebSearchCallInProgressEvent,
    WebSearchCallSearchingEvent,
)
from litellm.types.responses.main import GenericResponseOutputItemContentAnnotation, with_requested_web_search_action
from litellm.types.utils import (
    Choices,
    ModelResponse,
    ModelResponseStream,
    StreamingChoices,
    TextCompletionResponse,
    Usage,
)
from litellm.types.utils import Delta as ChatCompletionDelta

_REQUEST_FIELDS: Final = TypeAdapter(Mapping[str, object])


def _starts_thinking_after_text(block: Mapping[str, object]) -> bool:
    """A fragment with a ``text_offset`` and nothing else places a block that already ended, so no thinking follows it."""
    return bool(block.get("text_offset")) and any(block.get(key) for key in ("thinking", "signature", "data"))


def _text_offset_of(delta: tuple[int, str]) -> int:
    return delta[0]


def _int_or_zero(value: object) -> int:
    return value if isinstance(value, int) and not isinstance(value, bool) else 0


class _CopiesWithUpdate(Protocol):
    def model_copy(self, *, update: Mapping[str, object]) -> object: ...


def _output_items_with_ids(
    items: tuple[object, ...], item_type: str, item_ids: Sequence[str | None]
) -> tuple[object, ...]:
    positions: Final = (index for index, item in enumerate(items) if getattr(item, "type", None) == item_type)
    id_by_position: Final = {position: item_id for position, item_id in zip(positions, item_ids) if item_id is not None}
    return tuple(
        require_attributes(item, _CopiesWithUpdate, "model_copy").model_copy(update={"id": id_by_position[index]})
        if index in id_by_position
        else item
        for index, item in enumerate(items)
    )


def _tool_call_objects(tool_calls: object) -> tuple[object, ...]:
    return tuple(tool_calls) if isinstance(tool_calls, list) else ()


def _tool_call_id_of(tool_call: object) -> str:
    mapping: Final = as_str_mapping(tool_call)
    call_id: Final = mapping.get("id") if mapping is not None else getattr(tool_call, "id", None)
    return str(call_id) if call_id else ""


def _tool_call_provider_specific_fields(tool_call: object) -> Mapping[str, object]:
    mapping: Final = as_str_mapping(tool_call)
    fields: Final[object] = (
        mapping.get("provider_specific_fields")
        if mapping is not None
        else getattr(tool_call, "provider_specific_fields", None)
    )
    return {"provider_specific_fields": fields} if fields else {}


def _is_signed_thinking_block(block: object) -> bool:
    fields: Final = as_str_mapping(block)
    return fields is not None and isinstance(block, dict) and bool(fields.get("signature") or fields.get("data"))


def _streams_compaction(chunk: ModelResponseStream) -> bool:
    delta_fields: Final = chunk.choices[0].delta.provider_specific_fields if chunk.choices else None
    return delta_fields is not None and "compaction_blocks" in delta_fields


def _delta_has_signed_thinking_block(delta: object) -> bool:
    return any(_is_signed_thinking_block(block) for block in attribute_items(delta, "thinking_blocks"))


def _delta_opens_reasoning(delta: object) -> bool:
    return bool(getattr(delta, "reasoning_content", None)) or _delta_has_signed_thinking_block(delta)


def _first_delta(chunk: ModelResponseStream) -> ChatCompletionDelta | None:
    return chunk.choices[0].delta if chunk.choices else None


def _delta_fields_carry_output(delta: ChatCompletionDelta) -> bool:
    fields: Final = (
        delta.content,
        getattr(delta, "reasoning_content", None),
        delta.tool_calls,
        delta.function_call,
        getattr(delta, "images", None),
        getattr(delta, "audio", None),
        openai_chat_refusal_text(delta),
        anthropic_server_call_fields(delta),
    )
    return any(fields)


def _delta_carries_output(delta: ChatCompletionDelta) -> bool:
    return _delta_fields_carry_output(delta) or _delta_has_signed_thinking_block(delta)


def _chunk_carries_output(chunk: ModelResponseStream) -> bool:
    delta: Final = _first_delta(chunk)
    return delta is not None and (
        _delta_fields_carry_output(delta)
        or any(is_signed_or_visible_thinking_block(block) for block in attribute_items(delta, "thinking_blocks"))
    )


def _delta_carries_reasoning_and_answer(delta: ChatCompletionDelta) -> bool:
    return _delta_opens_reasoning(delta) and bool(delta.content or delta.tool_calls)


_WEB_SEARCH_PROGRESS_EVENTS: Final = (
    (ResponsesAPIStreamEvents.WEB_SEARCH_CALL_IN_PROGRESS, WebSearchCallInProgressEvent),
    (ResponsesAPIStreamEvents.WEB_SEARCH_CALL_SEARCHING, WebSearchCallSearchingEvent),
    (ResponsesAPIStreamEvents.WEB_SEARCH_CALL_COMPLETED, WebSearchCallCompletedEvent),
)


class LiteLLMCompletionStreamingIterator(ResponsesAPIStreamingIterator):
    """
    Async iterator for processing streaming responses from the Responses API.
    """

    def __init__(
        self,
        model: str,
        litellm_custom_stream_wrapper: litellm.CustomStreamWrapper,
        request_input: str | ResponseInputParam,
        responses_api_request: ResponsesAPIOptionalRequestParams,
        custom_llm_provider: str | None = None,
        litellm_metadata: Mapping[str, object] | None = None,
        tool_call_provider_fields: bool = False,
        compaction_summary: CompactionSummaryStream | None = None,
        earlier_searches: Sequence[Mapping[str, object]] = (),
        sent_code_commands: Mapping[str, str] = MappingProxyType({}),
    ):
        self.model: str = model
        self.earlier_searches: Final = earlier_searches
        self.sent_code_commands: Final = sent_code_commands
        self.async_stream_cleanup = AsyncStreamCleanup()  # pyright: ignore[reportGeneralTypeIssues]  # the parent __init__ that sets it never runs
        self.litellm_custom_stream_wrapper: litellm.CustomStreamWrapper = litellm_custom_stream_wrapper
        self.request_input: str | ResponseInputParam = request_input
        self.responses_api_request: ResponsesAPIOptionalRequestParams = responses_api_request
        self.custom_llm_provider: str | None = custom_llm_provider
        self.litellm_metadata: Mapping[str, object] | None = litellm_metadata or {}
        self.tool_call_provider_fields: Final = tool_call_provider_fields
        self._compaction_summary: Final = compaction_summary
        # Store lightweight dict snapshots for stream_chunk_builder to reduce
        # repeated Pydantic attribute access in end-of-stream assembly.
        self.collected_chat_completion_chunks: list[dict[str, object]] = []
        self.finished: bool = False
        self.litellm_logging_obj = litellm_custom_stream_wrapper.logging_obj
        self.sent_response_created_event: bool = False
        self.sent_response_in_progress_event: bool = False
        self.sent_output_item_added_event: bool = False
        self.sent_message_item_added_event: bool = False
        self.sent_content_part_added_event: bool = False
        self.sent_output_text_done_event: bool = False
        self.sent_output_content_part_done_event: bool = False
        self.sent_output_item_done_event: bool = False
        self._sent_refusal_events: bool = False
        self._annotation_index: int = 0
        self._annotations_awaiting_message: tuple[ChatCompletionAnnotation, ...] = ()
        self._open_message_annotations: tuple[GenericResponseOutputItemContentAnnotation, ...] = ()
        self.litellm_model_response: ModelResponse | TextCompletionResponse | None = None
        self.completed_response = None
        self.final_text: str = ""
        self._cached_item_id: str | None = None
        self._message_output_index: int | None = None
        self._reasoning_output_index: int | None = None
        self._compaction_output_index: int | None = None
        self._compaction_item_id: str | None = None
        self._sent_compaction_item_done: bool = False
        self._cached_response_id: str | None = None
        self._buffered_chunk: ModelResponseStream | None = None
        self._upstream_exhausted: bool = False
        self._response_id_primed: bool = False
        self._pending_tool_events: list[BaseLiteLLMOpenAIResponseObject] = []
        self._tool_calls_held_behind_text: tuple[object, ...] = ()
        self._tool_output_index_by_call_id: dict[str, int] = {}
        self._tool_args_by_call_id: dict[str, str] = {}
        self._tool_item_id_by_call_id: dict[str, str] = {}  # mutable-ok: filled per call id as tool call events stream
        self._tool_call_id_by_index: dict[int, str] = {}
        self._ambiguous_tool_call_indexes: set[int] = set()
        self._next_output_index: int = 0
        self._final_tool_events_queued: bool = False
        self._sequence_number: int = 0
        self._cached_reasoning_item_id: str | None = None
        self._sent_reasoning_summary_text_done_event: bool = False
        self._sent_reasoning_summary_part_done_event: bool = False
        self._reasoning_summary_text: str = ""
        # -- GENERIC RESPONSE-EVENTS PENDING QUEUE as required by fix --
        self._pending_response_events: list[BaseLiteLLMOpenAIResponseObject] = []
        self._reasoning_active = False
        self._reasoning_done_emitted = False
        self._reasoning_item_id: str | None = None
        self._accumulated_reasoning_content_parts: list[str] = []
        self._open_message_text_parts: list[str] = []  # mutable-ok: text streamed into the open message item
        self._closed_message_text_length: int = 0
        self._closed_message_text_lengths: list[int] = []  # mutable-ok: grows once per closed message item
        self._streamed_reasoning_deltas: list[tuple[int, str]] = []  # mutable-ok: appended once per delta
        self._reasoning_first_chunk: int = 0
        self._closed_message_ids: list[str] = []  # mutable-ok: grows once per closed message item
        self._closed_reasoning_ids: list[str] = []  # mutable-ok: grows once per closed reasoning item
        self._closed_item_output_indexes: dict[str, int] = {}  # mutable-ok: grows once per closed item
        self._sent_code_interpreter_calls: bool = False
        self._code_steps_seen: int = 0
        self._unplaced_code_steps: tuple[str, ...] = ()
        self._open_reasoning_code_steps: tuple[str, ...] = ()
        self._streamed_code_step_cuts: Mapping[str, int] = MappingProxyType({})
        self._accumulated_provider_specific_fields: dict[str, object] = {}
        request_tools: Final = self.responses_api_request.get("tools")
        self._custom_tool_names: set[str] = extract_custom_tool_names(request_tools)
        self._namespace_tool_names = LiteLLMCompletionResponsesConfig.namespace_tool_name_map(
            LiteLLMCompletionResponsesConfig.request_tools(self.responses_api_request), request_input
        )
        self._web_search_calls: dict[str, object] = {}  # mutable-ok: latest call by provider id
        self._queued_web_search_call_ids: set[str] = set()  # mutable-ok: emitted call ids
        self._late_web_search_call_ids: set[str] = set()  # mutable-ok: calls an earlier response started
        self._arrived_web_search_call_ids: tuple[str, ...] = ()
        self._finished_web_search_call_ids: tuple[str, ...] = ()
        self._in_progress_web_search_call_ids: frozenset[str] = frozenset()
        self._tool_search = tool_search_routing(request_tools)
        self._tool_search_executions: Mapping[str, ToolSearchExecution] = MappingProxyType({})
        self._tool_search_output_index_by_call_id: Mapping[str, int] = MappingProxyType({})
        self._done_tool_search_call_ids: frozenset[str] = frozenset()

    def close(self) -> None:
        if self.async_stream_cleanup.has_callback:
            close_async_stream(self.aclose)
        else:
            self.litellm_custom_stream_wrapper.close()

    async def aclose(self) -> None:
        try:
            await self.litellm_custom_stream_wrapper.aclose()
        finally:
            await self.async_stream_cleanup.aclose()

    def outlive_consumer_until_settled(self) -> None:
        """A bridged stream has no provider Responses stream to read on; its cut is billed from what already arrived."""

    async def settle_after_consumer_left(self, *, drain: bool) -> bool:
        return False

    def _tool_search_execution(self, call_id: str, fn_name: str) -> ToolSearchExecution | None:
        known: Final = self._tool_search_executions.get(call_id)
        if known is not None:
            return known
        execution: Final = self._tool_search.execution_of(call_id, fn_name)
        if execution is None:
            return None
        self._tool_search_executions = MappingProxyType({**self._tool_search_executions, call_id: execution})
        return execution

    def _next_output_item_added(self, output_index: int, item: BaseLiteLLMOpenAIResponseObject) -> OutputItemAddedEvent:
        return OutputItemAddedEvent(
            type=ResponsesAPIStreamEvents.OUTPUT_ITEM_ADDED,
            output_index=output_index,
            item=item,
        )

    def _queue_output_item_added(self, output_index: int, item: BaseLiteLLMOpenAIResponseObject) -> None:
        self._pending_tool_events.append(self._next_output_item_added(output_index, item))

    def _queue_tool_search_call_added(
        self, call_id: str, output_index: int, args_delta: str, execution: ToolSearchExecution
    ) -> None:
        if call_id not in self._tool_args_by_call_id:
            self._tool_args_by_call_id[call_id] = ""
            item: Final = build_tool_search_call(call_id, "", "in_progress", execution)
            self._tool_item_id_by_call_id[call_id] = item.id
            self._queue_output_item_added(output_index, BaseLiteLLMOpenAIResponseObject(**item.model_dump()))
        self._tool_args_by_call_id[call_id] += args_delta

    def _queue_tool_search_call_done(
        self, call_id: str, output_index: int, final_args: str, execution: ToolSearchExecution
    ) -> None:
        if call_id not in self._done_tool_search_call_ids:
            self._done_tool_search_call_ids = self._done_tool_search_call_ids | {call_id}
            self._queue_tool_search_call_added(call_id, output_index, "", execution)
            item: Final = build_tool_search_call(
                call_id, final_args or self._tool_args_by_call_id.get(call_id, ""), "completed", execution
            )
            self._pending_tool_events.append(
                OutputItemDoneEvent(
                    type=ResponsesAPIStreamEvents.OUTPUT_ITEM_DONE,
                    output_index=output_index,
                    item=BaseLiteLLMOpenAIResponseObject(**item.model_dump()),
                )
            )
        self._queue_tool_search_output(call_id)

    def _queue_arrived_tool_search_outputs(self) -> None:
        if "tool_results" not in self._accumulated_provider_specific_fields:
            return
        for call_id in tool_search_results_by_call_id((self._accumulated_provider_specific_fields,)):
            if self._tool_search_executions.get(call_id) == "server":
                self._queue_tool_search_call_done(call_id, self._get_or_assign_tool_output_index(call_id), "", "server")

    def _queue_tool_search_output(self, call_id: str) -> None:
        if call_id in self._tool_search_output_index_by_call_id:
            return
        result: Final = tool_search_results_by_call_id((self._accumulated_provider_specific_fields,)).get(call_id)
        if result is None:
            return
        output_index: Final = self._allocate_output_index()
        self._tool_search_output_index_by_call_id = MappingProxyType(
            {**self._tool_search_output_index_by_call_id, call_id: output_index}
        )
        request_tools: Final = parts_of(_REQUEST_FIELDS.validate_python(self.responses_api_request).get("tools"))
        item: Final = build_tool_search_output(result, request_tools)
        self._queue_output_item_added(
            output_index,
            BaseLiteLLMOpenAIResponseObject(**item.model_copy(update={"status": "in_progress"}).model_dump()),
        )
        self._pending_tool_events.append(
            OutputItemDoneEvent(
                type=ResponsesAPIStreamEvents.OUTPUT_ITEM_DONE,
                output_index=output_index,
                item=BaseLiteLLMOpenAIResponseObject(**item.model_dump()),
            )
        )

    def _queue_streamed_tool_search_calls(self, chunk: ModelResponseStream) -> None:
        if not chunk.choices:
            return
        for call in anthropic_server_tool_calls(chunk.choices[0].delta):
            if (execution := self._tool_search_execution(call.id, call.function.name or "")) is None:
                continue
            if call.id not in self._tool_output_index_by_call_id:
                self._queue_held_annotations()
            self._queue_tool_search_call_done(
                call.id, self._get_or_assign_tool_output_index(call.id), call.function.arguments, execution
            )

    def _get_or_assign_tool_output_index(self, call_id: str) -> int:
        existing: Final = self._tool_output_index_by_call_id.get(call_id)
        if existing is not None:
            return existing
        idx: Final = self._allocate_output_index()
        self._tool_output_index_by_call_id[call_id] = idx
        return idx

    def _allocate_output_index(self) -> int:
        idx: Final = self._next_output_index
        self._next_output_index += 1
        return idx

    def _message_index(self) -> int:
        if self._message_output_index is None:
            self._message_output_index = self._allocate_output_index()
        return self._message_output_index

    def _reasoning_index(self) -> int:
        if self._reasoning_output_index is None:
            self._reasoning_output_index = self._allocate_output_index()
        return self._reasoning_output_index

    def _streamed_output_index(self, item: object) -> int | None:
        closed_index: Final = self._closed_item_output_indexes.get(str(getattr(item, "id", None)))
        if closed_index is not None:
            return closed_index
        match getattr(item, "type", None):
            case "message":
                return self._message_output_index
            case "reasoning":
                return self._reasoning_output_index
            case "compaction":
                return self._compaction_output_index
            case "tool_search_output":
                return self._tool_search_output_index_by_call_id.get(str(getattr(item, "call_id", None)))
            case _:
                call_id: Final = getattr(item, "call_id", None) or str(getattr(item, "id", "")).removeprefix("ws_")
                return self._tool_output_index_by_call_id.get(str(call_id))

    def _streamed_output_position(self, item: object) -> tuple[bool, int]:
        index: Final = self._streamed_output_index(item)
        return (index is None, index or 0)

    def _streamed_compaction_item(self) -> BaseLiteLLMOpenAIResponseObject | None:
        item: Final = compaction_output_item(self._accumulated_provider_specific_fields)
        if item is None:
            return None
        self._compaction_item_id = self._compaction_item_id or item.id
        return BaseLiteLLMOpenAIResponseObject(**{**item.model_dump(exclude_none=True), "id": self._compaction_item_id})

    def _queue_compaction_item_added(self) -> None:
        if (
            self._compaction_output_index is not None
            or "compaction_blocks" not in self._accumulated_provider_specific_fields
        ):
            return
        streamed_item: Final = self._streamed_compaction_item()
        if streamed_item is None:
            return
        self._compaction_output_index = self._allocate_output_index()
        unfinished_item: Final = streamed_item.model_copy(update={"encrypted_content": ""})
        self._pending_response_events.append(
            self._next_output_item_added(self._compaction_output_index, unfinished_item)
        )

    def _queue_compaction_item_done(self) -> None:
        if self._compaction_output_index is None or self._sent_compaction_item_done:
            return
        streamed_item: Final = self._streamed_compaction_item()
        if streamed_item is None:
            return
        self._sent_compaction_item_done = True
        self._pending_response_events.append(
            OutputItemDoneEvent(
                type=ResponsesAPIStreamEvents.OUTPUT_ITEM_DONE,
                output_index=self._compaction_output_index,
                item=streamed_item,
            )
        )

    def _normalize_tool_call_index(self, tool_call: object) -> int | None:
        idx_raw: Final = tool_call.get("index") if isinstance(tool_call, dict) else getattr(tool_call, "index", None)
        if idx_raw is None:
            return None
        try:
            return int(idx_raw)
        except (TypeError, ValueError):
            return None

    def _responses_namespace_tool_call_fields(self, fn_name: str) -> tuple[str, str | None]:
        mapped: Final = self._namespace_tool_names.get(fn_name)
        if mapped is None:
            return fn_name, None
        return mapped.name, mapped.returned_namespace

    def _tool_call_item_kwargs(self, call_id: str, fn_name: str, arguments: str, status: str) -> dict[str, str]:
        item_kwargs: Final = build_tool_call_item_kwargs(call_id, fn_name, arguments, status, self._custom_tool_names)
        if is_custom_tool_call(fn_name, self._custom_tool_names):
            return item_kwargs
        tool_name, tool_namespace = self._responses_namespace_tool_call_fields(fn_name)
        namespace_kwargs: Final = {"namespace": tool_namespace} if tool_namespace else {}
        return {**item_kwargs, "name": tool_name, **namespace_kwargs}

    def _is_reasoning_end(self, chunk: ModelResponseStream) -> bool:
        if not chunk.choices:
            return False
        delta: Final = chunk.choices[0].delta

        # if this indicates reasoning content, don't consider reasoning ended
        if hasattr(delta, "reasoning_content") and delta.reasoning_content:
            return False
        if hasattr(delta, "thinking_blocks") and delta.thinking_blocks:
            return False

        return bool(
            delta.content or delta.function_call or delta.tool_calls or chunk.choices[0].finish_reason is not None
        )

    def _reserve_web_search_indexes(self, provider_fields: object) -> None:
        if not isinstance(provider_fields, dict):
            return
        calls: Final = provider_fields.get("web_search_calls")
        items: Final = calls.values() if isinstance(calls, dict) else calls if isinstance(calls, list) else ()
        for item in items:
            try:
                call_id = item.id.removeprefix("ws_")
                status = item.status
            except AttributeError:
                call_id = str(item.get("id", "")).removeprefix("ws_") if isinstance(item, dict) else ""
                status = item.get("status") if isinstance(item, dict) else None
            if call_id:
                output_index = self._get_or_assign_tool_output_index(call_id)
                if isinstance(call_id, str) and call_id not in self._web_search_calls and status != "in_progress":
                    self._arrived_web_search_call_ids = (*self._arrived_web_search_call_ids, call_id)
                elif status != "in_progress" and call_id in self._in_progress_web_search_call_ids:
                    self._finished_web_search_call_ids = (*self._finished_web_search_call_ids, call_id)
                self._web_search_calls[call_id] = item
                self._in_progress_web_search_call_ids = (
                    self._in_progress_web_search_call_ids | {call_id}
                    if status == "in_progress"
                    else self._in_progress_web_search_call_ids - {call_id}
                )
                if status == "in_progress":
                    self._pending_tool_events = [
                        event
                        for event in self._pending_tool_events
                        if getattr(event, "output_index", None) != output_index
                    ]

    def _tool_call_id(self, tool_call: object) -> str:
        index: Final = self._normalize_tool_call_index(tool_call)
        call_id_raw: Final = tool_call.get("id") if isinstance(tool_call, dict) else getattr(tool_call, "id", None)
        if call_id_raw:
            call_id: Final = str(call_id_raw)
            if index is not None:
                existing: Final = self._tool_call_id_by_index.get(index)
                if existing is not None and existing != call_id:
                    self._ambiguous_tool_call_indexes.add(index)
                self._tool_call_id_by_index[index] = call_id
            return call_id
        if index is None or index in self._ambiguous_tool_call_indexes:
            return ""
        return self._tool_call_id_by_index.get(index, "")

    def _hold_tool_calls_behind_text(self, tool_calls: object) -> None:
        if isinstance(tool_calls, list):
            self._tool_calls_held_behind_text = (*self._tool_calls_held_behind_text, *tool_calls)

    def _release_held_tool_calls(self) -> tuple[object, ...]:
        held: Final = self._tool_calls_held_behind_text
        self._tool_calls_held_behind_text = ()
        return held

    def _queue_tool_call_delta_events(self, tool_calls: object) -> None:
        """
        Convert chat-completions streaming `tool_calls` deltas into Responses API streaming events.

        We emit:
        - response.output_item.added (function_call)
        - response.function_call_arguments.delta (split into smaller chunks to match OpenAI behavior)

        Note: Some providers (like Bedrock) send tool call arguments in one large chunk.
        We split these into smaller deltas to match OpenAI's token-by-token streaming behavior.
        """
        if not isinstance(tool_calls, list):
            return

        for tc in tool_calls:
            call_id = self._tool_call_id(tc)
            if not call_id:
                continue
            if call_id in self._web_search_calls:
                continue

            fn = tc.get("function") if isinstance(tc, dict) else getattr(tc, "function", None)
            fn_name = ""
            fn_args_delta = ""
            if isinstance(fn, dict):
                fn_name = str(fn.get("name") or "")
                fn_args_delta = serialize_tool_call_arguments(fn.get("arguments"))
            else:
                fn_name = str(getattr(fn, "name", "") or "")
                fn_args_delta = serialize_tool_call_arguments(getattr(fn, "arguments", ""))
            if call_id not in self._tool_output_index_by_call_id:
                self._queue_held_annotations()
            output_index = self._get_or_assign_tool_output_index(call_id)

            if (search_execution := self._tool_search_execution(call_id, fn_name)) is not None:
                self._queue_tool_search_call_added(call_id, output_index, fn_args_delta, search_execution)
                continue
            self._started_tool_call = True

            if call_id not in self._tool_args_by_call_id:
                self._tool_args_by_call_id[call_id] = ""
                item_kwargs = self._tool_call_item_kwargs(call_id, fn_name, "", "in_progress")
                self._tool_item_id_by_call_id[call_id] = item_kwargs["id"]
                self._queue_output_item_added(output_index, BaseLiteLLMOpenAIResponseObject(**item_kwargs))

            if fn_args_delta:
                self._tool_args_by_call_id[call_id] += fn_args_delta

                # Split large argument deltas into smaller chunks to match OpenAI's streaming behavior
                # This is especially important for providers like Bedrock that send complete arguments at once
                chunk_size = 10  # Match typical OpenAI delta size
                for i in range(0, len(fn_args_delta), chunk_size):
                    delta_chunk = fn_args_delta[i : i + chunk_size]
                    delta_event: BaseLiteLLMOpenAIResponseObject = FunctionCallArgumentsDeltaEvent(
                        type=ResponsesAPIStreamEvents.FUNCTION_CALL_ARGUMENTS_DELTA,
                        item_id=self._tool_item_id_by_call_id.get(call_id, call_id),
                        output_index=output_index,
                        delta=delta_chunk,
                    )
                    self._pending_tool_events.append(delta_event)

    def _queue_final_tool_call_done_events(self, litellm_complete_object: ModelResponse) -> None:
        """
        Ensure tool calls that were not streamed as deltas still get emitted before response.completed.
        """
        if self._final_tool_events_queued:
            return
        self._final_tool_events_queued = True

        try:
            message: Final = litellm_complete_object.choices[0].message
            server_tool_calls: Final = anthropic_server_tool_calls(message)
            tool_calls: Final = (*server_tool_calls, *_tool_call_objects(getattr(message, "tool_calls", None)))
        except Exception:
            return

        if not tool_calls:
            return

        server_tool_call_ids: Final = frozenset(tool_call.id for tool_call in server_tool_calls)

        for tc in tool_calls:
            call_id_raw = tc.get("id") if isinstance(tc, dict) else getattr(tc, "id", None)
            if not call_id_raw:
                continue
            call_id = str(call_id_raw)

            fn = tc.get("function") if isinstance(tc, dict) else getattr(tc, "function", None)
            fn_name = ""
            fn_args = ""
            if isinstance(fn, dict):
                fn_name = str(fn.get("name") or "")
                fn_args = serialize_tool_call_arguments(fn.get("arguments"))
            else:
                fn_name = str(getattr(fn, "name", "") or "")
                fn_args = serialize_tool_call_arguments(getattr(fn, "arguments", ""))
            web_search_call = self._web_search_calls.get(call_id)
            if web_search_call is not None:
                if call_id not in self._queued_web_search_call_ids:
                    self._queue_web_search_events(call_id, web_search_call)
                    self._queued_web_search_call_ids.add(call_id)
                continue
            if (search_execution := self._tool_search_execution(call_id, fn_name)) is not None:
                self._queue_tool_search_call_done(
                    call_id, self._get_or_assign_tool_output_index(call_id), fn_args, search_execution
                )
                continue
            if call_id in server_tool_call_ids:
                continue
            output_index = self._get_or_assign_tool_output_index(call_id)

            # Track if this is a new tool call that wasn't streamed
            is_new_tool_call = call_id not in self._tool_item_id_by_call_id

            # If we never sent output_item.added for this call_id, emit it now.
            if is_new_tool_call:
                self._tool_args_by_call_id[call_id] = ""
                item_kwargs = self._tool_call_item_kwargs(call_id, fn_name, "", "in_progress")
                self._tool_item_id_by_call_id[call_id] = item_kwargs["id"]
                self._queue_output_item_added(output_index, BaseLiteLLMOpenAIResponseObject(**item_kwargs))

            final_args = (
                fn_args
                or self._tool_args_by_call_id.get(call_id, "")
                or ("" if is_custom_tool_call(fn_name, self._custom_tool_names) else "{}")
            )

            # Emit delta events for arguments that weren't streamed yet
            # This handles cases where Bedrock sends the complete tool call at the end
            already_streamed = self._tool_args_by_call_id.get(call_id, "")
            remaining_args = final_args[len(already_streamed) :] if final_args else ""

            if remaining_args:
                # Split into smaller chunks to match OpenAI's streaming behavior
                chunk_size = 10  # Match typical OpenAI delta size
                for i in range(0, len(remaining_args), chunk_size):
                    delta_chunk = remaining_args[i : i + chunk_size]
                    delta_event = FunctionCallArgumentsDeltaEvent(
                        type=ResponsesAPIStreamEvents.FUNCTION_CALL_ARGUMENTS_DELTA,
                        item_id=self._tool_item_id_by_call_id.get(call_id, call_id),
                        output_index=output_index,
                        delta=delta_chunk,
                    )
                    self._pending_tool_events.append(delta_event)

            done_event = FunctionCallArgumentsDoneEvent(
                type=ResponsesAPIStreamEvents.FUNCTION_CALL_ARGUMENTS_DONE,
                item_id=self._tool_item_id_by_call_id.get(call_id, call_id),
                output_index=output_index,
                arguments=final_args,
            )
            self._pending_tool_events.append(done_event)

            item_kwargs = self._tool_call_item_kwargs(call_id, fn_name, final_args, "completed")
            item_kwargs["id"] = self._tool_item_id_by_call_id.setdefault(call_id, item_kwargs["id"])
            item_done_event = OutputItemDoneEvent(
                type=ResponsesAPIStreamEvents.OUTPUT_ITEM_DONE,
                output_index=output_index,
                item=BaseLiteLLMOpenAIResponseObject(
                    **item_kwargs,
                    **(_tool_call_provider_specific_fields(tc) if self.tool_call_provider_fields else {}),
                ),
            )
            self._pending_tool_events.append(item_done_event)

    def _queue_web_search_events(self, call_id: str, web_search_call: object) -> None:
        self._pending_tool_events.extend(self._web_search_events(call_id, web_search_call))

    def _reserve_the_reasoning_index_opening_the_output(self, chunk: ModelResponseStream) -> None:
        if not self.sent_output_item_added_event and _delta_opens_reasoning(_first_delta(chunk)):
            self._reasoning_index()

    def _queue_web_search_calls_opening_the_output(self, chunk: ModelResponseStream) -> None:
        if not self.sent_output_item_added_event and not _delta_opens_reasoning(_first_delta(chunk)):
            self._queue_arrived_web_search_calls(chunk)

    def _queue_arrived_web_search_calls(self, chunk: ModelResponseStream) -> None:
        claimed: Final = self._claimed_tool_call_ids(chunk)
        self._late_web_search_call_ids.update(
            call_id for call_id in self._arrived_web_search_call_ids if call_id not in claimed
        )
        if self._reasoning_active and not self._reasoning_done_emitted:
            return
        arrived: Final = self._arrived_web_search_call_ids
        finished: Final = () if self.sent_message_item_added_event else self._finished_web_search_call_ids
        self._arrived_web_search_call_ids = ()
        self._finished_web_search_call_ids = self._finished_web_search_call_ids[len(finished) :]
        for call_id in (*(call_id for call_id in arrived if call_id not in claimed), *finished):
            if call_id in self._queued_web_search_call_ids:
                continue
            self._pending_response_events.extend(self._web_search_events(call_id, self._web_search_calls[call_id]))
            self._queued_web_search_call_ids.add(call_id)

    def _claimed_tool_call_ids(self, chunk: ModelResponseStream) -> frozenset[str]:
        delta: Final = _first_delta(chunk)
        delta_tool_calls: Final = (
            (*anthropic_server_tool_calls(delta), *_tool_call_objects(getattr(delta, "tool_calls", None)))
            if delta is not None
            else ()
        )
        return frozenset((*self._tool_call_id_by_index.values(), *map(_tool_call_id_of, delta_tool_calls)))

    def _web_search_events(self, call_id: str, web_search_call: object) -> tuple[BaseLiteLLMOpenAIResponseObject, ...]:
        from openai.types.responses import ResponseFunctionWebSearch

        item: Final = with_requested_web_search_action(
            web_search_call
            if isinstance(web_search_call, ResponseFunctionWebSearch)
            else ResponseFunctionWebSearch.model_validate(web_search_call),
            self.request_input,
            self.earlier_searches,
        )
        output_index: Final = self._get_or_assign_tool_output_index(call_id)
        progress_events: Final = (
            _WEB_SEARCH_PROGRESS_EVENTS[:1] if item.status == "in_progress" else _WEB_SEARCH_PROGRESS_EVENTS
        )
        return (
            self._next_output_item_added(
                output_index,
                BaseLiteLLMOpenAIResponseObject(
                    **{
                        "id": item.id,
                        "type": item.type,
                        "status": "in_progress",
                        "action": None,
                    }
                ),
            ),
            *(
                event_class(type=event_type, output_index=output_index, item_id=item.id)
                for event_type, event_class in progress_events
            ),
            OutputItemDoneEvent(
                type=ResponsesAPIStreamEvents.OUTPUT_ITEM_DONE,
                output_index=output_index,
                item=BaseLiteLLMOpenAIResponseObject(**item.model_dump()),
            ),
        )

    def _adopt_response_id_from_chunk(self, chunk: ModelResponseStream) -> None:
        if self._cached_response_id is not None:
            return
        chunk_id: Final = getattr(chunk, "id", None)
        if chunk_id and isinstance(chunk_id, str):
            self._cached_response_id = chunk_id

    async def _aprime_response_id(self) -> None:
        """
        Pull the first upstream chunk before `response.created` is emitted so every event
        carries the chat completion id that spend tracking stores as `request_id`.
        """
        if self._response_id_primed:
            return
        self._response_id_primed = True
        while True:
            try:
                chunk = await self.litellm_custom_stream_wrapper.__anext__()
            except StopAsyncIteration:
                self._upstream_exhausted = True
                return
            if chunk is not None:
                self._buffered_chunk = chunk
                self._adopt_response_id_from_chunk(chunk)
                return

    def _prime_response_id(self) -> None:
        if self._response_id_primed:
            return
        self._response_id_primed = True
        while True:
            try:
                chunk = self.litellm_custom_stream_wrapper.__next__()
            except StopIteration:
                self._upstream_exhausted = True
                return
            if chunk is not None:
                self._buffered_chunk = chunk
                self._adopt_response_id_from_chunk(chunk)
                return

    def _take_buffered_chunk(self) -> ModelResponseStream | None:
        buffered: Final = self._buffered_chunk
        self._buffered_chunk = None
        return buffered

    def _reasoning_part_first(self, chunk: ModelResponseStream) -> ModelResponseStream:
        if not chunk.choices or not _delta_carries_reasoning_and_answer(chunk.choices[0].delta):
            return chunk
        first_choice: Final = chunk.choices[0]
        delta: Final = first_choice.delta
        answer_delta: Final = delta.model_copy(update={"reasoning_content": None, "thinking_blocks": None})
        self._buffered_chunk = chunk.model_copy(
            update={"choices": [first_choice.model_copy(update={"delta": answer_delta}), *chunk.choices[1:]]}
        )
        reasoning_delta: Final = ChatCompletionDelta(
            reasoning_content=getattr(delta, "reasoning_content", None),
            thinking_blocks=delta.thinking_blocks if hasattr(delta, "thinking_blocks") else None,
        )
        return chunk.model_copy(
            update={
                "provider_specific_fields": None,
                "choices": [first_choice.model_copy(update={"delta": reasoning_delta, "finish_reason": None})],
            }
        )

    def _ordered_chunk(self, chunk: ModelResponseStream) -> ModelResponseStream:
        ordered: Final = self._reasoning_part_first(chunk)
        if not _streams_compaction(ordered):
            self._queue_compaction_item_added()
        return ordered

    def _received_and_client_chunks(
        self, chunk: ModelResponseStream
    ) -> tuple[ModelResponseStream, ModelResponseStream]:
        received: Final = self._ordered_chunk(chunk)
        return received, received if self._compaction_summary is None else self._compaction_summary.take(received)

    def _with_encoded_response_id(self, response: ResponsesAPIResponse) -> ResponsesAPIResponse:
        return ResponsesAPIRequestUtils.update_responses_api_response_id_with_model_id(
            responses_api_response=response,
            custom_llm_provider=self.custom_llm_provider,
            litellm_metadata=self.litellm_metadata,
        )

    def _default_response_created_event_data(self) -> dict:
        # Use cached response ID if available, otherwise generate a new one
        if self._cached_response_id is None:
            self._cached_response_id = f"resp_{uuid.uuid4()}"

        response_created_event_data: Final = dict[str, object](
            {
                "id": self._cached_response_id,
                "object": "response",
                "created_at": int(time.time()),
                "status": "in_progress",
                "error": None,
                "incomplete_details": None,
                "instructions": self.responses_api_request.get("instructions", None),
                "max_output_tokens": None,
                "model": self.model,
                "output": [],
                "parallel_tool_calls": True,
                "previous_response_id": None,
                "reasoning": echoed_reasoning(self.responses_api_request) or {"effort": None, "summary": None},
                "store": True,
            }
        )
        if "temperature" in self.responses_api_request:
            response_created_event_data["temperature"] = self.responses_api_request["temperature"]
        if "text" in self.responses_api_request:
            response_created_event_data["text"] = self.responses_api_request["text"]
        response_created_event_data["tool_choice"] = (
            LiteLLMCompletionResponsesConfig.transform_tool_choice_for_responses_api_response(
                self.responses_api_request.get("tool_choice")
            )
        )
        if "tools" in self.responses_api_request:
            response_created_event_data["tools"] = self.responses_api_request["tools"]
        else:
            response_created_event_data["tools"] = []
        if "top_p" in self.responses_api_request:
            response_created_event_data["top_p"] = self.responses_api_request["top_p"]
        else:
            response_created_event_data["top_p"] = 1.0
        if "truncation" in self.responses_api_request:
            response_created_event_data["truncation"] = self.responses_api_request["truncation"]
        if "user" in self.responses_api_request:
            response_created_event_data["user"] = self.responses_api_request["user"]
        if "metadata" in self.responses_api_request:
            response_created_event_data["metadata"] = self.responses_api_request["metadata"]
        return response_created_event_data

    def create_response_created_event(self) -> ResponseCreatedEvent:
        """
        data: {"type":"response.created","response":{"id":"resp_67c9fdcecf488190bdd9a0409de3a1ec07b8b0ad4e5eb654","object":"response","created_at":1741290958,"status":"in_progress","error":null,"incomplete_details":null,"instructions":"You are a helpful assistant.","max_output_tokens":null,"model":"gpt-4.1-2025-04-14","output":[],"parallel_tool_calls":true,"previous_response_id":null,"reasoning":{"effort":null,"summary":null},"store":true,"temperature":1.0,"text":{"format":{"type":"text"}},"tool_choice":"auto","tools":[],"top_p":1.0,"truncation":"disabled","usage":null,"user":null,"metadata":{}}}

        """
        response_created_event_data: Final = self._default_response_created_event_data()
        return ResponseCreatedEvent(
            type=ResponsesAPIStreamEvents.RESPONSE_CREATED,
            response=self._with_encoded_response_id(ResponsesAPIResponse(**response_created_event_data)),
        )

    def create_response_in_progress_event(self) -> ResponseInProgressEvent:
        response_in_progress_event_data: Final = self._default_response_created_event_data()
        response_in_progress_event_data["status"] = "in_progress"
        return ResponseInProgressEvent(
            type=ResponsesAPIStreamEvents.RESPONSE_IN_PROGRESS,
            response=self._with_encoded_response_id(ResponsesAPIResponse(**response_in_progress_event_data)),
        )

    def create_content_part_added_event(self) -> ContentPartAddedEvent:
        if self._cached_item_id is None:
            self._cached_item_id = f"msg_{uuid.uuid4()}"

        return ContentPartAddedEvent(
            type=ResponsesAPIStreamEvents.CONTENT_PART_ADDED,
            item_id=self._cached_item_id,
            output_index=self._message_index(),
            content_index=0,
            part=BaseLiteLLMOpenAIResponseObject(**{"type": "output_text", "text": "", "annotations": []}),
        )

    def _queue_message_item_added_events(self) -> None:
        if not self.sent_message_item_added_event:
            self._queue_message_item_added_event()
        self.sent_content_part_added_event = True
        self._pending_response_events.append(self.create_content_part_added_event())

    def _queue_message_item_added_event(self) -> None:
        item_id: Final = self._message_item_id()
        self.sent_message_item_added_event = True
        event: Final = OutputItemAddedEvent(
            type=ResponsesAPIStreamEvents.OUTPUT_ITEM_ADDED,
            output_index=self._message_index(),
            item=BaseLiteLLMOpenAIResponseObject(
                **{
                    "id": item_id,
                    "type": "message",
                    "role": "assistant",
                    "status": "in_progress",
                    "content": [],
                }
            ),
        )
        self._pending_response_events.append(event)

    def _queue_refusal_events(self, refusal: str) -> None:
        item_id: Final = self._message_item_id()
        output_index: Final = self._message_index()
        content_index: Final = 1 if self.sent_content_part_added_event else 0
        events: Final = (
            ContentPartAddedEvent(
                type=ResponsesAPIStreamEvents.CONTENT_PART_ADDED,
                item_id=item_id,
                output_index=output_index,
                content_index=content_index,
                part=ContentPartDonePartRefusal(type="refusal", refusal=""),
            ),
            RefusalDeltaEvent(
                type=ResponsesAPIStreamEvents.REFUSAL_DELTA,
                item_id=item_id,
                output_index=output_index,
                content_index=content_index,
                delta=refusal,
            ),
            RefusalDoneEvent(
                type=ResponsesAPIStreamEvents.REFUSAL_DONE,
                item_id=item_id,
                output_index=output_index,
                content_index=content_index,
                refusal=refusal,
            ),
            ContentPartDoneEvent(
                type=ResponsesAPIStreamEvents.CONTENT_PART_DONE,
                item_id=item_id,
                output_index=output_index,
                content_index=content_index,
                part=ContentPartDonePartRefusal(type="refusal", refusal=refusal),
            ),
        )
        self._pending_response_events.extend(events)

    def _merge_provider_specific_fields(self, src: Mapping[str, object]) -> None:
        """Merge provider_specific_fields using last-value-wins for lists.

        List-valued keys (web_search_results, tool_results,
        code_interpreter_results, etc.) are emitted cumulatively — each
        emission contains the full list so far.  Using "last value wins"
        matches stream_chunk_builder's semantics and avoids quadratic
        growth from repeated extend calls.
        """
        for key, val in src.items():
            self._accumulated_provider_specific_fields[key] = val

    def create_litellm_model_response(self) -> ModelResponse | None:
        response: Final = cast(
            ModelResponse | None,
            stream_chunk_builder(
                chunks=self.collected_chat_completion_chunks,
                logging_obj=self.litellm_logging_obj,
            ),
        )
        if response is not None and self._accumulated_provider_specific_fields:
            response_hidden_params: Final = get_or_create_hidden_params(response)
            provider_specific_fields: Final = cast(  # cast-ok: provider fields are stored as a mutable mapping
                dict[str, object], response_hidden_params.setdefault("provider_specific_fields", {})
            )
            provider_specific_fields.update(self._accumulated_provider_specific_fields)
        return response

    @staticmethod
    def _snapshot_chunk_for_stream_chunk_builder(
        chunk: ModelResponseStream,
    ) -> dict[str, object]:
        """
        Convert a streaming chunk into a plain dict for end-of-stream assembly.
        Keep _hidden_params so downstream usage/header behavior is preserved.
        """
        chunk_dict: Final = chunk.model_dump()
        hidden_params: Final = getattr(chunk, "_hidden_params", None)
        if hidden_params is not None:
            chunk_dict["_hidden_params"] = dict(hidden_params) if isinstance(hidden_params, dict) else hidden_params
        if (
            chunk_dict.get("usage") is None
            and isinstance(hidden_params, dict)
            and hidden_params.get("usage") is not None
        ):
            chunk_dict["usage"] = hidden_params["usage"]
        return chunk_dict

    def create_reasoning_summary_text_done_event(
        self,
        reasoning_item_id: str,
        reasoning_content: str,
    ) -> ReasoningSummaryTextDoneEvent:
        """
        Create response.reasoning_summary_text.done event.

        Example:
        {
            "type": "response.reasoning_summary_text.done",
            "item_id": "rs_0c5dae30e53172980069708ba2f59c8197b71ca9820edad07c",
            "output_index": 0,
            "summary_index": 0,
            "text": "**Clarifying the first humans**\n\nThe  I'm addressing the user's specific interest."
        }
        """
        return ReasoningSummaryTextDoneEvent(
            type=ResponsesAPIStreamEvents.REASONING_SUMMARY_TEXT_DONE,
            item_id=reasoning_item_id,
            output_index=self._reasoning_index(),
            sequence_number=SEQUENCE_NUMBER_STAMPED_ON_EMISSION,
            summary_index=0,
            text=reasoning_content,
        )

    def create_reasoning_summary_part_done_event(
        self,
        reasoning_item_id: str,
        reasoning_content: str,
    ) -> ReasoningSummaryPartDoneEvent:
        """
        Create response.reasoning_summary_part.done event.

        Example:
        {
            "type": "response.reasoning_summary_part.done",
            "item_id": "rs_0c5dae30e53172980069708ba2f59c8197b71ca9820edad07c",
            "output_index": 0,
            "part": {
                "type": "summary_text",
                "text": "**Clarifying the first humans**\n\nThe  earlier hominins. It feels important to ensure I'm addressing the user's specific interest."
            },
            "summary_index": 0
        }
        """
        return ReasoningSummaryPartDoneEvent(
            type=ResponsesAPIStreamEvents.REASONING_SUMMARY_PART_DONE,
            item_id=reasoning_item_id,
            output_index=self._reasoning_index(),
            sequence_number=SEQUENCE_NUMBER_STAMPED_ON_EMISSION,
            summary_index=0,
            part=BaseLiteLLMOpenAIResponseObject(
                **{
                    "type": "summary_text",
                    "text": reasoning_content,
                }
            ),
        )

    def _open_message_text(self, litellm_complete_object: ModelResponse) -> str:
        content: Final = getattr(litellm_complete_object.choices[0].message, "content", "") or ""
        return content[self._closed_message_text_length :]

    def _reasoning_follows_open_text(self, delta: ChatCompletionDelta | None) -> bool:
        blocks: Final = attribute_items(delta, "thinking_blocks")
        if blocks:
            return any(_starts_thinking_after_text(as_str_mapping(block) or {}) for block in blocks)
        return bool(getattr(delta, "reasoning_content", None)) and any(self._open_message_text_parts)

    def _queue_reasoning_written_after_text(self, chunk: ModelResponseStream) -> None:
        """
        A model can write thinking, text, thinking in one turn, and each thinking
        block is signed over what came before it. Thinking that arrives after
        text closes the message item and opens a new reasoning item, so the
        items a client sends back keep every block where the model wrote it.
        """
        if (
            self._reasoning_active
            or not self.sent_content_part_added_event
            or not self._reasoning_follows_open_text(_first_delta(chunk))
        ):
            return
        self._close_open_message()

    def _close_open_message(self) -> None:
        item_id: Final = self._message_item_id()
        output_index: Final = self._message_index()
        text: Final = "".join(self._open_message_text_parts)
        annotations: Final = annotations_within_text(self._open_message_annotations, 0, len(text))
        self._pending_response_events.extend(
            (
                OutputTextDoneEvent(
                    type=ResponsesAPIStreamEvents.OUTPUT_TEXT_DONE,
                    item_id=item_id,
                    output_index=output_index,
                    content_index=0,
                    text=text,
                ),
                ContentPartDoneEvent(
                    type=ResponsesAPIStreamEvents.CONTENT_PART_DONE,
                    item_id=item_id,
                    output_index=output_index,
                    content_index=0,
                    part=ContentPartDonePartOutputText(
                        type="output_text", text=text, annotations=[*annotations], logprobs=None
                    ),
                ),
                OutputItemDoneEvent(
                    type=ResponsesAPIStreamEvents.OUTPUT_ITEM_DONE,
                    output_index=output_index,
                    item=BaseLiteLLMOpenAIResponseObject.model_validate(
                        {
                            "id": item_id,
                            "status": "completed",
                            "type": "message",
                            "role": "assistant",
                            "content": [{"type": "output_text", "text": text, "annotations": [*annotations]}],
                        }
                    ),
                ),
            )
        )
        closed_reasoning: Final = (
            {self._cached_reasoning_item_id: self._reasoning_output_index}
            if self._reasoning_done_emitted
            and self._cached_reasoning_item_id is not None
            and self._reasoning_output_index is not None
            else {}
        )
        self._closed_item_output_indexes.update({**closed_reasoning, item_id: output_index})
        self._closed_message_ids.append(item_id)
        self._closed_reasoning_ids.extend(closed_reasoning)
        self._closed_message_text_length += len(text)
        self._closed_message_text_lengths.append(self._closed_message_text_length)
        self._open_message_text_parts = []
        self._open_message_annotations = ()
        self._annotation_index = 0
        self._cached_item_id = None
        self._message_output_index = None
        self.sent_message_item_added_event = False
        self.sent_content_part_added_event = False
        self._cached_reasoning_item_id = None
        self._reasoning_item_id = None
        self._reasoning_output_index = None
        self._reasoning_done_emitted = False
        self._accumulated_reasoning_content_parts = []
        self._reasoning_first_chunk = len(self.collected_chat_completion_chunks)
        self._open_reasoning_code_steps = ()
        self.sent_output_item_added_event = False

    def _place_arrived_code_steps(self) -> None:
        """
        Claude signs a thinking block over the code execution steps written
        before it, and reads a turn without a step it ran as one that never ran
        it, so every step goes back once at its place. A step joins the reasoning
        item open where it was written, or closes the open message and waits for
        what Claude writes next: thinking it joins, or anything else, before which
        it goes out as a reasoning item of its own.
        """
        positions: Final = code_execution_positions(self._accumulated_provider_specific_fields)
        arrived: Final = positions[self._code_steps_seen :]
        self._code_steps_seen = len(positions)
        for position in arrived:
            self._place_code_step(position["id"])

    def _place_code_step(self, step_id: str) -> None:
        if self._reasoning_active and not self._reasoning_done_emitted:
            self._open_reasoning_code_steps = (*self._open_reasoning_code_steps, step_id)
            self._record_streamed_code_steps((step_id,))
            return
        if self.sent_content_part_added_event:
            self._close_open_message()
        self._unplaced_code_steps = (*self._unplaced_code_steps, step_id)

    def _record_streamed_code_steps(self, step_ids: Sequence[str]) -> None:
        self._streamed_code_step_cuts = MappingProxyType(
            {**self._streamed_code_step_cuts, **dict.fromkeys(step_ids, self._closed_message_text_length)}
        )

    def _take_unplaced_code_steps(self) -> tuple[str, ...]:
        steps: Final = self._unplaced_code_steps
        self._unplaced_code_steps = ()
        return steps

    def _move_code_steps_into_opening_reasoning(self, chunk: ModelResponseStream) -> None:
        if (
            self._reasoning_active
            or self.sent_message_item_added_event
            or not _delta_opens_reasoning(_first_delta(chunk))
        ):
            return
        if self._unplaced_code_steps:
            self.sent_output_item_added_event = False
        self._open_reasoning_code_steps = self._take_unplaced_code_steps()
        self._record_streamed_code_steps(self._open_reasoning_code_steps)

    def _queue_code_steps_before_the_next_item(self, chunk: ModelResponseStream) -> None:
        delta: Final = _first_delta(chunk)
        opens_an_item: Final = delta is not None and bool(
            delta.content or delta.tool_calls or openai_chat_refusal_text(delta) is not None
        )
        if opens_an_item:
            self._queue_code_steps_of_their_own()

    def _queue_code_steps_of_their_own(self) -> None:
        if not self._unplaced_code_steps:
            return
        step_ids: Final = self._take_unplaced_code_steps()
        self._record_streamed_code_steps(step_ids)
        item_id: Final = mint_reasoning_item_id()
        output_index: Final = self._allocate_output_index()
        self._pending_response_events.extend(
            (
                OutputItemAddedEvent(
                    type=ResponsesAPIStreamEvents.OUTPUT_ITEM_ADDED,
                    output_index=output_index,
                    item=BaseLiteLLMOpenAIResponseObject.model_validate(
                        {"id": item_id, "type": "reasoning", "status": "in_progress", "summary": None}
                    ),
                ),
                OutputItemDoneEvent(
                    type=ResponsesAPIStreamEvents.OUTPUT_ITEM_DONE,
                    output_index=output_index,
                    item=BaseLiteLLMOpenAIResponseObject.model_validate(
                        {
                            "id": item_id,
                            "type": "reasoning",
                            "summary": [],
                            "encrypted_content": encode_thinking_blocks(
                                blocks_in_written_order((), self._code_blocks_of(step_ids))
                            ),
                        }
                    ),
                ),
            )
        )
        self._closed_item_output_indexes[item_id] = output_index
        self._closed_reasoning_ids.append(item_id)

    def _code_blocks_of(self, step_ids: Sequence[str]) -> tuple[CodeExecutionBlock, ...]:
        return tuple(
            code
            for code in code_execution_blocks(self._accumulated_provider_specific_fields)
            if code.step_id in step_ids
        )

    def _streamed_unsigned_reasoning_blocks(self) -> tuple[Mapping[str, object], ...]:
        return tuple(
            {
                "type": "thinking",
                "thinking": "".join(text for _, text in deltas),
                **({"text_offset": offset} if offset else {}),
            }
            for offset, deltas in groupby(self._streamed_reasoning_deltas, key=_text_offset_of)
        )

    def _split_where_the_stream_split(self, response: ModelResponse) -> ModelResponse:
        """
        The terminal output splits a message at each thinking block's ``text_offset``
        and each code execution step's place. Moves every offset to where this stream
        closed a message, and drops it when the stream closed none there, and keeps
        only the code steps the stream put in a reasoning item, at the place it put
        them, so the terminal items are the items streamed.
        """
        choice: Final = response.choices[0] if response.choices else None
        blocks: Final = tuple(
            filter(None, map(as_str_mapping, attribute_items(getattr(choice, "message", None), "thinking_blocks")))
        )
        if not isinstance(choice, Choices):
            return response
        thinking_update: Final = self._thinking_where_the_stream_closed_messages(blocks)
        code_step_update: Final = self._code_steps_where_the_stream_put_them(choice.message.provider_specific_fields)
        if not thinking_update and not code_step_update:
            return response
        message: Final = choice.message.model_copy(update={**thinking_update, **code_step_update})
        return response.model_copy(
            update={"choices": [choice.model_copy(update={"message": message}), *response.choices[1:]]}
        )

    def _thinking_where_the_stream_closed_messages(
        self, blocks: Sequence[Mapping[str, object]]
    ) -> Mapping[str, object]:
        if any("text_offset" in block for block in blocks):
            return {"thinking_blocks": list(self._thinking_where_the_stream_split(blocks))}
        if not self._closed_message_text_lengths:
            return {}
        unsigned: Final = self._streamed_unsigned_reasoning_blocks()
        if not blocks and not unsigned:
            return {}
        return {
            "thinking_blocks": [*blocks, *(block for block in unsigned if "text_offset" in block)]
            if blocks
            else list(unsigned)
        }

    def _thinking_where_the_stream_split(
        self, blocks: Sequence[Mapping[str, object]]
    ) -> tuple[Mapping[str, object], ...]:
        cuts: Final = (0, *self._closed_message_text_lengths)
        streamed: Final = tuple(
            cuts[max(bisect_right(cuts, _int_or_zero(block.get("text_offset"))) - 1, 0)] for block in blocks
        )
        return tuple(
            {
                **{key: value for key, value in block.items() if key != "text_offset"},
                **({"text_offset": cut} if cut else {}),
            }
            for block, cut in zip(blocks, streamed)
        )

    def _code_steps_where_the_stream_put_them(self, provider_specific_fields: object) -> Mapping[str, object]:
        positions: Final = code_execution_positions(provider_specific_fields)
        fields: Final = as_str_mapping(provider_specific_fields)
        if not positions or fields is None:
            return {}
        streamed: Final = [
            at_text_offset(position, self._streamed_code_step_cuts[position["id"]])
            for position in positions
            if position["id"] in self._streamed_code_step_cuts
        ]
        return {"provider_specific_fields": {**fields, CODE_EXECUTION_POSITIONS_FIELD: streamed}}

    def create_output_text_done_event(self, litellm_complete_object: ModelResponse) -> OutputTextDoneEvent:
        if self._cached_item_id is None:
            self._cached_item_id = f"msg_{uuid.uuid4()}"

        return OutputTextDoneEvent(
            type=ResponsesAPIStreamEvents.OUTPUT_TEXT_DONE,
            item_id=self._cached_item_id,
            output_index=self._message_index(),
            content_index=0,
            text=self._open_message_text(litellm_complete_object),
        )

    def create_output_content_part_done_event(self, litellm_complete_object: ModelResponse) -> ContentPartDoneEvent:
        if self._cached_item_id is None:
            self._cached_item_id = f"msg_{uuid.uuid4()}"

        text: Final = self._open_message_text(litellm_complete_object)
        annotations: Final = getattr(litellm_complete_object.choices[0].message, "annotations", None)

        response_annotations: Final = annotations_within_text(
            LiteLLMCompletionResponsesConfig.transform_chat_completion_annotations_to_response_output_annotations(
                annotations=annotations
            ),
            self._closed_message_text_length,
            None,
        )
        part: Final[PART_UNION_TYPES] = ContentPartDonePartOutputText(
            type="output_text",
            text=text,
            annotations=response_annotations,
            logprobs=None,
        )

        return ContentPartDoneEvent(
            type=ResponsesAPIStreamEvents.CONTENT_PART_DONE,
            item_id=self._cached_item_id,
            output_index=self._message_index(),
            content_index=0,
            part=part,
        )

    def create_output_item_done_event(self, litellm_complete_object: ModelResponse) -> OutputItemDoneEvent:
        if self._cached_item_id is None:
            self._cached_item_id = f"msg_{uuid.uuid4()}"

        message: Final = litellm_complete_object.choices[0].message
        text: Final = self._open_message_text(litellm_complete_object)
        annotations = getattr(message, "annotations", None)

        response_annotations: Final = annotations_within_text(
            LiteLLMCompletionResponsesConfig.transform_chat_completion_annotations_to_response_output_annotations(
                annotations=annotations
            ),
            self._closed_message_text_length,
            None,
        )
        text_parts: Final = (
            ({"type": "output_text", "text": text, "annotations": response_annotations},)
            if self.sent_content_part_added_event
            else ()
        )
        refusal: Final = openai_chat_refusal_text(message)
        refusal_parts: Final = ({"type": "refusal", "refusal": refusal},) if refusal is not None else ()
        return OutputItemDoneEvent(
            type=ResponsesAPIStreamEvents.OUTPUT_ITEM_DONE,
            output_index=self._message_index(),
            item=BaseLiteLLMOpenAIResponseObject(
                **{
                    "id": self._cached_item_id,
                    "status": LiteLLMCompletionResponsesConfig.responses_status_for_choice(
                        litellm_complete_object.choices[0]
                    ),
                    "type": "message",
                    "role": "assistant",
                    "content": [*text_parts, *refusal_parts],
                }
            ),
        )

    def _streamed_encrypted_reasoning(self) -> str | None:
        chunks: Final = cast(  # cast-ok: the collected chunks are model_dump snapshots of ModelResponseStream
            "list[_ThinkingChunk]",
            [
                chunk
                for chunk in self.collected_chat_completion_chunks[self._reasoning_first_chunk :]
                if chunk.get("choices")
            ],
        )
        thinking_blocks: Final = (ChunkProcessor(chunks).get_combined_thinking_content(chunks) or ()) if chunks else ()
        marked_thinking: Final = [
            {
                **{key: value for key, value in block.items() if key != "text_offset"},
                **({"text_offset": 0} if self._follows_a_closed_message(block) else {}),
            }
            for block in thinking_blocks
        ]
        code_blocks: Final = self._code_blocks_of(self._open_reasoning_code_steps)
        return encode_thinking_blocks(
            (
                blocks_in_written_order(
                    tuple(enumerate(marked_thinking, start=self._thinking_blocks_before_reasoning())), code_blocks
                )
                if code_blocks
                else marked_thinking
            ),
            self._late_hosted_tool_results(),
        )

    def _thinking_blocks_before_reasoning(self) -> int:
        chunks: Final = cast(  # cast-ok: the collected chunks are model_dump snapshots of ModelResponseStream
            "list[_ThinkingChunk]",
            [
                chunk
                for chunk in self.collected_chat_completion_chunks[: self._reasoning_first_chunk]
                if chunk.get("choices")
            ],
        )
        return len((ChunkProcessor(chunks).get_combined_thinking_content(chunks) or ()) if chunks else ())

    def _follows_a_closed_message(self, block: Mapping[str, object]) -> bool:
        return any(0 < cut <= _int_or_zero(block.get("text_offset")) for cut in self._closed_message_text_lengths)

    def _late_hosted_tool_results(self) -> tuple[Mapping[str, object], ...]:
        return hosted_tool_results_of(self._accumulated_provider_specific_fields, self._late_web_search_call_ids)

    def _queue_reasoning_item_holding_late_search_results(self) -> None:
        """
        A late hosted search result rides in the reasoning item's ``encrypted_content``.
        A response without reasoning gets an item that holds only the result.
        """
        if self._reasoning_active or self._reasoning_done_emitted or not self._late_hosted_tool_results():
            return
        self._reasoning_done_emitted = True
        reasoning_item_id: Final = self._cached_reasoning_item_id or mint_reasoning_item_id()
        self._cached_reasoning_item_id = reasoning_item_id
        self._pending_response_events.extend(
            (
                OutputItemAddedEvent(
                    type=ResponsesAPIStreamEvents.OUTPUT_ITEM_ADDED,
                    output_index=self._reasoning_index(),
                    item=BaseLiteLLMOpenAIResponseObject.model_validate(
                        {"id": reasoning_item_id, "type": "reasoning", "status": "in_progress", "summary": None}
                    ),
                ),
                OutputItemDoneEvent(
                    type=ResponsesAPIStreamEvents.OUTPUT_ITEM_DONE,
                    output_index=self._reasoning_index(),
                    item=BaseLiteLLMOpenAIResponseObject.model_validate(
                        {
                            "id": reasoning_item_id,
                            "type": "reasoning",
                            "summary": [],
                            "encrypted_content": self._streamed_encrypted_reasoning(),
                        }
                    ),
                ),
            )
        )

    def create_reasoning_output_item_done_event(
        self,
        reasoning_item_id: str,
        reasoning_content: str,
    ) -> OutputItemDoneEvent:
        """
        Create response.output_item.done event for reasoning items.

        Example:
        {
            "type": "response.output_item.done",
            "output_index": 0,
            "item": {
                "id": "rs_0c5dae30e53172980069708ba2f59c8197b71ca9820edad07c",
                "type": "reasoning",
                "summary": [
                    {
                        "type": "summary_text",
                        "text": "**Clarifying the first humans**..."
                    }
                ],
                "encrypted_content": "[{\"type\":\"thinking\",...}]"
            }
        }
        """
        encrypted_content: Final = self._streamed_encrypted_reasoning()
        return OutputItemDoneEvent(
            type=ResponsesAPIStreamEvents.OUTPUT_ITEM_DONE,
            output_index=self._reasoning_index(),
            item=BaseLiteLLMOpenAIResponseObject(
                **{
                    "id": reasoning_item_id,
                    "type": "reasoning",
                    "summary": [
                        {
                            "type": "summary_text",
                            "text": reasoning_content,
                        }
                    ],
                    **({"encrypted_content": encrypted_content} if encrypted_content else {}),
                }
            ),
        )

    def return_default_done_events(
        self, litellm_complete_object: ModelResponse
    ) -> BaseLiteLLMOpenAIResponseObject | None:
        message: Final = litellm_complete_object.choices[0].message
        refusal: Final = openai_chat_refusal_text(message)
        if self.sent_message_item_added_event is False:
            final_content: Final = self._open_message_text(litellm_complete_object)
            if not final_content and refusal is None:
                self.sent_output_text_done_event = True
                self.sent_output_content_part_done_event = True
                self.sent_output_item_done_event = True
                return None
            if final_content:
                self._queue_message_item_added_events()
            else:
                self._queue_message_item_added_event()
            return self._pending_response_events.pop(0)
        if self.sent_output_text_done_event is False and self.sent_content_part_added_event:
            self.sent_output_text_done_event = True
            return self.create_output_text_done_event(litellm_complete_object)
        if self.sent_output_content_part_done_event is False and self.sent_content_part_added_event:
            self.sent_output_content_part_done_event = True
            return self.create_output_content_part_done_event(litellm_complete_object)
        if refusal is not None and not self._sent_refusal_events:
            self._sent_refusal_events = True
            self._queue_refusal_events(refusal)
            return self._pending_response_events.pop(0)
        if self.sent_output_item_done_event is False:
            self.sent_output_text_done_event = True
            self.sent_output_content_part_done_event = True
            self.sent_output_item_done_event = True
            return self.create_output_item_done_event(litellm_complete_object)
        return None

    def return_default_initial_events(
        self,
    ) -> BaseLiteLLMOpenAIResponseObject | None:
        if self.sent_response_created_event is False:
            self.sent_response_created_event = True
            return self.create_response_created_event()
        elif self.sent_response_in_progress_event is False:
            self.sent_response_in_progress_event = True
            return self.create_response_in_progress_event()
        return None

    def is_stream_finished(self) -> bool:
        if (
            self.sent_output_text_done_event is True
            and self.sent_output_content_part_done_event is True
            and self.sent_output_item_done_event is True
        ):
            return True
        return False

    def _with_compaction_summary(self, response: ModelResponse | None) -> ModelResponse | None:
        if self._compaction_summary is None or response is None:
            return response
        reply: Final = self._compaction_summary.reply(response)
        self._merge_provider_specific_fields(dict(self._compaction_summary.provider_specific_fields(reply.model)))
        return reply

    def common_done_event_logic(self, sync_mode: bool = True) -> BaseLiteLLMOpenAIResponseObject:
        if not self.litellm_model_response or isinstance(self.litellm_model_response, TextCompletionResponse):
            self.litellm_model_response = self._with_compaction_summary(self.create_litellm_model_response())
        if self.litellm_model_response:
            self._queue_code_steps_of_their_own()
            self._queue_compaction_item_added()
            self._queue_compaction_item_done()
            self._queue_held_annotations()
            self._queue_reasoning_item_holding_late_search_results()
            if self._pending_response_events:
                return self._pending_response_events.pop(0)
            # If tool calls exist, emit tool events before finishing/response.completed.
            if isinstance(self.litellm_model_response, ModelResponse):
                self._queue_final_tool_call_done_events(self.litellm_model_response)
            if self._pending_tool_events:
                return self._pending_tool_events.pop(0)

            done_event: Final = self.return_default_done_events(self.litellm_model_response)
            if done_event:
                return done_event
            self._queue_code_interpreter_calls()
            if self._pending_response_events:
                return self._pending_response_events.pop(0)
        else:
            if sync_mode:
                raise StopIteration
            else:
                raise StopAsyncIteration

        self.finished = self.is_stream_finished()
        response_completed_event: Final = self._emit_terminal_response_event(self.litellm_model_response)
        if response_completed_event:
            # Latch so wrappers (FallbackResponsesStreamWrapper) + proxy
            # container-ownership hook can read completed_response.
            self.completed_response = response_completed_event
            return response_completed_event
        else:
            if sync_mode:
                raise StopIteration
            else:
                raise StopAsyncIteration

    def _queue_code_interpreter_calls(self) -> None:
        """
        A code run's ``code_interpreter_call`` item names the container the run
        used, which the stream learns only from Claude's closing ``message_delta``,
        so each finished run goes out after everything else, the way OpenAI streams
        one, as the item the completed response lists.
        """
        if self._sent_code_interpreter_calls or not isinstance(self.litellm_model_response, ModelResponse):
            return
        self._sent_code_interpreter_calls = True
        model_info: Final = as_str_mapping((self.litellm_metadata or {}).get("model_info")) or {}
        calls: Final = LiteLLMCompletionResponsesConfig.code_interpreter_call_items(
            self.litellm_model_response, self.sent_code_commands
        )
        self._pending_response_events.extend(
            chain.from_iterable(self._code_interpreter_call_events(call, model_info.get("id")) for call in calls)
        )

    def _code_interpreter_call_events(
        self, call: BaseModel, model_id: object
    ) -> tuple[BaseLiteLLMOpenAIResponseObject, ...]:
        item: Final = BaseLiteLLMOpenAIResponseObject.model_validate(call.model_dump())
        ResponsesAPIRequestUtils.encode_container_id_on_output_item(
            item=item, custom_llm_provider=self.custom_llm_provider, model_id=model_id
        )
        output_index: Final = self._allocate_output_index()
        item_id: Final = str(getattr(item, "id", ""))
        code: Final = getattr(item, "code", None) or ""
        self._closed_item_output_indexes[item_id] = output_index
        progress: Final[tuple[tuple[str, Mapping[str, str]], ...]] = (
            ("response.code_interpreter_call.in_progress", {}),
            ("response.code_interpreter_call_code.delta", {"delta": code}),
            ("response.code_interpreter_call_code.done", {"code": code}),
            ("response.code_interpreter_call.interpreting", {}),
            ("response.code_interpreter_call.completed", {}),
        )
        return (
            self._next_output_item_added(
                output_index, item.model_copy(update={"status": "in_progress", "code": "", "outputs": None})
            ),
            *(
                GenericEvent.model_validate(
                    {"type": event_type, "output_index": output_index, "item_id": item_id, **fields}
                )
                for event_type, fields in progress
            ),
            OutputItemDoneEvent(type=ResponsesAPIStreamEvents.OUTPUT_ITEM_DONE, output_index=output_index, item=item),
        )

    def _ensure_output_item_for_chunk(self, chunk: ModelResponseStream) -> None:
        # Change: Never return a value, just enqueue output item events
        if self.sent_output_item_added_event:
            return
        if not chunk.choices:
            return
        delta: Final = chunk.choices[0].delta
        opens_on_finish: Final = chunk.choices[0].finish_reason is not None and self._compaction_summary is None
        if not opens_on_finish and not _delta_carries_output(delta):
            return

        self.sent_output_item_added_event = True

        # Reasoning-first
        if _delta_opens_reasoning(delta):
            self._reasoning_active = True
            if self._cached_reasoning_item_id is None:
                self._cached_reasoning_item_id = mint_reasoning_item_id()
            self._reasoning_item_id = self._cached_reasoning_item_id

            self._pending_response_events.append(
                OutputItemAddedEvent(
                    type=ResponsesAPIStreamEvents.OUTPUT_ITEM_ADDED,
                    output_index=self._reasoning_index(),
                    item=BaseLiteLLMOpenAIResponseObject(
                        **{
                            "id": self._cached_reasoning_item_id,
                            "type": "reasoning",
                            "status": "in_progress",
                            "summary": None,
                        }
                    ),
                )
            )
            return

        # Tool-first
        if (hasattr(delta, "tool_calls") and delta.tool_calls) or anthropic_server_call_fields(delta):
            # Tool calls already handled via _queue_tool_call_delta_events
            # DO NOT create message item
            return

        if openai_chat_refusal_text(delta) is not None and not delta.content:
            self._queue_message_item_added_event()
            return
        self._queue_message_item_added_events()
        return

    def _queue_reasoning_done_events_on_reasoning_end(self, chunk: ModelResponseStream) -> None:
        if not self._reasoning_active or self._reasoning_done_emitted:
            return
        delta: Final = chunk.choices[0].delta if chunk.choices else None
        if delta and getattr(delta, "reasoning_content", None):
            self._accumulated_reasoning_content_parts.append(delta.reasoning_content)
        if self._is_reasoning_end(chunk):
            self._queue_reasoning_done_events()

    def _queue_reasoning_done_events(self) -> None:
        if not self._reasoning_active or self._reasoning_done_emitted:
            return
        reasoning_content: Final = "".join(self._accumulated_reasoning_content_parts)
        self._cached_reasoning_item_id = (
            self._reasoning_item_id or self._cached_reasoning_item_id or mint_reasoning_item_id()
        )
        reasoning_item_id: Final = self._cached_reasoning_item_id
        self._queue_compaction_item_done()
        text_done_event: Final = self.create_reasoning_summary_text_done_event(
            reasoning_item_id=reasoning_item_id,
            reasoning_content=reasoning_content,
        )
        part_done_event: Final = self.create_reasoning_summary_part_done_event(
            reasoning_item_id=reasoning_item_id,
            reasoning_content=reasoning_content,
        )
        reasoning_output_item_done_event: Final = self.create_reasoning_output_item_done_event(
            reasoning_item_id=reasoning_item_id,
            reasoning_content=reasoning_content,
        )
        self._pending_response_events.extend([text_done_event, part_done_event, reasoning_output_item_done_event])
        self._reasoning_done_emitted = True
        self._reasoning_active = False

    def _stamp_sequence_number(self, event: BaseLiteLLMOpenAIResponseObject) -> BaseLiteLLMOpenAIResponseObject:
        stamped: Final = event.model_copy(update={"sequence_number": self._sequence_number})
        self._sequence_number += 1
        affinity_model_id: Final = ResponsesAPIRequestUtils.affinity_model_id(self.litellm_metadata)
        return (
            stamped
            if affinity_model_id is None
            else ResponsesAPIRequestUtils.encode_stream_event_for_affinity(stamped, affinity_model_id)
        )

    async def __anext__(
        self,
    ) -> ResponsesAPIStreamingResponse | ResponseCompletedEvent | BaseLiteLLMOpenAIResponseObject:
        async with self.async_stream_cleanup.close_on_iteration_end(self.aclose):
            return self._stamp_sequence_number(await self._anext_unstamped_event())

    async def _anext_unstamped_event(
        self,
    ) -> ResponsesAPIStreamingResponse | ResponseCompletedEvent | BaseLiteLLMOpenAIResponseObject:
        try:
            while True:
                if self.finished is True:
                    raise StopAsyncIteration

                await self._aprime_response_id()
                result = self.return_default_initial_events()
                if result:
                    return result
                # Emit any pending output_item or other response events before reading a new chunk
                if self._pending_response_events:
                    return self._pending_response_events.pop(0)
                # Emit any pending tool events before reading a new chunk
                if self._pending_tool_events:
                    return self._pending_tool_events.pop(0)

                try:
                    chunk = self._take_buffered_chunk()
                    if chunk is None:
                        if self._upstream_exhausted:
                            raise StopAsyncIteration
                        chunk = await self.litellm_custom_stream_wrapper.__anext__()
                    if chunk is not None:
                        received, chunk = self._received_and_client_chunks(cast(ModelResponseStream, chunk))
                        if _chunk_carries_output(chunk):
                            first_output_arrived()
                        self._reserve_the_reasoning_index_opening_the_output(chunk)
                        for src in (
                            getattr(chunk, "provider_specific_fields", None),
                            getattr(
                                chunk.choices[0].delta if chunk.choices else None,
                                "provider_specific_fields",
                                None,
                            ),
                        ):
                            if src and isinstance(src, dict):
                                self._merge_provider_specific_fields(src)
                                self._reserve_web_search_indexes(src)
                                self._queue_arrived_tool_search_outputs()
                        self._queue_web_search_calls_opening_the_output(chunk)
                        self._place_arrived_code_steps()
                        self._queue_reasoning_written_after_text(chunk)
                        self._move_code_steps_into_opening_reasoning(chunk)
                        self._queue_code_steps_before_the_next_item(chunk)
                        self._ensure_output_item_for_chunk(chunk)
                        # Proceed to transformation
                        self.collected_chat_completion_chunks.append(
                            self._snapshot_chunk_for_stream_chunk_builder(received)
                        )
                        self._queue_reasoning_done_events_on_reasoning_end(chunk)
                        self._queue_arrived_web_search_calls(chunk)
                        self._queue_chunk_events(chunk)

                    if self._pending_response_events:
                        return self._pending_response_events.pop(0)

                except StopAsyncIteration:
                    return self.common_done_event_logic(sync_mode=False)

        except Exception as e:
            # Handle HTTP errors
            self.finished = True
            raise e

    def __iter__(self):
        return self

    def __next__(
        self,
    ) -> ResponsesAPIStreamingResponse | ResponseCompletedEvent | BaseLiteLLMOpenAIResponseObject:
        return self._stamp_sequence_number(self._next_unstamped_event())

    def _next_unstamped_event(
        self,
    ) -> ResponsesAPIStreamingResponse | ResponseCompletedEvent | BaseLiteLLMOpenAIResponseObject:
        try:
            while True:
                if self.finished is True:
                    raise StopIteration
                self._prime_response_id()
                result = self.return_default_initial_events()
                if result:
                    return result
                # Emit any pending output_item or other response events before reading a new chunk
                if self._pending_response_events:
                    return self._pending_response_events.pop(0)
                # Emit any pending tool events before reading a new chunk
                if self._pending_tool_events:
                    return self._pending_tool_events.pop(0)
                try:
                    buffered_chunk = self._take_buffered_chunk()
                    if buffered_chunk is None and self._upstream_exhausted:
                        raise StopIteration
                    received, chunk = self._received_and_client_chunks(
                        self.litellm_custom_stream_wrapper.__next__() if buffered_chunk is None else buffered_chunk
                    )
                    self._reserve_the_reasoning_index_opening_the_output(chunk)
                    for src in (
                        getattr(chunk, "provider_specific_fields", None),
                        getattr(
                            chunk.choices[0].delta if chunk.choices else None,
                            "provider_specific_fields",
                            None,
                        ),
                    ):
                        if src and isinstance(src, dict):
                            self._merge_provider_specific_fields(src)
                            self._reserve_web_search_indexes(src)
                            self._queue_arrived_tool_search_outputs()
                    self._queue_web_search_calls_opening_the_output(chunk)
                    self._place_arrived_code_steps()
                    self._queue_reasoning_written_after_text(chunk)
                    self._move_code_steps_into_opening_reasoning(chunk)
                    self._queue_code_steps_before_the_next_item(chunk)
                    self._ensure_output_item_for_chunk(chunk)
                    # Always snapshot before returning any pending events so that
                    # finish_reason (e.g. content_filter) is captured even when
                    # _ensure_output_item_for_chunk queues events on the same chunk.
                    # This mirrors the async path (see __anext__).
                    self.collected_chat_completion_chunks.append(
                        self._snapshot_chunk_for_stream_chunk_builder(received)
                    )
                    self._queue_reasoning_done_events_on_reasoning_end(chunk)
                    self._queue_arrived_web_search_calls(chunk)
                    self._queue_chunk_events(chunk)
                    if self._pending_response_events:
                        return self._pending_response_events.pop(0)
                    # Otherwise, loop to next chunk
                except StopIteration:
                    return self.common_done_event_logic(sync_mode=True)
        except Exception as e:
            # Handle HTTP errors
            self.finished = True
            raise e

    def _queue_chunk_events(self, chunk: ModelResponseStream) -> None:
        self._hold_chunk_annotations(chunk)
        self._queue_streamed_tool_search_calls(chunk)
        response_api_chunk: Final = self._transform_chat_completion_chunk_to_response_api_chunk(chunk)
        if response_api_chunk:
            self._pending_response_events.append(response_api_chunk)
        if self.sent_message_item_added_event:
            self._queue_held_annotations()

    def _hold_chunk_annotations(self, chunk: ModelResponseStream) -> None:
        chunk_annotations: Final = (getattr(chunk.choices[0].delta, "annotations", None) or ()) if chunk.choices else ()
        self._annotations_awaiting_message = (*self._annotations_awaiting_message, *chunk_annotations)

    def _queue_held_annotations(self) -> None:
        annotations: Final = self._annotations_awaiting_message
        if not annotations:
            return
        self._annotations_awaiting_message = ()
        self._queue_reasoning_done_events()
        self._queue_annotation_added_events(annotations)

    def _queue_annotation_added_events(self, annotations: Sequence[ChatCompletionAnnotation]) -> None:
        response_annotations: Final = annotations_within_text(
            LiteLLMCompletionResponsesConfig.transform_chat_completion_annotations_to_response_output_annotations(
                annotations=annotations
            ),
            self._closed_message_text_length,
            None,
        )
        if not response_annotations:
            return
        if not self.sent_message_item_added_event:
            self._queue_message_item_added_events()
        item_id: Final = self._message_item_id()
        self._open_message_annotations = (*self._open_message_annotations, *response_annotations)
        self._pending_response_events.extend(
            self._annotation_added_event(item_id, annotation) for annotation in response_annotations
        )

    def _message_item_id(self) -> str:
        if self._cached_item_id is None:
            self._cached_item_id = f"msg_{uuid.uuid4()}"
        return self._cached_item_id

    def _annotation_added_event(
        self, item_id: str, annotation: GenericResponseOutputItemContentAnnotation
    ) -> OutputTextAnnotationAddedEvent:
        event: Final = OutputTextAnnotationAddedEvent(
            type=ResponsesAPIStreamEvents.OUTPUT_TEXT_ANNOTATION_ADDED,
            item_id=item_id,
            output_index=self._message_index(),
            content_index=0,
            annotation_index=self._annotation_index,
            annotation=annotation.model_dump(),
        )
        self._annotation_index += 1
        return event

    def _transform_chat_completion_chunk_to_response_api_chunk(
        self, chunk: ModelResponseStream
    ) -> ResponsesAPIStreamingResponse | None:
        """
        Transform a chat completion chunk to a response API chunk.

        This currently handles emitting the OutputTextDeltaEvent, which is used by other tools using the responses API
        and the ReasoningSummaryTextDeltaEvent, which is used by the responses API to emit reasoning content.
        """
        item_id: Final = self._message_item_id()

        # Priority 1: Handle reasoning content (highest priority)
        if (
            chunk.choices
            and hasattr(chunk.choices[0].delta, "reasoning_content")
            and chunk.choices[0].delta.reasoning_content
        ):
            reasoning_content: Final = chunk.choices[0].delta.reasoning_content

            if self._cached_reasoning_item_id is None:
                self._cached_reasoning_item_id = mint_reasoning_item_id()
            self._streamed_reasoning_deltas.append((self._closed_message_text_length, reasoning_content))

            return ReasoningSummaryTextDeltaEvent(
                type=ResponsesAPIStreamEvents.REASONING_SUMMARY_TEXT_DELTA,
                item_id=self._cached_reasoning_item_id,
                output_index=self._reasoning_index(),
                delta=reasoning_content,
            )

        # Priority 2: Handle text deltas
        delta_content: Final = self._get_delta_string_from_streaming_choices(chunk.choices)
        if delta_content:
            if not self.sent_content_part_added_event:
                self._queue_message_item_added_events()
            self._hold_tool_calls_behind_text(getattr(chunk.choices[0].delta, "tool_calls", None))
            self._open_message_text_parts.append(delta_content)
            return OutputTextDeltaEvent(
                type=ResponsesAPIStreamEvents.OUTPUT_TEXT_DELTA,
                item_id=item_id,
                output_index=self._message_index(),
                content_index=0,
                delta=delta_content,
            )

        # Priority 3: Handle tool call deltas (if any) -> queue events and emit them
        # For each tool call delta, we emit events one at a time to match OpenAI's streaming behavior
        if chunk.choices and hasattr(chunk.choices[0].delta, "tool_calls") and chunk.choices[0].delta.tool_calls:
            self._queue_tool_call_delta_events([*self._release_held_tool_calls(), *chunk.choices[0].delta.tool_calls])
            # Return one pending tool event at a time
            if self._pending_tool_events:
                return self._pending_tool_events.pop(0)

        if self._pending_tool_events:
            return self._pending_tool_events.pop(0)

        return None

    def _get_delta_string_from_streaming_choices(self, choices: list[StreamingChoices]) -> str:
        """
        Get the delta string from the streaming choices

        For now this collected the first choice's delta string.

        It's unclear how users expect litellm to translate multiple-choices-per-chunk to the responses API output.
        """
        if not choices:
            return ""
        choice: Final = choices[0]
        chat_completion_delta: Final[ChatCompletionDelta] = choice.delta
        return chat_completion_delta.content or ""

    def _output_with_streamed_item_ids(self, responses_api_response: ResponsesAPIResponse) -> tuple[object, ...]:
        """
        Reuse the item IDs already emitted by the incremental streaming events in the
        ``response.completed`` snapshot, so a streaming client that replays the snapshot
        sends back the same IDs it observed mid-stream.
        """
        message_aligned: Final = _output_items_with_ids(
            tuple(responses_api_response.output or ()),
            "message",
            (*self._closed_message_ids, self._cached_item_id),
        )
        reasoning_aligned: Final = _output_items_with_ids(
            message_aligned,
            "reasoning",
            (*self._closed_reasoning_ids, self._cached_reasoning_item_id),
        )
        compaction_aligned: Final = _output_items_with_ids(reasoning_aligned, "compaction", (self._compaction_item_id,))
        streamed_items: Final = filterfalse(self._is_unstreamed_empty_message, compaction_aligned)
        return tuple(sorted(streamed_items, key=self._streamed_output_position))

    def _is_unstreamed_empty_message(self, item: object) -> bool:
        if getattr(item, "type", None) != "message" or self._message_output_index is not None:
            return False
        return not any(
            getattr(part, "text", None) or getattr(part, "annotations", None)
            for part in attribute_items(item, "content")
        )

    def finished_round_event(self) -> ResponseCompletedEvent | ResponseIncompleteEvent | None:
        if not isinstance(self.litellm_model_response, ModelResponse):
            return None
        finished: Final = self._emit_terminal_response_event(self.litellm_model_response)
        if finished is not None and served_from_cache(self.litellm_custom_stream_wrapper):
            finished.response.hidden_params = {**finished.response.hidden_params, "cache_hit": True}
        return finished

    def bill_failure_after_earlier_rounds(self, earlier: BilledRoundsSpend) -> None:
        self.litellm_custom_stream_wrapper.bill_failure_after_earlier_rounds(earlier)

    def _with_usage_of_every_streamed_chunk(self, built: ModelResponse, messages: Sequence[object]) -> ModelResponse:
        if should_skip_partial_stream_rebuild(self.litellm_custom_stream_wrapper.chunks, self.litellm_logging_obj):
            return built
        try:
            every_chunk: Final = stream_chunk_builder(
                chunks=self.litellm_custom_stream_wrapper.chunks,
                messages=messages,
                logging_obj=self.litellm_logging_obj,
            )
        except Exception as e:  # noqa: BLE001  # the bill built from the relayed chunks still stands
            verbose_logger.debug("Billing a cut stream from its relayed chunks, the full rebuild failed: %s", e)
            return built
        usage: Final[object] = getattr(every_chunk, "usage", None)
        if not isinstance(usage, Usage):
            return built
        billed: Final = built.model_copy(update={"usage": usage})
        set_hidden_params(
            billed,
            {
                **(get_hidden_params(built) or {}),
                "response_cost": (get_hidden_params(every_chunk) or {}).get("response_cost"),
            },
        )
        return billed

    @property
    def relayed_no_billable_output(self) -> bool:
        return self.completed_response is None and not (
            self.collected_chat_completion_chunks or self.litellm_custom_stream_wrapper.chunks
        )

    def partial_response_on_disconnect(self) -> ResponseIncompleteEvent | None:
        """
        The response.incomplete event to bill when the client went away mid-stream.
        The output is built from the chat completion chunks relayed so far (none yet means no output), and the usage
        from every chunk the provider sent, so a usage-only chunk such as Anthropic's
        message_start bills its input count instead of LiteLLM's estimate.
        """
        relayed_or_kept: Final = self.collected_chat_completion_chunks or self.litellm_custom_stream_wrapper.chunks
        if self.completed_response is not None or not relayed_or_kept:
            return None
        messages: Final = LiteLLMCompletionResponsesConfig.transform_responses_api_input_to_messages(  # pyright: ignore[reportUnknownMemberType]  # the transformer's signature is partially untyped
            input=self.request_input,
            responses_api_request=dict(self.responses_api_request),
            only_since_compaction=True,
        )
        built: Final = stream_chunk_builder(
            chunks=relayed_or_kept,
            messages=messages,
            logging_obj=self.litellm_logging_obj,
        )
        if not isinstance(built, ModelResponse):
            return None
        responses_api_response: Final = (
            LiteLLMCompletionResponsesConfig.transform_chat_completion_response_to_responses_api_response(  # pyright: ignore[reportUnknownMemberType]  # the transformer's signature is partially untyped
                request_input=self.request_input,
                chat_completion_response=self._split_where_the_stream_split(
                    self._with_usage_of_every_streamed_chunk(built, messages)
                ),
                responses_api_request=self.responses_api_request,
                earlier_searches=self.earlier_searches,
                sent_code_commands=self.sent_code_commands,
            )
        )
        partial: Final = self._with_encoded_response_id(
            responses_api_response.model_copy(
                update={
                    "id": self._cached_response_id or responses_api_response.id,
                    "status": "incomplete",
                    "output": list(self._output_with_streamed_item_ids(responses_api_response)),
                }
            )
        )
        stamp_responses_usage_cost(partial, self.litellm_logging_obj)
        return ResponseIncompleteEvent(type=ResponsesAPIStreamEvents.RESPONSE_INCOMPLETE, response=partial)

    def _emit_terminal_response_event(
        self, litellm_model_response: ModelResponse
    ) -> ResponseCompletedEvent | ResponseIncompleteEvent | None:
        if litellm_model_response:
            # Transform the response
            responses_api_response: Final = (
                LiteLLMCompletionResponsesConfig.transform_chat_completion_response_to_responses_api_response(
                    request_input=self.request_input,
                    chat_completion_response=self._split_where_the_stream_split(litellm_model_response),
                    responses_api_request=self.responses_api_request,
                    earlier_searches=self.earlier_searches,
                    sent_code_commands=self.sent_code_commands,
                )
            )

            # Use the cached response ID to ensure consistency across all events
            if self._cached_response_id:
                responses_api_response.id = self._cached_response_id

            aligned_response: Final = responses_api_response.model_copy(
                update={"output": list(self._output_with_streamed_item_ids(responses_api_response))}
            )

            # Encode the response ID to match non-streaming behavior
            encoded_response: Final = self._with_encoded_response_id(aligned_response)

            if aligned_response.status == "incomplete":
                return ResponseIncompleteEvent(
                    type=ResponsesAPIStreamEvents.RESPONSE_INCOMPLETE,
                    response=encoded_response,
                )
            return ResponseCompletedEvent(
                type=ResponsesAPIStreamEvents.RESPONSE_COMPLETED,
                response=encoded_response,
            )
        else:
            return None
