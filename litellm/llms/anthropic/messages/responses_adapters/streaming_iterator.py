# What is this?
## Translates OpenAI call to Anthropic `/v1/messages` format
import asyncio
import hashlib
import json
import threading
from collections import deque
from collections.abc import AsyncGenerator, AsyncIterable, Iterable, Iterator, Mapping, Sequence
from typing import TYPE_CHECKING, Final, Protocol, runtime_checkable

import anyio
from openai.types.responses import ResponseFunctionWebSearch
from openai.types.responses.response_function_web_search import ActionSearch
from pydantic import ConfigDict, field_validator

from litellm import verbose_logger
from litellm._logging import redact_internal_details_from_client_message
from litellm._uuid import uuid
from litellm.constants import ANTHROPIC_MESSAGES_DETACHED_STREAM_DRAIN_TIMEOUT_SECONDS
from litellm.exceptions import APIError, MidStreamFallbackError
from litellm.litellm_core_utils.core_helpers import as_str_mapping, has_attributes, iter_items
from litellm.litellm_core_utils.hidden_params import PricedAtStreamEnd, fireworks_provider_headers_hidden_params
from litellm.litellm_core_utils.reasoning_effort_utils import persistent_reasoning_item
from litellm.llms.anthropic.messages.native.utils import (
    INCOMPLETE_STREAM_ERROR_MESSAGE,
    refusal_stop_details,
    responses_output_refusal_text,
)
from litellm.llms.anthropic.messages.safeguards import StreamedSafeguardResults
from litellm.llms.anthropic.messages.utils import anthropic_sse_frame
from litellm.llms.custom_httpx.stream_close import SupportsAclose
from litellm.responses.streaming_iterator import (
    keep_responses_stream_open_for_disconnect_drain,
    map_stream_error_to_exception,
    partial_responses_incomplete_event_on_disconnect,
    settle_responses_stream_after_consumer_left,
    stream_error_status_and_message,
)
from litellm.responses.utils import FillsMissingUsageCounts
from litellm.types.llms.anthropic import AppliedEdit, ContextManagementResponse
from litellm.types.llms.anthropic_messages.anthropic_response import AnthropicUsage
from litellm.types.llms.base import LiteLLMBaseModel
from litellm.types.llms.openai import ResponseAPIUsage

from .transformation import (
    REASONING_SUMMARY_PART_SEPARATOR,
    LiteLLMAnthropicToResponsesAPIAdapter,
    with_searches_run,
)

if TYPE_CHECKING:
    from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObject
    from litellm.llms.anthropic.messages.safeguards import SafeguardsEvaluator
    from litellm.types.llms.openai import ResponseIncompleteEvent


class _UpstreamFailure(LiteLLMBaseModel):
    model_config = ConfigDict(frozen=True)

    status_code: int | None = None
    message: str | None = None

    @field_validator("status_code", mode="before")
    @classmethod
    def http_error_status_or_none(cls, value: object) -> int | None:
        candidate: Final = (
            value
            if isinstance(value, int) and not isinstance(value, bool)
            else int(value)
            if isinstance(value, str) and value.isdecimal()
            else None
        )
        return candidate if candidate is not None and 400 <= candidate <= 599 else None

    @field_validator("message", mode="before")
    @classmethod
    def str_or_none(cls, value: object) -> str | None:
        return value if isinstance(value, str) else None


class _FailedResponse(LiteLLMBaseModel):
    model_config = ConfigDict(frozen=True, from_attributes=True)

    error: object | None = None


class _FailedResponseEvent(LiteLLMBaseModel):
    model_config = ConfigDict(frozen=True, from_attributes=True)

    response: _FailedResponse | None = None


def _dict_value(source: object, name: str, default: object = None) -> object:
    """``source[name]`` when ``source`` is a dict that has it, else ``default``."""
    return source.get(name, default) if isinstance(source, dict) else default


def _original_failure(exception: Exception) -> Exception:
    failure = exception  # rebind-ok: walks the MidStreamFallbackError chain down to the provider failure
    while isinstance(failure, MidStreamFallbackError) and failure.original_exception is not None:
        failure = failure.original_exception
    return failure


def _failure_status_and_message(exception: Exception) -> tuple[int, str]:
    original: Final = _original_failure(exception)
    failure: Final = _UpstreamFailure.model_validate(
        {"status_code": getattr(original, "status_code", None), "message": getattr(original, "message", None)}
    )
    status_code: Final = failure.status_code if failure.status_code is not None else 500
    message: Final = failure.message or str(original) or INCOMPLETE_STREAM_ERROR_MESSAGE
    return status_code, message


@runtime_checkable
class _Closeable(Protocol):
    def close(self) -> None: ...


class _SentThinking:
    """What a thinking block has relayed, kept as a digest so a long stream is not buffered again."""

    def __init__(self) -> None:
        self._digest: Final = hashlib.sha256()
        self._chars = 0

    def add(self, thinking: str) -> None:
        self._digest.update(thinking.encode("utf-8", "surrogatepass"))
        self._chars += len(thinking)

    def left_out_of(self, whole: str) -> str | None:
        if not self._chars:
            return None
        starts_with_what_was_sent: Final = (
            hashlib.sha256(whole[: self._chars].encode("utf-8", "surrogatepass")).digest() == self._digest.digest()
        )
        return whole[self._chars :] if starts_with_what_was_sent else None


def _anthropic_error_chunk(status_code: int, message: str) -> dict[str, object]:
    from litellm.anthropic_interface.exceptions.exception_mapping_utils import (
        AnthropicExceptionMapping,
    )

    return dict(
        AnthropicExceptionMapping.transform_to_anthropic_error(
            status_code=status_code,
            raw_message=redact_internal_details_from_client_message(message),
        )
    )


@runtime_checkable
class _RecordsRelayedToolArguments(Protocol):
    def record_relayed_tool_arguments(self, arguments: str) -> None: ...


@runtime_checkable
class _RecordsRelayedWebSearchCalls(Protocol):
    def record_relayed_web_search_call(self, call: ResponseFunctionWebSearch) -> None: ...


@runtime_checkable
class _RecordsRelayedReasoning(Protocol):
    def record_relayed_reasoning(self, reasoning: str) -> None: ...


class AnthropicResponsesStreamWrapper:
    """
    Wraps a Responses API streaming iterator and re-emits events in Anthropic SSE format.

    Responses API event flow (relevant subset):
      response.created                   -> message_start
      response.output_item.added         -> content_block_start (if message/function_call)
      response.output_text.delta         -> content_block_delta (text_delta)
      response.reasoning_summary_part.added -> content_block_delta (thinking_delta separator)
      response.reasoning_summary_text.delta -> content_block_delta (thinking_delta)
      response.reasoning_text.delta      -> content_block_delta (thinking_delta)
      response.function_call_arguments.delta -> content_block_delta (input_json_delta)
      response.function_call_arguments.done  -> content_block_delta (input_json_delta) if no delta came
      response.output_item.done          -> content_block_delta (signature_delta) + content_block_stop
      response.completed                 -> message_delta + message_stop
      response.failed                    -> error (the stream ends without message_stop)
    """

    def __init__(
        self,
        responses_stream: object,
        model: str,
        litellm_logging_obj: "LiteLLMLoggingObject | None" = None,
        safeguards_evaluator: "SafeguardsEvaluator | None" = None,
        applied_edits: Sequence[AppliedEdit] | None = None,
        tool_search_name: str | None = None,
        web_search_requested: bool = False,
    ) -> None:
        self.responses_stream = responses_stream
        self._tool_search_name: Final = tool_search_name
        self._web_search_requested: Final = web_search_requested
        self._searches_run: int = 0
        self._applied_edits: Final = tuple(applied_edits or ())
        self.model = model
        self.litellm_logging_obj = litellm_logging_obj
        self.safeguards_evaluator: Final = safeguards_evaluator
        self._message_id: str = f"msg_{uuid.uuid4()}"
        if litellm_logging_obj is not None:
            litellm_logging_obj.record_streamed_anthropic_message_id(self._message_id)
        self._unreported_failure: Exception | None = None
        # The failure behind this stream's error frame, for a router that accounts for it.
        self.stream_failure: Exception | None = None
        self._current_block_index: int = -1
        # Map item_id -> content_block_index so we can stop the right block later
        self._item_id_to_block_index: dict[str, int] = {}
        # Track open function_call items by item_id so we can emit tool_use start
        self._pending_tool_ids: dict[str, str] = {}  # item_id -> call_id / name accumulator
        self._tool_input_settled_blocks: frozenset[int] = frozenset()
        self._persistent_reasoning_items: tuple[Mapping[str, object], ...] = ()
        self._thinking_block_without_item_id = -1
        self._summary_sent_without_item_id = _SentThinking()
        self._reasoning_text_sent_without_item_id = _SentThinking()
        self._sent_message_start = False
        self._sent_message_stop = False
        self._stream_failed = False
        self._chunk_queue: deque[dict[str, object]] = deque()
        self._refusal_text: str = ""
        self._sync_responses_iterator: Iterator[object] | None = None
        self._sync_upstream_lock: Final = threading.Lock()
        self._sync_upstream_closed = False
        self._sync_upstream_to_close: _Closeable | None = None
        self._closed = False

    def _make_message_start(self) -> dict[str, object]:
        return {
            "type": "message_start",
            "message": {
                "id": self._message_id,
                "type": "message",
                "role": "assistant",
                "content": [],
                "model": self.model,
                "stop_reason": None,
                "stop_sequence": None,
                "usage": {
                    "input_tokens": 0,
                    "output_tokens": 0,
                    "cache_creation_input_tokens": 0,
                    "cache_read_input_tokens": 0,
                },
            },
        }

    @property
    def relayed_no_provider_output(self) -> bool:
        return getattr(self.responses_stream, "relayed_no_billable_output", False) is True and not (
            self._sent_message_stop or self._stream_failed
        )

    def _next_block_index(self) -> int:
        self._current_block_index += 1
        return self._current_block_index

    def _open_block(self, item_id: str | None, content_block: Mapping[str, object]) -> int:
        block_idx = self._next_block_index()
        if item_id:
            self._item_id_to_block_index[item_id] = block_idx
        self._chunk_queue.append(
            {
                "type": "content_block_start",
                "index": block_idx,
                "content_block": content_block,
            }
        )
        return block_idx

    def _emit_tool_pair(self, tool_use: Mapping[str, object], result: Mapping[str, object]) -> None:
        use_idx: Final = self._open_block(None, {**tool_use, "input": {}})
        self._chunk_queue.append(
            {
                "type": "content_block_delta",
                "index": use_idx,
                "delta": {"type": "input_json_delta", "partial_json": json.dumps(tool_use["input"])},
            }
        )
        self._chunk_queue.append({"type": "content_block_stop", "index": use_idx})
        result_idx: Final = self._open_block(None, result)
        self._chunk_queue.append({"type": "content_block_stop", "index": result_idx})

    @staticmethod
    def _field(source: object, name: str) -> object:
        return source.get(name) if isinstance(source, dict) else getattr(source, name, None)

    def _take_persistent_reasoning_items(self) -> tuple[Mapping[str, object], ...]:
        carried: Final = self._persistent_reasoning_items
        self._persistent_reasoning_items = ()
        return carried

    def _emit_persistent_reasoning_carrier(self) -> None:
        carried: Final = self._take_persistent_reasoning_items()
        if not carried:
            return
        carrier_idx: Final = self._open_block(
            None, LiteLLMAnthropicToResponsesAPIAdapter.persistent_reasoning_carrier_block(carried)
        )
        self._chunk_queue.append({"type": "content_block_stop", "index": carrier_idx})

    def _replay_whole_reasoning_item(self, item: object, item_id: str | None) -> None:
        block: Final = LiteLLMAnthropicToResponsesAPIAdapter.thinking_block_from_reasoning_item(
            iter_items(self._field(item, "summary") or self._field(item, "content") or ()),
            self._field(item, "encrypted_content"),
            self._take_persistent_reasoning_items(),
        )
        if block is None:
            return
        if block.get("type") == "redacted_thinking":
            redacted_idx: Final = self._open_block(item_id, block)
            self._chunk_queue.append({"type": "content_block_stop", "index": redacted_idx})
            return
        block_idx: Final = self._open_block(item_id, {"type": "thinking", "thinking": "", "signature": ""})
        thinking: Final = block.get("thinking")
        if isinstance(thinking, str) and isinstance(self.responses_stream, _RecordsRelayedReasoning):
            self.responses_stream.record_relayed_reasoning(thinking)
        self._chunk_queue.extend(
            (
                {
                    "type": "content_block_delta",
                    "index": block_idx,
                    "delta": {"type": "thinking_delta", "thinking": block.get("thinking")},
                },
                {
                    "type": "content_block_delta",
                    "index": block_idx,
                    "delta": {"type": "signature_delta", "signature": block.get("signature")},
                },
                {"type": "content_block_stop", "index": block_idx},
            )
        )

    def _thinking_the_deltas_left_out(self, item: object) -> str | None:
        summary: Final = self._field(item, "summary")
        parts, sent = (
            (summary, self._summary_sent_without_item_id)
            if summary
            else (self._field(item, "content"), self._reasoning_text_sent_without_item_id)
        )
        return sent.left_out_of("".join(str(self._field(part, "text") or "") for part in iter_items(parts or ())))

    def _close_reasoning_item(self, item: object, item_id: str | None) -> None:
        still_open_without_item_id: Final = (
            self._current_block_index if self._thinking_block_without_item_id == self._current_block_index else -1
        )
        self._thinking_block_without_item_id = -1
        streamed_block_idx: Final = (
            self._item_id_to_block_index.get(item_id, -1) if item_id else self._current_block_index
        )
        left_out: Final = (
            self._thinking_the_deltas_left_out(item)
            if streamed_block_idx < 0 and still_open_without_item_id >= 0
            else None
        )
        block_idx: Final = streamed_block_idx if left_out is None else still_open_without_item_id
        if block_idx < 0:
            if still_open_without_item_id >= 0:
                self._chunk_queue.append({"type": "content_block_stop", "index": still_open_without_item_id})
            self._replay_whole_reasoning_item(item, item_id)
            return
        if left_out:
            if isinstance(self.responses_stream, _RecordsRelayedReasoning):
                self.responses_stream.record_relayed_reasoning(left_out)
            self._chunk_queue.append(
                {
                    "type": "content_block_delta",
                    "index": block_idx,
                    "delta": {"type": "thinking_delta", "thinking": left_out},
                }
            )
        signature: Final = LiteLLMAnthropicToResponsesAPIAdapter.reasoning_signature(
            self._field(item, "encrypted_content"), self._take_persistent_reasoning_items()
        )
        self._chunk_queue.append(
            {
                "type": "content_block_delta",
                "index": block_idx,
                "delta": {"type": "signature_delta", "signature": signature},
            }
        )
        self._chunk_queue.append({"type": "content_block_stop", "index": block_idx})

    def _stream_unstreamed_tool_input(self, item_id: object, arguments: object) -> None:
        if not isinstance(item_id, str) or item_id not in self._pending_tool_ids:
            return
        block_idx: Final = self._item_id_to_block_index[item_id]
        if block_idx in self._tool_input_settled_blocks or not isinstance(arguments, str) or not arguments:
            return
        self._tool_input_settled_blocks = self._tool_input_settled_blocks | {block_idx}
        self._chunk_queue.append(
            {
                "type": "content_block_delta",
                "index": block_idx,
                "delta": {"type": "input_json_delta", "partial_json": arguments},
            }
        )
        if isinstance(self.responses_stream, _RecordsRelayedToolArguments):
            self.responses_stream.record_relayed_tool_arguments(arguments)

    def _process_event(self, event: object) -> None:
        """Convert one Responses API event into zero or more Anthropic chunks queued for emission."""
        event_type: Final = self._field(event, "type")
        if event_type is None:
            return

        # ---- message_start ----
        if event_type == "response.created":
            if not self._sent_message_start:
                self._sent_message_start = True
                self._chunk_queue.append(self._make_message_start())
            return

        # ---- content_block_start for a new output message item ----
        if event_type == "response.output_item.added":
            item = getattr(event, "item", None) or _dict_value(event, "item")
            if item is None:
                return
            item_type: Final = getattr(item, "type", None) or _dict_value(item, "type")
            item_id = getattr(item, "id", None) or (item.get("id") if isinstance(item, dict) else None)
            if item_type != "reasoning" and persistent_reasoning_item(self._field(event, "item")) is None:
                self._emit_persistent_reasoning_carrier()

            if item_type == "message":
                self._open_block(item_id, {"type": "text", "text": ""})
            elif item_type == "function_call" or (
                item_type == "tool_search_call" and self._tool_search_name is not None
            ):
                call_id: Final = (
                    getattr(item, "call_id", None) or (item.get("call_id") if isinstance(item, dict) else None) or ""
                )
                name: Final = (
                    (self._tool_search_name if item_type == "tool_search_call" else None)
                    or getattr(item, "name", None)
                    or _dict_value(item, "name")
                    or ""
                )
                if item_id:
                    self._pending_tool_ids[item_id] = call_id
                self._open_block(
                    item_id,
                    {
                        "type": "tool_use",
                        "id": call_id,
                        "name": name,
                        "input": {},
                    },
                )
            return

        if event_type == "response.refusal.delta":
            delta = getattr(event, "delta", "") or _dict_value(event, "delta", "")
            if not isinstance(delta, str) or not delta:
                return
            self._refusal_text = self._refusal_text + delta
            item_id = getattr(event, "item_id", None) or (event.get("item_id") if isinstance(event, dict) else None)
            block_idx = self._item_id_to_block_index.get(item_id, -1) if item_id else self._current_block_index
            if block_idx < 0:
                block_idx = self._open_block(item_id, {"type": "text", "text": ""})
            self._chunk_queue.append(
                {
                    "type": "content_block_delta",
                    "index": block_idx,
                    "delta": {"type": "text_delta", "text": delta},
                }
            )
            return

        # ---- text delta ----
        if event_type == "response.output_text.delta":
            item_id = getattr(event, "item_id", None) or (event.get("item_id") if isinstance(event, dict) else None)
            delta = getattr(event, "delta", "") or _dict_value(event, "delta", "")
            block_idx = self._item_id_to_block_index.get(item_id, -1) if item_id else self._current_block_index
            if block_idx < 0:
                # Some providers (e.g. LMStudio) skip response.output_item.added,
                # so no text block is open yet; synthesize content_block_start
                # instead of emitting a delta with index -1
                block_idx = self._open_block(item_id, {"type": "text", "text": ""})
            self._chunk_queue.append(
                {
                    "type": "content_block_delta",
                    "index": block_idx,
                    "delta": {"type": "text_delta", "text": delta},
                }
            )
            return

        if event_type == "response.reasoning_summary_part.added":
            part_item_id: Final = self._field(event, "item_id")
            summary_index: Final = self._field(event, "summary_index")
            part_block_idx: Final = (
                self._item_id_to_block_index.get(part_item_id, -1) if isinstance(part_item_id, str) else -1
            )
            if part_block_idx < 0 or not isinstance(summary_index, int) or summary_index == 0:
                return
            self._chunk_queue.append(
                {
                    "type": "content_block_delta",
                    "index": part_block_idx,
                    "delta": {
                        "type": "thinking_delta",
                        "thinking": REASONING_SUMMARY_PART_SEPARATOR,
                    },
                }
            )
            return

        if event_type in ("response.reasoning_summary_text.delta", "response.reasoning_text.delta"):
            item_id = getattr(event, "item_id", None) or (event.get("item_id") if isinstance(event, dict) else None)
            delta = getattr(event, "delta", "") or _dict_value(event, "delta", "")
            block_idx = self._item_id_to_block_index.get(item_id, -1) if item_id else self._current_block_index
            if block_idx < 0:
                if not delta:
                    return
                block_idx = self._open_block(
                    item_id,
                    {"type": "thinking", "thinking": "", "signature": ""},
                )
                if not item_id:
                    self._thinking_block_without_item_id = block_idx
                    self._summary_sent_without_item_id = _SentThinking()
                    self._reasoning_text_sent_without_item_id = _SentThinking()
            if not item_id and block_idx == self._thinking_block_without_item_id and isinstance(delta, str):
                (
                    self._summary_sent_without_item_id
                    if event_type == "response.reasoning_summary_text.delta"
                    else self._reasoning_text_sent_without_item_id
                ).add(delta)
            self._chunk_queue.append(
                {
                    "type": "content_block_delta",
                    "index": block_idx,
                    "delta": {"type": "thinking_delta", "thinking": delta},
                }
            )
            return

        # ---- function call arguments delta ----
        if event_type == "response.function_call_arguments.delta":
            item_id = getattr(event, "item_id", None) or (event.get("item_id") if isinstance(event, dict) else None)
            delta = getattr(event, "delta", "") or _dict_value(event, "delta", "")
            block_idx = (
                self._item_id_to_block_index.get(item_id, self._current_block_index)
                if item_id
                else self._current_block_index
            )
            if delta:
                self._tool_input_settled_blocks = self._tool_input_settled_blocks | {block_idx}
            self._chunk_queue.append(
                {
                    "type": "content_block_delta",
                    "index": block_idx,
                    "delta": {"type": "input_json_delta", "partial_json": delta},
                }
            )
            return

        if event_type == "response.function_call_arguments.done":
            self._stream_unstreamed_tool_input(self._field(event, "item_id"), self._field(event, "arguments"))
            return

        # ---- output item done -> content_block_stop ----
        if event_type == "response.output_item.done":
            item = self._field(event, "item")
            done_item_id: Final = self._field(item, "id")
            item_id = done_item_id if isinstance(done_item_id, str) and done_item_id else None
            if (carried_item := persistent_reasoning_item(item)) is not None:
                self._persistent_reasoning_items = (*self._persistent_reasoning_items, carried_item)
                return
            if self._field(item, "type") == "reasoning":
                self._close_reasoning_item(item, item_id)
                return
            if self._field(item, "type") == "mcp_call":
                self._emit_tool_pair(*LiteLLMAnthropicToResponsesAPIAdapter.mcp_blocks_from_call(item))
                return
            if self._field(item, "type") == "web_search_call":
                search_call: Final = LiteLLMAnthropicToResponsesAPIAdapter.web_search_call(item)
                if search_call is None or not isinstance(search_call.action, ActionSearch):
                    return
                if isinstance(self.responses_stream, _RecordsRelayedWebSearchCalls):
                    self.responses_stream.record_relayed_web_search_call(search_call)
                search_pair: Final = (
                    LiteLLMAnthropicToResponsesAPIAdapter.web_search_blocks_from_call(search_call)
                    if self._web_search_requested
                    else None
                )
                if search_pair is None:
                    return
                self._emit_tool_pair(*search_pair)
                if search_call.status == "completed":
                    self._searches_run += 1
                return
            block_idx = self._item_id_to_block_index.get(item_id, -1) if item_id else self._current_block_index
            if block_idx < 0:
                return
            if self._field(item, "type") == "function_call":
                self._stream_unstreamed_tool_input(item_id, self._field(item, "arguments"))
            search_arguments: Final = as_str_mapping(self._field(item, "arguments"))
            if self._field(item, "type") == "tool_search_call" and search_arguments:
                self._stream_unstreamed_tool_input(item_id, json.dumps(search_arguments))
            self._tool_input_settled_blocks = self._tool_input_settled_blocks | {block_idx}
            self._chunk_queue.append(
                {
                    "type": "content_block_stop",
                    "index": block_idx,
                }
            )
            return

        if event_type == "response.failed":
            failed: Final = _FailedResponseEvent.model_validate(event)
            upstream_error: Final = failed.response.error if failed.response is not None else None
            status_code, message = stream_error_status_and_message(upstream_error)
            verbose_logger.error(
                "AnthropicResponsesStreamWrapper: upstream Responses stream for %s failed (%s): %s",
                self.model,
                status_code,
                message,
            )
            self._fail_stream(
                status_code,
                message,
                failure=map_stream_error_to_exception(
                    upstream_error,
                    self.model,
                    getattr(self.responses_stream, "custom_llm_provider", None) or "",
                    logging_obj=self.litellm_logging_obj,
                ),
            )
            return

        # ---- response completed -> message_delta + message_stop ----
        if event_type in (
            "response.completed",
            "response.incomplete",
        ):
            self._emit_persistent_reasoning_carrier()
            response_obj: Final = getattr(event, "response", None) or _dict_value(event, "response")
            output: Final[Iterable[object]] = (
                (getattr(response_obj, "output", None) or ()) if response_obj is not None else ()
            )
            refusal_text: Final = responses_output_refusal_text(output) or (self._refusal_text or None)
            status: Final = getattr(response_obj, "status", None) if response_obj is not None else None
            tool_call_types: Final = (
                frozenset({"function_call", "tool_search_call"})
                if self._tool_search_name is not None
                else frozenset({"function_call"})
            )
            has_tool_call: Final = any(self._field(item, "type") in tool_call_types for item in output)
            stop_reason: Final = (
                "max_tokens"
                if status == "incomplete"
                else "refusal"
                if refusal_text is not None
                else "tool_use"
                if has_tool_call
                else "end_turn"
            )
            anthropic_usage: Final[AnthropicUsage] = (
                LiteLLMAnthropicToResponsesAPIAdapter.translate_responses_api_usage_to_anthropic_usage(
                    self._usage_with_missing_counts_filled(getattr(response_obj, "usage", None))
                )
                if response_obj is not None
                else AnthropicUsage(input_tokens=0, output_tokens=0)
            )

            message_delta_payload: Final = {
                "stop_reason": stop_reason,
                "stop_sequence": None,
                **({"stop_details": refusal_stop_details(refusal_text)} if stop_reason == "refusal" else {}),
            }

            self._chunk_queue.append(
                {
                    "type": "message_delta",
                    "delta": message_delta_payload,
                    "usage": dict(with_searches_run(anthropic_usage, self._searches_run)),
                    **(
                        {"context_management": ContextManagementResponse(applied_edits=list(self._applied_edits))}
                        if self._applied_edits
                        else {}
                    ),
                }
            )
            self._chunk_queue.append({"type": "message_stop"})
            self._sent_message_stop = True
            return

    def _usage_with_missing_counts_filled(self, usage: ResponseAPIUsage | None) -> ResponseAPIUsage | None:
        if not isinstance(self.responses_stream, FillsMissingUsageCounts):
            return usage
        return self.responses_stream.usage_with_missing_counts_filled(usage) or usage

    def _fail_stream(self, status_code: int, message: str, failure: Exception | None = None) -> None:
        self._stream_failed = True
        self._unreported_failure = failure or APIError(
            status_code=status_code,
            message=message,
            llm_provider=getattr(self.responses_stream, "custom_llm_provider", None),
            model=self.model,
        )
        self.stream_failure = self._unreported_failure
        self._chunk_queue.append(_anthropic_error_chunk(status_code, message))

    async def _report_unreported_failure(self) -> None:
        failure: Final = self._unreported_failure
        if failure is None:
            return
        self._unreported_failure = None
        logging_obj: Final = self.litellm_logging_obj
        if logging_obj is None:
            return
        try:
            with anyio.CancelScope(shield=True):
                await logging_obj.report_detached_stream_failure(failure)
        except Exception as hook_failure:  # noqa: BLE001  # a failing proxy hook must not hide the error event from the client
            verbose_logger.warning(
                "AnthropicResponsesStreamWrapper: stream failure hook raised: %s(%s)",
                type(hook_failure).__name__,
                hook_failure,
            )

    def __aiter__(self) -> "AnthropicResponsesStreamWrapper":
        return self

    async def __anext__(self) -> Mapping[str, object]:
        if self._closed:
            raise StopAsyncIteration
        if self._chunk_queue:
            return self._chunk_queue.popleft()
        if self._stream_failed:
            await self._report_unreported_failure()
            raise StopAsyncIteration

        if not self._sent_message_start:
            self._sent_message_start = True
            self._chunk_queue.append(self._make_message_start())
            return self._chunk_queue.popleft()

        try:
            if has_attributes(self.responses_stream, AsyncIterable[object], "__aiter__"):
                async for event in self.responses_stream:
                    self._process_event(event)
                    if self._chunk_queue:
                        return self._chunk_queue.popleft()
            else:
                sync_iterator: Final = self._sync_upstream()
                missing: Final = object()
                while (event := await asyncio.to_thread(self._next_sync_event, sync_iterator, missing)) is not missing:
                    self._process_event(event)
                    if self._chunk_queue:
                        return self._chunk_queue.popleft()
        except StopAsyncIteration:
            pass
        except Exception as e:  # noqa: BLE001  # every upstream failure becomes a client error event
            self._fail_on_upstream_error(e)

        if self._closed:
            raise StopAsyncIteration
        last_chunk: Final = self._chunk_after_upstream_ends()
        if last_chunk is None:
            raise StopAsyncIteration
        return last_chunk

    def __iter__(self) -> "AnthropicResponsesStreamWrapper":
        return self

    def __next__(self) -> Mapping[str, object]:
        if self._closed:
            raise StopIteration
        if self._chunk_queue:
            return self._chunk_queue.popleft()
        if self._stream_failed:
            raise StopIteration

        if not self._sent_message_start:
            self._sent_message_start = True
            return self._make_message_start()

        try:
            for event in self._sync_upstream():
                self._process_event(event)
                if self._chunk_queue:
                    return self._chunk_queue.popleft()
        except Exception as e:  # noqa: BLE001  # every upstream failure becomes a client error event
            self._fail_on_upstream_error(e)

        last_chunk: Final = self._chunk_after_upstream_ends()
        if last_chunk is None:
            raise StopIteration
        return last_chunk

    def close(self) -> None:
        self._closed = True
        if isinstance(self.responses_stream, _Closeable):
            self._close_sync_upstream(self.responses_stream)

    def _sync_upstream(self) -> Iterator[object]:
        if self._sync_responses_iterator is None:
            self._sync_responses_iterator = iter(iter_items(self.responses_stream))
        return self._sync_responses_iterator

    def _fail_on_upstream_error(self, error: Exception) -> None:
        verbose_logger.exception("AnthropicResponsesStreamWrapper: upstream Responses stream for %s failed", self.model)
        self._fail_stream(*_failure_status_and_message(error), failure=_original_failure(error))

    def _chunk_after_upstream_ends(self) -> Mapping[str, object] | None:
        if not self._chunk_queue and not self._sent_message_stop and not self._stream_failed:
            verbose_logger.error(
                "AnthropicResponsesStreamWrapper: upstream Responses stream for %s ended without a terminal event",
                self.model,
            )
            self._fail_stream(500, INCOMPLETE_STREAM_ERROR_MESSAGE)
        return self._chunk_queue.popleft() if self._chunk_queue else None

    def anthropic_sse_wrapper(self) -> "AnthropicResponsesSyncSSEByteStream":
        return AnthropicResponsesSyncSSEByteStream(self)

    def async_anthropic_sse_wrapper(self) -> "AnthropicResponsesSSEByteStream":
        """SSE-encoded bytes for each Anthropic event chunk."""
        return AnthropicResponsesSSEByteStream(self)

    async def _sse_frames(self) -> AsyncGenerator[bytes, None]:
        safeguard_results: Final = StreamedSafeguardResults(self.safeguards_evaluator)
        try:
            async for chunk in self:
                yield anthropic_sse_frame(await safeguard_results.observe(chunk))
        finally:
            from litellm.llms.anthropic.messages.native.streaming_iterator import closing_superseded_attempt

            if not closing_superseded_attempt():
                await self._report_unreported_failure()

    def partial_response_on_disconnect(self) -> "ResponseIncompleteEvent | None":
        return partial_responses_incomplete_event_on_disconnect(self.responses_stream)

    def _next_sync_event(self, sync_iterator: Iterator[object], missing: object) -> object:
        try:
            with self._sync_upstream_lock:
                return missing if self._sync_upstream_closed else next(sync_iterator, missing)
        finally:
            if (upstream := self._sync_upstream_to_close) is not None:
                self._close_sync_upstream_unless_reading(upstream)

    async def aclose_upstream(self) -> None:
        upstream: Final = self.responses_stream
        if self._sync_responses_iterator is not None and isinstance(upstream, _Closeable):
            self._close_sync_upstream(upstream)
        elif isinstance(upstream, SupportsAclose):
            await upstream.aclose()
        elif isinstance(upstream, _Closeable):
            self._close_sync_upstream(upstream)

    def _close_sync_upstream(self, upstream: _Closeable) -> None:
        self._sync_upstream_to_close = upstream
        self._close_sync_upstream_unless_reading(upstream)

    def _close_sync_upstream_unless_reading(self, upstream: _Closeable) -> None:
        if not self._sync_upstream_lock.acquire(blocking=False):
            return
        try:
            self._sync_upstream_closed = True
            upstream.close()
        finally:
            self._sync_upstream_lock.release()


class AnthropicResponsesSSEByteStream(PricedAtStreamEnd):
    """
    The byte stream the proxy relays for a default-route /v1/messages request.
    Keeps the Responses API iterator reachable so a client disconnect can bill
    the partial output the way native /v1/responses streams do.
    """

    def __init__(self, wrapper: AnthropicResponsesStreamWrapper) -> None:
        self._wrapper: Final = wrapper
        self._frames: Final = wrapper._sse_frames()  # pyright: ignore[reportPrivateUsage]  # the wrapper's own byte stream
        bridged_hidden_params: Final = fireworks_provider_headers_hidden_params(wrapper.responses_stream)
        self._hidden_params: Final[dict[str, object]] = dict(bridged_hidden_params)  # mutable-ok: the proxy tags it

    def __aiter__(self) -> "AnthropicResponsesSSEByteStream":
        return self

    async def __anext__(self) -> bytes:
        return await self._frames.__anext__()

    async def aclose(self) -> None:
        from litellm.llms.anthropic.messages.native.streaming_iterator import closing_superseded_attempt

        await self._frames.aclose()
        if closing_superseded_attempt():
            await self.settle_after_consumer_left(drain=False)
        await self._wrapper.aclose_upstream()

    def outlive_consumer_until_settled(self) -> None:
        keep_responses_stream_open_for_disconnect_drain(self._wrapper.responses_stream)

    async def settle_after_consumer_left(self, *, drain: bool, drain_timeout_seconds: float | None = None) -> bool:
        from litellm.llms.anthropic.messages.native.streaming_iterator import try_claim_detached_drain_slot

        return await settle_responses_stream_after_consumer_left(
            self._wrapper.responses_stream,
            drain=drain and try_claim_detached_drain_slot(),
            drain_timeout_seconds=(
                ANTHROPIC_MESSAGES_DETACHED_STREAM_DRAIN_TIMEOUT_SECONDS
                if drain_timeout_seconds is None
                else min(ANTHROPIC_MESSAGES_DETACHED_STREAM_DRAIN_TIMEOUT_SECONDS, drain_timeout_seconds)
            ),
        )

    @property
    def stream_failure(self) -> Exception | None:
        return self._wrapper.stream_failure

    @property
    def relayed_no_provider_output(self) -> bool:
        return self._wrapper.relayed_no_provider_output

    def partial_response_on_disconnect(self) -> "ResponseIncompleteEvent | None":
        return self._wrapper.partial_response_on_disconnect()


class AnthropicResponsesSyncSSEByteStream(AnthropicResponsesSSEByteStream):
    def __iter__(self) -> "AnthropicResponsesSyncSSEByteStream":
        return self

    def __next__(self) -> bytes:
        return anthropic_sse_frame(next(self._wrapper))

    def close(self) -> None:
        self._wrapper.close()

    async def aclose(self) -> None:
        await super().aclose()
        self.close()
