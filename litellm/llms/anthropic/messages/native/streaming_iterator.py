import asyncio
import contextlib
import json
import math
import re
from collections.abc import AsyncGenerator, AsyncIterator, Callable, Mapping, Sequence
from contextvars import ContextVar
from datetime import datetime
from typing import TYPE_CHECKING, Any, Final

import anyio
import httpx
from pydantic import TypeAdapter
from typing_extensions import TypedDict

from litellm.constants import (
    ANTHROPIC_MESSAGES_DETACHED_STREAM_DRAIN_TIMEOUT_SECONDS,
    ANTHROPIC_MESSAGES_MAX_DETACHED_STREAM_DRAINS,
    ANTHROPIC_MESSAGES_STREAM_CLIENT_STALL_TIMEOUT_SECONDS,
    ANTHROPIC_MESSAGES_STREAM_RELAY_QUEUE_MAXSIZE,
)
from litellm.litellm_core_utils.core_helpers import as_str_mapping, loads_json_object, process_response_headers
from litellm.litellm_core_utils.exception_mapping_utils import with_deployment_debug_info
from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj
from litellm.litellm_core_utils.litellm_logging import enqueue_tracked_stream_success_log
from litellm.litellm_core_utils.logging_worker import GLOBAL_LOGGING_WORKER
from litellm.llms.anthropic.common_utils import ANTHROPIC_ERROR_STATUS_CODE_MAP
from litellm.llms.anthropic.messages.native.detached_stream_reader import (
    DetachedAwareUpstreamReader,
)
from litellm.llms.anthropic.messages.native.utils import (
    INCOMPLETE_STREAM_ERROR_MESSAGE,
    MESSAGE_DELTA_OPTIONAL_KEYS,
    anthropic_message_delta,
)
from litellm.llms.anthropic.messages.safeguards import StreamedSafeguardResults
from litellm.llms.anthropic.messages.utils import anthropic_sse_frame
from litellm.llms.custom_httpx.stream_close import aclose_if_supported
from litellm.proxy.pass_through_endpoints.success_handler import (
    PassThroughEndpointLogging,
)
from litellm.responses.mcp.parked_stream_dispatch import DeferredStreamRelease
from litellm.types.llms.anthropic_messages.anthropic_response import AnthropicMessagesResponse
from litellm.types.passthrough_endpoints.pass_through_endpoints import EndpointType
from litellm.types.utils import GenericStreamingChunk, ModelResponseStream

if TYPE_CHECKING:
    from litellm.llms.anthropic.messages.safeguards import SafeguardsEvaluator

GLOBAL_PASS_THROUGH_SUCCESS_HANDLER_OBJ: Final = PassThroughEndpointLogging()

_UPSTREAM_PUMP_TASKS: Final[set[asyncio.Task[None]]] = set()  # mutable-ok: stdlib strong-ref set for pump tasks
_DETACHED_STREAM_DRAINS: Final[set[asyncio.Task[None]]] = set()  # mutable-ok: bounded strong-ref set, detached drains


class _PumpExited:
    pass


_PUMP_EXITED: Final = _PumpExited()


def _start_detached_drain_deadline(drain_deadline: anyio.CancelScope) -> None:
    if drain_deadline.deadline == math.inf:
        drain_deadline.deadline = (  # rebind-ok: anyio cancel scopes are armed by setting their deadline
            anyio.current_time() + ANTHROPIC_MESSAGES_DETACHED_STREAM_DRAIN_TIMEOUT_SECONDS
        )


async def _next_relay_item(
    queue: "asyncio.Queue[bytes | None | BaseException]", pump_task: "asyncio.Task[None]"
) -> bytes | None | BaseException | _PumpExited:
    """The next queued item, or ``_PUMP_EXITED`` once the pump is gone and will never send another."""
    with contextlib.suppress(asyncio.QueueEmpty):
        return queue.get_nowait()
    if pump_task.done():
        return _PUMP_EXITED
    getter: Final = asyncio.ensure_future(queue.get())
    try:
        await asyncio.wait(frozenset((getter, pump_task)), return_when=asyncio.FIRST_COMPLETED)
    finally:
        if not getter.done():
            getter.cancel()
    if getter.done() and not getter.cancelled():
        return getter.result()
    with contextlib.suppress(asyncio.QueueEmpty):
        return queue.get_nowait()
    return _PUMP_EXITED


def sse_event_name(line: bytes | bytearray) -> bytes | None:
    return bytes(line[len(b"event:") :].removeprefix(b" ")) if line.startswith(b"event:") else None


def is_message_stop_chunk(chunk: object) -> bool:
    if isinstance(chunk, dict):
        return chunk.get("type") == "message_stop"
    if isinstance(chunk, (bytes, bytearray)):
        return any(sse_event_name(line) == b"message_stop" for line in chunk.splitlines())
    return False


_is_message_stop_chunk = is_message_stop_chunk


def is_anthropic_ping_chunk(chunk: object) -> bool:
    """
    Whether a chunk is made only of whole ``ping`` keepalive frames. A ping
    carries no content or lifecycle, so a mid-stream fallback wrapper can
    forward it live while still deciding whether to commit to the primary
    stream, without risking two overlapping message lifecycles on the wire.

    A physical transport chunk that coalesces a ping with any other SSE
    event (``message_start``, ``content_block_delta``, ``event: error``, ...)
    is NOT a pure ping, and neither is a fragment of a ping frame split
    across two reads, or a chunk that opens with the tail of an earlier
    frame: forwarding either live would interleave it with frames still
    held back for a fallback. Only a chunk that begins with ``event: ping``,
    ends on a frame boundary, and whose every ``event:`` line is
    ``event: ping`` qualifies.
    """
    if isinstance(chunk, dict):
        return chunk.get("type") == "ping"
    if not isinstance(chunk, (bytes, bytearray)):
        return False
    lines: Final = chunk.splitlines()
    event_names: Final = tuple(name for name in map(sse_event_name, lines) if name is not None)
    return (
        bool(event_names)
        and all(name == b"ping" for name in event_names)
        and sse_event_name(lines[0]) == b"ping"
        and chunk.endswith((b"\n\n", b"\r\n\r\n"))
    )


_MAX_CARRIED_LINE_BYTES: Final = 64 * 1024
_NOT_A_LINE_START: Final = b"\xff"


def is_anthropic_content_delta_chunk(chunk: object) -> bool:
    """
    Whether a chunk carries actual assistant-generated output (a
    ``content_block_delta`` frame), as opposed to a lifecycle/bookkeeping
    frame (``message_start``, ``content_block_start``/``stop``,
    ``message_delta``, ``message_stop``, ``ping``) that carries nothing
    worth preserving before an invisible mid-stream fallback retry.
    """
    if isinstance(chunk, dict):
        return chunk.get("type") == "content_block_delta"
    if isinstance(chunk, (bytes, bytearray)):
        return any(sse_event_name(line) == b"content_block_delta" for line in chunk.splitlines())
    return False


_TOOL_CALL_BLOCK_TYPES: Final = frozenset(("tool_use", "server_tool_use"))


def _starts_tool_use_block(event: object) -> bool:
    payload: Final = as_str_mapping(event)
    if payload is None or payload.get("type") != "content_block_start":
        return False
    block: Final = as_str_mapping(payload.get("content_block"))
    return block is not None and block.get("type") in _TOOL_CALL_BLOCK_TYPES


def is_anthropic_first_output_chunk(chunk: object) -> bool:
    """Whether a chunk carries the model's first output: a ``content_block_delta``, or a
    ``content_block_start`` that already names the tool the model calls."""
    if is_anthropic_content_delta_chunk(chunk):
        return True
    if isinstance(chunk, (bytes, bytearray)):
        return any(_starts_tool_use_block(_decoded_sse_data_line(line)) for line in bytes(chunk).splitlines())
    return _starts_tool_use_block(chunk)


def anthropic_first_output_detector() -> Callable[[object], bool]:
    """Detect the first output frame across transport chunk boundaries."""
    pending = b""  # rebind-ok: the unterminated last line carried into the next chunk

    def is_first_output(chunk: object) -> bool:
        nonlocal pending
        if not isinstance(chunk, (bytes, bytearray)):
            pending = b""  # rebind-ok: a non-byte chunk ends any split line
            return is_anthropic_first_output_chunk(chunk)
        window: Final = pending + bytes(chunk)
        if is_anthropic_first_output_chunk(window):
            return True
        last_line: Final = window.rpartition(b"\n")[2]
        pending = (  # rebind-ok: carry this chunk's unterminated line
            last_line if len(last_line) <= _MAX_CARRIED_LINE_BYTES else _NOT_A_LINE_START
        )
        return False

    return is_first_output


def _decoded_sse_data_line(line: bytes) -> object | None:
    if not line.startswith(b"data:"):
        return None
    return loads_json_object(line[len(b"data:") :])


def _anthropic_event_payload(chunk: object, event_type: str) -> Mapping[str, object] | None:
    if isinstance(chunk, dict):
        return chunk if chunk.get("type") == event_type else None
    if isinstance(chunk, (bytes, bytearray)):
        if event_type.encode() not in chunk:
            return None
        decoded_lines: Final = (_decoded_sse_data_line(line) for line in chunk.splitlines())
        return next(
            (
                candidate
                for candidate in decoded_lines
                if isinstance(candidate, dict) and candidate.get("type") == event_type
            ),
            None,
        )
    return None


def _anthropic_error_event_payload(chunk: object) -> Mapping[str, object] | None:
    return _anthropic_event_payload(chunk, "error")


def parse_anthropic_refusal_stop_details(chunk: object) -> Mapping[str, object] | None:
    """
    Return the ``stop_details`` object of an Anthropic SSE ``message_delta``
    chunk whose delta carries ``stop_reason: "refusal"`` (a safeguard refusal:
    https://platform.claude.com/docs/en/build-with-claude/refusals-and-fallback),
    or None for any other chunk, a plain refusal without ``stop_details`` included.
    """
    payload: Final = _anthropic_event_payload(chunk, "message_delta")
    delta: Final = payload.get("delta") if payload is not None else None
    if not isinstance(delta, dict) or delta.get("stop_reason") != "refusal":
        return None
    stop_details: Final = delta.get("stop_details")
    return stop_details if isinstance(stop_details, dict) else None


def _anthropic_error_body(chunk: object) -> Mapping[str, object] | None:
    """Return the ``error`` object of an Anthropic SSE ``event: error`` chunk, or None."""
    payload: Final = _anthropic_error_event_payload(chunk)
    error_body: Final = payload.get("error") if payload is not None else None
    return error_body if isinstance(error_body, dict) else None


def is_provider_error_chunk(chunk: object) -> bool:
    return _anthropic_error_body(chunk) is not None


_is_provider_error_chunk = is_provider_error_chunk


def parse_anthropic_error_event(chunk: object) -> tuple[str, str, int] | None:
    """
    Extract ``(error_type, message, http_status_code)`` from an Anthropic SSE
    ``event: error`` chunk (raw bytes or an already-decoded dict), or None if
    ``chunk`` is not an error event.

    The status code is looked up via ANTHROPIC_ERROR_STATUS_CODE_MAP,
    defaulting to 500 for an error ``type`` Anthropic hasn't documented yet.
    """
    error_body: Final = _anthropic_error_body(chunk)
    if error_body is None:
        return None
    error_type: Final = error_body.get("type")
    if not isinstance(error_type, str):
        return None
    message: Final = error_body.get("message")
    return (
        error_type,
        message if isinstance(message, str) else error_type,
        ANTHROPIC_ERROR_STATUS_CODE_MAP.get(error_type, 500),
    )


def _is_terminal_stream_chunk(chunk: object) -> bool:
    return is_message_stop_chunk(chunk) or is_provider_error_chunk(chunk)


def _try_claim_detached_drain_slot() -> bool:
    """Claim a detached-drain slot for the current task, bounding concurrency.

    Returns True if a slot was claimed (the caller may keep draining upstream
    for billing) or False if the cap is already reached (the caller should stop
    and bill what it has). Only touched from the event loop, so the check +
    insert need no lock.
    """
    if len(_DETACHED_STREAM_DRAINS) >= ANTHROPIC_MESSAGES_MAX_DETACHED_STREAM_DRAINS:
        return False
    current_task: Final = asyncio.current_task()
    if current_task is not None:
        _DETACHED_STREAM_DRAINS.add(current_task)
        current_task.add_done_callback(_DETACHED_STREAM_DRAINS.discard)
    return True


def _exception_left_unconsumed(queue: "asyncio.Queue[bytes | None | BaseException]", exc: BaseException) -> bool:
    """Drop ``exc`` from ``queue`` if the client never consumed it, keeping the chunks queued ahead of it."""
    remaining: Final = tuple(queue.get_nowait() for _ in range(queue.qsize()))
    for item in remaining:
        if item is not exc:
            queue.put_nowait(item)
    return any(item is exc for item in remaining)


def _sse_event(event_type: str, payload: Mapping[str, object]) -> bytes:
    return f"event: {event_type}\ndata: {json.dumps(payload)}\n\n".encode()


def _incomplete_stream_error_sse_event() -> bytes:
    return _sse_event(
        "error",
        {"type": "error", "error": {"type": "api_error", "message": INCOMPLETE_STREAM_ERROR_MESSAGE}},
    )


def _anthropic_content_block_start_and_deltas(
    block: Mapping[str, object],
) -> tuple[Mapping[str, object], tuple[Mapping[str, object], ...]]:
    """
    ``(content_block_start.content_block, content_block_delta.delta events)``
    for one Anthropic response content block. A thinking block emits both a
    thinking_delta and a trailing signature_delta - a real Anthropic stream
    does the same, and dropping the signature makes any replay of that
    assistant message (a follow-up turn, a tool-use continuation) fail
    Anthropic's thinking-signature verification. redacted_thinking has no
    delta at all - it is sent complete in content_block_start.
    """
    match block.get("type"):
        case "tool_use":
            return (
                {
                    "id": block.get("id"),
                    "name": block.get("name"),
                    "input": {},
                    "type": "tool_use",
                },
                (
                    {
                        "partial_json": json.dumps(block.get("input") or {}),
                        "type": "input_json_delta",
                    },
                ),
            )
        case "thinking":
            signature: Final = block.get("signature")
            return (
                {"thinking": "", "signature": "", "type": "thinking"},
                (
                    {"thinking": block.get("thinking") or "", "type": "thinking_delta"},
                    {"signature": signature if isinstance(signature, str) else "", "type": "signature_delta"},
                ),
            )
        case "redacted_thinking":
            return ({"type": "redacted_thinking", "data": block.get("data")}, ())
        case _:
            return (
                {"type": "text", "text": ""},
                ({"type": "text_delta", "text": block.get("text") or ""},),
            )


def anthropic_messages_response_as_sse_events(response: AnthropicMessagesResponse) -> tuple[bytes, ...]:
    """
    Render a complete (non-streaming) AnthropicMessagesResponse as the SSE
    event sequence a real streaming request would have produced.

    A mid-stream fallback can resolve to a non-streaming response even
    though the client asked to stream (e.g. an agentic tool-use loop that
    intercepts and returns a complete message) - yielding that dict directly
    into a `/v1/messages` SSE byte stream would produce a malformed
    response, so it's synthesized into the message_start/content_block_*/
    message_delta/message_stop lifecycle a real stream would have sent.
    """
    content_blocks: Final = response.get("content") or ()
    content_events: Final = (
        event for index, block in enumerate(content_blocks) for event in _anthropic_content_block_events(index, block)
    )
    # A real message_start always carries a null stop_reason/stop_sequence/stop_details,
    # a zero output_tokens and no safeguard_results - those are only known once
    # generation finishes, so copying the completed response's final values here
    # would let a client treat the message as already finished, or double-count
    # output tokens.
    message_start_usage: Final = {
        **(response.get("usage") or {}),
        "output_tokens": 0,
    }
    message_start_fields: Final = {
        key: value for key, value in response.items() if key not in MESSAGE_DELTA_OPTIONAL_KEYS
    }
    message_start_payload: Final = {
        "type": "message_start",
        "message": {
            **message_start_fields,
            "content": [],
            "stop_reason": None,
            "stop_sequence": None,
            "stop_details": None,
            "usage": message_start_usage,
        },
    }
    message_delta_payload: Final = {
        "type": "message_delta",
        "delta": anthropic_message_delta(response),
        "usage": response.get("usage") or {},
    }
    return (
        _sse_event("message_start", message_start_payload),
        *content_events,
        _sse_event("message_delta", message_delta_payload),
        _sse_event("message_stop", {"type": "message_stop"}),
    )


def _anthropic_content_block_events(index: int, block: Mapping[str, object]) -> tuple[bytes, ...]:
    start_block, deltas = _anthropic_content_block_start_and_deltas(block)
    start_payload: Final = {
        "type": "content_block_start",
        "index": index,
        "content_block": start_block,
    }
    stop_payload: Final = {
        "type": "content_block_stop",
        "index": index,
    }
    delta_events: Final = tuple(
        _sse_event(
            "content_block_delta",
            {"type": "content_block_delta", "index": index, "delta": delta},
        )
        for delta in deltas
    )
    return (
        _sse_event("content_block_start", start_payload),
        *delta_events,
        _sse_event("content_block_stop", stop_payload),
    )


class AnthropicMessagesStreamHiddenParams(TypedDict):
    additional_headers: dict[str, str]


_CLOSING_SUPERSEDED_ATTEMPT: Final[ContextVar[bool]] = ContextVar("closing_superseded_attempt", default=False)


async def aclose_superseded_attempt(stream: object) -> None:
    """Close an attempt a retry or fallback is taking over, so its end-of-stream logging records a failure."""
    token: Final = _CLOSING_SUPERSEDED_ATTEMPT.set(True)
    try:
        await aclose_if_supported(stream)
    finally:
        _CLOSING_SUPERSEDED_ATTEMPT.reset(token)


def closing_superseded_attempt() -> bool:
    return _CLOSING_SUPERSEDED_ATTEMPT.get()


_RESPONSE_HEADERS_ADAPTER: Final[TypeAdapter[dict[str, str]]] = TypeAdapter(dict[str, str])


def anthropic_messages_stream_hidden_params(
    response_headers: httpx.Headers,
) -> AnthropicMessagesStreamHiddenParams:
    return AnthropicMessagesStreamHiddenParams(
        additional_headers=_RESPONSE_HEADERS_ADAPTER.validate_python(process_response_headers(response_headers))
    )


class AnthropicMessagesStreamingResponse:
    """
    Wraps the /v1/messages SSE byte stream so upstream provider response
    headers (e.g. Bedrock's x-amzn-requestid / x-amzn-trace-id) survive as
    ``_hidden_params["additional_headers"]``, which the proxy forwards to
    clients as ``llm_provider-*`` response headers. Bare async generators
    cannot carry attributes, so header context was previously dropped.
    """

    def __init__(
        self,
        completion_stream: AsyncIterator[bytes],
        hidden_params: AnthropicMessagesStreamHiddenParams,
        litellm_logging_obj: LiteLLMLoggingObj | None = None,
    ) -> None:
        self.completion_stream = completion_stream
        self._hidden_params = hidden_params
        self.litellm_logging_obj: Final = litellm_logging_obj

    @property
    def hidden_params(self) -> AnthropicMessagesStreamHiddenParams:
        return self._hidden_params

    @hidden_params.setter
    def hidden_params(self, hidden_params: AnthropicMessagesStreamHiddenParams) -> None:
        self._hidden_params = hidden_params

    @property
    def has_buffered_provider_output(self) -> bool:
        return getattr(self.completion_stream, "has_buffered_provider_output", False) is True

    @property
    def holds_back_server_fulfilled_tools(self) -> bool:
        return getattr(self.completion_stream, "holds_back_server_fulfilled_tools", False) is True

    def __aiter__(self) -> "AnthropicMessagesStreamingResponse":
        return self

    async def __anext__(self) -> bytes:
        return await self.completion_stream.__anext__()

    async def aclose(self) -> None:
        await aclose_if_supported(self.completion_stream)


_SSE_FRAME_END: Final = re.compile(rb"(?<=\n\n)|(?<=\r\n\r\n)")
SSE_FRAME_TERMINATORS: Final = (b"\n\n", b"\r\n\r\n")
_SSE_TERMINATOR_OVERLAP: Final = max(len(terminator) for terminator in SSE_FRAME_TERMINATORS) - 1


def _sse_data_payload(line: bytes) -> bytes | None:
    return line[len(b"data:") :].removeprefix(b" ") if line.startswith(b"data:") else None


def sse_frame_event(frame: bytes) -> Mapping[str, object] | None:
    payloads: Final = (_sse_data_payload(line) for line in frame.splitlines())
    return loads_json_object(b"\n".join(payload for payload in payloads if payload is not None))


async def _stamped_sse_frame(frame: bytes, safeguard_results: StreamedSafeguardResults) -> bytes:
    event: Final = sse_frame_event(frame)
    if event is None:
        return frame
    stamped: Final = await safeguard_results.observe(event)
    return frame if stamped is event else anthropic_sse_frame(stamped)


def _ends_a_frame(open_frame: bytearray, scan_from: int) -> bool:
    return any(open_frame.find(terminator, scan_from) != -1 for terminator in SSE_FRAME_TERMINATORS)


async def _stamped_sse_frames(
    stream: AsyncIterator[bytes], safeguard_results: StreamedSafeguardResults
) -> AsyncGenerator[bytes, None]:
    open_frame: Final = bytearray()
    async for chunk in stream:
        scan_from = max(len(open_frame) - _SSE_TERMINATOR_OVERLAP, 0)
        open_frame.extend(chunk)
        if not _ends_a_frame(open_frame, scan_from):
            continue
        *frames, unterminated = _SSE_FRAME_END.split(open_frame)
        open_frame[:] = unterminated
        for frame in frames:
            yield await _stamped_sse_frame(frame, safeguard_results)
    if open_frame:
        yield await _stamped_sse_frame(bytes(open_frame), safeguard_results)


async def sse_frames_by_read(stream: AsyncIterator[bytes]) -> AsyncGenerator[tuple[bytes, ...], None]:
    open_frame: Final = bytearray()
    try:
        async for chunk in stream:
            if not isinstance(chunk, (bytes, bytearray)):  # pyright: ignore[reportUnnecessaryIsInstance]  # bridge-path chunks are not always bytes
                if open_frame:
                    yield (bytes(open_frame),)
                    open_frame.clear()
                yield (chunk,)
                continue
            scan_from = max(len(open_frame) - _SSE_TERMINATOR_OVERLAP, 0)
            open_frame.extend(chunk)
            if not _ends_a_frame(open_frame, scan_from):
                continue
            *frames, unterminated = _SSE_FRAME_END.split(open_frame)
            open_frame[:] = unterminated
            yield tuple(bytes(frame) for frame in frames)
    except Exception:
        if open_frame:
            yield (bytes(open_frame),)
        raise
    if open_frame:
        yield (bytes(open_frame),)


async def sse_frames(stream: AsyncIterator[bytes]) -> AsyncGenerator[bytes, None]:
    reads: Final = sse_frames_by_read(stream)
    try:
        async for frames in reads:
            for frame in frames:
                yield frame
    finally:
        await reads.aclose()


class SafeguardedAnthropicSSEStream:
    def __init__(self, stream: AsyncIterator[bytes], evaluator: "SafeguardsEvaluator") -> None:
        self._stream: Final = stream
        self._frames: Final = _stamped_sse_frames(stream, StreamedSafeguardResults(evaluator))

    @property
    def has_buffered_provider_output(self) -> bool:
        return getattr(self._stream, "has_buffered_provider_output", False) is True

    @property
    def holds_back_server_fulfilled_tools(self) -> bool:
        return getattr(self._stream, "holds_back_server_fulfilled_tools", False) is True

    def __aiter__(self) -> "SafeguardedAnthropicSSEStream":
        return self

    async def __anext__(self) -> bytes:
        return await self._frames.__anext__()

    async def aclose(self) -> None:
        await self._frames.aclose()
        await aclose_if_supported(self._stream)


class BaseAnthropicMessagesStreamingIterator:
    """
    Base class for Anthropic Messages streaming iterators that provides common logic
    for streaming response handling and logging.
    """

    def __init__(
        self,
        litellm_logging_obj: LiteLLMLoggingObj,
        request_body: dict[str, object],
    ):
        self.litellm_logging_obj = litellm_logging_obj
        self.request_body = request_body
        self.start_time = litellm_logging_obj.start_time
        self.completion_start_time: datetime | None = None

    async def _handle_streaming_logging(self, collected_chunks: list[bytes], *, stream_teardown: bool = False):
        """Handle the logging after all chunks have been collected."""
        from litellm.proxy.pass_through_endpoints.streaming_handler import (
            PassThroughStreamingHandler,
        )

        end_time: Final = datetime.now()
        # Set completion_start_time so TTFT is calculated from the first
        # chunk rather than falling back to end_time in async_success_handler.
        if self.completion_start_time is not None:
            self.litellm_logging_obj.completion_start_time = self.completion_start_time
            self.litellm_logging_obj.model_call_details["completion_start_time"] = self.completion_start_time
        logging_coroutine: Final = PassThroughStreamingHandler.route_streaming_logging_to_handler(
            litellm_logging_obj=self.litellm_logging_obj,
            passthrough_success_handler_obj=GLOBAL_PASS_THROUGH_SUCCESS_HANDLER_OBJ,
            url_route="/v1/messages",
            request_body=self.request_body or {},
            endpoint_type=EndpointType.ANTHROPIC,
            start_time=self.start_time,
            raw_bytes=collected_chunks,
            end_time=end_time,
        )
        deferred_dispatch_armed: Final = (
            getattr(self.litellm_logging_obj, "_on_deferred_stream_complete", None) is not None
        )
        if deferred_dispatch_armed and not stream_teardown:
            self.litellm_logging_obj._deferred_stream_complete_args = (logging_coroutine,)
            return
        # Enqueue on the rooted logging worker rather than asyncio.create_task:
        # this also runs during generator teardown after a client disconnect,
        # where an unrooted task could be garbage-collected before it bills.
        enqueue_tracked_stream_success_log(GLOBAL_LOGGING_WORKER, self.litellm_logging_obj, logging_coroutine)

    def get_async_streaming_response_iterator(
        self,
        httpx_response: httpx.Response,
        request_body: dict[str, object],
        litellm_logging_obj: LiteLLMLoggingObj,
    ) -> AsyncIterator[bytes]:
        """Helper function to handle Anthropic streaming responses using the existing logging handlers"""
        from litellm.proxy.pass_through_endpoints.streaming_handler import (
            PassThroughStreamingHandler,
        )

        # Use the existing streaming handler for Anthropic
        return PassThroughStreamingHandler.chunk_processor(
            response=httpx_response,
            request_body=request_body,
            litellm_logging_obj=litellm_logging_obj,
            endpoint_type=EndpointType.ANTHROPIC,
            start_time=self.start_time,
            passthrough_success_handler_obj=GLOBAL_PASS_THROUGH_SUCCESS_HANDLER_OBJ,
            url_route="/v1/messages",
            on_upstream_error=self._with_deployment_debug_info,
        )

    def _convert_chunk_to_sse_format(self, chunk: dict | Any) -> bytes:
        """
        Convert a chunk to Server-Sent Events format.

        This method should be overridden by subclasses if they need custom
        chunk formatting logic.
        """
        if isinstance(chunk, dict):
            event_type: Final[str] = str(chunk.get("type", "message"))
            payload: Final = f"event: {event_type}\ndata: {json.dumps(chunk)}\n\n"
            return payload.encode()
        else:
            # For non-dict chunks, return as is
            return chunk

    async def async_sse_wrapper(
        self,
        completion_stream: AsyncIterator[bytes | GenericStreamingChunk | ModelResponseStream | Mapping[str, object]],
    ) -> AsyncIterator[bytes]:
        """
        Generic async SSE wrapper that converts streaming chunks to SSE format
        and handles logging.

        The upstream read runs in a detached background task
        (``_pump_upstream_to_queue``) so that a client disconnect tears down only
        this client-facing generator while the proxy can optionally finish
        draining the upstream stream to capture the terminal ``message_delta`` /
        ``message_stop`` usage for spend tracking. Providers such as Bedrock stop
        generating and billing when the caller closes the stream, so draining
        after disconnect trades continued upstream generation for terminal usage
        accounting. Setting ``ANTHROPIC_MESSAGES_MAX_DETACHED_STREAM_DRAINS=0``
        disables detached draining and aborts the upstream stream immediately on
        disconnect without waiting for the next chunk.

        Chunks reach the client through a bounded queue. While the client is
        connected the pump blocks on a full queue (racing the disconnect
        signal), so a slow reader throttles the upstream read exactly as the old
        direct ``yield`` did instead of letting the whole response buffer in
        memory. Once the client goes away the pump stops enqueueing and only
        keeps a single ``collected_chunks`` copy for billing, and the number of
        such post-disconnect drains running at once is capped so client behavior
        can't create unbounded worker state; over the cap the pump bills what it
        has rather than draining further. A drain still reading
        ``ANTHROPIC_MESSAGES_DETACHED_STREAM_DRAIN_TIMEOUT_SECONDS`` after the
        client left, a stalled provider for one, bills what it has and closes the
        provider stream too, so it cannot hold its buffered response forever. A
        relay whose pump exited without an end-of-stream sentinel ends the stream
        with an incomplete-stream error instead of waiting on an empty queue.

        An upstream failure (Bedrock read / decode / chunk-conversion error)
        that happens while the client is still connected is forwarded through
        the queue and re-raised here, so the original provider exception (and
        its status) reaches the proxy's failure handling with the deployment's
        debug info attached, rather than being masked by a generic
        incomplete-stream event.

        This method provides the common logic for both Anthropic and Bedrock implementations.
        """
        queue: Final[asyncio.Queue[bytes | None | BaseException]] = asyncio.Queue(
            maxsize=ANTHROPIC_MESSAGES_STREAM_RELAY_QUEUE_MAXSIZE
        )
        client_detached: Final = asyncio.Event()
        drain_deadline: Final = anyio.CancelScope()

        pump_task: Final = asyncio.create_task(
            self._pump_upstream_to_queue(completion_stream, queue, client_detached, drain_deadline)
        )
        _UPSTREAM_PUMP_TASKS.add(pump_task)
        pump_task.add_done_callback(_UPSTREAM_PUMP_TASKS.discard)

        reached_end = False  # rebind-ok: flipped once the relay consumes the end-of-stream sentinel
        relayed_terminal_event = False  # rebind-ok: flipped once a message_stop or error event reaches the client
        try:
            while True:
                item = await _next_relay_item(queue, pump_task)
                if isinstance(item, _PumpExited):
                    if not relayed_terminal_event:
                        yield _incomplete_stream_error_sse_event()
                    break
                if item is None:
                    reached_end = True
                    break
                if isinstance(item, BaseException):
                    raise item
                relayed_terminal_event = relayed_terminal_event or _is_terminal_stream_chunk(item)
                yield item
        finally:
            client_detached.set()
            _start_detached_drain_deadline(drain_deadline)
            if not reached_end:
                self._dispatch_pending_deferred_logging()

    def _dispatch_pending_deferred_logging(self) -> None:
        """Fire deferred billing that a torn-down response would otherwise drop.

        When the pump finishes draining while the client is still connected it
        stores the logging coroutine for ProxyLogging._fire_deferred_stream_logging,
        which the proxy only fires on a normally completed response: a client
        disconnect (GeneratorExit / CancelledError) re-raises past it. Without
        this dispatch that window loses the spend row entirely.
        """
        deferred_cb: Final[DeferredStreamRelease | None] = getattr(
            self.litellm_logging_obj, "_on_deferred_stream_complete", None
        )
        deferred_args: Final[tuple[object, ...] | None] = getattr(
            self.litellm_logging_obj, "_deferred_stream_complete_args", None
        )
        if deferred_cb is None or deferred_args is None:
            return
        self.litellm_logging_obj._on_deferred_stream_complete = None
        self.litellm_logging_obj._deferred_stream_complete_args = None
        enqueue_tracked_stream_success_log(GLOBAL_LOGGING_WORKER, self.litellm_logging_obj, deferred_cb(*deferred_args))

    async def _bill_collected_chunks(
        self,
        collected_chunks: list[bytes],  # mutable-ok: SSE buffer forwarded to list-typed _handle_streaming_logging
        *,
        stream_teardown: bool,
    ) -> None:
        from litellm._logging import verbose_proxy_logger

        try:
            await self._handle_streaming_logging(collected_chunks, stream_teardown=stream_teardown)
        except Exception as exc:  # noqa: BLE001  # billing is best-effort; never crash the pump
            verbose_proxy_logger.warning(
                "async_sse_wrapper billing failed after %d chunks: %s(%s)",
                len(collected_chunks),
                type(exc).__name__,
                exc,
            )

    @staticmethod
    async def _abort_upstream(
        completion_stream: AsyncIterator[bytes | GenericStreamingChunk | ModelResponseStream | Mapping[str, object]],
    ) -> None:
        """Close the upstream provider stream so it stops generating and billing."""
        from litellm._logging import verbose_proxy_logger

        try:
            await aclose_if_supported(completion_stream)
        except Exception as exc:  # noqa: BLE001  # abort is best-effort; log and continue
            verbose_proxy_logger.warning(
                "async_sse_wrapper failed to abort upstream stream: %s(%s)",
                type(exc).__name__,
                exc,
            )

    @staticmethod
    async def _enqueue_for_client(
        queue: "asyncio.Queue[bytes | None | BaseException]",
        client_detached: "asyncio.Event",
        item: bytes | None | BaseException,
    ) -> bool:
        """Deliver one item to the client, applying backpressure.

        Returns True if the item was queued, False if the client disconnected
        before there was room (the item is then dropped, since a gone client
        can't receive it). Never blocks once the client has detached.
        """
        if client_detached.is_set():
            return False
        try:
            queue.put_nowait(item)
        except asyncio.QueueFull:
            pass
        else:
            return True
        put_task: Final = asyncio.ensure_future(queue.put(item))
        detached_task: Final = asyncio.ensure_future(client_detached.wait())
        try:
            await asyncio.wait(
                frozenset((put_task, detached_task)),
                timeout=ANTHROPIC_MESSAGES_STREAM_CLIENT_STALL_TIMEOUT_SECONDS,
                return_when=asyncio.FIRST_COMPLETED,
            )
        finally:
            if not detached_task.done():
                detached_task.cancel()
        if put_task.done() and not put_task.cancelled():
            return True
        put_task.cancel()
        client_detached.set()
        return False

    async def _pump_upstream_to_queue(
        self,
        completion_stream: AsyncIterator[bytes | GenericStreamingChunk | ModelResponseStream | Mapping[str, object]],
        queue: "asyncio.Queue[bytes | None | BaseException]",
        client_detached: "asyncio.Event",
        drain_deadline: anyio.CancelScope,
    ) -> None:
        """Drain the whole upstream into ``queue`` (backpressured) and bill once.

        Runs detached so a client disconnect can't interrupt the upstream read;
        see ``async_sse_wrapper`` for the full rationale. On a completed drain
        the success billing (or deferred park) happens before the end-of-stream
        sentinel is enqueued: the relay can only tear down after consuming the
        sentinel, so its teardown can never outrun the park and get mistaken
        for a client disconnect, and a sentinel the client never consumes falls
        back to dispatching the parked billing here.
        """
        from litellm._logging import verbose_proxy_logger

        collected_chunks: Final[list[bytes]] = []  # mutable-ok: SSE billing buffer appended to across the drain
        saw_terminal_event = False  # rebind-ok: accumulates across the upstream loop
        over_drain_cap = False  # rebind-ok: set when no detached-drain slot is free
        upstream_reads: Final = DetachedAwareUpstreamReader(
            completion_stream, client_detached, _try_claim_detached_drain_slot
        )
        try:
            with drain_deadline:
                while True:
                    chunk = await upstream_reads.next_chunk()
                    if chunk is None:
                        over_drain_cap = upstream_reads.drain_cap_hit
                        break
                    if self.completion_start_time is None:
                        self.completion_start_time = datetime.now()
                    saw_terminal_event = saw_terminal_event or _is_terminal_stream_chunk(chunk)
                    encoded_chunk = self._convert_chunk_to_sse_format(chunk)
                    collected_chunks.append(encoded_chunk)
                    if not client_detached.is_set() and not await self._enqueue_for_client(
                        queue, client_detached, encoded_chunk
                    ):
                        _start_detached_drain_deadline(drain_deadline)
        except Exception as exc:  # noqa: BLE001  # upstream errors are handled/forwarded by _handle_pump_upstream_error
            await self._handle_pump_upstream_error(queue, client_detached, collected_chunks, exc)
            return
        finally:
            await upstream_reads.aclose()

        if over_drain_cap or drain_deadline.cancelled_caught:
            verbose_proxy_logger.warning(
                "async_sse_wrapper: %s; billing %d partial chunks and aborting the upstream stream to stop "
                "provider billing",
                f"detached-drain cap ({ANTHROPIC_MESSAGES_MAX_DETACHED_STREAM_DRAINS}) reached"
                if over_drain_cap
                else f"detached drain still running {ANTHROPIC_MESSAGES_DETACHED_STREAM_DRAIN_TIMEOUT_SECONDS}s "
                "after the client left",
                len(collected_chunks),
            )
            await self._bill_collected_chunks(collected_chunks, stream_teardown=True)
            await self._abort_upstream(completion_stream)
            return
        if client_detached.is_set():
            await self._bill_collected_chunks(collected_chunks, stream_teardown=True)
            return
        if not saw_terminal_event and not await self._enqueue_for_client(
            queue, client_detached, _incomplete_stream_error_sse_event()
        ):
            await self._bill_collected_chunks(collected_chunks, stream_teardown=True)
            return
        await self._bill_collected_chunks(collected_chunks, stream_teardown=False)
        if not await self._enqueue_for_client(queue, client_detached, None):
            self._dispatch_pending_deferred_logging()

    async def _handle_pump_upstream_error(
        self,
        queue: "asyncio.Queue[bytes | None | BaseException]",
        client_detached: "asyncio.Event",
        collected_chunks: Sequence[bytes],
        exc: Exception,
    ) -> None:
        """Log the request as failed with its partial usage, then make sure the proxy's failure hook runs once.

        A still-connected client gets the original exception through the queue,
        the relay re-raises it, and the proxy's own failure handling records the
        failed spend. When the client already left, or leaves before consuming
        the queued exception, that handling never runs, so the detached-failure
        hook the proxy armed on the logging object fires here instead.
        """
        from litellm.proxy.pass_through_endpoints.streaming_handler import PassThroughStreamingHandler

        described: Final = self._with_deployment_debug_info(exc)
        await PassThroughStreamingHandler.schedule_stream_failure_logging(
            litellm_logging_obj=self.litellm_logging_obj,
            endpoint_type=EndpointType.ANTHROPIC,
            request_body=self.request_body,
            raw_bytes=collected_chunks,
            exception=described,
        )
        if not client_detached.is_set() and await self._enqueue_for_client(queue, client_detached, described):
            with contextlib.suppress(asyncio.TimeoutError):
                await asyncio.wait_for(
                    client_detached.wait(), timeout=ANTHROPIC_MESSAGES_STREAM_CLIENT_STALL_TIMEOUT_SECONDS
                )
            if not _exception_left_unconsumed(queue, described):
                return
        await self._fire_detached_failure_hook(described)

    def _with_deployment_debug_info(self, exc: Exception) -> Exception:
        details: Final = self.litellm_logging_obj.model_call_details
        provider: Final = details.get("custom_llm_provider")
        return with_deployment_debug_info(
            exc,
            self.litellm_logging_obj.model,
            provider if isinstance(provider, str) and provider else "anthropic",
            details.get("litellm_params"),
        )

    async def _fire_detached_failure_hook(self, exc: Exception) -> None:
        from litellm._logging import verbose_proxy_logger

        try:
            await self.litellm_logging_obj.report_detached_stream_failure(exc)
        except Exception as hook_failure:  # noqa: BLE001  # a failing proxy hook must not crash the detached pump
            verbose_proxy_logger.warning(
                "async_sse_wrapper detached failure hook raised: %s(%s)", type(hook_failure).__name__, hook_failure
            )
