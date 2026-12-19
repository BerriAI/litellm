from collections.abc import AsyncGenerator, AsyncIterator, Awaitable, Callable, Mapping, Sequence
from typing import Final, TypeAlias

from litellm.litellm_core_utils.core_helpers import as_str_mapping
from litellm.llms.anthropic.messages.context_management import PolyfillResult
from litellm.llms.anthropic.messages.utils import anthropic_sse_frame
from litellm.llms.custom_httpx.stream_close import aclose_if_supported
from litellm.types.llms.anthropic import ContextManagementResponse, UsageIteration
from litellm.types.llms.anthropic_messages.anthropic_response import AnthropicMessagesResponse, AnthropicUsage

from .streaming_iterator import AnthropicMessagesStreamingResponse, sse_frame_event, sse_frames

NativeMessagesResult: TypeAlias = AnthropicMessagesResponse | AsyncIterator[bytes]
SendNativeRequest: TypeAlias = Callable[
    [Sequence[object], Mapping[str, object]], AnthropicMessagesResponse | Awaitable[NativeMessagesResult]
]
_CONTENT_BLOCK_EVENTS: Final = frozenset({"content_block_start", "content_block_delta", "content_block_stop"})
_REPLACED_REQUEST_PARAMS: Final = frozenset({"context_management", "system"})


def _token_count(usage: Mapping[str, object], name: str) -> int:
    count: Final = usage.get(name)
    return count if isinstance(count, int) else 0


def _iterations(
    usage: Mapping[str, object], polyfill_iterations: Sequence[UsageIteration]
) -> tuple[UsageIteration, ...]:
    input_tokens: Final = _token_count(usage, "input_tokens")
    output_tokens: Final = _token_count(usage, "output_tokens")
    if input_tokens == 0 and output_tokens == 0:
        return tuple(polyfill_iterations)
    return (
        *polyfill_iterations,
        UsageIteration(type="message", input_tokens=input_tokens, output_tokens=output_tokens),
    )


def _message_usage(usage: AnthropicUsage | None, polyfill: PolyfillResult) -> AnthropicUsage | None:
    polyfill_iterations: Final = polyfill.iterations_usage
    if usage is None or polyfill_iterations is None or "iterations" in usage:
        return None
    iterated: Final[AnthropicUsage] = {**usage, "iterations": _iterations(usage, polyfill_iterations)}
    return iterated


def _context_managed_message(
    response: AnthropicMessagesResponse, polyfill: PolyfillResult
) -> AnthropicMessagesResponse:
    applied_edits: Final = polyfill.applied_edits_for_response()
    usage: Final = _message_usage(response.get("usage"), polyfill)
    compaction_block: Final = polyfill.compaction_block
    compacted: Final[AnthropicMessagesResponse] = (
        response
        if compaction_block is None
        else {**response, "content": [compaction_block, *(response.get("content") or [])]}
    )
    edited: Final[AnthropicMessagesResponse] = (
        compacted
        if applied_edits is None
        else {**compacted, "context_management": ContextManagementResponse(applied_edits=applied_edits)}
    )
    iterated: Final[AnthropicMessagesResponse] = edited if usage is None else {**edited, "usage": usage}
    return iterated


def _compaction_frames(polyfill: PolyfillResult) -> tuple[bytes, ...]:
    if polyfill.compaction_block is None:
        return ()
    summary: Final = polyfill.compaction_block.get("content") or ""
    return (
        anthropic_sse_frame(
            {"type": "content_block_start", "index": 0, "content_block": {"type": "compaction", "content": ""}}
        ),
        anthropic_sse_frame(
            {"type": "content_block_delta", "index": 0, "delta": {"type": "compaction_delta", "content": summary}}
        ),
        anthropic_sse_frame({"type": "content_block_stop", "index": 0}),
    )


def _context_managed_message_delta(event: Mapping[str, object], polyfill: PolyfillResult) -> Mapping[str, object]:
    applied_edits: Final = polyfill.applied_edits_for_response()
    usage: Final = as_str_mapping(event.get("usage"))
    polyfill_iterations: Final = polyfill.iterations_usage
    edited: Final[Mapping[str, object]] = (
        event
        if applied_edits is None or "context_management" in event
        else {**event, "context_management": ContextManagementResponse(applied_edits=applied_edits)}
    )
    if usage is None or polyfill_iterations is None or "iterations" in usage:
        return edited
    return {**edited, "usage": {**usage, "iterations": _iterations(usage, polyfill_iterations)}}


def _context_managed_frames_of(frame: bytes, polyfill: PolyfillResult) -> tuple[bytes, ...]:
    event: Final = sse_frame_event(frame)
    if event is None:
        return (frame,)
    event_type: Final = event.get("type")
    index: Final = event.get("index")
    if event_type == "message_start":
        return (frame, *_compaction_frames(polyfill))
    if event_type in _CONTENT_BLOCK_EVENTS and isinstance(index, int) and polyfill.compaction_block is not None:
        return (anthropic_sse_frame({**event, "index": index + 1}),)
    if event_type == "message_delta":
        return (anthropic_sse_frame(_context_managed_message_delta(event, polyfill)),)
    return (frame,)


async def _context_managed_frames(
    stream: AsyncIterator[bytes], polyfill: PolyfillResult
) -> AsyncGenerator[bytes, None]:
    frames: Final = sse_frames(stream)
    try:
        async for frame in frames:
            for edited in _context_managed_frames_of(frame, polyfill):
                yield edited
    finally:
        await frames.aclose()


class ContextManagedAnthropicSSEStream:
    def __init__(self, stream: AsyncIterator[bytes], polyfill: PolyfillResult) -> None:
        self._stream: Final = stream
        self._frames: Final = _context_managed_frames(stream, polyfill)

    @property
    def has_buffered_provider_output(self) -> bool:
        return getattr(self._stream, "has_buffered_provider_output", False) is True

    def __aiter__(self) -> "ContextManagedAnthropicSSEStream":
        return self

    async def __anext__(self) -> bytes:
        return await self._frames.__anext__()

    async def aclose(self) -> None:
        await self._frames.aclose()
        await aclose_if_supported(self._stream)


def _reports_nothing(polyfill: PolyfillResult) -> bool:
    return (
        polyfill.compaction_block is None
        and polyfill.iterations_usage is None
        and polyfill.applied_edits_for_response() is None
    )


def _context_managed_response(response: NativeMessagesResult, polyfill: PolyfillResult) -> NativeMessagesResult:
    if _reports_nothing(polyfill):
        return response
    if isinstance(response, AnthropicMessagesStreamingResponse):
        return AnthropicMessagesStreamingResponse(
            completion_stream=ContextManagedAnthropicSSEStream(response, polyfill),
            hidden_params=response.hidden_params,
            litellm_logging_obj=response.litellm_logging_obj,
        )
    if isinstance(response, dict):
        return _context_managed_message(response, polyfill)
    return ContextManagedAnthropicSSEStream(response, polyfill)


def _request_without_context_management(
    request_params: Mapping[str, object], polyfill: PolyfillResult | None
) -> Mapping[str, object]:
    kept: Final = {key: value for key, value in request_params.items() if key not in _REPLACED_REQUEST_PARAMS}
    system: Final = request_params.get("system") if polyfill is None else polyfill.system
    return kept if system is None else {**kept, "system": system}


async def with_gateway_context_management(
    polyfilled: Awaitable[PolyfillResult | None],
    messages: Sequence[object],
    request_params: Mapping[str, object],
    send: SendNativeRequest,
) -> NativeMessagesResult:
    polyfill: Final = await polyfilled
    sent: Final = send(
        messages if polyfill is None else polyfill.messages,
        _request_without_context_management(request_params, polyfill),
    )
    response: Final = await sent if isinstance(sent, Awaitable) else sent
    return response if polyfill is None else _context_managed_response(response, polyfill)
