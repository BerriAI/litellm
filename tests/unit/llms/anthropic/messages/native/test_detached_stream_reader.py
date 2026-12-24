import asyncio
from collections.abc import AsyncIterator
from datetime import datetime
from typing import Final

import pytest

from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj
from litellm.llms.anthropic.messages.native import streaming_iterator as streaming_iterator_module
from litellm.llms.anthropic.messages.native.detached_stream_reader import DetachedAwareUpstreamReader
from litellm.llms.anthropic.messages.native.streaming_iterator import BaseAnthropicMessagesStreamingIterator


class _RecordingLoggingIterator(BaseAnthropicMessagesStreamingIterator):
    def __init__(self, litellm_logging_obj: LiteLLMLoggingObj, request_body: dict[str, object]):
        super().__init__(litellm_logging_obj=litellm_logging_obj, request_body=request_body)
        self.logged_chunks: list[bytes] = []
        self.logging_call_count = 0
        self.logging_done: Final = asyncio.Event()

    async def _handle_streaming_logging(self, collected_chunks: list[bytes], *, stream_teardown: bool = False) -> None:
        self.logged_chunks = list(collected_chunks)
        self.logging_call_count += 1
        self.logging_done.set()


def _make_logging_obj(test_name: str) -> LiteLLMLoggingObj:
    return LiteLLMLoggingObj(
        model="bedrock/invoke/anthropic.claude-3-sonnet-20240229-v1:0",
        messages=[{"role": "user", "content": "hi"}],
        stream=True,
        call_type="chat",
        start_time=datetime(2026, 12, 11, 12, 0, 0),
        litellm_call_id=test_name,
        function_id=test_name,
    )


@pytest.mark.asyncio
async def test_async_sse_wrapper_aborts_stalled_upstream_as_soon_as_client_detaches(
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setattr(streaming_iterator_module, "ANTHROPIC_MESSAGES_MAX_DETACHED_STREAM_DRAINS", 0)
    monkeypatch.setattr(streaming_iterator_module, "ANTHROPIC_MESSAGES_STREAM_RELAY_QUEUE_MAXSIZE", 4)

    provider_stalled: Final = asyncio.Event()
    upstream_closed: Final = asyncio.Event()

    async def _stalling_stream() -> AsyncIterator[dict[str, object]]:
        try:
            yield {"type": "message_start", "message": {"id": "m", "usage": {"input_tokens": 5, "output_tokens": 1}}}
            yield {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "x"}}
            await provider_stalled.wait()
        finally:
            upstream_closed.set()

    iterator = _RecordingLoggingIterator(litellm_logging_obj=_make_logging_obj("stalled_no_drains"), request_body={})
    gen = iterator.async_sse_wrapper(_stalling_stream())
    await gen.__anext__()
    await gen.__anext__()
    await gen.aclose()

    try:
        await asyncio.wait_for(upstream_closed.wait(), timeout=5)
        closed_before_next_chunk = True
    except asyncio.TimeoutError:
        closed_before_next_chunk = False
    finally:
        provider_stalled.set()

    await asyncio.wait_for(iterator.logging_done.wait(), timeout=5)

    assert closed_before_next_chunk, "the pump waited for the next chunk instead of aborting the stalled stream"
    assert iterator.logging_call_count == 1, "the aborted pump never billed the partial output"
    assert len(iterator.logged_chunks) == 2, f"expected 2 partial chunks billed, got {len(iterator.logged_chunks)}"


@pytest.mark.asyncio
async def test_async_sse_wrapper_drains_stalled_upstream_when_drain_slot_available(
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setattr(streaming_iterator_module, "ANTHROPIC_MESSAGES_MAX_DETACHED_STREAM_DRAINS", 1)
    monkeypatch.setattr(streaming_iterator_module, "ANTHROPIC_MESSAGES_STREAM_RELAY_QUEUE_MAXSIZE", 4)

    entered_stall: Final = asyncio.Event()
    release_stall: Final = asyncio.Event()
    upstream_cancelled = False

    async def _stalling_then_completing_stream() -> AsyncIterator[dict[str, object]]:
        nonlocal upstream_cancelled
        try:
            yield {"type": "message_start", "message": {"id": "m", "usage": {"input_tokens": 5, "output_tokens": 1}}}
            entered_stall.set()
            await release_stall.wait()
            yield {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "tail"}}
            yield {"type": "message_stop"}
        except asyncio.CancelledError:
            upstream_cancelled = True
            raise

    iterator = _RecordingLoggingIterator(litellm_logging_obj=_make_logging_obj("stalled_with_slot"), request_body={})
    gen = iterator.async_sse_wrapper(_stalling_then_completing_stream())
    await gen.__anext__()
    await asyncio.wait_for(entered_stall.wait(), timeout=5)
    await gen.aclose()

    release_stall.set()
    await asyncio.wait_for(iterator.logging_done.wait(), timeout=5)

    assert not upstream_cancelled, "pump aborted upstream despite having an available detached-drain slot"
    assert iterator.logging_call_count == 1
    assert len(iterator.logged_chunks) == 3, (
        f"expected all 3 chunks drained and billed, got {len(iterator.logged_chunks)}"
    )
    assert b"tail" in iterator.logged_chunks[1], "in-flight chunk was dropped during detached drain"
    assert b"message_stop" in iterator.logged_chunks[2], "terminal message_stop chunk was not drained"


@pytest.mark.asyncio
async def test_async_sse_wrapper_closes_non_generator_iterator_on_stalled_detach(
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setattr(streaming_iterator_module, "ANTHROPIC_MESSAGES_MAX_DETACHED_STREAM_DRAINS", 0)
    monkeypatch.setattr(streaming_iterator_module, "ANTHROPIC_MESSAGES_STREAM_RELAY_QUEUE_MAXSIZE", 4)

    class _StallingClassStream(AsyncIterator[dict[str, object]]):
        def __init__(self) -> None:
            self._index = 0
            self.parked: Final = asyncio.Event()
            self.never_fires: Final = asyncio.Event()
            self.aclose_called: Final = asyncio.Event()
            self.read_cancelled = False

        def __aiter__(self) -> "_StallingClassStream":
            return self

        async def __anext__(self) -> dict[str, object]:
            if self._index == 0:
                self._index += 1
                return {
                    "type": "message_start",
                    "message": {"id": "m", "usage": {"input_tokens": 5, "output_tokens": 1}},
                }
            self.parked.set()
            try:
                await self.never_fires.wait()
            except asyncio.CancelledError:
                self.read_cancelled = True
                raise
            raise StopAsyncIteration

        async def aclose(self) -> None:
            self.aclose_called.set()

    stream = _StallingClassStream()
    iterator = _RecordingLoggingIterator(litellm_logging_obj=_make_logging_obj("non_gen_stalled"), request_body={})
    gen = iterator.async_sse_wrapper(stream)
    await gen.__anext__()
    await asyncio.wait_for(stream.parked.wait(), timeout=5)
    await gen.aclose()

    try:
        await asyncio.wait_for(stream.aclose_called.wait(), timeout=5)
        closed_before_next_chunk = True
    except asyncio.TimeoutError:
        closed_before_next_chunk = False
    finally:
        stream.never_fires.set()

    await asyncio.wait_for(iterator.logging_done.wait(), timeout=5)

    assert stream.read_cancelled, "parked __anext__ was not cancelled on detach"
    assert closed_before_next_chunk, "aclose() was not called on the non-generator stream before the next chunk"
    assert iterator.logging_call_count == 1
    assert len(iterator.logged_chunks) == 1


@pytest.mark.asyncio
async def test_async_sse_wrapper_forwards_upstream_error_while_parked(
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setattr(streaming_iterator_module, "ANTHROPIC_MESSAGES_MAX_DETACHED_STREAM_DRAINS", 0)
    monkeypatch.setattr(streaming_iterator_module, "ANTHROPIC_MESSAGES_STREAM_RELAY_QUEUE_MAXSIZE", 4)

    upstream_error: Final = RuntimeError("upstream socket reset")

    async def _failing_stream() -> AsyncIterator[dict[str, object]]:
        yield {"type": "message_start", "message": {"id": "m", "usage": {"input_tokens": 5, "output_tokens": 1}}}
        await asyncio.sleep(0)
        raise upstream_error

    iterator = _RecordingLoggingIterator(litellm_logging_obj=_make_logging_obj("error_while_parked"), request_body={})
    gen = iterator.async_sse_wrapper(_failing_stream())
    first_chunk = await gen.__anext__()
    assert b"message_start" in first_chunk

    with pytest.raises(RuntimeError, match="upstream socket reset"):
        await gen.__anext__()


@pytest.mark.asyncio
async def test_detached_aware_reader_returns_concurrent_chunk_then_aborts_on_cap_zero():
    client_detached: Final = asyncio.Event()
    chunks_yielded = 0

    async def _stream() -> AsyncIterator[dict[str, object]]:
        nonlocal chunks_yielded
        chunks_yielded += 1
        client_detached.set()
        yield {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "last"}}
        chunks_yielded += 1
        yield {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "never"}}

    reader: Final = DetachedAwareUpstreamReader(_stream(), client_detached, lambda: False)
    try:
        first = await reader.next_chunk()
        second = await reader.next_chunk()
    finally:
        await reader.aclose()

    assert first == {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "last"}}
    assert second is None
    assert reader.drain_cap_hit is True
    assert chunks_yielded == 1, "reader pulled a second chunk after hitting the drain cap"
