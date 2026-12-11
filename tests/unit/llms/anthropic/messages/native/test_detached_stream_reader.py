import asyncio
from collections.abc import AsyncIterator
from datetime import datetime
from typing import Final

import pytest

from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj
from litellm.llms.anthropic.messages.native import streaming_iterator as streaming_iterator_module
from litellm.llms.anthropic.messages.native.streaming_iterator import BaseAnthropicMessagesStreamingIterator


class _RecordingLoggingIterator(BaseAnthropicMessagesStreamingIterator):
    def __init__(self, litellm_logging_obj: LiteLLMLoggingObj, request_body: dict[str, object]):
        super().__init__(litellm_logging_obj=litellm_logging_obj, request_body=request_body)
        self.logged_chunks: list[bytes] = []
        self.logging_call_count = 0

    async def _handle_streaming_logging(self, collected_chunks: list[bytes], *, stream_teardown: bool = False) -> None:
        self.logged_chunks = list(collected_chunks)
        self.logging_call_count += 1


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
    """
    Regression: the detached-drain cap was consulted only after the next
    upstream chunk arrived, so a client that disconnected while the provider
    was silent (extended thinking) left the pump parked in the read and the
    provider generating. With detached drains disabled the pump must cancel
    the parked read and close the stream as soon as the client goes, not when
    the next chunk lands.
    """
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

    async def _closed_before_the_next_chunk() -> bool:
        try:
            await asyncio.wait_for(upstream_closed.wait(), timeout=5)
            return True
        except asyncio.TimeoutError:
            return False
        finally:
            provider_stalled.set()

    iterator = _RecordingLoggingIterator(litellm_logging_obj=_make_logging_obj("stalled_no_drains"), request_body={})
    gen = iterator.async_sse_wrapper(_stalling_stream())
    await gen.__anext__()
    await gen.__anext__()
    await gen.aclose()

    closed_before_next_chunk: Final = await _closed_before_the_next_chunk()
    for _ in range(300):
        if iterator.logging_call_count:
            break
        await asyncio.sleep(0.01)

    assert closed_before_next_chunk, "the pump waited for the next chunk instead of aborting the stalled stream"
    assert iterator.logging_call_count == 1, "the aborted pump never billed the partial output"
