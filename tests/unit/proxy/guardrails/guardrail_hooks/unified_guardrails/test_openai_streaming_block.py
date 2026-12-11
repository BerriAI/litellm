"""
Regression tests for blocking an OpenAI-format streaming response from the
unified guardrail post-call streaming iterator hook.

When a guardrail's ``apply_guardrail`` raises ``ModifyResponseException``
while (or at the end of) a chat completions or Responses API stream is being
relayed, the hook must emit a well-formed SSE termination sequence carrying
the block message - NOT a bare ``data: {"error": ...}`` blob that surfaces as
an HTTP 500 error frame and truncates the stream.
"""

import json
from itertools import chain
from typing import Any, AsyncGenerator, Dict, Final, Literal, Optional, Tuple, Union

import pytest

import litellm
from litellm.completion_extras.litellm_responses_transformation.transformation import (
    OpenAiResponsesToChatCompletionStreamIterator,
)
from litellm.integrations.custom_guardrail import (
    CustomGuardrail,
    ModifyResponseException,
)
from litellm.litellm_core_utils.litellm_logging import Logging
from litellm.proxy._types import UserAPIKeyAuth
from litellm.proxy.common_utils.user_api_key_cache import UserApiKeyCache
from litellm.proxy.guardrails.guardrail_hooks.unified_guardrail.unified_guardrail import (
    UnifiedLLMGuardrails,
)
from litellm.proxy.utils import ProxyLogging
from litellm.types.utils import (
    Delta,
    GenericGuardrailAPIInputs,
    ModelResponseStream,
    StreamingChoices,
)

BLOCK_MESSAGE = "This response was replaced by policy."

JsonPayload = Dict[str, object]
StreamChunk = Union[ModelResponseStream, JsonPayload, bytes]


class _BlockingGuardrail(CustomGuardrail):
    """Mock guardrail that always blocks response scans by raising ModifyResponseException."""

    async def apply_guardrail(
        self,
        inputs: GenericGuardrailAPIInputs,
        request_data: dict,
        input_type: Literal["request", "response"],
        logging_obj: Optional[Any] = None,
    ) -> GenericGuardrailAPIInputs:
        raise ModifyResponseException(
            message=BLOCK_MESSAGE,
            model="gpt-5.4-mini",
            request_data=request_data,
            guardrail_name=self.guardrail_name,
        )


class _PassingGuardrail(CustomGuardrail):
    """Mock guardrail that always lets response scans through unchanged."""

    async def apply_guardrail(
        self,
        inputs: GenericGuardrailAPIInputs,
        request_data: dict,
        input_type: Literal["request", "response"],
        logging_obj: Optional[Any] = None,
    ) -> GenericGuardrailAPIInputs:
        return inputs


def _chat_chunk(delta: Delta, finish_reason: Optional[str] = None) -> ModelResponseStream:
    return ModelResponseStream(
        id="chatcmpl-live",
        created=1724900000,
        model="gpt-5.4-mini",
        choices=[StreamingChoices(index=0, delta=delta, finish_reason=finish_reason)],
    )


async def _chat_stream(end: bool) -> AsyncGenerator[ModelResponseStream, None]:
    yield _chat_chunk(Delta(role="assistant", content="This "))
    for text in ["is ", "the ", "original ", "answer."]:
        yield _chat_chunk(Delta(content=text))
    if end:
        yield _chat_chunk(Delta(), finish_reason="stop")


async def _responses_stream(end: bool) -> AsyncGenerator[JsonPayload, None]:
    original_text = "This is the original answer."
    response_envelope = {"id": "resp_live", "model": "gpt-5.4-mini", "status": "in_progress", "output": []}
    yield {"type": "response.created", "response": response_envelope}
    yield {"type": "response.in_progress", "response": response_envelope}
    yield {
        "type": "response.output_item.added",
        "output_index": 0,
        "item": {"id": "msg_orig", "type": "message", "role": "assistant", "content": []},
    }
    yield {
        "type": "response.content_part.added",
        "item_id": "msg_orig",
        "output_index": 0,
        "content_index": 0,
        "part": {"type": "output_text", "text": "", "annotations": []},
    }
    for delta in ["This ", "is ", "the ", "original ", "answer."]:
        yield {
            "type": "response.output_text.delta",
            "item_id": "msg_orig",
            "output_index": 0,
            "content_index": 0,
            "delta": delta,
        }
    yield {
        "type": "response.output_text.done",
        "item_id": "msg_orig",
        "output_index": 0,
        "content_index": 0,
        "text": original_text,
    }
    if end:
        yield {
            "type": "response.completed",
            "response": {
                "id": "resp_live",
                "model": "gpt-5.4-mini",
                "status": "completed",
                "output": [
                    {
                        "id": "msg_orig",
                        "type": "message",
                        "role": "assistant",
                        "status": "completed",
                        "content": [{"type": "output_text", "text": original_text, "annotations": []}],
                    }
                ],
                "usage": {"input_tokens": 7, "output_tokens": 21, "total_tokens": 28},
            },
        }


async def _run_hook(
    route: str,
    stream: AsyncGenerator[Union[ModelResponseStream, JsonPayload], None],
    sampling_rate: int = 1,
    end_of_stream_only: bool = False,
    buffer_until_moderated: bool = False,
    blocks: bool = True,
    guardrail: CustomGuardrail | None = None,
) -> Tuple[StreamChunk, ...]:
    selected_guardrail: Final = guardrail or (
        _BlockingGuardrail(guardrail_name="test-blocking-guardrail", event_hook="post_call")
        if blocks
        else _PassingGuardrail(guardrail_name="test-passing-guardrail", event_hook="post_call")
    )
    selected_guardrail.streaming_sampling_rate = sampling_rate
    selected_guardrail.streaming_end_of_stream_only = end_of_stream_only
    selected_guardrail.streaming_buffer_until_moderated = buffer_until_moderated

    unified_guardrail: Final = UnifiedLLMGuardrails()
    user_api_key_dict: Final = UserAPIKeyAuth(api_key="test", request_route=route)
    request_data: Final = {
        "messages": [{"role": "user", "content": "hi"}],
        "guardrail_to_apply": selected_guardrail,
        "metadata": {"guardrails": [selected_guardrail.guardrail_name]},
    }

    return tuple(
        [
            chunk
            async for chunk in unified_guardrail.async_post_call_streaming_iterator_hook(
                user_api_key_dict=user_api_key_dict,
                response=stream,
                request_data=request_data,
            )
        ]
    )


def _sse_payloads(collected: Tuple[StreamChunk, ...]) -> Tuple[JsonPayload, ...]:
    return tuple(
        json.loads(line[len("data:") :].strip())
        for chunk in collected
        if isinstance(chunk, bytes)
        for block in chunk.decode().split("\n\n")
        for line in block.strip().split("\n")
        if line.startswith("data:")
    )


def _assert_no_error_frame(collected: Tuple[StreamChunk, ...]) -> None:
    raw: Final = "".join(chunk.decode() for chunk in collected if isinstance(chunk, bytes))
    assert '"error"' not in raw, f"unexpected error blob in stream: {raw!r}"


@pytest.mark.asyncio
@pytest.mark.parametrize("buffer", [None, False], ids=["default", "live-opt-out"])
async def test_apply_guardrail_holds_chat_content_by_default(
    monkeypatch: pytest.MonkeyPatch, buffer: bool | None
) -> None:
    guardrail: Final = _BlockingGuardrail(
        guardrail_name="test-blocking-guardrail", event_hook="post_call", streaming_buffer_until_moderated=buffer
    )
    monkeypatch.setattr(litellm, "callbacks", [guardrail])
    chunks: Final = tuple(
        [
            chunk
            async for chunk in ProxyLogging(
                user_api_key_cache=UserApiKeyCache()
            ).async_post_call_streaming_iterator_hook(
                response=_chat_stream(end=True),
                user_api_key_dict=UserAPIKeyAuth(request_route="/v1/chat/completions"),
                request_data={"metadata": {"guardrails": [guardrail.guardrail_name]}},
            )
        ]
    )
    assert any(isinstance(chunk, ModelResponseStream) for chunk in chunks) is (buffer is False)
    assert _sse_payloads(chunks)[-1]["choices"][0]["finish_reason"] == "content_filter"


@pytest.mark.asyncio
async def test_responses_incremental_diff_fallback_holds_content_by_default(monkeypatch: pytest.MonkeyPatch) -> None:
    guardrail: Final = _BlockingGuardrail(guardrail_name="test-blocking-guardrail", event_hook="post_call")
    guardrail.streaming_transform_mode = "incremental_diff"
    monkeypatch.setattr(litellm, "callbacks", [guardrail])
    logger: Final = ProxyLogging(user_api_key_cache=UserApiKeyCache())
    stream: Final = logger.async_post_call_streaming_iterator_hook(
        response=_responses_stream(end=True),
        user_api_key_dict=UserAPIKeyAuth(request_route="/v1/responses"),
        request_data={"metadata": {"guardrails": [guardrail.guardrail_name]}},
    )
    collected: Final[Tuple[StreamChunk, ...]] = tuple([chunk async for chunk in stream])

    assert not any(isinstance(chunk, dict) for chunk in collected), "original Responses events leaked before the block"
    terminal: Final = _sse_payloads(collected)[-1]
    assert terminal["type"] == "response.incomplete"


@pytest.mark.asyncio
async def test_chat_pre_stream_block_emits_standalone_completion():
    """Block on the first chunk: a standalone completion opens with a role delta
    and ends with finish_reason content_filter."""
    collected = await _run_hook("/v1/chat/completions", _chat_stream(end=False))
    _assert_no_error_frame(collected)
    payloads = _sse_payloads(collected)
    assert payloads, "no block SSE chunks were emitted"
    assert payloads[0]["choices"][0]["delta"] == {"role": "assistant", "content": BLOCK_MESSAGE}
    assert payloads[-1]["choices"][0]["finish_reason"] == "content_filter"


@pytest.mark.asyncio
async def test_chat_mid_stream_block_continues_the_completion():
    """Regression for the LIT-6496 500 error frame: after chunks were already
    forwarded, the block continues the same completion id and terminates with
    finish_reason content_filter instead of raising into an error blob."""
    collected = await _run_hook("/v1/chat/completions", _chat_stream(end=False), sampling_rate=5)
    _assert_no_error_frame(collected)
    forwarded = [chunk for chunk in collected if isinstance(chunk, ModelResponseStream)]
    assert forwarded, "original chunks should have streamed before the block"
    payloads = _sse_payloads(collected)
    assert payloads, "no block SSE chunks were emitted"
    assert all(payload["id"] == "chatcmpl-live" for payload in payloads), (
        "block chunks must continue the in-progress completion, not start a new one"
    )
    assert payloads[0]["choices"][0]["delta"] == {"content": BLOCK_MESSAGE}
    assert payloads[-1]["choices"][0]["finish_reason"] == "content_filter"


@pytest.mark.asyncio
async def test_chat_end_of_stream_block_terminates_cleanly():
    """Regression for bugbot's finish-ordering finding: in end_of_stream_only
    mode the original finish chunk must be withheld until moderation decides,
    so a block's content_filter finish is the only stream terminator a client
    ever sees - never policy text trailing after finish_reason stop."""
    collected = await _run_hook("/v1/chat/completions", _chat_stream(end=True), end_of_stream_only=True)
    _assert_no_error_frame(collected)
    forwarded = [chunk for chunk in collected if isinstance(chunk, ModelResponseStream)]
    assert forwarded, "content chunks still stream to the client before end-of-stream moderation"
    assert all(choice.finish_reason is None for chunk in forwarded for choice in chunk.choices), (
        "the original finish chunk must be withheld until moderation decides"
    )
    payloads = _sse_payloads(collected)
    assert BLOCK_MESSAGE in json.dumps(payloads)
    assert payloads[-1]["choices"][0]["finish_reason"] == "content_filter"


@pytest.mark.asyncio
async def test_live_end_only_checks_stream_termination_in_linear_work() -> None:
    checked: int = 0

    class ObservedChoice(StreamingChoices):
        def __getattribute__(self, name: str) -> object:
            nonlocal checked
            if name == "finish_reason":
                checked += 1
            return super().__getattribute__(name)

    async def stream() -> AsyncGenerator[ModelResponseStream, None]:
        for _ in range(100):
            chunk: Final = _chat_chunk(Delta(content="word "))
            chunk.choices = [ObservedChoice(index=0, delta=Delta(content="word "))]
            yield chunk
        yield _chat_chunk(Delta(), finish_reason="stop")

    collected: Final = await _run_hook("/v1/chat/completions", stream(), end_of_stream_only=True, blocks=False)
    assert len(collected) == 101
    assert collected[-1].choices[0].finish_reason == "stop"
    assert 0 < checked <= 8 * len(collected)


@pytest.mark.asyncio
async def test_buffered_masking_releases_only_moderated_chat_text() -> None:
    class MaskingGuardrail(CustomGuardrail):
        async def apply_guardrail(
            self,
            inputs: GenericGuardrailAPIInputs,
            request_data: dict[str, object],
            input_type: Literal["request", "response"],
            logging_obj: Logging | None = None,
        ) -> GenericGuardrailAPIInputs:
            return {**inputs, "texts": ["Public answer."]}

    guardrail: Final = MaskingGuardrail(
        guardrail_name="test-masking-guardrail", event_hook="post_call", mask_response_content=True
    )
    collected: Final = await _run_hook(
        "/v1/chat/completions", _chat_stream(end=True), buffer_until_moderated=True, guardrail=guardrail
    )

    chat_chunks: Final = tuple(chunk for chunk in collected if isinstance(chunk, ModelResponseStream))
    choice_groups: Final = (chunk.choices for chunk in chat_chunks)
    text_deltas: Final = (choice.delta.content or "" for choice in chain.from_iterable(choice_groups))
    assert "".join(text_deltas) == "Public answer."


@pytest.mark.asyncio
async def test_chat_end_of_stream_pass_releases_withheld_finish_chunk() -> None:
    """When end-of-stream moderation passes, the withheld finish chunk is
    released so a clean stream still terminates normally."""
    collected: Final = await _run_hook(
        "/v1/chat/completions", _chat_stream(end=True), end_of_stream_only=True, blocks=False
    )
    assert not [chunk for chunk in collected if isinstance(chunk, bytes)], (
        "a clean stream must carry no synthetic block frames"
    )
    forwarded: Final = [chunk for chunk in collected if isinstance(chunk, ModelResponseStream)]
    choice_groups: Final = (chunk.choices for chunk in forwarded)
    finish_reasons: Final = [choice.finish_reason for choice in chain.from_iterable(choice_groups)]
    assert finish_reasons[-1] == "stop", "the withheld finish chunk must be released after moderation passes"
    assert all(reason is None for reason in finish_reasons[:-1])


@pytest.mark.asyncio
async def test_responses_buffered_block_emits_full_event_sequence() -> None:
    """Buffered moderation blocks before anything streams: a complete synthetic
    Responses stream from response.created through response.incomplete carrying
    the block message, with the original content never released."""
    collected: Final = await _run_hook("/v1/responses", _responses_stream(end=True), buffer_until_moderated=True)
    _assert_no_error_frame(collected)
    assert not [chunk for chunk in collected if isinstance(chunk, dict)], (
        "buffered original chunks must never be released after a block"
    )
    payloads: Final = _sse_payloads(collected)
    event_types: Final = [payload["type"] for payload in payloads]
    assert event_types[0] == "response.created"
    assert "response.output_text.delta" in event_types
    assert event_types[-1] == "response.incomplete"
    completed: Final = payloads[-1]["response"]
    assert completed["status"] == "incomplete"
    assert completed["incomplete_details"] == {"reason": "content_filter"}
    assert completed["output"][0]["content"][0]["text"] == BLOCK_MESSAGE
    assert completed["usage"] == {"input_tokens": 7, "output_tokens": 21, "total_tokens": 28}
    assert "original answer" not in json.dumps(payloads)


@pytest.mark.asyncio
async def test_responses_buffered_block_adapts_to_a_chat_content_filter_finish() -> None:
    collected: Final = await _run_hook("/v1/responses", _responses_stream(end=True), buffer_until_moderated=True)
    iterator: Final = OpenAiResponsesToChatCompletionStreamIterator(streaming_response=None, sync_stream=True)

    terminal: Final = iterator.chunk_parser(_sse_payloads(collected)[-1])

    assert terminal.choices[0].finish_reason == "content_filter"


@pytest.mark.asyncio
async def test_responses_mid_stream_block_continues_the_response() -> None:
    """Regression for the LIT-6496 500 error frame and bugbot's unclosed-item
    finding: after events were already forwarded, the block first closes the
    output item still open on the wire, then appends the replacement item under
    the same response id, and closes with response.incomplete without leaving
    an output item open or emitting another response.created."""
    collected: Final = await _run_hook("/v1/responses", _responses_stream(end=False))
    _assert_no_error_frame(collected)
    forwarded: Final = [chunk for chunk in collected if isinstance(chunk, dict)]
    forwarded_types: Final = [chunk["type"] for chunk in forwarded]
    assert "response.created" in forwarded_types, "original events should have streamed before the block"
    payloads: Final = _sse_payloads(collected)
    assert payloads, "no block SSE chunks were emitted"
    block_types: Final = [payload["type"] for payload in payloads]
    assert "response.created" not in block_types, "a mid-stream block must not restart the response"
    assert block_types[-1] == "response.incomplete"

    all_events: Final = forwarded + list(payloads)
    opened: Final = sorted(
        event["output_index"] for event in all_events if event["type"] == "response.output_item.added"
    )
    closed: Final = sorted(
        event["output_index"] for event in all_events if event["type"] == "response.output_item.done"
    )
    assert opened == closed, "every output item opened on the stream must be closed before response.incomplete"
    original_done_position: Final = block_types.index("response.output_item.done")
    block_item_position: Final = block_types.index("response.output_item.added")
    assert original_done_position < block_item_position, (
        "the in-progress original item must be closed before the block item is appended"
    )
    assert payloads[original_done_position]["item"]["id"] == "msg_orig"
    assert payloads[block_item_position]["output_index"] == 1, (
        "the block item must continue after the original output item"
    )
    completed: Final = payloads[-1]["response"]
    assert completed["id"] == "resp_live"
    assert completed["incomplete_details"] == {"reason": "content_filter"}
    assert completed["output"][0]["content"][0]["text"] == BLOCK_MESSAGE


@pytest.mark.asyncio
async def test_responses_end_of_stream_block_reports_original_usage() -> None:
    collected: Final = await _run_hook("/v1/responses", _responses_stream(end=True), end_of_stream_only=True)
    _assert_no_error_frame(collected)
    forwarded_types: Final = [chunk["type"] for chunk in collected if isinstance(chunk, dict)]
    assert "response.completed" not in forwarded_types, (
        "the original terminal event must be withheld and replaced by the block sequence"
    )
    payloads: Final = _sse_payloads(collected)
    completed: Final = payloads[-1]["response"]
    assert payloads[-1]["type"] == "response.incomplete"
    assert completed["id"] == "resp_live"
    assert completed["output"][0]["content"][0]["text"] == BLOCK_MESSAGE
    assert completed["usage"] == {"input_tokens": 7, "output_tokens": 21, "total_tokens": 28}
