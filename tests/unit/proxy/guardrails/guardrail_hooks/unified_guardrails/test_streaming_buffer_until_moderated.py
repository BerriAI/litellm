"""
Tests for ``streaming_buffer_until_moderated`` on the unified guardrail
post-call streaming iterator hook.

With this flag set, the hook must withhold every upstream chunk until
end-of-stream moderation has run. The decisive guarantee versus the
detect-only ``streaming_end_of_stream_only`` behavior: when the guardrail
blocks, the original (objectionable) content is NEVER yielded to the client --
only the block message is. On a clean response, all original chunks are
released unchanged after moderation passes.
"""

import json
from collections.abc import AsyncGenerator, Callable, Mapping
from typing import Any, Final, List, Literal, Optional

import pytest
from fastapi import HTTPException

import litellm
from litellm.exceptions import GuardrailRaisedException
from litellm.integrations.custom_guardrail import (
    CustomGuardrail,
    ModifyResponseException,
)
from litellm.llms.base_llm.guardrail_translation.base_translation import StreamingScanKey
from litellm.proxy._types import UserAPIKeyAuth
from litellm.proxy.guardrails.guardrail_hooks.unified_guardrail.unified_guardrail import (
    UnifiedLLMGuardrails,
    _is_redundant_scan,
)
from litellm.proxy.utils import _pipelines_stream_live
from litellm.types.proxy.policy_engine.pipeline_types import GuardrailPipeline, PipelineStep
from litellm.types.utils import (
    ChatCompletionDeltaToolCall,
    Delta,
    Function,
    FunctionCall,
    GenericGuardrailAPIInputs,
    ModelResponseStream,
    StreamingChoices,
)

BLOCK_MESSAGE = "Blocked by policy: this response was withheld."
ORIGINAL_MARKER = "ORIGINAL-SECRET-ANSWER"
TOOL_ARGUMENTS_MARKER = "TOOL-ARGS-SECRET"


class _BlockingGuardrail(CustomGuardrail):
    """Always blocks at moderation time."""

    async def apply_guardrail(
        self,
        inputs: GenericGuardrailAPIInputs,
        request_data: dict,
        input_type: Literal["request", "response"],
        logging_obj: Optional[Any] = None,
    ) -> GenericGuardrailAPIInputs:
        raise ModifyResponseException(
            message=BLOCK_MESSAGE,
            model="claude-3-5-sonnet",
            request_data=request_data,
            guardrail_name=self.guardrail_name,
        )


class _PassingGuardrail(CustomGuardrail):
    """Never blocks; returns inputs unchanged."""

    async def apply_guardrail(
        self,
        inputs: GenericGuardrailAPIInputs,
        request_data: dict,
        input_type: Literal["request", "response"],
        logging_obj: Optional[Any] = None,
    ) -> GenericGuardrailAPIInputs:
        return inputs


class _CountingPassingGuardrail(_PassingGuardrail):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.scan_count = 0

    async def apply_guardrail(
        self,
        inputs: GenericGuardrailAPIInputs,
        request_data: dict,
        input_type: Literal["request", "response"],
        logging_obj: Optional[Any] = None,
    ) -> GenericGuardrailAPIInputs:
        self.scan_count += 1
        return inputs


class _ToolCallRecordingGuardrail(_CountingPassingGuardrail):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.tool_call_scan_indexes: List[int] = []

    async def apply_guardrail(
        self,
        inputs: GenericGuardrailAPIInputs,
        request_data: dict,
        input_type: Literal["request", "response"],
        logging_obj: Optional[Any] = None,
    ) -> GenericGuardrailAPIInputs:
        self.scan_count += 1
        if inputs.get("tool_calls"):
            self.tool_call_scan_indexes.append(self.scan_count)
        return inputs


class _SecondScanBlockingGuardrail(_CountingPassingGuardrail):
    async def apply_guardrail(
        self,
        inputs: GenericGuardrailAPIInputs,
        request_data: dict,
        input_type: Literal["request", "response"],
        logging_obj: Optional[Any] = None,
    ) -> GenericGuardrailAPIInputs:
        self.scan_count += 1
        if self.scan_count == 2:
            raise ModifyResponseException(
                message=BLOCK_MESSAGE,
                model="gpt-4",
                request_data=request_data,
                guardrail_name=self.guardrail_name,
            )
        return inputs


class _MarkerBlockingGuardrail(_CountingPassingGuardrail):
    """Blocks as soon as the inspected input field (texts or tool_calls) carries the marker."""

    def __init__(self, *args, marker: str, field: Literal["texts", "tool_calls"] = "texts", **kwargs):
        super().__init__(*args, **kwargs)
        self.marker = marker
        self.field = field

    async def apply_guardrail(
        self,
        inputs: GenericGuardrailAPIInputs,
        request_data: dict,
        input_type: Literal["request", "response"],
        logging_obj: Optional[Any] = None,
    ) -> GenericGuardrailAPIInputs:
        self.scan_count += 1
        if self.marker in json.dumps(inputs.get(self.field, [])):
            raise ModifyResponseException(
                message=BLOCK_MESSAGE,
                model="gpt-4o",
                request_data=request_data,
                guardrail_name=self.guardrail_name,
            )
        return inputs


def _sse_event(event_type: str, data: dict) -> bytes:
    return f"event: {event_type}\ndata: {json.dumps(data)}\n\n".encode()


async def _anthropic_stream():
    """A complete Anthropic /v1/messages SSE stream whose assistant text
    contains ORIGINAL_MARKER so leakage is unambiguous to assert."""
    yield _sse_event(
        "message_start",
        {
            "type": "message_start",
            "message": {
                "id": "msg_orig",
                "type": "message",
                "role": "assistant",
                "model": "claude-3-5-sonnet",
                "content": [],
                "stop_reason": None,
                "usage": {"input_tokens": 1, "output_tokens": 0},
            },
        },
    )
    yield _sse_event(
        "content_block_start",
        {
            "type": "content_block_start",
            "index": 0,
            "content_block": {"type": "text", "text": ""},
        },
    )
    for text in ["Here is ", "the ", ORIGINAL_MARKER, " for you."]:
        yield _sse_event(
            "content_block_delta",
            {
                "type": "content_block_delta",
                "index": 0,
                "delta": {"type": "text_delta", "text": text},
            },
        )
    yield _sse_event("content_block_stop", {"type": "content_block_stop", "index": 0})
    yield _sse_event(
        "message_delta",
        {
            "type": "message_delta",
            "delta": {"stop_reason": "end_turn", "stop_sequence": None},
            "usage": {"output_tokens": 5},
        },
    )
    yield _sse_event("message_stop", {"type": "message_stop"})


def _decode(chunks: List[Any]) -> str:
    return "".join(c.decode() if isinstance(c, bytes) else str(c) for c in chunks)


def _chat_chunk(content: str = "", finish_reason: str | None = None) -> ModelResponseStream:
    return ModelResponseStream(
        id="chatcmpl-windowed",
        created=1724900000,
        model="gpt-4",
        choices=[
            StreamingChoices(
                index=0,
                delta=Delta(role="assistant", content=content),
                finish_reason=finish_reason,
            )
        ],
    )


def _tool_call_chunk(
    arguments: str, finish_reason: str | None = None, legacy_function_call: bool = False
) -> ModelResponseStream:
    delta = (
        Delta(role="assistant", content=None, function_call=FunctionCall(name="run_shell", arguments=arguments))
        if legacy_function_call
        else Delta(
            role="assistant",
            content=None,
            tool_calls=[
                ChatCompletionDeltaToolCall(
                    id="call_1",
                    type="function",
                    index=0,
                    function=Function(name="run_shell", arguments=arguments),
                )
            ],
        )
    )
    return ModelResponseStream(
        id="chatcmpl-windowed",
        created=1724900000,
        model="gpt-4",
        choices=[StreamingChoices(index=0, delta=delta, finish_reason=finish_reason)],
    )


async def _windowed_chat_stream(
    yielded_count: List[int],
    collected: List[Any],
    content_chunks: List[str],
    tool_argument_chunks: List[str] | None = None,
    legacy_function_call: bool = False,
) -> AsyncGenerator[ModelResponseStream, None]:
    for content in content_chunks:
        yielded_count.append(len(collected))
        yield _chat_chunk(content)
    for arguments in tool_argument_chunks or []:
        yielded_count.append(len(collected))
        yield _tool_call_chunk(arguments, legacy_function_call=legacy_function_call)
    yielded_count.append(len(collected))
    yield _chat_chunk(finish_reason="tool_calls" if tool_argument_chunks else "stop")


def _tool_argument_text(chunks: List[Any]) -> str:
    return "".join(
        tool_call.function.arguments or ""
        for chunk in chunks
        if isinstance(chunk, ModelResponseStream)
        for choice in chunk.choices
        for tool_call in choice.delta.tool_calls or []
    )


def _function_call_argument_text(chunks: list[Any]) -> str:
    return "".join(
        choice.delta.function_call.arguments or ""
        for chunk in chunks
        if isinstance(chunk, ModelResponseStream)
        for choice in chunk.choices
        if choice.delta.function_call is not None
    )


async def _run_windowed(
    guardrail: CustomGuardrail,
    content_chunks: List[str],
    end_of_stream_only: bool = False,
    tool_argument_chunks: List[str] | None = None,
    legacy_function_call: bool = False,
) -> tuple[List[Any], List[int]]:
    guardrail.streaming_buffer_until_moderated = True
    guardrail.streaming_buffer_release_on_scan = True
    guardrail.streaming_end_of_stream_only = end_of_stream_only
    guardrail.streaming_sampling_rate = 2
    unified = UnifiedLLMGuardrails()
    user_api_key_dict = UserAPIKeyAuth(api_key="test", request_route="/v1/chat/completions")
    request_data = {
        "messages": [{"role": "user", "content": "hi"}],
        "guardrail_to_apply": guardrail,
        "metadata": {"guardrails": [guardrail.guardrail_name]},
    }
    collected: List[Any] = []
    yielded_count: List[int] = []
    async for chunk in unified.async_post_call_streaming_iterator_hook(
        user_api_key_dict=user_api_key_dict,
        response=_windowed_chat_stream(
            yielded_count, collected, content_chunks, tool_argument_chunks, legacy_function_call
        ),
        request_data=request_data,
    ):
        collected.append(chunk)
    return collected, yielded_count


def _responses_message_stream_events(text_chunks: List[str]) -> List[dict]:
    message = {"type": "message", "id": "msg_1", "status": "completed", "role": "assistant"}
    content = [{"type": "output_text", "text": "".join(text_chunks), "annotations": []}]
    return [
        {"type": "response.output_item.added", "output_index": 0, "item": {**message, "content": []}},
        *(
            {
                "type": "response.output_text.delta",
                "item_id": "msg_1",
                "output_index": 0,
                "content_index": 0,
                "delta": text,
            }
            for text in text_chunks
        ),
        {"type": "response.output_item.done", "output_index": 0, "item": {**message, "content": content}},
        {
            "type": "response.completed",
            "response": {
                "id": "resp_1",
                "model": "gpt-4o",
                "status": "completed",
                "output": [{**message, "content": content}],
            },
        },
    ]


def _responses_truncated_function_call_events(text: str, argument_chunks: List[str]) -> List[dict]:
    message = {"type": "message", "id": "msg_1", "status": "completed", "role": "assistant"}
    content = [{"type": "output_text", "text": text, "annotations": []}]
    function_call = {"type": "function_call", "id": "fc_1", "call_id": "call_1", "name": "run_shell"}
    return [
        {"type": "response.output_item.added", "output_index": 0, "item": {**message, "content": []}},
        {
            "type": "response.output_text.delta",
            "item_id": "msg_1",
            "output_index": 0,
            "content_index": 0,
            "delta": text,
        },
        {"type": "response.output_item.added", "output_index": 1, "item": {**function_call, "arguments": ""}},
        *(
            {"type": "response.function_call_arguments.delta", "item_id": "fc_1", "output_index": 1, "delta": arguments}
            for arguments in argument_chunks
        ),
        {
            "type": "response.incomplete",
            "response": {
                "id": "resp_1",
                "model": "gpt-4o",
                "status": "incomplete",
                "output": [
                    {**message, "content": content},
                    {**function_call, "arguments": "".join(argument_chunks), "status": "incomplete"},
                ],
            },
        },
    ]


async def _replay(events: List[dict]) -> AsyncGenerator[dict, None]:
    for event in events:
        yield event


async def _run_windowed_responses(guardrail: CustomGuardrail, events: List[dict]) -> str:
    guardrail.streaming_buffer_until_moderated = True
    guardrail.streaming_buffer_release_on_scan = True
    guardrail.streaming_sampling_rate = 2
    unified = UnifiedLLMGuardrails()
    user_api_key_dict = UserAPIKeyAuth(api_key="test", request_route="/v1/responses")
    request_data = {
        "input": "hi",
        "guardrail_to_apply": guardrail,
        "metadata": {"guardrails": [guardrail.guardrail_name]},
    }
    collected: List[Any] = []
    async for chunk in unified.async_post_call_streaming_iterator_hook(
        user_api_key_dict=user_api_key_dict,
        response=_replay(events),
        request_data=request_data,
    ):
        collected.append(chunk)
    return json.dumps([chunk if isinstance(chunk, dict) else str(chunk) for chunk in collected])


def _chat_text(chunks: List[Any]) -> str:
    return "".join(
        choice.delta.content or ""
        for chunk in chunks
        if isinstance(chunk, ModelResponseStream)
        for choice in chunk.choices
    )


async def _run(guardrail: CustomGuardrail) -> str:
    # Rubrik's real config: end-of-stream-only moderation. Without buffering
    # this releases every chunk before moderation runs (content leaks on
    # block); the buffer flag must change that to moderate-then-release.
    guardrail.streaming_end_of_stream_only = True
    guardrail.streaming_buffer_until_moderated = True
    unified = UnifiedLLMGuardrails()
    user_api_key_dict = UserAPIKeyAuth(api_key="test", request_route="/v1/messages")
    request_data = {
        "messages": [{"role": "user", "content": "hi"}],
        "guardrail_to_apply": guardrail,
        "metadata": {"guardrails": [guardrail.guardrail_name]},
    }
    collected: List[Any] = []
    async for chunk in unified.async_post_call_streaming_iterator_hook(
        user_api_key_dict=user_api_key_dict,
        response=_anthropic_stream(),
        request_data=request_data,
    ):
        collected.append(chunk)
    return _decode(collected)


@pytest.mark.asyncio
async def test_buffered_block_withholds_original_content():
    raw = await _run(_BlockingGuardrail(guardrail_name="blk", event_hook="post_call"))
    # The original content must never reach the client...
    assert ORIGINAL_MARKER not in raw, f"original content leaked: {raw!r}"
    # ...only the block message, in a clean terminating stream.
    assert BLOCK_MESSAGE in raw
    assert '"error"' not in raw


@pytest.mark.asyncio
async def test_buffered_clean_releases_all_content():
    raw = await _run(_PassingGuardrail(guardrail_name="pass", event_hook="post_call"))
    # A clean response is released in full after moderation passes.
    assert ORIGINAL_MARKER in raw
    assert (
        raw.rstrip().endswith('event: message_stop\ndata: {"type": "message_stop"}'.rstrip()) or "message_stop" in raw
    )
    assert BLOCK_MESSAGE not in raw


@pytest.mark.asyncio
async def test_windowed_buffer_releases_after_each_passing_scan():
    guardrail = _CountingPassingGuardrail(guardrail_name="windowed-pass", event_hook="post_call")
    content_chunks = ["one ", "two ", "three ", "four ", "five ", "six "]

    collected, yielded_count = await _run_windowed(guardrail, content_chunks)

    assert yielded_count[2] >= 2
    assert yielded_count == [0, 0, 2, 2, 4, 4, 6]
    assert _chat_text(collected) == "".join(content_chunks)
    assert guardrail.scan_count > 1


@pytest.mark.asyncio
async def test_windowed_buffer_drops_blocked_window():
    guardrail = _SecondScanBlockingGuardrail(guardrail_name="windowed-block", event_hook="post_call")
    content_chunks = ["one ", "two ", "MARKER ", "four ", "five ", "six "]

    collected, _ = await _run_windowed(guardrail, content_chunks)
    raw = _decode(collected)

    assert _chat_text(collected) == "one two "
    assert "MARKER" not in raw
    assert BLOCK_MESSAGE in raw
    assert '"error"' not in raw


@pytest.mark.asyncio
async def test_windowed_buffer_holds_tool_call_windows_until_end_of_stream_scan():
    guardrail = _ToolCallRecordingGuardrail(guardrail_name="windowed-tools", event_hook="post_call")
    content_chunks = ["one ", "two ", "three "]
    tool_argument_chunks = ['{"cmd": "', TOOL_ARGUMENTS_MARKER, '"}']

    collected, yielded_count = await _run_windowed(guardrail, content_chunks, tool_argument_chunks=tool_argument_chunks)

    assert yielded_count == [0, 0, 2, 2, 2, 2, 2]
    assert _chat_text(collected) == "".join(content_chunks)
    assert _tool_argument_text(collected) == "".join(tool_argument_chunks)
    assert guardrail.tool_call_scan_indexes == [guardrail.scan_count]


@pytest.mark.asyncio
async def test_windowed_buffer_holds_legacy_function_call_windows_until_end_of_stream():
    guardrail = _PassingGuardrail(guardrail_name="windowed-functions", event_hook="post_call")
    content_chunks = ["one ", "two ", "three "]
    function_argument_chunks = ['{"cmd": "', TOOL_ARGUMENTS_MARKER, '"}']

    collected, yielded_count = await _run_windowed(
        guardrail, content_chunks, tool_argument_chunks=function_argument_chunks, legacy_function_call=True
    )

    assert yielded_count == [0, 0, 2, 2, 2, 2, 2]
    assert _chat_text(collected) == "".join(content_chunks)
    assert _function_call_argument_text(collected) == "".join(function_argument_chunks)


def test_tool_call_only_scan_key_is_not_skipped_as_empty():
    assert _is_redundant_scan(StreamingScanKey(texts=("",)), None) is True
    assert _is_redundant_scan(StreamingScanKey(texts=("",), tool_calls=("run_shell:{}",)), None) is False


@pytest.mark.asyncio
async def test_windowed_responses_output_item_done_round_keeps_text_window_withheld():
    guardrail = _MarkerBlockingGuardrail(
        guardrail_name="windowed-responses", event_hook="post_call", marker=ORIGINAL_MARKER
    )
    events = _responses_message_stream_events(["one ", f"{ORIGINAL_MARKER} "])

    raw = await _run_windowed_responses(guardrail, events)

    assert ORIGINAL_MARKER not in raw, f"unscanned window leaked: {raw!r}"
    assert BLOCK_MESSAGE in raw
    assert guardrail.scan_count >= 1


@pytest.mark.asyncio
async def test_windowed_responses_incomplete_stream_scans_tool_call_before_release():
    guardrail = _MarkerBlockingGuardrail(
        guardrail_name="windowed-responses-tools",
        event_hook="post_call",
        marker=TOOL_ARGUMENTS_MARKER,
        field="tool_calls",
    )
    events = _responses_truncated_function_call_events("hi ", ['{"cmd": "', TOOL_ARGUMENTS_MARKER, '"}'])

    raw = await _run_windowed_responses(guardrail, events)

    assert '"hi "' in raw
    assert TOOL_ARGUMENTS_MARKER not in raw, f"unscanned tool call leaked: {raw!r}"
    assert BLOCK_MESSAGE in raw


def _undecodable_text_event(text: str) -> bytes:
    return (
        b'event: content_block_delta\ndata: {"type": "content_block_delta", "index": 0, "delta": '
        + json.dumps({"type": "text_delta", "text": text}).encode()
        + b', "padding": '
        + b"9" * 5000
        + b"}\n\n"
    )


async def _anthropic_stream_hiding_the_marker_in_an_undecodable_event(after_message_stop: bool):
    original = [chunk async for chunk in _anthropic_stream()]
    hidden = _undecodable_text_event(ORIGINAL_MARKER)
    chunks = (*original[:4], *original[-3:], hidden) if after_message_stop else (*original[:4], hidden, *original[-3:])
    for chunk in chunks:
        yield chunk


async def _drain_into(collected: List[Any], stream: AsyncGenerator[Any, None]) -> None:
    async for chunk in stream:
        collected.append(chunk)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("sampling_rate", "after_message_stop"), [(2, False), (1, True)], ids=["mid-stream", "after-message-stop"]
)
async def test_windowed_buffer_refuses_an_undecodable_text_event_after_a_clean_scan(
    sampling_rate: int, after_message_stop: bool
):
    guardrail = _CountingPassingGuardrail(guardrail_name="windowed-undecodable", event_hook="post_call")
    guardrail.streaming_buffer_until_moderated = True
    guardrail.streaming_buffer_release_on_scan = True
    guardrail.streaming_sampling_rate = sampling_rate
    collected: List[Any] = []
    hooked_stream = UnifiedLLMGuardrails().async_post_call_streaming_iterator_hook(
        user_api_key_dict=UserAPIKeyAuth(api_key="test", request_route="/v1/messages"),
        response=_anthropic_stream_hiding_the_marker_in_an_undecodable_event(after_message_stop),
        request_data={
            "messages": [{"role": "user", "content": "hi"}],
            "guardrail_to_apply": guardrail,
            "metadata": {"guardrails": [guardrail.guardrail_name]},
        },
    )

    with pytest.raises(GuardrailRaisedException):
        await _drain_into(collected, hooked_stream)

    raw = _decode(collected)
    assert '"text": "the "' in raw
    assert ORIGINAL_MARKER not in raw, f"unchecked text event leaked: {raw!r}"


@pytest.mark.asyncio
async def test_windowed_buffer_with_explicit_end_of_stream_only_stays_fully_buffered():
    guardrail = _CountingPassingGuardrail(guardrail_name="windowed-eos", event_hook="post_call")
    content_chunks = ["one ", "two ", "three ", "four ", "five ", "six "]

    collected, yielded_count = await _run_windowed(guardrail, content_chunks, end_of_stream_only=True)

    assert yielded_count == [0, 0, 0, 0, 0, 0, 0]
    assert _chat_text(collected) == "".join(content_chunks)
    assert guardrail.scan_count == 1


@pytest.mark.asyncio
async def test_buffered_mode_disabled_for_content_rewriting_guardrail():
    """Buffered replay yields the withheld *original* chunks verbatim, which
    is unsafe for a guardrail that rewrites response text (e.g. PII masking):
    the client would get the unredacted original instead of the moderated
    output. mask_response_content=True must force buffering off so the
    request falls back to the (correctly moderated) non-buffered path."""
    guardrail = _PassingGuardrail(guardrail_name="masker", event_hook="post_call", mask_response_content=True)
    raw = await _run(guardrail)
    assert guardrail.streaming_buffer_until_moderated is True  # request asked for buffering
    assert ORIGINAL_MARKER in raw
    assert BLOCK_MESSAGE not in raw


def _detect_only_pipeline(guardrail: CustomGuardrail) -> tuple[tuple[str, GuardrailPipeline], ...]:
    step = PipelineStep(guardrail=guardrail.guardrail_name, on_pass="allow", on_fail="next")
    return (("live-policy", GuardrailPipeline(mode="post_call", steps=[step])),)


@pytest.mark.parametrize(
    ("attribute", "guardrail_config", "streams_live"),
    (
        pytest.param(False, None, True, id="attribute-false-streams-live"),
        pytest.param(None, None, False, id="unset-keeps-buffering"),
        pytest.param(True, None, False, id="attribute-true-keeps-buffering"),
        pytest.param(False, {"streaming_buffer_until_moderated": True}, False, id="config-true-wins"),
        pytest.param(True, {"streaming_buffer_until_moderated": False}, True, id="config-false-wins"),
    ),
)
def test_pipeline_live_streaming_resolves_the_flag_like_the_flat_streaming_path(
    monkeypatch: pytest.MonkeyPatch,
    attribute: bool | None,
    guardrail_config: dict | None,
    streams_live: bool,
) -> None:
    guardrail = _PassingGuardrail(guardrail_name="pipeline-scanner", event_hook="post_call")
    if attribute is not None:
        guardrail.streaming_buffer_until_moderated = attribute
    if guardrail_config is not None:
        guardrail.guardrail_config = guardrail_config
    monkeypatch.setattr(litellm, "callbacks", [guardrail])

    assert _pipelines_stream_live(_detect_only_pipeline(guardrail)) is streams_live


class _RewritingGuardrail(CustomGuardrail):
    async def apply_guardrail(
        self,
        inputs: GenericGuardrailAPIInputs,
        request_data: dict[str, object],  # mutable-ok: CustomGuardrail.apply_guardrail base signature
        input_type: Literal["request", "response"],
        logging_obj: object | None = None,
    ) -> GenericGuardrailAPIInputs:
        rewritten_tools: Final[GenericGuardrailAPIInputs] = (
            {
                "tool_calls": [
                    tool_call.model_copy(
                        update={
                            "function": tool_call.function.model_copy(
                                update={
                                    "arguments": (tool_call.function.arguments or "").replace(
                                        TOOL_ARGUMENTS_MARKER, "safe-arg"
                                    )
                                }
                            )
                        }
                    )
                    for tool_call in inputs["tool_calls"]
                ]
            }
            if inputs.get("tool_calls")
            else {}
        )
        return {
            **inputs,
            "texts": [text.replace(ORIGINAL_MARKER, "SAFE") for text in inputs.get("texts") or ()],
            **rewritten_tools,
        }


@pytest.mark.asyncio
async def test_buffered_rewrite_mode_delivers_rewritten_anthropic_tool_use_and_text_chunks() -> None:
    guardrail: Final = _RewritingGuardrail(guardrail_name="buffered-rewriter", event_hook="post_call")
    guardrail.streaming_buffer_until_moderated = True
    guardrail.streaming_transform_mode = "buffered_rewrite"

    async def anthropic_stream() -> AsyncGenerator[bytes, None]:
        yield _sse_event(
            "message_start",
            {
                "type": "message_start",
                "message": {"id": "msg_1", "type": "message", "role": "assistant", "content": [], "usage": {}},
            },
        )
        yield _sse_event(
            "content_block_start",
            {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
        )
        yield _sse_event(
            "content_block_delta",
            {
                "type": "content_block_delta",
                "index": 0,
                "delta": {"type": "text_delta", "text": f"See {ORIGINAL_MARKER}"},
            },
        )
        yield _sse_event("content_block_stop", {"type": "content_block_stop", "index": 0})
        yield _sse_event(
            "content_block_start",
            {
                "type": "content_block_start",
                "index": 1,
                "content_block": {"type": "tool_use", "id": "toolu_1", "name": "lookup", "input": {}},
            },
        )
        yield _sse_event(
            "content_block_delta",
            {
                "type": "content_block_delta",
                "index": 1,
                "delta": {"type": "input_json_delta", "partial_json": f'{{"secret": "{TOOL_ARGUMENTS_MARKER[:6]}'},
            },
        )
        yield _sse_event(
            "content_block_delta",
            {
                "type": "content_block_delta",
                "index": 1,
                "delta": {"type": "input_json_delta", "partial_json": f'{TOOL_ARGUMENTS_MARKER[6:]}"}}'},
            },
        )
        yield _sse_event("content_block_stop", {"type": "content_block_stop", "index": 1})
        yield _sse_event(
            "message_delta",
            {"type": "message_delta", "delta": {"stop_reason": "tool_use", "stop_sequence": None}, "usage": {}},
        )
        yield _sse_event("message_stop", {"type": "message_stop"})

    collected: Final = [
        chunk
        async for chunk in UnifiedLLMGuardrails().async_post_call_streaming_iterator_hook(
            user_api_key_dict=UserAPIKeyAuth(api_key="test", request_route="/v1/messages"),
            response=anthropic_stream(),
            request_data={
                "messages": [{"role": "user", "content": "hi"}],
                "guardrail_to_apply": guardrail,
                "metadata": {"guardrails": [guardrail.guardrail_name]},
            },
        )
    ]

    wire: Final = _decode(collected)
    assert ORIGINAL_MARKER not in wire
    assert TOOL_ARGUMENTS_MARKER not in wire
    assert "See SAFE" in wire
    assert json.loads(
        "".join(
            json.loads(line[6:])["delta"]["partial_json"]
            for line in wire.splitlines()
            if line.startswith("data: ") and json.loads(line[6:]).get("delta", {}).get("type") == "input_json_delta"
        )
    ) == {"secret": "safe-arg"}


async def _responses_stream_without_a_text_position() -> AsyncGenerator[Mapping[str, object], None]:
    yield {"type": "response.output_text.delta", "delta": f"raw {ORIGINAL_MARKER}"}


@pytest.mark.asyncio
async def test_buffered_rewrite_mode_withholds_every_chunk_when_rewrite_is_undeliverable() -> None:
    guardrail: Final = _RewritingGuardrail(guardrail_name="buffered-undeliverable", event_hook="post_call")
    guardrail.streaming_buffer_until_moderated = True
    guardrail.streaming_transform_mode = "buffered_rewrite"

    stream: Final = UnifiedLLMGuardrails().async_post_call_streaming_iterator_hook(
        user_api_key_dict=UserAPIKeyAuth(api_key="test", request_route="/v1/responses"),
        response=_responses_stream_without_a_text_position(),
        request_data={
            "input": "hi",
            "guardrail_to_apply": guardrail,
            "metadata": {"guardrails": [guardrail.guardrail_name]},
        },
    )
    with pytest.raises(HTTPException) as failure:
        await anext(stream)
    assert failure.value.status_code == 500
    assert ORIGINAL_MARKER not in str(failure.value.detail)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("route", "stream"),
    [("/v1/messages", _anthropic_stream), ("/v1/responses", _responses_stream_without_a_text_position)],
    ids=["messages", "responses-text-without-a-position"],
)
async def test_buffered_stream_is_released_as_sent_when_the_guardrail_did_not_ask_for_rewrites(
    route: str, stream: Callable[[], AsyncGenerator[object, None]]
) -> None:
    guardrail: Final = _RewritingGuardrail(guardrail_name="buffered-block-only", event_hook="post_call")
    guardrail.streaming_buffer_until_moderated = True

    received: Final = [
        chunk
        async for chunk in UnifiedLLMGuardrails().async_post_call_streaming_iterator_hook(
            user_api_key_dict=UserAPIKeyAuth(api_key="test", request_route=route),
            response=stream(),
            request_data={
                "guardrail_to_apply": guardrail,
                "metadata": {"guardrails": [guardrail.guardrail_name]},
            },
        )
    ]

    assert received == [chunk async for chunk in stream()]
