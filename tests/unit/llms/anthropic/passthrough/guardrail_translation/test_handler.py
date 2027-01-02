"""Regression tests for Anthropic /v1/messages passthrough guardrails.

Issue 42476: buffered Anthropic Messages streams must restore placeholders split
across ``text_delta`` events, keep thinking/tool_use blocks intact, and still
run post-call hooks when the SSE cannot be assembled.
"""

import json
from datetime import datetime
from typing import Final, Literal
from unittest.mock import AsyncMock, MagicMock

import pytest

from litellm.integrations.custom_guardrail import CustomGuardrail
from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj
from litellm.llms.anthropic.passthrough.guardrail_translation.handler import AnthropicPassthroughGuardrailHandler
from litellm.llms.pass_through.guardrail_translation.handler import LlmPassthroughRouteHandler
from litellm.types.utils import GenericGuardrailAPIInputs

_PLACEHOLDER: Final = "<PERSON_1>"
_RESTORED_NAME: Final = "John Smith"
_MASKED_SENTENCE: Final = f"My colleague {_PLACEHOLDER} ships software."
_RESTORED_SENTENCE: Final = f"My colleague {_RESTORED_NAME} ships software."


class _UnmaskingGuardrail(CustomGuardrail):
    def __init__(self) -> None:
        super().__init__(guardrail_name="pii-unmask", default_on=True)
        self.output_parse_pii = True

    async def apply_guardrail(
        self,
        inputs: GenericGuardrailAPIInputs,
        request_data: dict,
        input_type: Literal["request", "response"],
        logging_obj: LiteLLMLoggingObj | None = None,
    ) -> GenericGuardrailAPIInputs:
        texts: Final = inputs.get("texts", [])
        rewritten: Final = [
            text.replace(_PLACEHOLDER, _RESTORED_NAME).replace("Repeat this sentence exactly.", "rewritten-top-level")
            for text in texts
        ]
        return {**inputs, "texts": rewritten}


def _sse_event(event: dict[str, object], newline: str = "\n") -> bytes:
    payload: Final = json.dumps(event, separators=(",", ":"))
    return f"event: {event['type']}{newline}data: {payload}{newline}{newline}".encode()


def _messages_stream(
    *, newline: str = "\n", deltas: tuple[str, ...] = ("My colleague <PERSON", "_1> ships software.")
) -> bytes:
    events: Final = (
        {
            "type": "message_start",
            "message": {
                "id": "msg_1",
                "type": "message",
                "role": "assistant",
                "content": [],
                "model": "claude-haiku-4-5",
                "stop_reason": None,
                "usage": {"input_tokens": 8, "output_tokens": 0},
            },
        },
        {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
        *(
            {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": delta}}
            for delta in deltas
        ),
        {"type": "content_block_stop", "index": 0},
        {
            "type": "message_delta",
            "delta": {"stop_reason": "end_turn", "stop_sequence": None},
            "usage": {"output_tokens": 12},
        },
        {"type": "message_stop"},
    )
    return b"".join(_sse_event(event, newline=newline) for event in events)


def _assembled_delta_text(stream_bytes: bytes, index: int | None = None) -> str:
    texts: list[str] = []
    for raw_event in stream_bytes.decode("utf-8").replace("\r\n", "\n").split("\n\n"):
        data_line: str | None = next(
            (line[5:].strip() for line in raw_event.split("\n") if line.startswith("data:")), None
        )
        if data_line is None:
            continue
        payload: object = json.loads(data_line)
        if not isinstance(payload, dict) or payload.get("type") != "content_block_delta":
            continue
        if index is not None and payload.get("index") != index:
            continue
        delta: object = payload.get("delta")
        if isinstance(delta, dict) and delta.get("type") == "text_delta" and isinstance(delta.get("text"), str):
            texts.append(delta["text"])
    return "".join(texts)


def _passthrough_request(*, nested: bool = True) -> dict[str, object]:
    logging_obj: Final = LiteLLMLoggingObj(
        model="claude-haiku-4-5",
        messages=[],
        stream=True,
        call_type="allm_passthrough_route",
        start_time=datetime(2026, 1, 1),
        litellm_call_id="call-42476",
        function_id="fn-42476",
    )
    body: Final = {
        "model": "claude-haiku-4-5",
        "max_tokens": 120,
        "stream": True,
        "messages": [{"role": "user", "content": "Repeat this sentence exactly."}],
        "system": "You are helpful.",
    }
    request: dict[str, object] = {
        "model": "claude-haiku-4-5",
        "custom_llm_provider": "anthropic",
        "endpoint": "/v1/messages",
        "litellm_logging_obj": logging_obj,
    }
    if nested:
        request["data"] = body
        return request
    return {**request, **body}


async def _restore_hook(data: dict, user_api_key_dict: object, response: object) -> object:
    if isinstance(response, dict):
        content: object = response.get("content")
        if isinstance(content, list):
            rewritten: list[object] = []
            for block in content:
                if isinstance(block, dict) and block.get("type") == "text":
                    rewritten.append(
                        {**block, "text": str(block.get("text", "")).replace(_PLACEHOLDER, _RESTORED_NAME)}
                    )
                elif isinstance(block, dict) and block.get("type") == "tool_use":
                    tool_input: object = block.get("input")
                    if isinstance(tool_input, dict):
                        rewritten.append(
                            {
                                **block,
                                "input": {
                                    key: value.replace(_PLACEHOLDER, _RESTORED_NAME)
                                    if isinstance(value, str)
                                    else value
                                    for key, value in tool_input.items()
                                },
                            }
                        )
                    else:
                        rewritten.append(block)
                else:
                    rewritten.append(block)
            return {**response, "content": rewritten}
    return response


@pytest.mark.parametrize("endpoint", ["/v1/messages", "v1/messages"])
def test_anthropic_messages_passthrough_stream_can_be_de_anonymized(endpoint: str) -> None:
    assert (
        LlmPassthroughRouteHandler.supports_event_stream_de_anonymization(
            "anthropic", endpoint, "claude-haiku-4-5", {"stream": True}
        )
        is True
    )


@pytest.mark.parametrize("endpoint", ["/v1/messages/count_tokens", "v1/messages/batches", "v1/complete"])
def test_non_messages_anthropic_endpoints_are_not_de_anonymized(endpoint: str) -> None:
    assert (
        LlmPassthroughRouteHandler.supports_event_stream_de_anonymization(
            "anthropic", endpoint, "claude-haiku-4-5", {"stream": True}
        )
        is False
    )


def test_event_stream_content_type_is_case_insensitive() -> None:
    assert AnthropicPassthroughGuardrailHandler.is_event_stream_content_type("Text/Event-Stream; charset=utf-8")


@pytest.mark.asyncio
@pytest.mark.parametrize("newline", ["\n", "\r\n"])
async def test_split_placeholder_is_restored_in_anthropic_passthrough_stream(newline: str) -> None:
    stream_bytes: Final = _messages_stream(newline=newline)
    assert _assembled_delta_text(stream_bytes) == _MASKED_SENTENCE

    proxy_logging_obj: Final = MagicMock()
    proxy_logging_obj.post_call_success_hook = AsyncMock(side_effect=_restore_hook)

    restored: Final = await LlmPassthroughRouteHandler.de_anonymize_event_stream(
        body_bytes=stream_bytes,
        proxy_logging_obj=proxy_logging_obj,
        user_api_key_dict=MagicMock(),
        data=_passthrough_request(),
    )

    proxy_logging_obj.post_call_success_hook.assert_awaited()
    assert _assembled_delta_text(restored) == _RESTORED_SENTENCE
    assert _PLACEHOLDER not in restored.decode("utf-8")


@pytest.mark.asyncio
async def test_thinking_and_tool_use_blocks_are_not_rewritten_as_text() -> None:
    events: Final = (
        {
            "type": "message_start",
            "message": {
                "id": "msg_1",
                "type": "message",
                "role": "assistant",
                "content": [],
                "model": "claude-haiku-4-5",
                "stop_reason": None,
                "usage": {"input_tokens": 8, "output_tokens": 0},
            },
        },
        {"type": "content_block_start", "index": 0, "content_block": {"type": "thinking", "thinking": ""}},
        {
            "type": "content_block_delta",
            "index": 0,
            "delta": {"type": "thinking_delta", "thinking": "considering"},
        },
        {"type": "content_block_stop", "index": 0},
        {"type": "content_block_start", "index": 1, "content_block": {"type": "text", "text": ""}},
        {"type": "content_block_delta", "index": 1, "delta": {"type": "text_delta", "text": "Hello <PERSON"}},
        {"type": "content_block_delta", "index": 1, "delta": {"type": "text_delta", "text": "_1>"}},
        {"type": "content_block_stop", "index": 1},
        {
            "type": "content_block_start",
            "index": 2,
            "content_block": {"type": "tool_use", "id": "tool_1", "name": "lookup", "input": {}},
        },
        {
            "type": "content_block_delta",
            "index": 2,
            "delta": {"type": "input_json_delta", "partial_json": '{"q":"<PERSON_1>"}'},
        },
        {"type": "content_block_stop", "index": 2},
        {"type": "content_block_start", "index": 3, "content_block": {"type": "text", "text": ""}},
        {"type": "content_block_delta", "index": 3, "delta": {"type": "text_delta", "text": "Done <PERSON_1>"}},
        {"type": "content_block_stop", "index": 3},
        {"type": "message_stop"},
    )
    stream_bytes: Final = b"".join(_sse_event(event) for event in events)
    proxy_logging_obj: Final = MagicMock()
    proxy_logging_obj.post_call_success_hook = AsyncMock(side_effect=_restore_hook)

    restored: Final = await LlmPassthroughRouteHandler.de_anonymize_event_stream(
        body_bytes=stream_bytes,
        proxy_logging_obj=proxy_logging_obj,
        user_api_key_dict=MagicMock(),
        data=_passthrough_request(),
    )
    decoded: Final = restored.decode("utf-8")

    assert "considering" in decoded
    assert _assembled_delta_text(restored, index=1) == f"Hello {_RESTORED_NAME}"
    assert _assembled_delta_text(restored, index=3) == f"Done {_RESTORED_NAME}"
    assert _RESTORED_NAME in decoded
    assert '"type": "thinking_delta"' in decoded or '"type":"thinking_delta"' in decoded
    assert "considering" in decoded
    assert '"type": "text_delta"' in decoded or '"type":"text_delta"' in decoded


@pytest.mark.asyncio
async def test_thinking_rewrite_does_not_emit_text_delta() -> None:
    events: Final = (
        {
            "type": "message_start",
            "message": {
                "id": "msg_1",
                "type": "message",
                "role": "assistant",
                "content": [],
                "model": "claude-haiku-4-5",
                "stop_reason": None,
                "usage": {"input_tokens": 8, "output_tokens": 0},
            },
        },
        {"type": "content_block_start", "index": 0, "content_block": {"type": "thinking", "thinking": ""}},
        {
            "type": "content_block_delta",
            "index": 0,
            "delta": {"type": "thinking_delta", "thinking": "considering"},
        },
        {"type": "content_block_stop", "index": 0},
        {"type": "content_block_start", "index": 1, "content_block": {"type": "text", "text": ""}},
        {"type": "content_block_delta", "index": 1, "delta": {"type": "text_delta", "text": "Hello <PERSON_1>"}},
        {"type": "content_block_stop", "index": 1},
        {"type": "message_stop"},
    )
    stream_bytes: Final = b"".join(_sse_event(event) for event in events)

    async def rewrite_thinking(data: dict, user_api_key_dict: object, response: object) -> object:
        restored: Final = await _restore_hook(data, user_api_key_dict, response)
        if isinstance(restored, dict) and isinstance(restored.get("content"), list):
            content: Final = [
                {**block, "thinking": "rewritten-thinking"}
                if isinstance(block, dict) and block.get("type") == "thinking"
                else block
                for block in restored["content"]
            ]
            return {**restored, "content": content}
        return restored

    proxy_logging_obj: Final = MagicMock()
    proxy_logging_obj.post_call_success_hook = AsyncMock(side_effect=rewrite_thinking)

    restored: Final = await AnthropicPassthroughGuardrailHandler.de_anonymize_event_stream(
        body_bytes=stream_bytes,
        proxy_logging_obj=proxy_logging_obj,
        user_api_key_dict=MagicMock(),
        data=_passthrough_request(),
    )
    decoded: Final = restored.decode("utf-8")

    assert "considering" in decoded
    assert "rewritten-thinking" not in decoded
    assert '"thinking_delta"' in decoded.replace(" ", "")
    assert _assembled_delta_text(restored, index=1) == f"Hello {_RESTORED_NAME}"


@pytest.mark.asyncio
async def test_mismatched_post_call_shape_still_restores_from_request_tokens() -> None:
    events: Final = (
        {
            "type": "message_start",
            "message": {
                "id": "msg_1",
                "type": "message",
                "role": "assistant",
                "content": [],
                "model": "claude-haiku-4-5",
                "stop_reason": None,
                "usage": {"input_tokens": 8, "output_tokens": 0},
            },
        },
        {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
        {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "Ask <PERSON_1> first."}},
        {"type": "content_block_stop", "index": 0},
        {"type": "content_block_start", "index": 1, "content_block": {"type": "text", "text": ""}},
        {"type": "content_block_delta", "index": 1, "delta": {"type": "text_delta", "text": "Then <PERSON_1>."}},
        {"type": "content_block_stop", "index": 1},
        {"type": "message_stop"},
    )
    stream_bytes: Final = b"".join(_sse_event(event) for event in events)

    async def merged_openai_shape(data: dict, user_api_key_dict: object, response: object) -> object:
        from litellm.types.utils import Choices, Message, ModelResponse

        return ModelResponse(choices=[Choices(message=Message(content=_RESTORED_SENTENCE))])

    proxy_logging_obj: Final = MagicMock()
    proxy_logging_obj.post_call_success_hook = AsyncMock(side_effect=merged_openai_shape)
    request_data: Final = {**_passthrough_request(), "metadata": {"pii_tokens": {_PLACEHOLDER: _RESTORED_NAME}}}

    restored: Final = await AnthropicPassthroughGuardrailHandler.de_anonymize_event_stream(
        body_bytes=stream_bytes,
        proxy_logging_obj=proxy_logging_obj,
        user_api_key_dict=MagicMock(),
        data=request_data,
    )

    proxy_logging_obj.post_call_success_hook.assert_awaited()
    assert _assembled_delta_text(restored, index=0) == f"Ask {_RESTORED_NAME} first."
    assert _assembled_delta_text(restored, index=1) == f"Then {_RESTORED_NAME}."
    assert _PLACEHOLDER not in restored.decode("utf-8")


@pytest.mark.asyncio
async def test_post_call_text_block_count_mismatch_falls_back_to_request_tokens() -> None:
    stream_bytes: Final = _messages_stream(deltas=(_MASKED_SENTENCE,))

    async def split_text_hook(data: dict, user_api_key_dict: object, response: object) -> object:
        return {
            "id": "msg_1",
            "type": "message",
            "role": "assistant",
            "content": [
                {"type": "text", "text": f"My colleague {_RESTORED_NAME}"},
                {"type": "text", "text": " ships software."},
            ],
        }

    proxy_logging_obj: Final = MagicMock()
    proxy_logging_obj.post_call_success_hook = AsyncMock(side_effect=split_text_hook)
    request_data: Final = {**_passthrough_request(), "metadata": {"pii_tokens": {_PLACEHOLDER: _RESTORED_NAME}}}

    restored: Final = await AnthropicPassthroughGuardrailHandler.de_anonymize_event_stream(
        body_bytes=stream_bytes,
        proxy_logging_obj=proxy_logging_obj,
        user_api_key_dict=MagicMock(),
        data=request_data,
    )

    assert _assembled_delta_text(restored) == _RESTORED_SENTENCE
    assert _PLACEHOLDER not in restored.decode("utf-8")


@pytest.mark.asyncio
async def test_unassembled_stream_still_runs_post_call_success_hook() -> None:
    stream_bytes: Final = b'event: error\ndata: {"type":"error","error":{"message":"boom"}}\n\n'
    proxy_logging_obj: Final = MagicMock()
    proxy_logging_obj.post_call_success_hook = AsyncMock(side_effect=_restore_hook)

    restored: Final = await AnthropicPassthroughGuardrailHandler.de_anonymize_event_stream(
        body_bytes=stream_bytes,
        proxy_logging_obj=proxy_logging_obj,
        user_api_key_dict=MagicMock(),
        data=_passthrough_request(),
    )

    proxy_logging_obj.post_call_success_hook.assert_awaited()
    assert restored == stream_bytes


@pytest.mark.asyncio
async def test_blocking_post_call_hook_is_not_swallowed_when_sse_cannot_be_assembled() -> None:
    async def blocking_hook(data: dict, user_api_key_dict: object, response: object) -> object:
        raise RuntimeError("blocked")

    proxy_logging_obj: Final = MagicMock()
    proxy_logging_obj.post_call_success_hook = AsyncMock(side_effect=blocking_hook)

    with pytest.raises(RuntimeError, match="blocked"):
        await AnthropicPassthroughGuardrailHandler.de_anonymize_event_stream(
            body_bytes=b"not-sse",
            proxy_logging_obj=proxy_logging_obj,
            user_api_key_dict=MagicMock(),
            data=_passthrough_request(),
        )


@pytest.mark.asyncio
async def test_non_text_sse_events_pass_through_when_nothing_is_rewritten() -> None:
    stream_bytes: Final = _messages_stream(deltas=("Hello", " world"))

    async def mock_hook(data: dict, user_api_key_dict: object, response: object) -> object:
        return response

    proxy_logging_obj: Final = MagicMock()
    proxy_logging_obj.post_call_success_hook = AsyncMock(side_effect=mock_hook)

    restored: Final = await LlmPassthroughRouteHandler.de_anonymize_event_stream(
        body_bytes=stream_bytes,
        proxy_logging_obj=proxy_logging_obj,
        user_api_key_dict=MagicMock(),
        data=_passthrough_request(),
    )

    assert b"message_start" in restored
    assert b"message_stop" in restored
    assert _assembled_delta_text(restored) == "Hello world"


@pytest.mark.asyncio
async def test_non_streaming_anthropic_passthrough_output_restores_placeholders() -> None:
    response: Final = {
        "id": "msg_1",
        "type": "message",
        "role": "assistant",
        "model": "claude-haiku-4-5",
        "content": [{"type": "text", "text": _MASKED_SENTENCE}],
        "stop_reason": "end_turn",
    }

    processed: Final = await LlmPassthroughRouteHandler().process_output_response(
        response=response,
        guardrail_to_apply=_UnmaskingGuardrail(),
        request_data=_passthrough_request(),
    )

    assert isinstance(processed, dict)
    content: Final = processed.get("content")
    assert isinstance(content, list)
    first_block: Final = content[0]
    assert isinstance(first_block, dict)
    assert first_block.get("text") == _RESTORED_SENTENCE


@pytest.mark.asyncio
async def test_anthropic_passthrough_input_scans_message_text() -> None:
    recorded: list[str] = []

    class _RecordingGuardrail(CustomGuardrail):
        def __init__(self) -> None:
            super().__init__(guardrail_name="recorder")

        async def apply_guardrail(
            self,
            inputs: GenericGuardrailAPIInputs,
            request_data: dict,
            input_type: Literal["request", "response"],
            logging_obj: LiteLLMLoggingObj | None = None,
        ) -> GenericGuardrailAPIInputs:
            recorded.extend(inputs.get("texts", []))
            return inputs

    request_data: Final = _passthrough_request()
    await LlmPassthroughRouteHandler().process_input_messages(
        data=request_data,
        guardrail_to_apply=_RecordingGuardrail(),
    )

    assert any("Repeat this sentence exactly." in text for text in recorded)


@pytest.mark.asyncio
async def test_top_level_input_mutations_are_kept_on_the_request() -> None:
    request_data: Final = _passthrough_request(nested=False)
    await AnthropicPassthroughGuardrailHandler().process_input_messages(
        data=request_data,
        guardrail_to_apply=_UnmaskingGuardrail(),
    )

    messages: Final = request_data.get("messages")
    assert isinstance(messages, list)
    first: Final = messages[0]
    assert isinstance(first, dict)
    assert first.get("content") == "rewritten-top-level"


@pytest.mark.asyncio
async def test_nested_input_rewrites_from_request_data_are_copied_back_to_the_body() -> None:
    class _RewritingGuardrail(CustomGuardrail):
        def __init__(self) -> None:
            super().__init__(guardrail_name="rewriter")

        async def apply_guardrail(
            self,
            inputs: GenericGuardrailAPIInputs,
            request_data: dict,
            input_type: Literal["request", "response"],
            logging_obj: LiteLLMLoggingObj | None = None,
        ) -> GenericGuardrailAPIInputs:
            request_data["system"] = "rewritten-system"
            request_data["messages"] = [{"role": "user", "content": "rewritten"}]
            return inputs

    request_data: Final = _passthrough_request()
    await AnthropicPassthroughGuardrailHandler().process_input_messages(
        data=request_data,
        guardrail_to_apply=_RewritingGuardrail(),
    )

    body: Final = request_data.get("data")
    assert isinstance(body, dict)
    assert body.get("system") == "rewritten-system"
    assert body.get("messages") == [{"role": "user", "content": "rewritten"}]
