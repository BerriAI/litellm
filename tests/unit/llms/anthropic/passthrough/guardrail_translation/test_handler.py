"""Regression tests for Anthropic /v1/messages passthrough guardrails.

Issue 42476: native Anthropic passthrough streams skipped post-call restore, so
``output_parse_pii`` left masked placeholders in ``text_delta`` events. A
placeholder is often split across deltas, so restore has to run on the assembled
block text.
"""

import json
from datetime import datetime
from typing import Final, Literal
from unittest.mock import AsyncMock, MagicMock

import pytest

from litellm.integrations.custom_guardrail import CustomGuardrail
from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj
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
        return {**inputs, "texts": [text.replace(_PLACEHOLDER, _RESTORED_NAME) for text in texts]}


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


def _assembled_delta_text(stream_bytes: bytes) -> str:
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
        delta: object = payload.get("delta")
        if isinstance(delta, dict) and delta.get("type") == "text_delta" and isinstance(delta.get("text"), str):
            texts.append(delta["text"])
    return "".join(texts)


def _passthrough_request() -> dict[str, object]:
    logging_obj: Final = LiteLLMLoggingObj(
        model="claude-haiku-4-5",
        messages=[],
        stream=True,
        call_type="allm_passthrough_route",
        start_time=datetime(2026, 1, 1),
        litellm_call_id="call-42476",
        function_id="fn-42476",
    )
    return {
        "model": "claude-haiku-4-5",
        "custom_llm_provider": "anthropic",
        "endpoint": "/v1/messages",
        "data": {
            "model": "claude-haiku-4-5",
            "max_tokens": 120,
            "stream": True,
            "messages": [{"role": "user", "content": "Repeat this sentence exactly."}],
        },
        "litellm_logging_obj": logging_obj,
    }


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


@pytest.mark.asyncio
@pytest.mark.parametrize("newline", ["\n", "\r\n"])
async def test_split_placeholder_is_restored_in_anthropic_passthrough_stream(newline: str) -> None:
    stream_bytes: Final = _messages_stream(newline=newline)
    assert _assembled_delta_text(stream_bytes) == _MASKED_SENTENCE

    async def mock_hook(data: dict, user_api_key_dict: object, response: object) -> object:
        if isinstance(response, dict):
            content: object = response.get("content")
            if isinstance(content, list):
                return {
                    **response,
                    "content": [
                        {**block, "text": str(block.get("text", "")).replace(_PLACEHOLDER, _RESTORED_NAME)}
                        if isinstance(block, dict)
                        else block
                        for block in content
                    ],
                }
        return response

    proxy_logging_obj: Final = MagicMock()
    proxy_logging_obj.post_call_success_hook = AsyncMock(side_effect=mock_hook)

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
