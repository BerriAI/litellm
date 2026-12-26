"""
Claude signs each thinking block over the text written before it. Bedrock
Converse answers 400 "Invalid signature in thinking block" when a turn that
wrote thinking after text goes back with the thinking moved ahead of the text.
"""

import asyncio
import json
from typing import Final

import httpx
import pytest

from litellm.litellm_core_utils.prompt_templates.factory import (
    BedrockConverseMessagesProcessor,
    _bedrock_converse_messages_pt,
)
from litellm.llms.bedrock.chat.converse_transformation import AmazonConverseConfig
from litellm.llms.bedrock.chat.invoke_handler import AWSEventStreamDecoder
from litellm.types.utils import ModelResponse

MODEL: Final = "us.anthropic.claude-opus-5-6"
TOOL_CALLS: Final[list[dict[str, object]]] = [
    {"id": "call_1", "type": "function", "function": {"name": "get_weather", "arguments": "{}"}}
]


def _reasoning(text: str, signature: str) -> dict[str, object]:
    return {"reasoningContent": {"reasoningText": {"text": text, "signature": signature}}}


def _thinking(text: str, signature: str, **extra: int) -> dict[str, object]:
    return {"type": "thinking", "thinking": text, "signature": signature, **extra}


def _assistant_content(
    assistant_message: dict[str, object], use_async: bool, earlier_text: str | None = None, model: str = MODEL
) -> list[dict[str, object]]:
    messages: Final[list[dict[str, object]]] = [
        {"role": "user", "content": "hi"},
        *([{"role": "assistant", "content": earlier_text}] if earlier_text else []),
        {**assistant_message, "role": "assistant", "tool_calls": TOOL_CALLS},
        {"role": "tool", "tool_call_id": "call_1", "content": "18C"},
    ]
    converted: Final = (
        asyncio.run(
            BedrockConverseMessagesProcessor._bedrock_converse_messages_pt_async(messages, model, "bedrock_converse")
        )
        if use_async
        else _bedrock_converse_messages_pt(messages, model, "bedrock_converse")
    )
    return [block for block in converted[1]["content"] if "toolUse" not in block]


@pytest.mark.parametrize("use_async", [False, True])
def test_request_puts_thinking_back_where_text_offset_says(use_async: bool):
    content: Final = _assistant_content(
        {
            "content": "PlanAnswerEnd",
            "thinking_blocks": [
                _thinking("t0", "s0"),
                _thinking("t1", "s1", text_offset=4),
                _thinking("t2", "s2", text_offset=10),
            ],
        },
        use_async,
    )
    assert content == [
        _reasoning("t0", "s0"),
        {"text": "Plan"},
        _reasoning("t1", "s1"),
        {"text": "Answer"},
        _reasoning("t2", "s2"),
        {"text": "End"},
    ]


@pytest.mark.parametrize("use_async", [False, True])
def test_request_keeps_thinking_inside_list_content_in_place(use_async: bool):
    block: Final = _thinking("t1", "s1")
    content: Final = _assistant_content(
        {
            "content": [{"type": "text", "text": "Plan"}, block, {"type": "text", "text": "Answer"}],
            "thinking_blocks": [block],
        },
        use_async,
    )
    assert content == [{"text": "Plan"}, _reasoning("t1", "s1"), {"text": "Answer"}]


@pytest.mark.parametrize("use_async", [False, True])
def test_request_without_text_offset_still_sends_thinking_first(use_async: bool):
    content: Final = _assistant_content(
        {"content": "Answer", "thinking_blocks": [_thinking("t0", "s0"), _thinking("t1", "s1")]}, use_async
    )
    assert content == [_reasoning("t0", "s0"), _reasoning("t1", "s1"), {"text": "Answer"}]


@pytest.mark.parametrize("use_async", [False, True])
def test_request_keeps_thinking_after_the_text_of_an_earlier_assistant_message(use_async: bool):
    """The Responses API sends the turn back this way, with ``text_offset`` kept on the block."""
    content: Final = _assistant_content(
        {"content": "Answer", "thinking_blocks": [_thinking("t1", "s1", text_offset=0)]}, use_async, earlier_text="Plan"
    )
    assert content == [{"text": "Plan"}, _reasoning("t1", "s1"), {"text": "Answer"}]


@pytest.mark.parametrize("use_async", [False, True])
def test_request_keeps_thinking_after_earlier_text_when_a_front_proxy_forwarded_its_position(use_async: bool):
    """A front LiteLLM proxy moves ``text_offset`` off the block into ``thinking_text_offsets``."""
    content: Final = _assistant_content(
        {
            "content": "Answer",
            "thinking_blocks": [_thinking("t1", "s1")],
            "provider_specific_fields": {"thinking_text_offsets": [0]},
        },
        use_async,
        earlier_text="Plan",
    )
    assert content == [{"text": "Plan"}, _reasoning("t1", "s1"), {"text": "Answer"}]


@pytest.mark.parametrize("use_async", [False, True])
def test_request_sends_thinking_first_when_an_unrelated_assistant_message_comes_before_it(use_async: bool):
    content: Final = _assistant_content(
        {"content": "Answer", "thinking_blocks": [_thinking("t0", "s0")]}, use_async, earlier_text="Sure, on it."
    )
    assert content == [_reasoning("t0", "s0"), {"text": "Sure, on it."}, {"text": "Answer"}]


@pytest.mark.parametrize("use_async", [False, True])
def test_request_sends_list_content_thinking_first_when_an_unrelated_assistant_message_comes_before_it(
    use_async: bool,
):
    content: Final = _assistant_content(
        {"content": [_thinking("t0", "s0"), {"type": "text", "text": "Answer"}]}, use_async, earlier_text="Sure, on it."
    )
    assert content == [_reasoning("t0", "s0"), {"text": "Sure, on it."}, {"text": "Answer"}]


@pytest.mark.parametrize("use_async", [False, True])
def test_request_keeps_a_cache_point_on_the_text_written_before_thinking(use_async: bool):
    """Bedrock answers 400 "Cache point cannot be inserted after reasoning block" otherwise."""
    content: Final = _assistant_content(
        {
            "content": [
                {"type": "text", "text": "Plan", "cache_control": {"type": "ephemeral"}},
                _thinking("t1", "s1"),
            ]
        },
        use_async,
        model="us.anthropic.claude-sonnet-4-5-20250929-v1:0",
    )
    assert content == [{"text": "Plan"}, {"cachePoint": {"type": "default"}}, _reasoning("t1", "s1")]


@pytest.mark.parametrize("use_async", [False, True])
def test_request_to_a_model_without_signed_thinking_still_sends_thinking_first(use_async: bool):
    content: Final = _assistant_content(
        {"content": "PlanAnswer", "thinking_blocks": [{"type": "thinking", "thinking": "t1", "text_offset": 4}]},
        use_async,
        model="us.amazon.nova-pro-v1:0",
    )
    assert content == [{"text": "t1"}, {"text": "PlanAnswer"}]


def test_response_marks_thinking_written_after_text():
    response: Final = {
        "output": {
            "message": {
                "role": "assistant",
                "content": [
                    _reasoning("t0", "s0"),
                    {"text": "Plan"},
                    _reasoning("t1", "s1"),
                    {"text": "Answer"},
                    {"reasoningContent": {"redactedContent": "cmVkYWN0ZWQ="}},
                    {"toolUse": {"toolUseId": "call_1", "name": "get_weather", "input": {}}},
                ],
            }
        }
    }
    config: Final = AmazonConverseConfig()
    blocks: Final = config._written_after_text(
        config._transform_thinking_blocks(
            [
                block["reasoningContent"]
                for block in response["output"]["message"]["content"]
                if "reasoningContent" in block
            ]
        ),
        response["output"]["message"]["content"],
    )
    assert [block.get("text_offset") for block in blocks] == [None, 4, 10]
    assert [block["type"] for block in blocks] == ["thinking", "thinking", "redacted_thinking"]


def test_stream_marks_first_fragment_of_thinking_written_after_text():
    decoder: Final = AWSEventStreamDecoder(model=MODEL)
    events: Final = [
        {"contentBlockIndex": 0, "delta": {"reasoningContent": {"text": "t0"}}},
        {"contentBlockIndex": 0, "delta": {"reasoningContent": {"signature": "s0"}}},
        {"contentBlockIndex": 1, "delta": {"text": "Plan"}},
        {"contentBlockIndex": 2, "delta": {"reasoningContent": {"text": "t1"}}},
        {"contentBlockIndex": 2, "delta": {"reasoningContent": {"signature": "s1"}}},
        {"contentBlockIndex": 3, "delta": {"text": "Answer"}},
        {"contentBlockIndex": 4, "start": {"reasoningContent": {"redactedContent": "cmVkYWN0ZWQ="}}},
    ]
    offsets: Final = [
        block.get("text_offset")
        for event in events
        for block in decoder.converse_chunk_parser(event).choices[0].delta.get("thinking_blocks") or ()
    ]
    assert offsets == [None, None, 4, None, 10]


def test_stream_marks_the_first_fragment_with_content_when_thinking_opens_with_an_empty_piece():
    decoder: Final = AWSEventStreamDecoder(model=MODEL)
    events: Final = [
        {"contentBlockIndex": 0, "delta": {"text": "Plan"}},
        {"contentBlockIndex": 1, "delta": {"reasoningContent": {"text": ""}}},
        {"contentBlockIndex": 1, "delta": {"reasoningContent": {"text": "t1"}}},
        {"contentBlockIndex": 1, "delta": {"reasoningContent": {"signature": "s1"}}},
    ]
    fragments: Final = [
        (block["thinking"], block.get("text_offset"))
        for event in events
        for block in decoder.converse_chunk_parser(event).choices[0].delta.get("thinking_blocks") or ()
    ]
    assert fragments == [("", None), ("t1", 4), ("", None)]


def test_json_answer_drops_offsets_measured_on_the_text_it_replaced():
    answer: Final = {"answer": "Linz", "confidence": "low"}
    response_json: Final = {
        "metrics": {"latencyMs": 100},
        "output": {
            "message": {
                "role": "assistant",
                "content": [
                    _reasoning("t0", "s0"),
                    {"text": "My plan"},
                    _reasoning("t1", "s1"),
                    {"toolUse": {"toolUseId": "tooluse_001", "name": "json_tool_call", "input": answer}},
                ],
            }
        },
        "stopReason": "tool_use",
        "usage": {"inputTokens": 50, "outputTokens": 20, "totalTokens": 70},
    }
    message: Final = (
        AmazonConverseConfig()
        ._transform_response(
            model=MODEL,
            response=httpx.Response(200, json=response_json),
            model_response=ModelResponse(),
            stream=False,
            logging_obj=None,
            optional_params={
                "json_mode": True,
                "tools": [
                    {
                        "type": "function",
                        "function": {
                            "name": "json_tool_call",
                            "parameters": {"type": "object", "additionalProperties": True, "properties": {}},
                        },
                    }
                ],
            },
            api_key=None,
            data={},
            messages=[],
            encoding=None,
        )
        .choices[0]
        .message
    )
    assert json.loads(message.content) == answer
    assert message.thinking_blocks == [_thinking("t0", "s0"), _thinking("t1", "s1")]
