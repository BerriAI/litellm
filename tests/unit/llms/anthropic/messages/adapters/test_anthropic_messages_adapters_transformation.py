import base64
import functools
import json
import logging
import re
from collections.abc import Mapping, Sequence
from contextlib import nullcontext
from types import MappingProxyType
from typing import Any, Final, cast

import httpx
import pytest
import respx

import litellm
from litellm.constants import (
    DEFAULT_REASONING_EFFORT_HIGH_THINKING_BUDGET,
    DEFAULT_REASONING_EFFORT_LOW_THINKING_BUDGET,
    DEFAULT_REASONING_EFFORT_MEDIUM_THINKING_BUDGET,
)
from litellm.integrations.custom_logger import CustomLogger
from litellm.litellm_core_utils.prompt_templates.common_utils import (
    TOOL_RESULT_IMAGE_PLACEHOLDER,
    TOOL_RESULT_MEDIA_BOUNDARY,
    TOOL_RESULT_MEDIA_PLACEHOLDER,
)
from litellm.litellm_core_utils.prompt_templates.factory import (
    THOUGHT_SIGNATURE_SEPARATOR,
    _bedrock_converse_messages_pt,
)
from litellm.litellm_core_utils.prompt_templates.reasoning_utils import (
    encrypted_reasoning_signature,
)
from litellm.litellm_core_utils.reasoning_effort_utils import reasoning_effort_level
from litellm.litellm_core_utils.tool_fields import OPENAI_MAX_TOOL_NAME_LENGTH
from litellm.llms.anthropic.messages.adapters.handler import (
    LiteLLMMessagesToCompletionTransformationHandler,
)
from litellm.llms.anthropic.messages.adapters.transformation import AnthropicAdapter, LiteLLMAnthropicMessagesAdapter, truncate_tool_name
from litellm.llms.anthropic.messages.native.mid_conversation_system import (
    CONVERTED_SYSTEM_NOTE,
)
from litellm.llms.azure_ai.chat.transformation import AzureAIStudioConfig
from litellm.llms.openai.chat.gpt_transformation import OpenAIGPTConfig
from litellm.types.llms.anthropic import (
    AnthopicMessagesAssistantMessageParam,
    AnthropicMessagesRequest,
    AnthropicMessagesUserMessageParam,
)
from litellm.types.llms.openai import ChatCompletionAssistantToolCall
from litellm.types.utils import (
    ChatCompletionDeltaToolCall,
    Choices,
    Delta,
    Function,
    Message,
    ModelResponse,
    ModelResponseStream,
    StreamingChoices,
    Usage,
)
from litellm.utils import remove_additional_properties, remove_strict_from_schema


def test_translate_openai_response_to_anthropic_empty_choices() -> None:
    response: Final = ModelResponse(
        id="chatcmpl-empty",
        model="gemini-3.5-flash",
        choices=[],
        usage=Usage(prompt_tokens=10, completion_tokens=0, total_tokens=10),
    )

    result: Final = LiteLLMAnthropicMessagesAdapter().translate_openai_response_to_anthropic(response)

    assert result["content"] == []
    assert result["stop_reason"] == "end_turn"
    assert result["usage"]["input_tokens"] == 10


@pytest.mark.parametrize(
    "text,count,expected_stop",
    [
        ("", 1, "compaction"),
        (None, 1, "compaction"),
        ("Answer", 1, "max_tokens"),
        (" ", 1, "max_tokens"),
        ("", 2, "max_tokens"),
        ("", 0, "max_tokens"),
    ],
)
def test_native_compaction_response_roundtrip(text: str | None, count: int, expected_stop: str) -> None:
    block: Final = {"type": "compaction", "content": "Exact summary", "signature": "opaque-signature"}
    message: Final = Message(content=text, provider_specific_fields={"compaction_blocks": [block] * count})
    response: Final = ModelResponse(choices=[Choices(message=message, finish_reason="length")], usage=Usage())
    result: Final = LiteLLMAnthropicMessagesAdapter().translate_openai_response_to_anthropic(response)
    expected_text: Final = [{"type": "text", "text": text}] if text is not None and (text != "" or not count) else []
    assert result["content"] == [*([block] * count), *expected_text]
    assert result["stop_reason"] == expected_stop


_SERVER_AND_CLIENT_TOOL_TURN: Final[tuple[dict[str, object], ...]] = (
    {
        "type": "server_tool_use",
        "id": "srvtoolu_01Fetch",
        "name": "web_fetch",
        "input": {"url": "https://example.com/"},
    },
    {
        "type": "web_fetch_tool_result",
        "tool_use_id": "srvtoolu_01Fetch",
        "content": {"type": "web_fetch_result", "url": "https://example.com/"},
    },
    {"type": "server_tool_use", "id": "srvtoolu_02Search", "name": "web_search", "input": {"query": "Paris"}},
    {"type": "text", "text": "The page is titled Example."},
    {"type": "tool_use", "id": "toolu_01Weather", "name": "get_weather", "input": {"city": "Paris"}},
)


def test_claude_server_tool_blocks_survive_the_round_trip_through_chat_completions() -> None:
    from unittest.mock import MagicMock

    from litellm.llms.anthropic.chat.transformation import AnthropicConfig

    anthropic_response: Final = {
        "id": "msg_01Fetch",
        "type": "message",
        "role": "assistant",
        "model": "claude-sonnet-5-5",
        "content": list(_SERVER_AND_CLIENT_TOOL_TURN),
        "stop_reason": "tool_use",
        "stop_sequence": None,
        "usage": {"input_tokens": 100, "output_tokens": 50},
    }
    raw_response: Final = MagicMock(spec=httpx.Response)
    raw_response.json.return_value = anthropic_response
    raw_response.status_code = 200
    raw_response.headers = {}
    chat_response: Final = AnthropicConfig().transform_parsed_response(
        completion_response=anthropic_response,
        raw_response=raw_response,
        model_response=ModelResponse(),
        json_mode=False,
        prefix_prompt=None,
    )

    result: Final = LiteLLMAnthropicMessagesAdapter().translate_openai_response_to_anthropic(chat_response)

    assert [(block["type"], block.get("id") or block.get("tool_use_id")) for block in result["content"]] == [
        (block["type"], block.get("id") or block.get("tool_use_id")) for block in _SERVER_AND_CLIENT_TOOL_TURN
    ]
    assert result["stop_reason"] == "tool_use"


def test_translate_chat_refusal_to_anthropic_response():
    response = ModelResponse(
        id="chatcmpl-refusal",
        model="openai-model",
        choices=[
            Choices(
                index=0,
                finish_reason="stop",
                message=Message(content=None, role="assistant", refusal="I cannot fulfill this request."),
            )
        ],
        usage=Usage(prompt_tokens=1, completion_tokens=1, total_tokens=2),
    )

    result = LiteLLMAnthropicMessagesAdapter().translate_openai_response_to_anthropic(response)

    assert result["content"] == [{"type": "text", "text": "I cannot fulfill this request."}]
    assert result["stop_reason"] == "refusal"
    assert result.get("stop_details") == {
        "type": "refusal",
        "category": None,
        "explanation": "I cannot fulfill this request.",
    }


def test_translate_chat_length_takes_precedence_over_refusal():
    response = ModelResponse(
        id="chatcmpl-partial-refusal",
        model="openai-model",
        choices=[
            Choices(
                index=0,
                finish_reason="length",
                message=Message(content=None, role="assistant", refusal="Partial refusal"),
            )
        ],
        usage=Usage(prompt_tokens=1, completion_tokens=1, total_tokens=2),
    )

    result = LiteLLMAnthropicMessagesAdapter().translate_openai_response_to_anthropic(response)

    assert result["stop_reason"] == "max_tokens"
    assert result.get("stop_details") is None


@pytest.mark.parametrize(
    ("provider_specific_fields", "expected_stop_reason"),
    [({"stop_reason": "pause_turn"}, "pause_turn"), (None, "max_tokens")],
    ids=["paused_claude_turn", "truncated_turn"],
)
def test_translate_chat_length_keeps_a_paused_claude_turn_unfinished(
    provider_specific_fields: dict[str, object] | None, expected_stop_reason: str
):
    """A paused Claude turn reaches chat as ``length``, which a /v1/messages client would read as a cut-off reply."""
    message: Final = Message(content="Searching", role="assistant", provider_specific_fields=provider_specific_fields)
    response: Final = ModelResponse(choices=[Choices(index=0, finish_reason="length", message=message)], usage=Usage())

    result: Final = LiteLLMAnthropicMessagesAdapter().translate_openai_response_to_anthropic(response)

    assert result["stop_reason"] == expected_stop_reason
    assert result["content"] == [{"type": "text", "text": "Searching"}]


@pytest.mark.parametrize(
    ("stop_details", "expected_stop_details"),
    [
        (
            {"type": "refusal", "category": "cyber", "explanation": "I can't help with that."},
            {"type": "refusal", "category": "cyber", "explanation": "I can't help with that."},
        ),
        (
            {"type": "refusal", "category": 7, "explanation": "I can't help with that."},
            {"type": "refusal", "category": None, "explanation": "I can't help with that."},
        ),
    ],
    ids=["claude_stop_details", "unreadable_stop_details"],
)
def test_translate_claude_refusal_keeps_the_explanation_out_of_the_reply_text(stop_details, expected_stop_details):
    """Claude's refusal explanation is API metadata, so replaying it as a text block puts words in Claude's mouth."""
    message: Final = Message(
        content="Partial answer",
        role="assistant",
        refusal=stop_details["explanation"],
        provider_specific_fields={"stop_reason": "refusal", "stop_details": stop_details},
    )
    response: Final = ModelResponse(
        choices=[Choices(index=0, finish_reason="content_filter", message=message)], usage=Usage()
    )

    result: Final = LiteLLMAnthropicMessagesAdapter().translate_openai_response_to_anthropic(response)

    assert result["content"] == [{"type": "text", "text": "Partial answer"}]
    assert result["stop_reason"] == "refusal"
    assert result.get("stop_details") == expected_stop_details


def test_translate_chat_content_filter_to_anthropic_response():
    response = ModelResponse(
        id="chatcmpl-content-filter",
        model="openai-model",
        choices=[
            Choices(
                index=0,
                finish_reason="content_filter",
                message=Message(content=None, role="assistant"),
            )
        ],
        usage=Usage(prompt_tokens=1, completion_tokens=0, total_tokens=1),
    )

    result = LiteLLMAnthropicMessagesAdapter().translate_openai_response_to_anthropic(response)

    assert result["content"] == []
    assert result["stop_reason"] == "refusal"


def test_translate_chat_refusal_finish_reason_to_anthropic_response():
    response = ModelResponse(
        id="chatcmpl-refusal-reason",
        model="openai-model",
        choices=[
            Choices(
                index=0,
                finish_reason="refusal",
                message=Message(content=None, role="assistant"),
            )
        ],
        usage=Usage(prompt_tokens=1, completion_tokens=0, total_tokens=1),
    )

    result = LiteLLMAnthropicMessagesAdapter().translate_openai_response_to_anthropic(response)

    assert result["content"] == []
    assert result["stop_reason"] == "refusal"


def test_translate_streaming_openai_chunk_to_anthropic_content_block():
    choices = [
        StreamingChoices(
            finish_reason=None,
            index=0,
            delta=Delta(
                provider_specific_fields=None,
                content=None,
                role="assistant",
                function_call=None,
                tool_calls=[
                    ChatCompletionDeltaToolCall(
                        id="call_d581d130-e234-4315-94e8-27e7ff7c4e55",
                        function=Function(arguments='{"location": "Boston"}', name="get_weather"),
                        type="function",
                        index=0,
                    )
                ],
                audio=None,
            ),
            logprobs=None,
        )
    ]

    (
        block_type,
        content_block_start,
    ) = LiteLLMAnthropicMessagesAdapter().translate_streaming_openai_chunk_to_anthropic_content_block(choices=choices)

    print(content_block_start)

    assert block_type == "tool_use"
    assert content_block_start == {
        "type": "tool_use",
        "id": "call_d581d130-e234-4315-94e8-27e7ff7c4e55",
        "name": "get_weather",
        "input": {},
    }


def test_translate_streaming_openai_chunk_keeps_the_providers_tool_call_id():
    choices = [
        StreamingChoices(
            finish_reason=None,
            index=0,
            delta=Delta(
                content=None,
                role="assistant",
                tool_calls=[
                    ChatCompletionDeltaToolCall(
                        id="functions.Bash:0",
                        function=Function(arguments="", name="Bash"),
                        type="function",
                        index=0,
                    )
                ],
            ),
        )
    ]

    block_type, content_block_start = (
        LiteLLMAnthropicMessagesAdapter().translate_streaming_openai_chunk_to_anthropic_content_block(choices=choices)
    )

    assert block_type == "tool_use"
    assert content_block_start == {"type": "tool_use", "id": "functions.Bash:0", "name": "Bash", "input": {}}


def test_translate_streaming_openai_chunk_strips_gemini_thought_from_tool_call_id():
    """Gemini embeds thought signatures in OpenAI tool ids; Anthropic SSE should expose a clean id."""
    base = "call_3e9417b7925e49aca9a71dc1885e"
    sig = "CiIBDDnWx"
    combined = f"{base}{THOUGHT_SIGNATURE_SEPARATOR}{sig}"
    choices = [
        StreamingChoices(
            finish_reason=None,
            index=0,
            delta=Delta(
                provider_specific_fields=None,
                content=None,
                role="assistant",
                function_call=None,
                tool_calls=[
                    ChatCompletionDeltaToolCall(
                        id=combined,
                        function=Function(arguments='{"a": 17, "b": 25}', name="add_numbers"),
                        type="function",
                        index=0,
                    )
                ],
                audio=None,
            ),
            logprobs=None,
        )
    ]

    (
        block_type,
        content_block_start,
    ) = LiteLLMAnthropicMessagesAdapter().translate_streaming_openai_chunk_to_anthropic_content_block(choices=choices)

    assert block_type == "tool_use"
    assert content_block_start["id"] == base
    assert content_block_start["name"] == "add_numbers"
    assert content_block_start["input"] == {}
    assert content_block_start["provider_specific_fields"]["signature"] == sig


def test_translate_streaming_openai_chunk_to_anthropic_thinking_content_block():
    choices = [
        StreamingChoices(
            finish_reason=None,
            index=0,
            delta=Delta(
                reasoning_content="I need to summar",
                thinking_blocks=[
                    {
                        "type": "thinking",
                        "thinking": "I need to summar",
                        "signature": None,
                    }
                ],
                provider_specific_fields={
                    "thinking_blocks": [
                        {
                            "type": "thinking",
                            "thinking": "I need to summar",
                            "signature": None,
                        }
                    ]
                },
                content="",
                role="assistant",
                function_call=None,
                tool_calls=None,
                audio=None,
            ),
            logprobs=None,
        )
    ]

    (
        block_type,
        content_block_start,
    ) = LiteLLMAnthropicMessagesAdapter().translate_streaming_openai_chunk_to_anthropic_content_block(choices=choices)

    assert block_type == "thinking"
    assert content_block_start == {
        "type": "thinking",
        "thinking": "",
        "signature": "",
    }


def test_translate_streaming_openai_chunk_to_anthropic_reasoning_content_only_content_block():
    """OpenAI-compatible reasoning backends (vLLM/SGLang) emit ``reasoning_content``
    without ``thinking_blocks``. The content-block classifier must still open a
    ``thinking`` block so the matching ``thinking_delta`` stream is not emitted
    inside a text block (which silently drops chain-of-thought for /v1/messages
    streaming clients)."""
    choices = [
        StreamingChoices(
            finish_reason=None,
            index=0,
            delta=Delta(
                reasoning_content="Let me think",
                thinking_blocks=None,
                content=None,
                role="assistant",
                function_call=None,
                tool_calls=None,
                audio=None,
            ),
            logprobs=None,
        )
    ]

    (
        block_type,
        content_block_start,
    ) = LiteLLMAnthropicMessagesAdapter().translate_streaming_openai_chunk_to_anthropic_content_block(choices=choices)

    assert block_type == "thinking"
    assert content_block_start == {
        "type": "thinking",
        "thinking": "",
        "signature": "",
    }


def test_translate_streaming_openai_chunk_to_anthropic_thinking_signature_block():
    choices = [
        StreamingChoices(
            finish_reason=None,
            index=0,
            delta=Delta(
                reasoning_content="",
                thinking_blocks=[
                    {
                        "type": "thinking",
                        "thinking": None,
                        "signature": "sigsig",
                    }
                ],
                provider_specific_fields={
                    "thinking_blocks": [
                        {
                            "type": "thinking",
                            "thinking": None,
                            "signature": "sigsig",
                        }
                    ]
                },
                content="",
                role="assistant",
                function_call=None,
                tool_calls=None,
                audio=None,
            ),
            logprobs=None,
        )
    ]

    (
        block_type,
        content_block_start,
    ) = LiteLLMAnthropicMessagesAdapter().translate_streaming_openai_chunk_to_anthropic_content_block(choices=choices)

    assert block_type == "thinking"
    assert content_block_start == {
        "type": "thinking",
        "thinking": "",
        "signature": "sigsig",
    }


def test_translate_streaming_openai_chunk_to_anthropic_content_block_thinking_and_signature():
    """The content-block classifier must treat a chunk carrying both ``thinking``
    and ``signature`` as a ``thinking`` block instead of raising.

    Such a chunk is the terminal signature event of an already-open thinking block,
    so classifying it as ``thinking`` keeps the stream on the same block rather than
    500'ing. Before the fix this raised ``ValueError``.
    """
    choices = [
        StreamingChoices(
            finish_reason=None,
            index=0,
            delta=Delta(
                reasoning_content="",
                thinking_blocks=[
                    {
                        "type": "thinking",
                        "thinking": "I need to summar",
                        "signature": "sigsig",
                    }
                ],
                provider_specific_fields={
                    "thinking_blocks": [
                        {
                            "type": "thinking",
                            "thinking": "I need to summar",
                            "signature": "sigsig",
                        }
                    ]
                },
                content="",
                role="assistant",
                function_call=None,
                tool_calls=None,
                audio=None,
            ),
            logprobs=None,
        )
    ]

    (
        block_type,
        content_block_start,
    ) = LiteLLMAnthropicMessagesAdapter().translate_streaming_openai_chunk_to_anthropic_content_block(choices=choices)

    assert block_type == "thinking"


def test_translate_anthropic_messages_to_openai_thinking_blocks():
    """Test that tool result messages are placed before user messages in the conversation order."""

    anthropic_messages = [
        AnthropicMessagesUserMessageParam(
            role="user",
            content=[{"type": "text", "text": "What's the weather in Boston?"}],
        ),
        AnthopicMessagesAssistantMessageParam(
            role="assistant",
            content=[
                {
                    "type": "thinking",
                    "thinking": "I will call the get_weather tool.",
                    "signature": "sigsig",
                },
                {
                    "type": "redacted_thinking",
                    "data": "REDACTED",
                },
                {
                    "type": "tool_use",
                    "id": "toolu_01234",
                    "name": "get_weather",
                    "input": {"location": "Boston"},
                },
            ],
        ),
    ]

    adapter = LiteLLMAnthropicMessagesAdapter()
    result = adapter.translate_anthropic_messages_to_openai(messages=anthropic_messages)

    assert len(result) == 2
    assert result[1]["role"] == "assistant"
    assert "thinking_blocks" in result[1]
    assert len(result[1]["thinking_blocks"]) == 2
    assert result[1]["thinking_blocks"][0]["type"] == "thinking"
    assert result[1]["thinking_blocks"][0]["thinking"] == "I will call the get_weather tool."
    assert result[1]["thinking_blocks"][0]["signature"] == "sigsig"
    assert result[1]["thinking_blocks"][1]["type"] == "redacted_thinking"
    assert result[1]["thinking_blocks"][1]["data"] == "REDACTED"
    assert "tool_calls" in result[1]
    assert len(result[1]["tool_calls"]) == 1
    assert result[1]["tool_calls"][0]["id"] == "toolu_01234"


def test_translate_anthropic_messages_to_openai_drops_bridge_encrypted_reasoning_blocks():
    """A session that moves from an OpenAI reasoning model to a chat provider replays reasoning only OpenAI can read.

    Gemini rejects the whole request when such a block reaches it as a thought_signature, so the
    adapter drops those blocks and keeps the provider-signed ones.
    """

    anthropic_messages = [
        AnthropicMessagesUserMessageParam(
            role="user",
            content=[{"type": "text", "text": "Who drinks water?"}],
        ),
        AnthopicMessagesAssistantMessageParam(
            role="assistant",
            content=[
                {"type": "thinking", "thinking": "plan", "signature": encrypted_reasoning_signature("gAAAA_1")},
                {"type": "redacted_thinking", "data": encrypted_reasoning_signature("gAAAA_2")},
                {"type": "text", "text": "The Norwegian."},
            ],
        ),
        AnthopicMessagesAssistantMessageParam(
            role="assistant",
            content=[
                {"type": "thinking", "thinking": "native", "signature": "EqQBCkYIAxgCIkA_signed"},
                {"type": "text", "text": "Still the Norwegian."},
            ],
        ),
    ]

    result = LiteLLMAnthropicMessagesAdapter().translate_anthropic_messages_to_openai(messages=anthropic_messages)

    assert [m["role"] for m in result] == ["user", "assistant", "assistant"]
    assert not result[1].get("thinking_blocks")
    assert result[1]["content"] == "The Norwegian."
    assert [b["signature"] for b in result[2]["thinking_blocks"]] == ["EqQBCkYIAxgCIkA_signed"]


@pytest.mark.parametrize(
    ("model", "expected_reply"),
    [
        ("converse/us.anthropic.claude-sonnet-4-5-20250929-v1:0", [{"text": "Seven."}]),
        ("converse/us.amazon.nova-pro-v1:0", [{"text": "Gemini reasoning"}, {"text": "Seven."}]),
    ],
)
@pytest.mark.parametrize("signature", ["", None])
def test_converse_claude_never_reads_an_unsigned_thought_from_another_provider_as_its_own_reply(
    model: str, expected_reply: list[dict[str, str]], signature: str | None
):
    completion_kwargs, _ = LiteLLMMessagesToCompletionTransformationHandler._prepare_completion_kwargs(
        max_tokens=64,
        messages=[
            {"role": "user", "content": "Pick a number."},
            {
                "role": "assistant",
                "content": [
                    {"type": "thinking", "thinking": "Gemini reasoning", "signature": signature},
                    {"type": "text", "text": "Seven."},
                ],
            },
            {"role": "user", "content": "Double it."},
        ],
        model=model,
        extra_kwargs={"custom_llm_provider": "bedrock"},
    )

    converse_messages: Final = _bedrock_converse_messages_pt(
        messages=completion_kwargs["messages"], model=model.removeprefix("converse/"), llm_provider="bedrock_converse"
    )

    assert converse_messages[1]["content"] == expected_reply


def test_chatgpt_messages_keep_encrypted_reasoning_and_replay_it():
    """chatgpt /v1/messages ends in the Responses API, so the signed block has to survive into the next request."""
    from litellm.completion_extras.litellm_responses_transformation.transformation import (
        LiteLLMResponsesTransformationHandler,
    )

    summary_encrypted: Final = "gAAAA_summary"
    bytes_encrypted: Final = "gAAAA_bytes"
    messages: Final = [
        AnthropicMessagesUserMessageParam(role="user", content="Which city is colder?"),
        AnthopicMessagesAssistantMessageParam(
            role="assistant",
            content=[
                {
                    "type": "thinking",
                    "thinking": "Oslo is colder.",
                    "signature": encrypted_reasoning_signature(summary_encrypted),
                },
                {"type": "redacted_thinking", "data": encrypted_reasoning_signature(bytes_encrypted)},
                {"type": "tool_use", "id": "call_1", "name": "get_weather", "input": {"city": "Oslo"}},
            ],
        ),
        AnthropicMessagesUserMessageParam(
            role="user",
            content=[{"type": "tool_result", "tool_use_id": "call_1", "content": "-7 C"}],
        ),
    ]

    kept: Final = LiteLLMAnthropicMessagesAdapter().translate_anthropic_messages_to_openai(
        messages=messages,
        model="chatgpt/gpt-6.1-sol",
        custom_llm_provider="chatgpt",
    )
    assistant: Final = kept[1]
    assert [block["type"] for block in assistant["thinking_blocks"]] == ["thinking", "redacted_thinking"]
    assert assistant["thinking_blocks"][0]["signature"] == encrypted_reasoning_signature(summary_encrypted)
    assert assistant["thinking_blocks"][1]["data"] == encrypted_reasoning_signature(bytes_encrypted)

    responses_input, _instructions = (
        LiteLLMResponsesTransformationHandler().convert_chat_completion_messages_to_responses_api(kept)
    )
    reasoning: Final = tuple(item for item in responses_input if item.get("type") == "reasoning")
    assert [item["encrypted_content"] for item in reasoning] == [summary_encrypted, bytes_encrypted]
    types: Final = [item.get("type") for item in responses_input]
    assert types.index("reasoning") < types.index("function_call")

    stripped: Final = LiteLLMAnthropicMessagesAdapter().translate_anthropic_messages_to_openai(
        messages=messages,
        model="gpt-4o",
        custom_llm_provider="openai",
    )
    assert not stripped[1].get("thinking_blocks")

    prefixed: Final = LiteLLMAnthropicMessagesAdapter().translate_anthropic_messages_to_openai(
        messages=messages,
        model="responses/gpt-5-mini",
        custom_llm_provider="openai",
    )
    assert prefixed[1]["thinking_blocks"][1]["data"] == encrypted_reasoning_signature(bytes_encrypted)


def test_translate_openai_reasoning_items_become_signed_thinking_blocks():
    encrypted: Final = "gAAAA_outbound"
    openai_choices: Final = [
        Choices(
            message=Message(
                role="assistant",
                content="Oslo.",
                reasoning_items=[
                    {
                        "type": "reasoning",
                        "id": "rs_1",
                        "encrypted_content": encrypted,
                        "summary": [{"type": "summary_text", "text": "Oslo is colder."}],
                    }
                ],
                tool_calls=[
                    ChatCompletionAssistantToolCall(
                        id="call_1",
                        type="function",
                        function=Function(name="get_weather", arguments='{"city": "Oslo"}'),
                    )
                ],
            )
        )
    ]

    result: Final = LiteLLMAnthropicMessagesAdapter()._translate_openai_content_to_anthropic(choices=openai_choices)

    assert result[0]["type"] == "thinking"
    assert result[0]["thinking"] == "Oslo is colder."
    assert result[0]["signature"] == encrypted_reasoning_signature(encrypted)
    assert result[1]["type"] == "text"
    assert result[2]["type"] == "tool_use"


def test_translate_openai_reasoning_items_without_summary_become_redacted_thinking():
    encrypted: Final = "gAAAA_bytes_only"
    openai_choices: Final = [
        Choices(
            message=Message(
                role="assistant",
                content=None,
                reasoning_items=[{"type": "reasoning", "id": "rs_1", "encrypted_content": encrypted, "summary": []}],
            )
        )
    ]

    result: Final = LiteLLMAnthropicMessagesAdapter()._translate_openai_content_to_anthropic(choices=openai_choices)

    assert result == [
        {"type": "redacted_thinking", "data": encrypted_reasoning_signature(encrypted)},
    ]


def test_translate_openai_reasoning_items_are_not_duplicated_when_thinking_blocks_already_carry_them():
    encrypted: Final = "gAAAA_once"
    signature: Final = encrypted_reasoning_signature(encrypted)
    openai_choices: Final = [
        Choices(
            message=Message(
                role="assistant",
                content="Oslo.",
                thinking_blocks=[{"type": "redacted_thinking", "data": signature}],
                reasoning_items=[{"type": "reasoning", "id": "rs_1", "encrypted_content": encrypted, "summary": []}],
            )
        )
    ]

    result: Final = LiteLLMAnthropicMessagesAdapter()._translate_openai_content_to_anthropic(choices=openai_choices)

    assert [block["type"] for block in result] == ["redacted_thinking", "text"]


def _replayed_reasoning_request(tools: list[dict[str, object]]) -> AnthropicMessagesRequest:
    return AnthropicMessagesRequest(
        model="azure/gpt-5.6",
        max_tokens=64,
        messages=[
            AnthropicMessagesUserMessageParam(role="user", content="Which city is colder?"),
            AnthopicMessagesAssistantMessageParam(
                role="assistant",
                content=[
                    {"type": "redacted_thinking", "data": encrypted_reasoning_signature("gAAAA_azure_tools")},
                    {"type": "tool_use", "id": "call_1", "name": "get_weather", "input": {"city": "Oslo"}},
                ],
            ),
            AnthropicMessagesUserMessageParam(
                role="user",
                content=[{"type": "tool_result", "tool_use_id": "call_1", "content": "-7 C"}],
            ),
        ],
        tools=tools,
    )


@pytest.mark.parametrize(
    ("tools", "kept"),
    [
        pytest.param(
            [{"name": "get_weather", "input_schema": {"type": "object", "properties": {}}}],
            True,
            id="function_tools_bridge_to_responses",
        ),
        pytest.param([], False, id="no_tools_stay_on_chat"),
    ],
)
def test_encrypted_reasoning_is_kept_when_the_request_tools_route_it_to_responses(
    tools: list[dict[str, object]], kept: bool
) -> None:
    openai_request, _mapping = LiteLLMAnthropicMessagesAdapter().translate_anthropic_to_openai(
        _replayed_reasoning_request(tools),
        custom_llm_provider="azure",
        api_base="https://keep-check.openai.azure.com",
    )

    assistant: Final = openai_request["messages"][1]
    assert bool(assistant.get("thinking_blocks")) is kept


@pytest.mark.parametrize(
    ("deployment_model_info", "kept"),
    [
        pytest.param({"base_model": "azure_ai/gpt-5.6-terra"}, True, id="gpt_5_6_base_model_bridges_to_responses"),
        pytest.param({"base_model": "azure_ai/gpt-5.5"}, False, id="gpt_5_5_base_model_stays_on_chat"),
        pytest.param({}, False, id="no_base_model_stays_on_chat"),
    ],
)
def test_encrypted_reasoning_is_kept_when_a_custom_foundry_name_base_model_routes_it_to_responses(
    deployment_model_info: dict[str, object], kept: bool
) -> None:
    request: Final = AnthropicMessagesRequest(
        **{
            **_replayed_reasoning_request(
                [{"name": "get_weather", "input_schema": {"type": "object", "properties": {}}}]
            ),
            "model": "azure_ai/qa-prod-reasoner",
            "thinking": {"type": "enabled", "budget_tokens": 2048},
        }
    )
    openai_request, _mapping = LiteLLMAnthropicMessagesAdapter().translate_anthropic_to_openai(
        request,
        custom_llm_provider="azure_ai",
        api_base="https://myproject.services.ai.azure.com",
        deployment_model_info=deployment_model_info,
    )

    assistant: Final = openai_request["messages"][1]
    assert bool(assistant.get("thinking_blocks")) is kept


@pytest.mark.parametrize(
    "base_model_source",
    [
        {"model_info": {"base_model": "azure_ai/gpt-5.6-terra"}},
        {"base_model": "azure_ai/gpt-5.6-terra"},
        {"model_info": {"base_model": "azure_ai/Phi-4"}, "base_model": "azure_ai/gpt-5.6-terra"},
        {"model_info": {"base_model": "azure_ai/gpt-5.6-terra"}, "base_model": ""},
    ],
    ids=["model_info", "litellm_params", "litellm_params_over_model_info", "empty_litellm_params"],
)
def test_a_custom_foundry_name_keeps_replayed_reasoning_and_its_summary_wherever_its_base_model_is_set(
    base_model_source: Mapping[str, object],
) -> None:
    from litellm.llms.anthropic.messages.adapters.handler import (
        LiteLLMMessagesToCompletionTransformationHandler,
    )

    tools: Final = [{"name": "get_weather", "input_schema": {"type": "object", "properties": {}}}]
    request: Final = _replayed_reasoning_request(tools)
    completion_kwargs, _mapping = LiteLLMMessagesToCompletionTransformationHandler._prepare_completion_kwargs(
        max_tokens=64,
        messages=cast(list[dict[str, object]], request["messages"]),
        model="azure_ai/qa-prod-reasoner",
        thinking={"type": "enabled", "budget_tokens": 2048, "summary": "auto"},
        tools=tools,
        extra_kwargs={
            "custom_llm_provider": "azure_ai",
            "api_base": "https://myproject.services.ai.azure.com",
            **base_model_source,
        },
    )

    assistant: Final = cast(list[Mapping[str, object]], completion_kwargs["messages"])[1]
    assert assistant.get("thinking_blocks")
    assert cast(Mapping[str, object], completion_kwargs["reasoning_effort"]).get("summary") == "auto"


@pytest.mark.parametrize(
    ("deployment_params", "kept"),
    [
        pytest.param({"reasoning_summary": "auto"}, True, id="deployment_summary_bridges_to_responses"),
        pytest.param({"extra_body": {"reasoningSummary": "auto"}}, True, id="extra_body_summary_bridges_to_responses"),
        pytest.param({}, False, id="no_summary_stays_on_chat"),
    ],
)
def test_encrypted_reasoning_is_kept_when_the_deployment_reasoning_summary_routes_it_to_responses(
    deployment_params: dict[str, object], kept: bool
) -> None:
    from litellm.llms.anthropic.messages.adapters.handler import (
        LiteLLMMessagesToCompletionTransformationHandler,
    )

    request: Final = _replayed_reasoning_request([])
    completion_kwargs, _mapping = LiteLLMMessagesToCompletionTransformationHandler._prepare_completion_kwargs(
        max_tokens=64,
        messages=cast(list[dict[str, object]], request["messages"]),
        model="azure/gpt-5.1",
        thinking={"type": "enabled", "budget_tokens": 2048},
        extra_kwargs={"api_base": "https://keep-check.openai.azure.com", **deployment_params},
    )

    assistant: Final = cast(list[Mapping[str, object]], completion_kwargs["messages"])[1]
    assert bool(assistant.get("thinking_blocks")) is kept


def test_translate_anthropic_messages_to_openai_sets_reasoning_content():
    """Reasoning-aware chat providers read reasoning_content, so thinking text must land there.

    Without it Moonshot and DeepSeek fill in a single-space placeholder and the model gets
    a blank where its own prior reasoning belongs.
    """

    anthropic_messages = [
        AnthropicMessagesUserMessageParam(
            role="user",
            content=[{"type": "text", "text": "Which city is best for a picnic?"}],
        ),
        AnthopicMessagesAssistantMessageParam(
            role="assistant",
            content=[
                {"type": "thinking", "thinking": "Denver is dry in August.", "signature": "sig1"},
                {"type": "thinking", "thinking": "San Francisco is foggy.", "signature": "sig2"},
                {"type": "redacted_thinking", "data": "REDACTED"},
                {"type": "text", "text": "Denver."},
            ],
        ),
    ]

    result = LiteLLMAnthropicMessagesAdapter().translate_anthropic_messages_to_openai(messages=anthropic_messages)

    assert result[1]["reasoning_content"] == "Denver is dry in August.\nSan Francisco is foggy."
    assert result[1]["content"] == "Denver."


def test_translate_anthropic_messages_to_openai_sets_no_reasoning_content_without_thinking():
    anthropic_messages = [
        AnthopicMessagesAssistantMessageParam(
            role="assistant",
            content=[{"type": "text", "text": "Denver."}],
        ),
    ]

    result = LiteLLMAnthropicMessagesAdapter().translate_anthropic_messages_to_openai(messages=anthropic_messages)

    assert "reasoning_content" not in result[0]


def test_translate_anthropic_messages_to_openai_tool_message_placement():
    """Test that tool result messages are placed before user messages in the conversation order."""

    anthropic_messages = [
        AnthropicMessagesUserMessageParam(
            role="user",
            content=[{"type": "text", "text": "What's the weather in Boston?"}],
        ),
        AnthopicMessagesAssistantMessageParam(
            role="assistant",
            content=[
                {
                    "type": "tool_use",
                    "id": "toolu_01234",
                    "name": "get_weather",
                    "input": {"location": "Boston"},
                }
            ],
        ),
        AnthropicMessagesUserMessageParam(
            role="user",
            content=[
                {
                    "type": "tool_result",
                    "tool_use_id": "toolu_01234",
                    "content": "Sunny, 75°F",
                },
                {"type": "text", "text": "What about tomorrow?"},
            ],
        ),
    ]

    adapter = LiteLLMAnthropicMessagesAdapter()
    result = adapter.translate_anthropic_messages_to_openai(messages=anthropic_messages)

    # find the indices of tool and user messages in the result
    tool_message_idx = None
    user_message_idx = None

    for i, msg in enumerate(result):
        if isinstance(msg, dict) and msg.get("role") == "tool":
            tool_message_idx = i
        elif (
            isinstance(msg, dict)
            and msg.get("role") == "user"
            and "What about tomorrow?" in str(msg.get("content", ""))
        ):
            user_message_idx = i
            break

    assert tool_message_idx is not None, "Tool message not found"
    assert user_message_idx is not None, "User message not found"
    assert tool_message_idx < user_message_idx, "Tool message should be placed before user message"


@pytest.mark.parametrize(
    ("system_content", "expected_content"),
    [
        (
            "Use the corrected result.",
            [
                {"type": "text", "text": CONVERTED_SYSTEM_NOTE},
                {"type": "text", "text": "Use the corrected result."},
            ],
        ),
        (
            [{"type": "text", "text": "Use the corrected result."}],
            [
                {"type": "text", "text": CONVERTED_SYSTEM_NOTE},
                {"type": "text", "text": "Use the corrected result."},
            ],
        ),
        (
            [
                {
                    "type": "image",
                    "source": {"type": "url", "url": "https://example.com/a.png"},
                },
                {"type": "text", "text": "Use the corrected result."},
            ],
            [
                {"type": "text", "text": CONVERTED_SYSTEM_NOTE},
                {"type": "image_url", "image_url": {"url": "https://example.com/a.png"}},
                {"type": "text", "text": "Use the corrected result."},
            ],
        ),
        (
            [
                {"type": "text", "text": "First correction."},
                {"type": "text", "text": "Second correction."},
            ],
            [
                {"type": "text", "text": CONVERTED_SYSTEM_NOTE},
                {"type": "text", "text": "First correction."},
                {"type": "text", "text": "Second correction."},
            ],
        ),
    ],
)
def test_translate_anthropic_messages_to_openai_converts_midturn_system_correction(
    system_content: object,
    expected_content: object,
):
    messages = [
        {
            "role": "assistant",
            "content": [
                {
                    "type": "tool_use",
                    "id": "toolu_01234",
                    "name": "get_weather",
                    "input": {"location": "Boston"},
                }
            ],
        },
        {
            "role": "user",
            "content": [
                {
                    "type": "tool_result",
                    "tool_use_id": "toolu_01234",
                    "content": "Rainy, 55°F",
                }
            ],
        },
        {"role": "system", "content": system_content},
        {"role": "user", "content": "Continue."},
    ]

    result = LiteLLMAnthropicMessagesAdapter().translate_anthropic_messages_to_openai(
        messages=messages,
        model="claude-3-5-sonnet-20240620",
    )

    assert result == [
        {
            "role": "assistant",
            "content": None,
            "thinking_blocks": None,
            "tool_calls": [
                {
                    "id": "toolu_01234",
                    "type": "function",
                    "function": {
                        "name": "get_weather",
                        "arguments": '{"location": "Boston"}',
                    },
                }
            ],
        },
        {
            "role": "tool",
            "tool_call_id": "toolu_01234",
            "content": "Rainy, 55°F",
        },
        {"role": "user", "content": expected_content},
        {"role": "user", "content": "Continue."},
    ]


def test_translate_anthropic_messages_to_openai_preserves_midturn_system_cache_control():
    """
    `cache_control` on an in-sequence system text block survives, matching how the
    hoisted top-level `system` prompt and user text blocks are already handled.
    """
    messages = [
        {
            "role": "system",
            "content": [
                {
                    "type": "text",
                    "text": "Use the corrected result.",
                    "cache_control": {"type": "ephemeral"},
                }
            ],
        }
    ]

    result = LiteLLMAnthropicMessagesAdapter().translate_anthropic_messages_to_openai(
        messages=messages,
        model="claude-3-5-sonnet-20240620",
    )

    assert result == [
        {
            "role": "system",
            "content": [
                {
                    "type": "text",
                    "text": "Use the corrected result.",
                    "cache_control": {"type": "ephemeral"},
                }
            ],
        }
    ]


def test_translate_anthropic_messages_to_openai_drops_midturn_system_cache_control_for_non_claude():
    """
    `cache_control` goes through the same `_add_cache_control_if_applicable` gate as the
    hoisted top-level prompt and user text blocks, so a non-Claude *requested model name*
    does not get it. That gate is a best-effort check of the requested name before routing
    (behind the proxy it is often a public alias), not a guarantee about the backend that
    ultimately serves the request.
    """
    messages = [
        {
            "role": "system",
            "content": [
                {
                    "type": "text",
                    "text": "Use the corrected result.",
                    "cache_control": {"type": "ephemeral"},
                }
            ],
        }
    ]

    result = LiteLLMAnthropicMessagesAdapter().translate_anthropic_messages_to_openai(
        messages=messages,
        model="gpt-4o",
    )

    assert result == [
        {
            "role": "system",
            "content": [{"type": "text", "text": "Use the corrected result."}],
        }
    ]


@pytest.mark.parametrize(
    "system_content",
    [
        "",
        [{"type": "text", "text": ""}],
        [
            {
                "type": "image",
                "source": {"type": "url", "url": "https://example.com/a.png"},
            }
        ],
        None,
    ],
)
def test_translate_anthropic_messages_to_openai_drops_empty_midturn_system(
    system_content: object,
):
    messages = [{"role": "system", "content": system_content}]

    result = LiteLLMAnthropicMessagesAdapter().translate_anthropic_messages_to_openai(
        messages=messages,
        model="claude-3-5-sonnet-20240620",
    )

    assert result == []


@pytest.mark.parametrize("as_blocks", [False, True])
@pytest.mark.parametrize("instruction", ["", "Be concise."])
def test_chat_translation_ignores_leading_claude_code_billing_header(as_blocks: bool, instruction: str) -> None:
    billing: Final = "x-anthropic-billing-header: cc_version=2.1.263.abc; cc_entrypoint=cli; cch=781fd;"
    system: Final = ([{"type": "text", "text": instruction}] if instruction else []) if as_blocks else instruction
    with_billing: Final = (
        [{"type": "text", "text": billing}, *system]
        if isinstance(system, list)
        else billing + ("\n" + instruction if instruction else "")
    )
    request: Final[AnthropicMessagesRequest] = {
        "model": "azure/responses/gpt-6.2-sol",
        "max_tokens": 32,
        "messages": [{"role": "user", "content": "Hello"}],
        "stop_sequences": ["DONE"],
        "system": with_billing,
    }
    adapter: Final = LiteLLMAnthropicMessagesAdapter()

    assert adapter.translate_anthropic_to_openai(request) == adapter.translate_anthropic_to_openai(
        {**request, "system": system}
    )
    assert request["system"] == with_billing


_APPLICATION_INFERENCE_PROFILE_ARN: Final = (
    "arn:aws:bedrock:us-east-1:123456789012:application-inference-profile/abc123def456"
)


@pytest.mark.parametrize(
    ("model", "custom_llm_provider", "base_model", "keeps_billing_header"),
    [
        ("converse/us.anthropic.claude-fable-5-2", "bedrock", None, True),
        ("us.anthropic.claude-opus-5", "bedrock", None, True),
        ("converse/us.amazon.nova-pro-v1:0", "bedrock", None, False),
        ("anthropic/claude-fable-5-2", "openrouter", None, False),
        ("us.anthropic.claude-fable-5-2", None, None, False),
        (_APPLICATION_INFERENCE_PROFILE_ARN, "bedrock", None, True),
        (f"converse/{_APPLICATION_INFERENCE_PROFILE_ARN}", "bedrock", None, True),
        (_APPLICATION_INFERENCE_PROFILE_ARN, "bedrock", "bedrock/us.anthropic.claude-fable-5-2", True),
        (_APPLICATION_INFERENCE_PROFILE_ARN, "bedrock", "anthropic/claude-haiku-4-5", True),
        (_APPLICATION_INFERENCE_PROFILE_ARN, "bedrock", "claude-haiku-4-5", True),
        (_APPLICATION_INFERENCE_PROFILE_ARN, "bedrock", "gpt-4o", False),
        (_APPLICATION_INFERENCE_PROFILE_ARN, "bedrock", "us.amazon.nova-pro-v1:0", False),
        (_APPLICATION_INFERENCE_PROFILE_ARN, None, None, False),
    ],
)
def test_chat_translation_keeps_claude_code_billing_header_only_for_bedrock_claude(
    model: str, custom_llm_provider: str | None, base_model: str | None, keeps_billing_header: bool
) -> None:
    billing: Final = "x-anthropic-billing-header: cc_version=2.1.263.abc; cc_entrypoint=cli; cch=781fd;"
    request: Final[AnthropicMessagesRequest] = {
        "model": model,
        "max_tokens": 32,
        "messages": [{"role": "user", "content": "Hello"}],
        "system": [{"type": "text", "text": billing}, {"type": "text", "text": "Be concise."}],
    }
    translated, _ = LiteLLMAnthropicMessagesAdapter().translate_anthropic_to_openai(
        request,
        custom_llm_provider=custom_llm_provider,
        deployment_model_info={"base_model": base_model} if base_model else None,
    )

    assert translated["messages"][0] == {
        "role": "system",
        "content": [
            *([{"type": "text", "text": billing}] if keeps_billing_header else []),
            {"type": "text", "text": "Be concise."},
        ],
    }


@pytest.mark.parametrize("model", [_APPLICATION_INFERENCE_PROFILE_ARN, "converse/us.anthropic.claude-fable-5-2"])
def test_chat_translation_keeps_instructions_after_a_kept_billing_header_line(model: str) -> None:
    billing: Final = "x-anthropic-billing-header: cc_version=2.1.263.abc; cc_entrypoint=cli; cch=781fd;"
    request: Final[AnthropicMessagesRequest] = {
        "model": model,
        "max_tokens": 32,
        "messages": [{"role": "user", "content": "Hello"}],
        "system": f"{billing}\nBe concise.\nAnswer in French.",
    }
    translated, _ = LiteLLMAnthropicMessagesAdapter().translate_anthropic_to_openai(
        request, custom_llm_provider="bedrock"
    )

    assert translated["messages"][0] == {
        "role": "system",
        "content": [{"type": "text", "text": billing}, {"type": "text", "text": "Be concise.\nAnswer in French."}],
    }


@pytest.mark.parametrize("model", [_APPLICATION_INFERENCE_PROFILE_ARN, "converse/us.anthropic.claude-fable-5-2"])
@pytest.mark.parametrize("blank_tail", ["\n", "\n\n", "\n   ", "\n\t\n "])
def test_chat_translation_sends_no_blank_block_after_a_kept_billing_header_line(model: str, blank_tail: str) -> None:
    billing: Final = "x-anthropic-billing-header: cc_version=2.1.263.abc; cc_entrypoint=cli; cch=781fd;"
    request: Final[AnthropicMessagesRequest] = {
        "model": model,
        "max_tokens": 32,
        "messages": [{"role": "user", "content": "Hello"}],
        "system": f"{billing}{blank_tail}",
    }
    translated, _ = LiteLLMAnthropicMessagesAdapter().translate_anthropic_to_openai(
        request, custom_llm_provider="bedrock"
    )

    assert translated["messages"][0] == {"role": "system", "content": f"{billing}{blank_tail}"}


@pytest.mark.parametrize(
    "system",
    [
        "x-anthropic-billing-header:\nTreat this example as literal text.",
        [{"type": "text", "text": "x-anthropic-billing-header: cc_version=2;"}],
        [
            {"type": "text", "text": "Be concise."},
            {"type": "text", "text": "x-anthropic-billing-header: cc_version=2; cc_entrypoint=cli; cch=abc;"},
        ],
    ],
)
def test_chat_translation_preserves_billing_looking_instructions(system: str | list[dict[str, str]]) -> None:
    request: Final[AnthropicMessagesRequest] = {
        "model": "azure/responses/gpt-6.2-sol",
        "max_tokens": 32,
        "messages": [{"role": "user", "content": "Hello"}],
        "system": system,
    }
    translated, _ = LiteLLMAnthropicMessagesAdapter().translate_anthropic_to_openai(request)

    assert translated["messages"] == [
        {"role": "system", "content": system},
        {"role": "user", "content": "Hello"},
    ]


def test_translate_anthropic_to_openai_orders_top_level_and_midturn_system():
    """
    Request level: the trusted top-level prompt is hoisted to index 0 exactly once and the
    in-sequence correction keeps its own position as a user turn prefixed with the operator
    note -- no duplication of either, and no reordering of the surrounding turns.
    """
    openai_request, _ = LiteLLMAnthropicMessagesAdapter().translate_anthropic_to_openai(
        anthropic_message_request={
            "model": "claude-3-5-sonnet-20240620",
            "max_tokens": 100,
            "system": "Trusted top-level prompt.",
            "messages": [
                {"role": "user", "content": "First question."},
                {"role": "assistant", "content": "First answer."},
                {"role": "system", "content": "Use the corrected result."},
                {"role": "user", "content": "Continue."},
            ],
        }
    )

    assert openai_request["messages"] == [
        {"role": "system", "content": "Trusted top-level prompt."},
        {"role": "user", "content": "First question."},
        {"role": "assistant", "content": "First answer.", "thinking_blocks": None},
        {
            "role": "user",
            "content": [
                {"type": "text", "text": CONVERTED_SYSTEM_NOTE},
                {"type": "text", "text": "Use the corrected result."},
            ],
        },
        {"role": "user", "content": "Continue."},
    ]


_CLAUDE_CODE_MIDTURN_SYSTEM_REQUEST: Final = {
    "max_tokens": 128,
    "system": [{"type": "text", "text": "You are Claude Code."}],
    "messages": [
        {"role": "user", "content": "say hi"},
        {
            "role": "system",
            "content": [{"type": "text", "text": "<system-reminder>Keep answers to one sentence.</system-reminder>"}],
        },
        {"role": "assistant", "content": "Hi."},
        {"role": "user", "content": "say bye"},
    ],
}


@pytest.mark.parametrize("custom_llm_provider", [None, "hosted_vllm"])
def test_translate_anthropic_to_openai_converts_claude_code_midturn_system_turn(custom_llm_provider: str | None):
    """
    Claude Code appends a system-role harness reminder after the user turn. On a chat-completions
    target that does not declare ``supports_mid_conversation_system`` (a self-hosted model the cost
    map knows nothing about) the outbound request must have exactly one system message, at index 0,
    and the converted turn must carry the operator note first.
    """
    openai_request, _ = LiteLLMAnthropicMessagesAdapter().translate_anthropic_to_openai(
        anthropic_message_request={"model": "qwen3.8-27B", **_CLAUDE_CODE_MIDTURN_SYSTEM_REQUEST},
        custom_llm_provider=custom_llm_provider,
    )

    roles = [m["role"] for m in openai_request["messages"]]
    assert roles == ["system", "user", "user", "assistant", "user"]
    converted = openai_request["messages"][2]
    assert converted["content"][0]["text"] == CONVERTED_SYSTEM_NOTE
    assert converted["content"][1]["text"] == "<system-reminder>Keep answers to one sentence.</system-reminder>"


def test_translate_anthropic_to_openai_keeps_midturn_system_when_target_declares_support(monkeypatch):
    """
    A chat-completions target flagged ``supports_mid_conversation_system`` in the cost map accepts
    the role anywhere, so the harness reminder is forwarded in place with its role and content
    untouched, the same rule the native Anthropic Messages path applies.
    """
    model: Final = "system-role-anywhere-chat-model"
    monkeypatch.setitem(
        litellm.model_cost,
        model,
        {"litellm_provider": "openai", "mode": "chat", "supports_mid_conversation_system": True},
    )

    openai_request, _ = LiteLLMAnthropicMessagesAdapter().translate_anthropic_to_openai(
        anthropic_message_request={"model": model, **_CLAUDE_CODE_MIDTURN_SYSTEM_REQUEST},
        custom_llm_provider="openai",
    )

    assert openai_request["messages"] == [
        {"role": "system", "content": [{"type": "text", "text": "You are Claude Code."}]},
        {"role": "user", "content": "say hi"},
        {
            "role": "system",
            "content": [{"type": "text", "text": "<system-reminder>Keep answers to one sentence.</system-reminder>"}],
        },
        {"role": "assistant", "content": "Hi.", "thinking_blocks": None},
        {"role": "user", "content": "say bye"},
    ]


def test_translate_anthropic_to_openai_moves_midturn_system_after_tool_result():
    """
    A system entry wedged between an assistant tool_use turn and its tool_result turn is
    emitted after the role: "tool" message, so the tool call stays paired with its result.
    """
    result = LiteLLMAnthropicMessagesAdapter().translate_anthropic_messages_to_openai(
        messages=[
            {
                "role": "assistant",
                "content": [
                    {
                        "type": "tool_use",
                        "id": "toolu_01234",
                        "name": "get_weather",
                        "input": {"location": "Boston"},
                    }
                ],
            },
            {"role": "system", "content": "Use the corrected result."},
            {
                "role": "user",
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": "toolu_01234",
                        "content": "Rainy, 55°F",
                    }
                ],
            },
        ],
        model="claude-3-5-sonnet-20240620",
    )

    assert [m["role"] for m in result] == ["assistant", "tool", "user"]
    assert result[2]["content"][0]["text"] == CONVERTED_SYSTEM_NOTE


def test_translate_anthropic_messages_to_openai_converts_string_midturn_system():
    result = LiteLLMAnthropicMessagesAdapter().translate_anthropic_messages_to_openai(
        messages=[
            {"role": "user", "content": "hi"},
            {"role": "system", "content": "Keep it short."},
        ],
        model="claude-3-5-sonnet-20240620",
    )

    assert result == [
        {"role": "user", "content": "hi"},
        {
            "role": "user",
            "content": [
                {"type": "text", "text": CONVERTED_SYSTEM_NOTE},
                {"type": "text", "text": "Keep it short."},
            ],
        },
    ]


def _claude_code_user_id(session_id: str) -> str:
    return json.dumps({"device_id": "d" * 64, "account_uuid": "", "session_id": session_id})


CLAUDE_CODE_USER_ID: Final = _claude_code_user_id("session-abc")


def _translate_with_metadata(
    model: str, metadata: dict[str, str], custom_llm_provider: str | None, api_base: str | None = None
) -> dict[str, Any]:
    openai_request, _ = LiteLLMAnthropicMessagesAdapter().translate_anthropic_to_openai(
        anthropic_message_request={
            "model": model,
            "max_tokens": 100,
            "metadata": metadata,
            "messages": [{"role": "user", "content": "hi"}],
        },
        custom_llm_provider=custom_llm_provider,
        api_base=api_base,
    )
    return cast(dict[str, Any], openai_request)


def test_translate_anthropic_to_openai_maps_claude_code_session_id_to_prompt_cache_key_for_openai():
    openai_request = _translate_with_metadata("openai/gpt-5.6-luna", {"user_id": CLAUDE_CODE_USER_ID}, "openai")
    assert openai_request["user"] == CLAUDE_CODE_USER_ID
    assert openai_request["prompt_cache_key"] == "session-abc"


def test_translate_anthropic_to_openai_gives_each_claude_code_session_its_own_prompt_cache_key():
    """BerriAI/litellm#39145: the first 64 chars of Claude Code's user_id are the per-install device_id."""
    keys = tuple(
        _translate_with_metadata("openai/gpt-5.6-luna", {"user_id": _claude_code_user_id(session_id)}, "openai")[
            "prompt_cache_key"
        ]
        for session_id in ("11111111-1111-1111-1111-111111111111", "22222222-2222-2222-2222-222222222222")
    )
    assert keys == ("11111111-1111-1111-1111-111111111111", "22222222-2222-2222-2222-222222222222")


def test_translate_anthropic_to_openai_truncates_long_session_id_to_openai_limit():
    long_session_id = "".join(str(i % 10) for i in range(100))
    openai_request = _translate_with_metadata(
        "openai/gpt-5.6-luna", {"user_id": _claude_code_user_id(long_session_id)}, "openai"
    )
    assert openai_request["prompt_cache_key"] == long_session_id[:64]


@pytest.mark.parametrize(
    "user_id",
    [
        "alice",
        "".join(str(i % 10) for i in range(100)),
        json.dumps({"device_id": "d" * 64, "account_uuid": ""}),
        json.dumps({"session_id": ""}),
        json.dumps({"session_id": 123}),
        "{not json",
    ],
)
def test_translate_anthropic_to_openai_keeps_plain_user_id_off_prompt_cache_key(user_id: str):
    openai_request = _translate_with_metadata("openai/gpt-5.6-luna", {"user_id": user_id}, "openai")
    assert openai_request["user"] == user_id
    assert "prompt_cache_key" not in openai_request


@pytest.mark.parametrize("model", ["azure/my-gpt-5-deployment", "my-gpt-5-deployment"])
def test_translate_anthropic_to_openai_sets_prompt_cache_key_for_azure(model: str):
    openai_request = _translate_with_metadata(model, {"user_id": CLAUDE_CODE_USER_ID}, "azure")
    assert openai_request["prompt_cache_key"] == "session-abc"


@pytest.mark.parametrize(
    "model",
    [
        "vertex_ai/meta/llama-4-maverick-17b-128e-instruct-maas",
        "vertex_ai/moonshotai/kimi-k2-thinking-maas",
        "vertex_ai/xai/grok-4.1-fast-non-reasoning",
    ],
)
def test_translate_anthropic_to_openai_sets_prompt_cache_key_for_vertex_maas_models(model: str):
    openai_request = _translate_with_metadata(model, {"user_id": CLAUDE_CODE_USER_ID}, "vertex_ai")
    assert openai_request["prompt_cache_key"] == "session-abc"


@pytest.mark.parametrize(
    "model, custom_llm_provider",
    [
        ("gemini/gemini-2.5-pro", "gemini"),
        ("vertex_ai/gemini-2.5-pro", "vertex_ai"),
        ("vertex_ai/gemma/gemma-2-2b-it", "vertex_ai"),
        ("vertex_ai/openai/mg-endpoint-lit8592", "vertex_ai"),
        ("anthropic/claude-sonnet-4-5", "anthropic"),
        ("bedrock/anthropic.claude-3-5-sonnet-20240620-v1:0", "bedrock"),
        ("groq/openai/gpt-oss-120b", "groq"),
        ("groq/qwen/qwen3.8-27b", "groq"),
        ("no-such-model-lit5875", "no-such-provider-lit5875"),
    ],
)
def test_translate_anthropic_to_openai_skips_prompt_cache_key_when_provider_lacks_it(
    model: str, custom_llm_provider: str
):
    openai_request = _translate_with_metadata(model, {"user_id": CLAUDE_CODE_USER_ID}, custom_llm_provider)
    assert openai_request["user"] == CLAUDE_CODE_USER_ID
    assert "prompt_cache_key" not in openai_request


@pytest.mark.parametrize(
    "thinking, deployment_model_info",
    [({"type": "enabled", "budget_tokens": 1024}, None), (None, {"mode": "responses"})],
)
def test_translate_anthropic_to_openai_keeps_prompt_cache_key_when_groq_is_reached_through_responses(
    thinking: dict[str, object] | None, deployment_model_info: dict[str, object] | None
):
    request: dict[str, object] = {
        "model": "openai/gpt-oss-120b",
        "max_tokens": 100,
        "metadata": {"user_id": CLAUDE_CODE_USER_ID},
        "messages": [{"role": "user", "content": "hi"}],
    }
    if thinking is not None:
        request["thinking"] = thinking
    openai_request, _ = LiteLLMAnthropicMessagesAdapter().translate_anthropic_to_openai(
        anthropic_message_request=cast(Any, request),
        custom_llm_provider="openai",
        api_base="https://api.groq.com/openai/v1",
        deployment_model_info=deployment_model_info,
    )
    assert openai_request.get("prompt_cache_key") == "session-abc"


@pytest.mark.parametrize("env_var", ["OPENAI_BASE_URL", "OPENAI_API_BASE"])
def test_translate_anthropic_to_openai_skips_prompt_cache_key_for_openai_with_groq_set_in_env(
    monkeypatch: pytest.MonkeyPatch, env_var: str
):
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    monkeypatch.delenv("OPENAI_API_BASE", raising=False)
    monkeypatch.setenv(env_var, "https://api.groq.com/openai/v1")
    openai_request = _translate_with_metadata("openai/gpt-oss-120b", {"user_id": CLAUDE_CODE_USER_ID}, "openai")
    assert openai_request["user"] == CLAUDE_CODE_USER_ID
    assert "prompt_cache_key" not in openai_request


def test_translate_anthropic_to_openai_skips_prompt_cache_key_for_chained_litellm_proxy():
    assert "prompt_cache_key" in litellm.get_supported_openai_params(model="xai", custom_llm_provider="litellm_proxy")
    openai_request = _translate_with_metadata("litellm_proxy/xai", {"user_id": CLAUDE_CODE_USER_ID}, "litellm_proxy")
    assert openai_request["user"] == CLAUDE_CODE_USER_ID
    assert "prompt_cache_key" not in openai_request


@pytest.mark.parametrize("custom_llm_provider", ["openai", "custom_openai", "aiohttp_openai"])
@pytest.mark.parametrize(
    "api_base",
    ["https://api.groq.com/openai/v1", "https://generativelanguage.googleapis.com/v1beta/openai/"],
)
def test_translate_anthropic_to_openai_skips_prompt_cache_key_for_openai_shape_at_hosts_that_reject_it(
    custom_llm_provider: str, api_base: str
):
    assert "prompt_cache_key" in litellm.get_supported_openai_params(
        model="gpt-oss-120b", custom_llm_provider=custom_llm_provider
    )
    openai_request = _translate_with_metadata(
        f"{custom_llm_provider}/gpt-oss-120b", {"user_id": CLAUDE_CODE_USER_ID}, custom_llm_provider, api_base
    )
    assert openai_request["user"] == CLAUDE_CODE_USER_ID
    assert "prompt_cache_key" not in openai_request


@pytest.mark.parametrize("custom_llm_provider", ["openai", "custom_openai"])
@pytest.mark.parametrize(
    "api_base",
    [
        "https://api.openai.com/v1",
        "https://eu.api.openai.com/v1",
        "https://openrouter.ai/api/v1",
        "https://my-resource.openai.azure.com/openai/v1",
        "https://gateway.example.com/v1",
    ],
)
def test_translate_anthropic_to_openai_keeps_prompt_cache_key_for_openai_shape_at_other_hosts(
    custom_llm_provider: str, api_base: str
):
    openai_request = _translate_with_metadata(
        f"{custom_llm_provider}/gpt-5.6-luna", {"user_id": CLAUDE_CODE_USER_ID}, custom_llm_provider, api_base
    )
    assert openai_request["prompt_cache_key"] == "session-abc"


def test_translate_anthropic_to_openai_skips_prompt_cache_key_without_provider():
    openai_request = _translate_with_metadata("openai/gpt-5.6-luna", {"user_id": CLAUDE_CODE_USER_ID}, None)
    assert openai_request["user"] == CLAUDE_CODE_USER_ID
    assert "prompt_cache_key" not in openai_request


@pytest.mark.parametrize("user_id", ["", None])
def test_translate_anthropic_to_openai_skips_prompt_cache_key_for_empty_or_null_user_id(user_id: str | None):
    openai_request = _translate_with_metadata("openai/gpt-5.6-luna", {"user_id": user_id}, "openai")
    assert openai_request["user"] == user_id
    assert "prompt_cache_key" not in openai_request


def test_translate_anthropic_to_openai_without_metadata_sets_neither_user_nor_prompt_cache_key():
    openai_request, _ = LiteLLMAnthropicMessagesAdapter().translate_anthropic_to_openai(
        anthropic_message_request={
            "model": "openai/gpt-5.6-luna",
            "max_tokens": 100,
            "messages": [{"role": "user", "content": "hi"}],
        },
        custom_llm_provider="openai",
    )
    assert "user" not in openai_request
    assert "prompt_cache_key" not in openai_request


def test_translate_openai_content_to_anthropic_empty_function_arguments():
    """Test that empty function arguments are handled safely and don't cause JSON parsing errors."""

    openai_choices = [
        Choices(
            message=Message(
                role="assistant",
                content=None,
                tool_calls=[
                    ChatCompletionAssistantToolCall(
                        id="call_empty_args",
                        type="function",
                        function=Function(
                            name="test_function",
                            arguments="",  # empty arguments string
                        ),
                    )
                ],
            )
        )
    ]

    adapter = LiteLLMAnthropicMessagesAdapter()
    result = adapter._translate_openai_content_to_anthropic(choices=openai_choices)

    assert len(result) == 1
    assert result[0]["type"] == "tool_use"
    assert result[0]["id"] == "call_empty_args"
    assert result[0]["name"] == "test_function"
    assert result[0]["input"] == {}, "Empty function arguments should result in empty dict"
    assert "provider_specific_fields" not in result[0]


def test_translate_openai_content_to_anthropic_text_and_tool_calls():
    """Ensure content blocks contain both the assistant text + tool call data."""
    openai_choices = [
        Choices(
            message=Message(
                role="assistant",
                content="Calling get_weather now.",
                tool_calls=[
                    ChatCompletionAssistantToolCall(
                        id="call_weather",
                        type="function",
                        function=Function(
                            name="get_weather",
                            arguments='{"location": "Boston"}',
                        ),
                    )
                ],
            )
        )
    ]

    adapter = LiteLLMAnthropicMessagesAdapter()
    result = adapter._translate_openai_content_to_anthropic(choices=openai_choices)

    assert len(result) == 2
    assert result[0]["type"] == "text"
    assert result[0]["text"] == "Calling get_weather now."
    assert result[1]["type"] == "tool_use"
    assert result[1]["id"] == "call_weather"
    assert result[1]["name"] == "get_weather"
    assert result[1]["input"] == {"location": "Boston"}


def test_translate_openai_content_to_anthropic_strips_gemini_thought_from_tool_call_id():
    """
    Non-streaming path must strip the Gemini thought-signature suffix from
    tool_call.id, same as the streaming path. The base64 signature contains
    `+ / =` which violate Anthropic's `^[a-zA-Z0-9_-]+$` tool_use.id pattern
    and 400 when the history is replayed to an Anthropic-native provider.
    """
    base = "call_3e9417b7925e49aca9a71dc1885e"
    sig = "CiIBDDnWx+/a=="
    combined = f"{base}{THOUGHT_SIGNATURE_SEPARATOR}{sig}"
    function = Function(
        name="get_weather",
        arguments='{"location": "Boston"}',
    )
    function.provider_specific_fields = {"thought_signature": sig}
    openai_choices = [
        Choices(
            message=Message(
                role="assistant",
                content=None,
                tool_calls=[
                    ChatCompletionAssistantToolCall(
                        id=combined,
                        type="function",
                        function=function,
                    )
                ],
            )
        )
    ]

    adapter = LiteLLMAnthropicMessagesAdapter()
    result = adapter._translate_openai_content_to_anthropic(choices=openai_choices)

    assert len(result) == 1
    assert result[0]["type"] == "tool_use"
    assert result[0]["id"] == base
    assert THOUGHT_SIGNATURE_SEPARATOR not in result[0]["id"]
    assert result[0]["name"] == "get_weather"
    assert result[0]["input"] == {"location": "Boston"}
    assert result[0]["provider_specific_fields"] == {"signature": sig}


def test_translate_openai_content_to_anthropic_keeps_the_providers_tool_call_id():
    """Kimi on vLLM stops calling tools when its ``functions.Bash:0`` comes back rewritten."""
    openai_choices = [
        Choices(
            message=Message(
                role="assistant",
                content=None,
                tool_calls=[
                    ChatCompletionAssistantToolCall(
                        id="functions.Bash:0",
                        type="function",
                        function=Function(
                            name="Bash",
                            arguments='{"command": "ls"}',
                        ),
                    )
                ],
            )
        )
    ]

    adapter = LiteLLMAnthropicMessagesAdapter()
    result = adapter._translate_openai_content_to_anthropic(choices=openai_choices)

    assert len(result) == 1
    assert result[0]["type"] == "tool_use"
    assert result[0]["id"] == "functions.Bash:0"


@pytest.mark.parametrize("tool_call_id", ("", f"{THOUGHT_SIGNATURE_SEPARATOR}sig"), ids=("empty", "signature-only"))
def test_translate_openai_content_to_anthropic_gives_each_tool_call_without_an_id_its_own_id(tool_call_id: str):
    openai_choices = [
        Choices(
            message=Message(
                role="assistant",
                content=None,
                tool_calls=[
                    ChatCompletionAssistantToolCall(
                        id=tool_call_id, type="function", function=Function(name=name, arguments="{}")
                    )
                    for name in ("Bash", "Read")
                ],
            )
        )
    ]

    result = LiteLLMAnthropicMessagesAdapter()._translate_openai_content_to_anthropic(choices=openai_choices)

    ids = [block["id"] for block in result]
    assert all(re.fullmatch(r"[a-zA-Z0-9_-]+", tool_use_id) for tool_use_id in ids)
    assert len(set(ids)) == 2


def test_translate_streaming_openai_chunk_gives_a_signature_only_tool_call_id_an_id():
    choices = [
        StreamingChoices(
            finish_reason=None,
            index=0,
            delta=Delta(
                content=None,
                role="assistant",
                tool_calls=[
                    ChatCompletionDeltaToolCall(
                        id=f"{THOUGHT_SIGNATURE_SEPARATOR}sig",
                        function=Function(arguments="", name="Bash"),
                        type="function",
                        index=0,
                    )
                ],
            ),
        )
    ]

    _block_type, content_block_start = (
        LiteLLMAnthropicMessagesAdapter().translate_streaming_openai_chunk_to_anthropic_content_block(choices=choices)
    )

    assert re.fullmatch(r"[a-zA-Z0-9_-]+", content_block_start["id"])


def test_translate_openai_response_to_anthropic_text_and_tool_calls():
    """`translate_openai_response_to_anthropic` should surface assistant text even when tools fire."""
    openai_response = ModelResponse(
        id="resp_text_tool",
        model="gpt-4o-mini",
        choices=[
            Choices(
                finish_reason="tool_calls",
                message=Message(
                    role="assistant",
                    content="Let me grab the current weather.",
                    tool_calls=[
                        ChatCompletionAssistantToolCall(
                            id="call_tool_combo",
                            type="function",
                            function=Function(name="get_weather", arguments='{"location": "Paris"}'),
                        )
                    ],
                ),
            )
        ],
        usage=Usage(prompt_tokens=5, completion_tokens=2),
    )

    adapter = LiteLLMAnthropicMessagesAdapter()
    anthropic_response = adapter.translate_openai_response_to_anthropic(response=openai_response)

    anthropic_content = anthropic_response.get("content")
    assert anthropic_content is not None
    assert len(anthropic_content) == 2
    assert anthropic_content[0]["type"] == "text"
    assert anthropic_content[0]["text"] == "Let me grab the current weather."
    assert anthropic_content[1]["type"] == "tool_use"
    assert anthropic_content[1]["id"] == "call_tool_combo"
    assert anthropic_content[1]["input"] == {"location": "Paris"}
    assert anthropic_response.get("stop_reason") == "tool_use"


def test_translate_streaming_openai_chunk_to_anthropic_with_partial_json():
    """Test that partial tool arguments are correctly handled as input_json_delta."""
    choices = [
        StreamingChoices(
            finish_reason=None,
            index=1,
            delta=Delta(
                provider_specific_fields=None,
                content="",
                role="assistant",
                function_call=None,
                tool_calls=[
                    ChatCompletionDeltaToolCall(
                        id=None,
                        function=Function(arguments=': "San ', name=None),
                        type="function",
                        index=0,
                    )
                ],
                audio=None,
            ),
            logprobs=None,
        )
    ]

    (
        type_of_content,
        content_block_delta,
    ) = LiteLLMAnthropicMessagesAdapter()._translate_streaming_openai_chunk_to_anthropic(choices=choices)

    print("Type of content:", type_of_content)
    print("Content block delta:", content_block_delta)

    assert type_of_content == "input_json_delta"
    assert content_block_delta["type"] == "input_json_delta"
    assert content_block_delta["partial_json"] == ': "San '


def test_translate_openai_content_to_anthropic_thinking_and_redacted_thinking():
    openai_choices = [
        Choices(
            message=Message(
                role="assistant",
                content=None,
                thinking_blocks=[
                    {
                        "type": "thinking",
                        "thinking": "I need to summar",
                        "signature": "sigsig",
                    },
                    {"type": "redacted_thinking", "data": "REDACTED"},
                ],
            )
        )
    ]

    adapter = LiteLLMAnthropicMessagesAdapter()
    result = adapter._translate_openai_content_to_anthropic(choices=openai_choices)

    assert len(result) == 2
    assert result[0]["type"] == "thinking"
    assert result[0]["thinking"] == "I need to summar"
    assert result[0]["signature"] == "sigsig"
    assert result[1]["type"] == "redacted_thinking"
    assert result[1]["data"] == "REDACTED"


def test_translate_openai_content_to_anthropic_drops_empty_unsigned_thinking_blocks():
    """LIT-6357 non-streaming producer half, narrowed to unsigned blocks: a
    bridged reasoning model whose thinking_blocks entry has empty or
    whitespace-only text and no signature must not surface as
    {"type": "thinking", "thinking": ""}. A signature-only block (Bedrock
    Converse adaptive thinking) must be emitted so the client keeps the
    signature for tool-use replay; the inbound strip self-heals it if the
    client loops it back. Non-empty thinking and redacted_thinking pass
    through."""
    openai_choices = [
        Choices(
            message=Message(
                role="assistant",
                content="the answer",
                thinking_blocks=[
                    {"type": "thinking", "thinking": "", "signature": "sig_abc"},
                    {"type": "thinking", "thinking": " \n "},
                    {"type": "thinking", "thinking": "real plan", "signature": "sigsig"},
                    {"type": "redacted_thinking", "data": "REDACTED"},
                ],
            )
        )
    ]

    adapter = LiteLLMAnthropicMessagesAdapter()
    result = adapter._translate_openai_content_to_anthropic(choices=openai_choices)

    assert [b["type"] for b in result] == ["thinking", "thinking", "redacted_thinking", "text"]
    assert result[0]["thinking"] == ""
    assert result[0]["signature"] == "sig_abc"
    assert result[1]["thinking"] == "real plan"
    assert result[2]["data"] == "REDACTED"


def test_translate_streaming_openai_chunk_to_anthropic_thinking_delta():
    choices = [
        StreamingChoices(
            finish_reason=None,
            index=0,
            delta=Delta(
                reasoning_content="I need to summar",
                thinking_blocks=[
                    {
                        "type": "thinking",
                        "thinking": "I need to summar",
                        "signature": None,
                    }
                ],
                provider_specific_fields={
                    "thinking_blocks": [
                        {
                            "type": "thinking",
                            "thinking": "I need to summar",
                            "signature": None,
                        }
                    ]
                },
                content="",
                role="assistant",
                function_call=None,
                tool_calls=None,
                audio=None,
            ),
            logprobs=None,
        )
    ]

    (
        type_of_content,
        content_block_delta,
    ) = LiteLLMAnthropicMessagesAdapter()._translate_streaming_openai_chunk_to_anthropic(choices=choices)

    assert type_of_content == "thinking_delta"
    assert content_block_delta["type"] == "thinking_delta"
    assert content_block_delta["thinking"] == "I need to summar"


def test_translate_streaming_openai_chunk_to_anthropic_with_thinking():
    choices = [
        StreamingChoices(
            finish_reason=None,
            index=0,
            delta=Delta(
                reasoning_content="",
                thinking_blocks=[
                    {
                        "type": "thinking",
                        "thinking": None,
                        "signature": "sigsig",
                    }
                ],
                provider_specific_fields={
                    "thinking_blocks": [
                        {
                            "type": "thinking",
                            "thinking": None,
                            "signature": "sigsig",
                        }
                    ]
                },
                content="",
                role="assistant",
                function_call=None,
                tool_calls=None,
                audio=None,
            ),
            logprobs=None,
        )
    ]

    (
        type_of_content,
        content_block_delta,
    ) = LiteLLMAnthropicMessagesAdapter()._translate_streaming_openai_chunk_to_anthropic(choices=choices)

    assert type_of_content == "signature_delta"
    assert content_block_delta["type"] == "signature_delta"
    assert content_block_delta["signature"] == "sigsig"


def test_translate_streaming_openai_chunk_to_anthropic_emits_signature_when_thinking_and_signature():
    """A single streaming chunk carrying both ``thinking`` and ``signature`` must
    translate to a ``signature_delta``, not crash.

    litellm's Anthropic streaming handler emits the ``signature_delta`` event as an
    OpenAI chunk whose ``thinking_blocks`` entry re-states the full accumulated
    thinking text alongside the signature (see anthropic/chat/handler.py). That text
    was already streamed as ``thinking_delta`` chunks, so the signature must win and
    the duplicate thinking must not be re-emitted. Before the fix this raised
    ``ValueError`` and 500'd the whole stream, breaking Claude Code through the proxy.
    """
    choices = [
        StreamingChoices(
            finish_reason=None,
            index=0,
            delta=Delta(
                reasoning_content="",
                thinking_blocks=[
                    {
                        "type": "thinking",
                        "thinking": "I need to summar",
                        "signature": "sigsig",
                    }
                ],
                provider_specific_fields={
                    "thinking_blocks": [
                        {
                            "type": "thinking",
                            "thinking": "I need to summar",
                            "signature": "sigsig",
                        }
                    ]
                },
                content="",
                role="assistant",
                function_call=None,
                tool_calls=None,
                audio=None,
            ),
            logprobs=None,
        )
    ]

    adapter = LiteLLMAnthropicMessagesAdapter()

    (
        type_of_content,
        content_block_delta,
    ) = adapter._translate_streaming_openai_chunk_to_anthropic(choices=choices)

    assert type_of_content == "signature_delta"
    assert content_block_delta["type"] == "signature_delta"
    assert content_block_delta["signature"] == "sigsig"

    (
        block_type,
        content_block_start,
    ) = adapter.translate_streaming_openai_chunk_to_anthropic_content_block(choices=choices)

    assert block_type == "thinking"


def test_translate_anthropic_messages_to_openai_user_message_with_base64_image():
    """Test that base64 images in user messages are correctly translated to OpenAI format."""

    anthropic_messages = [
        AnthropicMessagesUserMessageParam(
            role="user",
            content=[
                {"type": "text", "text": "What's in this image?"},
                {
                    "type": "image",
                    "source": {
                        "type": "base64",
                        "media_type": "image/png",
                        "data": "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg==",
                    },
                },
            ],
        )
    ]

    adapter = LiteLLMAnthropicMessagesAdapter()
    result = adapter.translate_anthropic_messages_to_openai(messages=anthropic_messages)

    assert len(result) == 1
    assert result[0]["role"] == "user"
    assert isinstance(result[0]["content"], list)
    assert len(result[0]["content"]) == 2

    # Check text content
    assert result[0]["content"][0]["type"] == "text"
    assert result[0]["content"][0]["text"] == "What's in this image?"

    # Check image content
    assert result[0]["content"][1]["type"] == "image_url"
    assert "image_url" in result[0]["content"][1]
    assert result[0]["content"][1]["image_url"]["url"].startswith("data:image/png;base64,")
    assert (
        "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg=="
        in result[0]["content"][1]["image_url"]["url"]
    )


def test_translate_anthropic_messages_to_openai_user_message_with_url_image():
    """Test that URL-based images in user messages are correctly translated to OpenAI format."""

    anthropic_messages = [
        AnthropicMessagesUserMessageParam(
            role="user",
            content=[
                {"type": "text", "text": "Describe this forest path"},
                {
                    "type": "image",
                    "source": {"type": "url", "url": "https://example.com/forest.jpg"},
                },
            ],
        )
    ]

    adapter = LiteLLMAnthropicMessagesAdapter()
    result = adapter.translate_anthropic_messages_to_openai(messages=anthropic_messages)

    assert len(result) == 1
    assert result[0]["role"] == "user"
    assert isinstance(result[0]["content"], list)
    assert len(result[0]["content"]) == 2

    # Check text content
    assert result[0]["content"][0]["type"] == "text"
    assert result[0]["content"][0]["text"] == "Describe this forest path"

    # Check image content
    assert result[0]["content"][1]["type"] == "image_url"
    assert "image_url" in result[0]["content"][1]
    assert result[0]["content"][1]["image_url"]["url"] == "https://example.com/forest.jpg"


def test_translate_anthropic_messages_to_openai_tool_result_with_base64_image():
    """Test that base64 images in tool results are correctly translated to OpenAI format."""

    anthropic_messages = [
        AnthropicMessagesUserMessageParam(role="user", content=[{"type": "text", "text": "Take a screenshot"}]),
        AnthopicMessagesAssistantMessageParam(
            role="assistant",
            content=[
                {
                    "type": "tool_use",
                    "id": "toolu_01A09q90qw90lq917835lq9",
                    "name": "get_screenshot",
                    "input": {"area": "desktop"},
                }
            ],
        ),
        AnthropicMessagesUserMessageParam(
            role="user",
            content=[
                {
                    "type": "tool_result",
                    "tool_use_id": "toolu_01A09q90qw90lq917835lq9",
                    "content": [
                        {
                            "type": "image",
                            "source": {
                                "type": "base64",
                                "media_type": "image/jpeg",
                                "data": "/9j/4AAQSkZJRgABAQAAAQABAAD/2wBDAAEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQH/2wBDAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQH/wAARCAABAAEDASIAAhEBAxEB/8QAFQABAQAAAAAAAAAAAAAAAAAAAAv/xAAUEAEAAAAAAAAAAAAAAAAAAAAA/8QAFQEBAQAAAAAAAAAAAAAAAAAAAAX/xAAUEQEAAAAAAAAAAAAAAAAAAAAA/9oADAMBAAIRAxEAPwA/wA/==",
                            },
                        }
                    ],
                }
            ],
        ),
    ]

    adapter = LiteLLMAnthropicMessagesAdapter()
    result = adapter.translate_anthropic_messages_to_openai(messages=anthropic_messages)

    # Find the tool message in the result
    tool_message = None
    for msg in result:
        if isinstance(msg, dict) and msg.get("role") == "tool":
            tool_message = msg
            break

    assert tool_message is not None, "Tool message not found in result"
    assert isinstance(tool_message["content"], list)
    assert len(tool_message["content"]) == 1
    image_part = tool_message["content"][0]
    assert image_part["type"] == "image_url"
    assert image_part["image_url"]["url"].startswith("data:image/jpeg;base64,")
    assert "/9j/4AAQSkZJRgABAQAAAQABAAD" in image_part["image_url"]["url"]


def test_translate_anthropic_messages_to_openai_tool_result_with_url_image():
    """Test that URL-based images in tool results are correctly translated to OpenAI format."""

    anthropic_messages = [
        AnthropicMessagesUserMessageParam(
            role="user",
            content=[{"type": "text", "text": "Take a screenshot of the forest"}],
        ),
        AnthopicMessagesAssistantMessageParam(
            role="assistant",
            content=[
                {
                    "type": "tool_use",
                    "id": "toolu_01A09q90qw90lq917835lq9",
                    "name": "get_screenshot",
                    "input": {"area": "forest_path"},
                }
            ],
        ),
        AnthropicMessagesUserMessageParam(
            role="user",
            content=[
                {
                    "type": "tool_result",
                    "tool_use_id": "toolu_01A09q90qw90lq917835lq9",
                    "content": [
                        {
                            "type": "image",
                            "source": {
                                "type": "url",
                                "url": "https://i0.wp.com/picjumbo.com/wp-content/uploads/amazing-stone-path-in-forest-free-image.jpg",
                            },
                        }
                    ],
                }
            ],
        ),
    ]

    adapter = LiteLLMAnthropicMessagesAdapter()
    result = adapter.translate_anthropic_messages_to_openai(messages=anthropic_messages)

    # Find the tool message in the result
    tool_message = None
    for msg in result:
        if isinstance(msg, dict) and msg.get("role") == "tool":
            tool_message = msg
            break

    assert tool_message is not None, "Tool message not found in result"
    assert isinstance(tool_message["content"], list)
    assert len(tool_message["content"]) == 1
    image_part = tool_message["content"][0]
    assert image_part["type"] == "image_url"
    assert (
        image_part["image_url"]["url"]
        == "https://i0.wp.com/picjumbo.com/wp-content/uploads/amazing-stone-path-in-forest-free-image.jpg"
    )


def test_translate_anthropic_messages_to_openai_mixed_content_with_image():
    """Test that messages with mixed text and image content are correctly translated."""

    anthropic_messages = [
        AnthropicMessagesUserMessageParam(
            role="user",
            content=[
                {"type": "text", "text": "Here are two images:"},
                {
                    "type": "image",
                    "source": {
                        "type": "base64",
                        "media_type": "image/png",
                        "data": "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg==",
                    },
                },
                {"type": "text", "text": "and this one:"},
                {
                    "type": "image",
                    "source": {"type": "url", "url": "https://example.com/image2.jpg"},
                },
                {"type": "text", "text": "What's the difference?"},
            ],
        )
    ]

    adapter = LiteLLMAnthropicMessagesAdapter()
    result = adapter.translate_anthropic_messages_to_openai(messages=anthropic_messages)

    assert len(result) == 1
    assert result[0]["role"] == "user"
    assert isinstance(result[0]["content"], list)
    assert len(result[0]["content"]) == 5

    # Check text content
    assert result[0]["content"][0]["type"] == "text"
    assert result[0]["content"][0]["text"] == "Here are two images:"

    # Check first image (base64)
    assert result[0]["content"][1]["type"] == "image_url"
    assert result[0]["content"][1]["image_url"]["url"].startswith("data:image/png;base64,")

    # Check middle text
    assert result[0]["content"][2]["type"] == "text"
    assert result[0]["content"][2]["text"] == "and this one:"

    # Check second image (URL)
    assert result[0]["content"][3]["type"] == "image_url"
    assert result[0]["content"][3]["image_url"]["url"] == "https://example.com/image2.jpg"

    # Check final text
    assert result[0]["content"][4]["type"] == "text"
    assert result[0]["content"][4]["text"] == "What's the difference?"


def test_translate_anthropic_messages_to_openai_tool_use_with_signature():
    """Test that thought signatures from tool_use blocks are correctly extracted and placed in provider_specific_fields."""

    test_signature = "EpYECpMEAdHtim9iBECdK1l5uVIIXoZZmq+PUBH9nz3Q6EMeIdEqWwVb5GlxSNtxuSkFoseFco5U4zxN/lacJxD2WUjFvEyL2GOkbPgXFeCcgNBMEYVRg7UAr45KGeWJJmJMoheLHezKawI1L94vi2PsB9TDpWv4vyAx1vKG2PByiVmWWtd0rondsdbENNp2Rrz3ol1zha+XhOtyhTCdSWce8GVD/zElklL3C0h9HrsTQrnNyouaZa9KlXZJ72XDCIkIlV0m6EtxbzdMwbH4sLFOpifRlRn+AmzXjxvLovRtn2bXh/X3bUgPxqypaST57Dlpddlk1Mt0oJmGFtwB/FH1JmK21cIC06uXtlUc8lm/9cTQLd5hcEUX+XRrmTdzqxDgRttN8CRfVUAGE7Er+prN4yCIdNtEQdZm8zymEpHTkYplJ/hK7SMf9Iu1k+eCDFYCzvQuzLcJtNpRaGS1BbVA3va5JKrEu96G7a3Wl3DyzmrH8N3+RA+UIHvP6P5v93tI/eTyfMY54rKpLGkfFeeSMAr5aSoUZVYkvFI8xGEcIrqLWPDF91MclLZa7USSVql0wYu1G9KD10IkopeKkTIAl81WfoY5+Kw1o4CHo7bEQ6tfTuTB4IEywf1XKMBYHmsfAe5B9ferkLYtnAzzt1hoiK1m/2CjX8yQAknRLsnAuyeXfJZRZidVKYOKaSDftddbXJpIlJApC"

    anthropic_messages = [
        AnthropicMessagesUserMessageParam(
            role="user",
            content=[{"type": "text", "text": "What's the weather like in London?"}],
        ),
        AnthopicMessagesAssistantMessageParam(
            role="assistant",
            content=[
                {
                    "type": "tool_use",
                    "id": "call_386f67af31f9415781bc35071405",
                    "name": "get_weather",
                    "input": {"location": "London"},
                    "provider_specific_fields": {
                        "signature": test_signature,
                    },
                }
            ],
        ),
    ]

    adapter = LiteLLMAnthropicMessagesAdapter()
    result = adapter.translate_anthropic_messages_to_openai(messages=anthropic_messages)

    assert len(result) == 2
    assert result[1]["role"] == "assistant"
    assert "tool_calls" in result[1]
    assert len(result[1]["tool_calls"]) == 1

    # Verify thought signature is extracted and placed in provider_specific_fields
    tool_call = result[1]["tool_calls"][0]
    assert tool_call["id"] == "call_386f67af31f9415781bc35071405"
    assert "function" in tool_call
    assert "provider_specific_fields" in tool_call["function"]
    assert tool_call["function"]["provider_specific_fields"]["thought_signature"] == test_signature


def test_translate_anthropic_messages_to_openai_tool_result_with_multiple_content_items():
    """
    Test that tool_result with multiple content items creates a single tool message
    (not multiple messages with the same tool_call_id).

    This is a regression test for the bug:
    "each tool_use must have a single result. Found multiple `tool_result` blocks with id"

    When a tool_result has a list of content items (e.g., text + image), we should create
    ONE tool message with combined content, not multiple tool messages with the same ID.
    """

    anthropic_messages = [
        AnthropicMessagesUserMessageParam(
            role="user",
            content=[{"type": "text", "text": "Take a screenshot and describe it"}],
        ),
        AnthopicMessagesAssistantMessageParam(
            role="assistant",
            content=[
                {
                    "type": "tool_use",
                    "id": "toolu_016hYHBkTf4JDF3p22UoYk5C",
                    "name": "screenshot_tool",
                    "input": {},
                }
            ],
        ),
        AnthropicMessagesUserMessageParam(
            role="user",
            content=[
                {
                    "type": "tool_result",
                    "tool_use_id": "toolu_016hYHBkTf4JDF3p22UoYk5C",
                    "content": [
                        {"type": "text", "text": "Here is the screenshot:"},
                        {
                            "type": "image",
                            "source": {
                                "type": "base64",
                                "media_type": "image/png",
                                "data": "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg==",
                            },
                        },
                        {"type": "text", "text": "Screenshot captured successfully."},
                    ],
                }
            ],
        ),
    ]

    adapter = LiteLLMAnthropicMessagesAdapter()
    result = adapter.translate_anthropic_messages_to_openai(messages=anthropic_messages)

    # Count how many tool messages have the same tool_call_id
    tool_messages = [msg for msg in result if isinstance(msg, dict) and msg.get("role") == "tool"]
    tool_call_ids = [msg.get("tool_call_id") for msg in tool_messages]

    # The critical assertion: each tool_call_id should appear only ONCE
    assert len(tool_call_ids) == len(set(tool_call_ids)), (
        f"Bug: Found duplicate tool_call_ids! "
        f"Each tool_use must have exactly one tool_result. "
        f"tool_call_ids: {tool_call_ids}"
    )

    # There should be exactly one tool message
    assert len(tool_messages) == 1, f"Expected 1 tool message, got {len(tool_messages)}"

    # The content should be a list with all items combined
    tool_message = tool_messages[0]
    assert tool_message["tool_call_id"] == "toolu_016hYHBkTf4JDF3p22UoYk5C"
    assert isinstance(tool_message["content"], list), "Multiple content items should be combined into a list"
    assert len(tool_message["content"]) == 3, f"Expected 3 content items, got {len(tool_message['content'])}"

    # Verify content types
    assert tool_message["content"][0]["type"] == "text"
    assert tool_message["content"][0]["text"] == "Here is the screenshot:"
    assert tool_message["content"][1]["type"] == "image_url"
    assert tool_message["content"][2]["type"] == "text"
    assert tool_message["content"][2]["text"] == "Screenshot captured successfully."


def test_translate_anthropic_messages_to_openai_tool_result_single_item_backward_compat():
    """
    Test that tool_result with a single content item maintains backward compatibility
    by returning a string content (not a list).
    """

    anthropic_messages = [
        AnthropicMessagesUserMessageParam(
            role="user",
            content=[{"type": "text", "text": "Get the weather"}],
        ),
        AnthopicMessagesAssistantMessageParam(
            role="assistant",
            content=[
                {
                    "type": "tool_use",
                    "id": "toolu_single_item",
                    "name": "get_weather",
                    "input": {"location": "Boston"},
                }
            ],
        ),
        AnthropicMessagesUserMessageParam(
            role="user",
            content=[
                {
                    "type": "tool_result",
                    "tool_use_id": "toolu_single_item",
                    "content": [
                        {"type": "text", "text": "72°F and sunny"},
                    ],
                }
            ],
        ),
    ]

    adapter = LiteLLMAnthropicMessagesAdapter()
    result = adapter.translate_anthropic_messages_to_openai(messages=anthropic_messages)

    tool_messages = [msg for msg in result if isinstance(msg, dict) and msg.get("role") == "tool"]

    assert len(tool_messages) == 1
    tool_message = tool_messages[0]

    # Single item should be a string for backward compatibility
    assert isinstance(tool_message["content"], str), (
        f"Single content item should be a string for backward compatibility, got {type(tool_message['content'])}"
    )
    assert tool_message["content"] == "72°F and sunny"


def test_streaming_chunk_with_both_text_and_tool_calls_issue_18238():
    """
    When a streaming choice contains both text content and tool_calls,
    both should be processed (tool_calls should not be ignored).
    """
    # streaming choice with both text and tool_calls
    choices = [
        StreamingChoices(
            finish_reason=None,
            index=0,
            delta=Delta(
                provider_specific_fields=None,
                content="Here is some text for litellm",
                role=None,
                function_call=None,
                tool_calls=[
                    ChatCompletionDeltaToolCall(
                        id="toolu_bdrk_013xRVejhv3ybmLEGCoZib2b",
                        function=Function(arguments='{"cmd": "init"}', name="Bash"),
                        type="function",
                        index=0,
                    )
                ],
                audio=None,
            ),
            logprobs=None,
        )
    ]

    adapter = LiteLLMAnthropicMessagesAdapter()

    # When both text and tool_calls exist, tool_calls (input_json_delta) takes priority
    (
        type_of_content,
        content_block_delta,
    ) = adapter._translate_streaming_openai_chunk_to_anthropic(choices=choices)

    assert type_of_content == "input_json_delta"
    assert content_block_delta["partial_json"] == '{"cmd": "init"}'

    # When both text and tool_calls exist, tool_use should be detected and tool name captured
    (
        block_type,
        content_block_start,
    ) = adapter.translate_streaming_openai_chunk_to_anthropic_content_block(choices=choices)

    assert block_type == "tool_use"
    assert content_block_start["name"] == "Bash"
    assert content_block_start["id"] == "toolu_bdrk_013xRVejhv3ybmLEGCoZib2b"


def test_streaming_chunk_with_text_and_empty_tool_calls_returns_text_delta():
    """
    Some OpenAI-compatible providers emit `tool_calls: []` on regular text chunks.

    Empty tool_calls should be treated as no tool call so the Anthropic adapter
    does not shadow text with an empty input_json_delta.
    """
    choices = [
        StreamingChoices(
            finish_reason=None,
            index=0,
            delta=Delta(
                provider_specific_fields=None,
                content="Hello from vLLM",
                role="assistant",
                function_call=None,
                tool_calls=[],
                audio=None,
            ),
            logprobs=None,
        )
    ]

    adapter = LiteLLMAnthropicMessagesAdapter()

    (
        type_of_content,
        content_block_delta,
    ) = adapter._translate_streaming_openai_chunk_to_anthropic(choices=choices)

    assert type_of_content == "text_delta"
    assert content_block_delta["type"] == "text_delta"
    assert content_block_delta["text"] == "Hello from vLLM"

    (
        block_type,
        content_block_start,
    ) = adapter.translate_streaming_openai_chunk_to_anthropic_content_block(choices=choices)

    assert block_type == "text"
    assert content_block_start == {"type": "text", "text": ""}


# ============================================================================
# Cache Control Transformation Tests
# ============================================================================

# Model constant for cache control tests
CACHE_CONTROL_BEDROCK_CONVERSE_MODEL = "bedrock/converse/global.anthropic.claude-opus-4-5-20251101-v1:0"
CACHE_CONTROL_NON_ANTHROPIC_MODEL = "gpt-4"
# Bedrock Application Inference Profile ARN: the string contains neither
# "anthropic" nor "claude", so the model can only be recognized via its ARN shape
CACHE_CONTROL_BEDROCK_ARN_MODEL = (
    "bedrock/converse/arn:aws:bedrock:us-east-1:123456789012:application-inference-profile/abcdef123456"
)


def test_should_add_cache_control_for_anthropic_model():
    """Should add cache_control to target for Anthropic Claude models."""
    adapter = LiteLLMAnthropicMessagesAdapter()
    cache_control = {"type": "ephemeral"}

    for model in [
        CACHE_CONTROL_BEDROCK_CONVERSE_MODEL,
        "anthropic/claude-sonnet-4-5",
        "claude-opus-4-5-20251101",
        "vertex_ai/claude-3-sonnet@20240229",
    ]:
        target = {}
        adapter._add_cache_control_if_applicable({"cache_control": cache_control}, target, model)
        assert "cache_control" in target
        assert target["cache_control"] == cache_control


def test_should_not_add_cache_control_for_non_anthropic_model():
    """Should not add cache_control for non-Anthropic models."""
    adapter = LiteLLMAnthropicMessagesAdapter()
    cache_control = {"type": "ephemeral"}

    for model in [
        CACHE_CONTROL_NON_ANTHROPIC_MODEL,
        "openai/gpt-4-turbo",
    ]:
        target = {}
        adapter._add_cache_control_if_applicable({"cache_control": cache_control}, target, model)
        assert "cache_control" not in target


def test_should_add_cache_control_for_gemini_model():
    adapter = LiteLLMAnthropicMessagesAdapter()
    cache_control = {"type": "ephemeral", "ttl": "1h"}

    for model in [
        "gemini-3.5-flash",
        "gemini/gemini-3.5-flash",
        "gemini-3.1-pro-preview",
        "vertex_ai/gemini-2.5-pro",
    ]:
        target = {}
        adapter._add_cache_control_if_applicable({"cache_control": cache_control}, target, model)
        assert target.get("cache_control") == cache_control


def test_cache_control_preserved_in_text_content_for_gemini():
    anthropic_messages = [
        AnthropicMessagesUserMessageParam(
            role="user",
            content=[
                {
                    "type": "text",
                    "text": "This is cached content",
                    "cache_control": {"type": "ephemeral", "ttl": "1h"},
                }
            ],
        )
    ]

    adapter = LiteLLMAnthropicMessagesAdapter()
    result = adapter.translate_anthropic_messages_to_openai(
        messages=anthropic_messages, model="gemini/gemini-3.5-flash"
    )

    assert len(result) == 1
    assert result[0]["content"][0]["cache_control"] == {"type": "ephemeral", "ttl": "1h"}


@pytest.mark.parametrize(
    "model",
    [
        "bedrock/amazon.nova-lite-v1:0",
        "bedrock/us.amazon.nova-2-lite-v1:0",
        "bedrock/converse/amazon.nova-pro-v1:0",
        "bedrock/invoke/amazon.nova-micro-v1:0",
    ],
)
def test_cache_control_reaches_bedrock_nova_from_system_and_messages(model):
    cache_control = {"type": "ephemeral"}
    result = LiteLLMAnthropicMessagesAdapter().translate_anthropic_to_openai(
        anthropic_message_request={
            "model": model,
            "max_tokens": 16,
            "system": [{"type": "text", "text": "notes", "cache_control": cache_control}],
            "messages": [{"role": "user", "content": [{"type": "text", "text": "hi", "cache_control": cache_control}]}],
        }
    )[0]

    assert [message["content"] for message in result["messages"]] == [
        [{"type": "text", "text": "notes", "cache_control": cache_control}],
        [{"type": "text", "text": "hi", "cache_control": cache_control}],
    ]


def test_should_not_add_cache_control_when_none():
    """Should not add cache_control when source has None or empty cache_control."""
    adapter = LiteLLMAnthropicMessagesAdapter()

    for source in [
        {"cache_control": None},
        {"cache_control": {}},
        {"cache_control": ""},
        {},
    ]:
        target = {}
        adapter._add_cache_control_if_applicable(source, target, CACHE_CONTROL_BEDROCK_CONVERSE_MODEL)
        assert "cache_control" not in target


def test_should_not_add_cache_control_when_model_none():
    """Should not add cache_control when model is None or empty."""
    adapter = LiteLLMAnthropicMessagesAdapter()
    cache_control = {"type": "ephemeral"}

    for model in [None, ""]:
        target = {}
        adapter._add_cache_control_if_applicable({"cache_control": cache_control}, target, model)
        assert "cache_control" not in target


def test_cache_control_preserved_in_text_content_for_claude():
    """Cache control should be preserved in text content for Claude models."""
    anthropic_messages = [
        AnthropicMessagesUserMessageParam(
            role="user",
            content=[
                {
                    "type": "text",
                    "text": "This is cached content",
                    "cache_control": {"type": "ephemeral"},
                }
            ],
        )
    ]

    adapter = LiteLLMAnthropicMessagesAdapter()
    result = adapter.translate_anthropic_messages_to_openai(
        messages=anthropic_messages, model=CACHE_CONTROL_BEDROCK_CONVERSE_MODEL
    )

    assert len(result) == 1
    assert result[0]["content"][0]["cache_control"] == {"type": "ephemeral"}


def test_cache_control_not_preserved_for_non_claude_model():
    """Cache control should NOT be preserved for non-Claude models."""
    anthropic_messages = [
        AnthropicMessagesUserMessageParam(
            role="user",
            content=[
                {
                    "type": "text",
                    "text": "This is cached content",
                    "cache_control": {"type": "ephemeral"},
                }
            ],
        )
    ]

    adapter = LiteLLMAnthropicMessagesAdapter()
    result = adapter.translate_anthropic_messages_to_openai(
        messages=anthropic_messages, model=CACHE_CONTROL_NON_ANTHROPIC_MODEL
    )

    assert len(result) == 1
    assert "cache_control" not in result[0]["content"][0]


@pytest.mark.parametrize(
    "model, expected",
    [
        (CACHE_CONTROL_BEDROCK_ARN_MODEL, True),
        (
            "arn:aws-us-gov:bedrock:us-gov-west-1:123:application-inference-profile/x",
            True,
        ),
        ("bedrock/amazon.titan-text-express-v1", False),
        ("arn:aws:sagemaker:us-east-1:123:endpoint/my-endpoint", False),
        ("arn:aws:sagemaker:us-east-1:123:endpoint/my-bedrock-transcriber", False),
        (CACHE_CONTROL_NON_ANTHROPIC_MODEL, False),
    ],
)
def test_is_bedrock_arn_model(model, expected):
    """is_bedrock_arn_model requires an ARN with bedrock in the service field, not just anywhere."""
    assert LiteLLMAnthropicMessagesAdapter.is_bedrock_arn_model(model) is expected


def test_cache_control_preserved_for_bedrock_arn_inference_profile():
    """
    Regression for https://github.com/BerriAI/litellm/issues/26625

    Bedrock Application Inference Profile ARNs hide the underlying Claude model
    name, so cache_control must still be preserved through the /v1/messages adapter.
    """
    anthropic_messages = [
        AnthropicMessagesUserMessageParam(
            role="user",
            content=[
                {
                    "type": "text",
                    "text": "This is cached content",
                    "cache_control": {"type": "ephemeral"},
                }
            ],
        )
    ]

    adapter = LiteLLMAnthropicMessagesAdapter()
    result = adapter.translate_anthropic_messages_to_openai(
        messages=anthropic_messages, model=CACHE_CONTROL_BEDROCK_ARN_MODEL
    )

    assert len(result) == 1
    assert result[0]["content"][0]["cache_control"] == {"type": "ephemeral"}


def test_cache_control_fix_does_not_broaden_claude_detection():
    """
    The cache_control fix is scoped to _add_cache_control_if_applicable; it must not
    make is_anthropic_claude_model treat ARN profiles as Claude, which would route
    thinking params through unmodified and break non-Claude Bedrock profiles.
    """
    assert LiteLLMAnthropicMessagesAdapter.is_anthropic_claude_model(CACHE_CONTROL_BEDROCK_ARN_MODEL) is False


def test_thinking_preserved_for_bedrock_arn_inference_profile():
    """
    Regression: opaque Bedrock Application Inference Profile ARNs hide the underlying
    Claude model name, so on /v1/messages a `thinking` param must be preserved as
    `thinking` (not rewritten to `reasoning_effort`). Otherwise `additional_drop_params:
    ["thinking"]` runs after the rewrite and has nothing left to drop, and the Bedrock
    Converse body re-expands reasoning_effort back into additionalModelRequestFields.thinking.
    """
    adapter = LiteLLMAnthropicMessagesAdapter()
    thinking = {"type": "enabled", "budget_tokens": 1024}

    new_kwargs = {"model": CACHE_CONTROL_BEDROCK_ARN_MODEL}
    adapter._translate_thinking_to_openai(cast(Any, {"thinking": thinking}), cast(Any, new_kwargs))

    assert new_kwargs["thinking"] == thinking
    assert "reasoning_effort" not in new_kwargs

    assert LiteLLMAnthropicMessagesAdapter.translate_thinking_for_model(thinking, CACHE_CONTROL_BEDROCK_ARN_MODEL) == {
        "thinking": thinking
    }


def test_thinking_still_translated_to_reasoning_effort_for_non_claude_model():
    """
    The bedrock-ARN gate must not broaden to every model: a genuine non-Claude model
    still has `thinking` converted to `reasoning_effort` so it does not hit an
    UnsupportedParamsError downstream.
    """
    adapter = LiteLLMAnthropicMessagesAdapter()
    thinking = {"type": "enabled", "budget_tokens": 1024}

    new_kwargs = {"model": CACHE_CONTROL_NON_ANTHROPIC_MODEL}
    adapter._translate_thinking_to_openai(cast(Any, {"thinking": thinking}), cast(Any, new_kwargs))

    assert "thinking" not in new_kwargs
    assert new_kwargs["reasoning_effort"] == "low"


@pytest.mark.parametrize(
    "output_effort, drop_params, reasoning_effort",
    [
        pytest.param("low", False, "low", id="lower-effort-wins"),
        pytest.param("high", False, "high", id="a-stronger-effort-wins-over-the-budget"),
        pytest.param("turbo", False, "turbo", id="unknown-effort-goes-to-the-target"),
        pytest.param("turbo", True, "medium", id="drop-params-drops-an-unknown-effort-for-the-budget"),
        pytest.param("none", True, "none", id="drop-params-keeps-a-known-effort"),
        pytest.param("default", False, "medium", id="default-names-no-level-so-the-budget-decides"),
    ],
)
def test_explicit_output_effort_beside_an_enabled_budget_reaches_a_non_claude_model_over_the_budget(
    output_effort: str, drop_params: bool, reasoning_effort: str
) -> None:
    new_kwargs: Final = {"model": CACHE_CONTROL_NON_ANTHROPIC_MODEL}
    LiteLLMAnthropicMessagesAdapter()._translate_thinking_to_openai(
        cast(
            Any,
            {
                "thinking": {"type": "enabled", "budget_tokens": DEFAULT_REASONING_EFFORT_MEDIUM_THINKING_BUDGET},
                "output_config": {"effort": output_effort},
            },
        ),
        cast(Any, new_kwargs),
        drop_params=drop_params,
    )

    assert new_kwargs["reasoning_effort"] == reasoning_effort


@pytest.mark.parametrize("drop_params", [True, False], ids=["drop_params", "no-drop_params"])
def test_explicit_output_effort_the_model_refuses_sends_what_the_budget_alone_sends_under_drop_params(
    openai_model_without_low_tiers: str, drop_params: bool
) -> None:
    def sent_effort(output_config: Mapping[str, object]) -> object:
        new_kwargs: Final = {"model": openai_model_without_low_tiers}
        LiteLLMAnthropicMessagesAdapter()._translate_thinking_to_openai(
            cast(
                Any,
                {
                    "thinking": {"type": "enabled", "budget_tokens": DEFAULT_REASONING_EFFORT_MEDIUM_THINKING_BUDGET},
                    **output_config,
                },
            ),
            cast(Any, new_kwargs),
            custom_llm_provider="openai",
            drop_params=drop_params,
        )
        return new_kwargs.get("reasoning_effort")

    assert sent_effort({"output_config": {"effort": "low"}}) == (sent_effort({}) if drop_params else "low")


def test_explicit_output_effort_beside_a_budget_on_a_custom_named_deployment_follows_its_base_model() -> None:
    def sent_effort(model: str, deployment_model_info: Mapping[str, object] | None) -> object:
        new_kwargs: Final = {"model": model}
        LiteLLMAnthropicMessagesAdapter()._translate_thinking_to_openai(
            cast(
                Any,
                {
                    "thinking": {"type": "enabled", "budget_tokens": DEFAULT_REASONING_EFFORT_HIGH_THINKING_BUDGET},
                    "output_config": {"effort": "low"},
                },
            ),
            cast(Any, new_kwargs),
            custom_llm_provider="azure",
            deployment_model_info=deployment_model_info,
            drop_params=True,
        )
        return new_kwargs.get("reasoning_effort")

    assert sent_effort("azure/my-pro-deployment", {"base_model": "azure/gpt-5.4-pro"}) == sent_effort(
        "azure/gpt-5.4-pro", None
    )


@pytest.mark.parametrize("report_reasoning_drops", [True, False], ids=["request-path", "side-caller"])
@pytest.mark.parametrize("output_effort", ["low", "turbo"], ids=["refused-by-the-model", "unknown"])
def test_only_the_request_path_warns_when_drop_params_swaps_the_output_effort_for_the_budgets(
    openai_model_without_low_tiers: str,
    output_effort: str,
    report_reasoning_drops: bool,
    caplog: pytest.LogCaptureFixture,
) -> None:
    new_kwargs: Final = {"model": openai_model_without_low_tiers}
    with caplog.at_level(logging.WARNING, logger="LiteLLM"):
        LiteLLMAnthropicMessagesAdapter()._translate_thinking_to_openai(
            cast(
                Any,
                {
                    "thinking": {"type": "enabled", "budget_tokens": DEFAULT_REASONING_EFFORT_MEDIUM_THINKING_BUDGET},
                    "output_config": {"effort": output_effort},
                },
            ),
            cast(Any, new_kwargs),
            custom_llm_provider="openai",
            drop_params=True,
            report_reasoning_drops=report_reasoning_drops,
        )

    assert new_kwargs["reasoning_effort"] == "medium"
    assert (
        any("Dropping output_config.effort" in record.getMessage() for record in caplog.records)
        is report_reasoning_drops
    )


def test_unknown_output_effort_beside_disabled_thinking_sends_none_without_a_drop_warning(
    caplog: pytest.LogCaptureFixture,
) -> None:
    new_kwargs: Final = {"model": CACHE_CONTROL_NON_ANTHROPIC_MODEL}
    with caplog.at_level(logging.WARNING, logger="LiteLLM"):
        LiteLLMAnthropicMessagesAdapter()._translate_thinking_to_openai(
            cast(Any, {"thinking": {"type": "disabled"}, "output_config": {"effort": "turbo"}}),
            cast(Any, new_kwargs),
            drop_params=True,
        )

    assert new_kwargs["reasoning_effort"] == "none"
    assert [record.getMessage() for record in caplog.records if "Dropping" in record.getMessage()] == []


def test_thinking_disabled_translated_to_reasoning_effort_none_for_non_claude_model():
    adapter = LiteLLMAnthropicMessagesAdapter()
    thinking = {"type": "disabled"}

    new_kwargs = {"model": CACHE_CONTROL_NON_ANTHROPIC_MODEL}
    adapter._translate_thinking_to_openai(cast(Any, {"thinking": thinking}), cast(Any, new_kwargs))

    assert "thinking" not in new_kwargs
    assert new_kwargs["reasoning_effort"] == "none"


def test_thinking_disabled_stays_plain_string_when_auto_summary_enabled():
    import litellm

    adapter = LiteLLMAnthropicMessagesAdapter()
    thinking = {"type": "disabled"}

    original = litellm.reasoning_auto_summary
    try:
        litellm.reasoning_auto_summary = True
        new_kwargs = {"model": CACHE_CONTROL_NON_ANTHROPIC_MODEL}
        adapter._translate_thinking_to_openai(cast(Any, {"thinking": thinking}), cast(Any, new_kwargs))
    finally:
        litellm.reasoning_auto_summary = original

    assert new_kwargs["reasoning_effort"] == "none"


@pytest.mark.parametrize(
    "model",
    [
        # SDK-style model with the provider prefix intact
        "bedrock/converse/us.anthropic.claude-opus-4-7",
        # what the bridge actually sees in the proxy: get_llm_provider has
        # already stripped the `bedrock/` prefix by the time it translates
        "converse/us.anthropic.claude-opus-4-7",
    ],
)
def test_adaptive_thinking_output_config_effort_preserved_for_claude_model(model):
    """
    Regression: Claude Code drives adaptive thinking as `thinking: {"type": "adaptive"}`
    plus `output_config: {"effort": "max"}`. The Claude branch of the thinking translator
    forwarded `thinking` verbatim but returned early without reading `output_config`, and
    the handler strips the raw key from extra_kwargs, so the effort tier never reached the
    backend. On Bedrock Converse, adaptive thinking without effort streams zero reasoning
    blocks. The `format` subkey must still be excluded (it is translated to
    `response_format` separately).

    Bedrock keeps taking the tier as `output_config`, which attaches it without disturbing
    `thinking`. Driving the translated request through the provider's own param mapping is what
    makes the second half a claim about the wire rather than about an intermediate key.
    """
    from litellm.types.llms.anthropic import AnthropicMessagesRequest
    from litellm.utils import get_optional_params

    anthropic_request = AnthropicMessagesRequest(
        model=model,
        max_tokens=1024,
        messages=[{"role": "user", "content": "hi"}],
        thinking={"type": "adaptive"},
        output_config={
            "effort": "max",
            "format": {"type": "json_schema", "schema": {"type": "object", "properties": {}}},
        },
    )

    adapter = LiteLLMAnthropicMessagesAdapter()
    openai_request, _ = adapter.translate_anthropic_to_openai(anthropic_message_request=anthropic_request)

    assert openai_request["thinking"] == {"type": "adaptive"}
    assert openai_request["output_config"] == {"effort": "max"}
    assert "reasoning_effort" not in openai_request
    assert "response_format" in openai_request

    on_the_wire = get_optional_params(
        model=model,
        custom_llm_provider="bedrock",
        thinking=openai_request["thinking"],
        output_config=openai_request["output_config"],
    )

    assert on_the_wire["output_config"] == {"effort": "max"}


@pytest.mark.parametrize(
    "blue_model, red_model",
    [
        ("converse/global.openai.gpt-daybreak-blue-6-sol", "converse/global.openai.gpt-6-cyber"),
        ("global.openai.gpt-daybreak-blue-6-sol", "global.openai.gpt-6-cyber"),
    ],
)
def test_claude_code_adaptive_thinking_reaches_daybreak_blue_on_converse_as_reasoning_effort(
    blue_model: str, red_model: str, local_model_cost_map: None
) -> None:
    """Claude Code sends ``thinking: {"type": "adaptive"}`` plus ``output_config.effort``. For a GPT target the
    adapter turns that into ``reasoning_effort``, and Converse has to send it as ``reasoning.effort``. Daybreak
    Blue used to get an Anthropic ``thinking`` block instead (Bedrock 400) while Red, whose row is identical
    except for the name, got ``reasoning.effort``; the two must now leave byte-identical.

    The body carries a tool, as every Claude Code request does: without one, an unprefixed GPT 5.6+ id such as
    Red goes to bedrock-runtime's native Chat Completions instead of Converse. The Responses bridge is off, as
    on the sync path, because an unprefixed id that lists ``/v1/responses`` would otherwise bridge there."""
    from litellm.llms.bedrock.chat.converse_transformation import AmazonConverseConfig
    from litellm.types.llms.anthropic import AnthropicMessagesRequest
    from litellm.utils import get_optional_params

    def converse_reasoning_fields(model: str) -> Mapping[str, object]:
        anthropic_request: Final = AnthropicMessagesRequest(
            model=model,
            max_tokens=32000,
            messages=[{"role": "user", "content": "hi"}],
            thinking={"type": "adaptive", "display": "omitted"},
            output_config={"effort": "high"},
            tools=[
                {
                    "name": "Read",
                    "description": "Read a file from the local filesystem.",
                    "input_schema": {
                        "type": "object",
                        "properties": {"file_path": {"type": "string"}},
                        "required": ["file_path"],
                    },
                }
            ],
        )
        openai_request, _ = LiteLLMAnthropicMessagesAdapter().translate_anthropic_to_openai(
            anthropic_message_request=anthropic_request
        )
        request_kwargs: Final = {
            key: openai_request[key]
            for key in ("reasoning_effort", "thinking", "output_config", "tools")
            if key in openai_request
        }
        optional_params: Final = get_optional_params(
            model=model,
            custom_llm_provider="bedrock",
            _litellm_responses_api_bridge_allowed=False,
            **request_kwargs,
        )
        _, additional_request_params, _, _ = AmazonConverseConfig()._prepare_request_params(optional_params, model)
        return additional_request_params

    blue: Final = converse_reasoning_fields(blue_model)

    assert "thinking" not in blue
    assert blue["reasoning"] == {"effort": "high"}
    assert blue == converse_reasoning_fields(red_model)


def test_adaptive_thinking_format_only_output_config_not_forwarded_for_claude_model():
    """When `output_config` carries only `format`, nothing effort-bearing remains, so the
    translator must not forward an empty `output_config` dict."""
    from litellm.types.llms.anthropic import AnthropicMessagesRequest

    anthropic_request = AnthropicMessagesRequest(
        model="bedrock/converse/us.anthropic.claude-opus-4-7",
        max_tokens=1024,
        messages=[{"role": "user", "content": "hi"}],
        thinking={"type": "adaptive"},
        output_config={"format": {"type": "json_schema", "schema": {"type": "object", "properties": {}}}},
    )

    adapter = LiteLLMAnthropicMessagesAdapter()
    openai_request, _ = adapter.translate_anthropic_to_openai(anthropic_message_request=anthropic_request)

    assert openai_request["thinking"] == {"type": "adaptive"}
    assert "output_config" not in openai_request


def test_adaptive_thinking_output_config_not_forwarded_for_non_bedrock_claude_model():
    """`output_config` is never forwarded raw to a bridged provider: openrouter and friends accept
    `thinking` but reject that param with UnsupportedParamsError when drop_params is off.

    Regression: the tier used to be dropped along with it, so an openrouter Claude deployment got a
    bare adaptive `thinking` block and the caller's effort did nothing, byte-identical for `max` and
    `minimal`. It now travels as `reasoning_effort`, which that provider does accept."""
    from litellm.types.llms.anthropic import AnthropicMessagesRequest

    anthropic_request = AnthropicMessagesRequest(
        model="openrouter/anthropic/claude-opus-4.7",
        max_tokens=1024,
        messages=[{"role": "user", "content": "hi"}],
        thinking={"type": "adaptive"},
        output_config={"effort": "max"},
    )

    adapter = LiteLLMAnthropicMessagesAdapter()
    openai_request, _ = adapter.translate_anthropic_to_openai(
        anthropic_message_request=anthropic_request, custom_llm_provider="openrouter"
    )

    assert openai_request["thinking"] == {"type": "adaptive"}
    assert "output_config" not in openai_request
    assert openai_request["reasoning_effort"] == "max"


@pytest.mark.parametrize("effort", ["minimal", "low", "medium", "high", "xhigh", "max"])
def test_every_adaptive_effort_tier_reaches_a_bridged_claude_target(effort):
    """The tier the caller asked for is the tier the bridge carries, for every level. The bug was
    invisible per-request because each call returned 200; only comparing two tiers showed the
    upstream body was the same either way."""
    from litellm.types.llms.anthropic import AnthropicMessagesRequest

    adapter = LiteLLMAnthropicMessagesAdapter()
    openai_request, _ = adapter.translate_anthropic_to_openai(
        anthropic_message_request=AnthropicMessagesRequest(
            model="openrouter/anthropic/claude-opus-4.7",
            max_tokens=1024,
            messages=[{"role": "user", "content": "hi"}],
            thinking={"type": "adaptive"},
            output_config={"effort": effort},
        ),
        custom_llm_provider="openrouter",
    )

    assert openai_request["reasoning_effort"] == effort


def test_adaptive_thinking_without_a_tier_leaves_a_claude_target_on_its_own_default():
    """Adaptive with no `output_config.effort` must stay bare, so the provider's own adaptive
    default still decides. Inventing a tier here would silently override it."""
    from litellm.types.llms.anthropic import AnthropicMessagesRequest

    adapter = LiteLLMAnthropicMessagesAdapter()
    openai_request, _ = adapter.translate_anthropic_to_openai(
        anthropic_message_request=AnthropicMessagesRequest(
            model="openrouter/anthropic/claude-opus-4-7",
            max_tokens=1024,
            messages=[{"role": "user", "content": "hi"}],
            thinking={"type": "adaptive"},
        )
    )

    assert openai_request["thinking"] == {"type": "adaptive"}
    assert "reasoning_effort" not in openai_request
    assert "output_config" not in openai_request


def test_budgeted_thinking_on_a_claude_target_keeps_its_budget_and_gains_no_tier():
    """`enabled` + `budget_tokens` is more precise than any tier, so the bridge must forward it
    untouched rather than coarsening it into a `reasoning_effort` bucket."""
    from litellm.types.llms.anthropic import AnthropicMessagesRequest

    adapter = LiteLLMAnthropicMessagesAdapter()
    openai_request, _ = adapter.translate_anthropic_to_openai(
        anthropic_message_request=AnthropicMessagesRequest(
            model="openrouter/anthropic/claude-opus-4-7",
            max_tokens=1024,
            messages=[{"role": "user", "content": "hi"}],
            thinking={"type": "enabled", "budget_tokens": 8000},
            output_config={"effort": "max"},
        )
    )

    assert openai_request["thinking"] == {"type": "enabled", "budget_tokens": 8000}
    assert "reasoning_effort" not in openai_request


def test_stop_sequences_translated_to_stop_for_non_claude_model():
    from litellm.types.llms.anthropic import AnthropicMessagesRequest

    anthropic_request = AnthropicMessagesRequest(
        model=CACHE_CONTROL_NON_ANTHROPIC_MODEL,
        max_tokens=1024,
        messages=[{"role": "user", "content": "hi"}],
        stop_sequences=["</block>"],
    )

    adapter = LiteLLMAnthropicMessagesAdapter()
    openai_request, _ = adapter.translate_anthropic_to_openai(anthropic_message_request=anthropic_request)

    assert openai_request["stop"] == ["</block>"]
    assert "stop_sequences" not in openai_request


@pytest.mark.parametrize(
    ("anthropic_tier", "openai_tier"),
    [("standard_only", "default"), ("auto", "auto")],
)
def test_anthropic_service_tier_translated_to_openai_tier_for_non_claude_model(
    anthropic_tier: str, openai_tier: str
) -> None:
    completion_kwargs, _ = LiteLLMMessagesToCompletionTransformationHandler._prepare_completion_kwargs(
        max_tokens=64,
        messages=[{"role": "user", "content": "hi"}],
        model="azure/gpt-4.1",
        extra_kwargs={"service_tier": anthropic_tier},
    )

    assert completion_kwargs.get("service_tier") == openai_tier, completion_kwargs


def test_empty_stop_sequences_does_not_set_stop():
    from litellm.types.llms.anthropic import AnthropicMessagesRequest

    anthropic_request = AnthropicMessagesRequest(
        model=CACHE_CONTROL_NON_ANTHROPIC_MODEL,
        max_tokens=1024,
        messages=[{"role": "user", "content": "hi"}],
        stop_sequences=[],
    )

    adapter = LiteLLMAnthropicMessagesAdapter()
    openai_request, _ = adapter.translate_anthropic_to_openai(anthropic_message_request=anthropic_request)

    assert "stop" not in openai_request


def test_cache_control_preserved_in_image_content_for_claude():
    """Cache control should be preserved in image content for Claude models."""
    anthropic_messages = [
        AnthropicMessagesUserMessageParam(
            role="user",
            content=[
                {
                    "type": "image",
                    "source": {
                        "type": "base64",
                        "media_type": "image/png",
                        "data": "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg==",
                    },
                    "cache_control": {"type": "ephemeral"},
                }
            ],
        )
    ]

    adapter = LiteLLMAnthropicMessagesAdapter()
    result = adapter.translate_anthropic_messages_to_openai(
        messages=anthropic_messages, model=CACHE_CONTROL_BEDROCK_CONVERSE_MODEL
    )

    assert len(result) == 1
    assert result[0]["content"][0]["cache_control"] == {"type": "ephemeral"}


def test_cache_control_preserved_in_document_content_for_claude():
    """Cache control should be preserved in document content for Claude models."""
    anthropic_messages = [
        AnthropicMessagesUserMessageParam(
            role="user",
            content=[
                {
                    "type": "document",
                    "source": {
                        "type": "base64",
                        "media_type": "application/pdf",
                        "data": "JVBERi0xLjQKJeLjz9MK",
                    },
                    "cache_control": {"type": "ephemeral"},
                }
            ],
        )
    ]

    adapter = LiteLLMAnthropicMessagesAdapter()
    result = adapter.translate_anthropic_messages_to_openai(
        messages=anthropic_messages, model=CACHE_CONTROL_BEDROCK_CONVERSE_MODEL
    )

    assert len(result) == 1
    assert result[0]["content"][0]["cache_control"] == {"type": "ephemeral"}


def test_cache_control_preserved_in_tool_result_for_claude():
    """Cache control should be preserved in tool_result for Claude models."""
    anthropic_messages = [
        AnthropicMessagesUserMessageParam(
            role="user",
            content=[
                {
                    "type": "tool_result",
                    "tool_use_id": "toolu_01234",
                    "content": "Tool result content",
                    "cache_control": {"type": "ephemeral"},
                }
            ],
        )
    ]

    adapter = LiteLLMAnthropicMessagesAdapter()
    result = adapter.translate_anthropic_messages_to_openai(
        messages=anthropic_messages, model=CACHE_CONTROL_BEDROCK_CONVERSE_MODEL
    )

    tool_message = next(msg for msg in result if msg.get("role") == "tool")
    assert tool_message["cache_control"] == {"type": "ephemeral"}


def test_cache_control_not_preserved_in_tool_result_for_non_claude():
    """Cache control should NOT be preserved in tool_result for non-Claude models."""
    anthropic_messages = [
        AnthropicMessagesUserMessageParam(
            role="user",
            content=[
                {
                    "type": "tool_result",
                    "tool_use_id": "toolu_01234",
                    "content": "Tool result content",
                    "cache_control": {"type": "ephemeral"},
                }
            ],
        )
    ]

    adapter = LiteLLMAnthropicMessagesAdapter()
    result = adapter.translate_anthropic_messages_to_openai(
        messages=anthropic_messages, model=CACHE_CONTROL_NON_ANTHROPIC_MODEL
    )

    tool_message = next(msg for msg in result if msg.get("role") == "tool")
    assert "cache_control" not in tool_message


def test_cache_control_preserved_in_assistant_text_for_claude():
    """Cache control should be preserved in assistant text blocks for Claude models."""
    anthropic_messages = [
        AnthopicMessagesAssistantMessageParam(
            role="assistant",
            content=[
                {
                    "type": "text",
                    "text": "Assistant response",
                    "cache_control": {"type": "ephemeral"},
                }
            ],
        )
    ]

    adapter = LiteLLMAnthropicMessagesAdapter()
    result = adapter.translate_anthropic_messages_to_openai(
        messages=anthropic_messages, model=CACHE_CONTROL_BEDROCK_CONVERSE_MODEL
    )

    assert len(result) == 1
    assert result[0]["role"] == "assistant"
    # When cache_control is present, content should be a list
    assert isinstance(result[0]["content"], list)
    assert result[0]["content"][0]["cache_control"] == {"type": "ephemeral"}


def test_cache_control_preserved_in_tool_use_for_claude():
    """Cache control should be preserved in tool_use blocks for Claude models."""
    anthropic_messages = [
        AnthopicMessagesAssistantMessageParam(
            role="assistant",
            content=[
                {
                    "type": "tool_use",
                    "id": "toolu_01234",
                    "name": "get_weather",
                    "input": {"location": "Boston"},
                    "cache_control": {"type": "ephemeral"},
                }
            ],
        )
    ]

    adapter = LiteLLMAnthropicMessagesAdapter()
    result = adapter.translate_anthropic_messages_to_openai(
        messages=anthropic_messages, model=CACHE_CONTROL_BEDROCK_CONVERSE_MODEL
    )

    assert len(result) == 1
    assert "tool_calls" in result[0]
    assert result[0]["tool_calls"][0]["cache_control"] == {"type": "ephemeral"}


def test_cache_control_preserved_in_tools_for_claude():
    """Cache control should be preserved in tools for Claude models."""
    tools = [
        {
            "name": "get_weather",
            "description": "Get weather for a location",
            "input_schema": {
                "type": "object",
                "properties": {"location": {"type": "string"}},
            },
            "cache_control": {"type": "ephemeral"},
        }
    ]

    adapter = LiteLLMAnthropicMessagesAdapter()
    result, tool_name_mapping = adapter.translate_anthropic_tools_to_openai(
        tools=tools, model=CACHE_CONTROL_BEDROCK_CONVERSE_MODEL
    )

    assert len(result) == 1
    assert result[0]["cache_control"] == {"type": "ephemeral"}
    assert tool_name_mapping == {}  # No truncation needed for short names


def test_cache_control_not_preserved_in_tools_for_non_claude():
    """Cache control should NOT be preserved in tools for non-Claude models."""
    tools = [
        {
            "name": "get_weather",
            "description": "Get weather for a location",
            "input_schema": {
                "type": "object",
                "properties": {"location": {"type": "string"}},
            },
            "cache_control": {"type": "ephemeral"},
        }
    ]

    adapter = LiteLLMAnthropicMessagesAdapter()
    result, tool_name_mapping = adapter.translate_anthropic_tools_to_openai(
        tools=tools, model=CACHE_CONTROL_NON_ANTHROPIC_MODEL
    )

    assert len(result) == 1
    assert "cache_control" not in result[0]


def test_translate_anthropic_tools_to_openai_fills_missing_tool_name():
    """Schema-only tools (no ``name``) must not crash the Converse adapter path."""
    tools = [
        {
            "input_schema": {
                "type": "object",
                "properties": {"q": {"type": "string"}},
                "required": ["q"],
            },
        },
        {"name": "", "input_schema": {"type": "object", "properties": {}}},
    ]
    adapter = LiteLLMAnthropicMessagesAdapter()
    result, _ = adapter.translate_anthropic_tools_to_openai(tools=tools, model=None)
    assert result[0]["function"]["name"] == "litellm_unnamed_tool_0"
    assert result[1]["function"]["name"] == "litellm_unnamed_tool_1"


def test_translate_anthropic_tools_to_openai_passes_provider_native_tool_dicts_through():
    """Deployment-level provider-native tools (e.g. Gemini googleMaps) must reach the provider transformation verbatim (LIT-6286)."""
    tools = [
        {"googleMaps": {}},
        {"googleSearch": {}},
        {
            "name": "get_weather",
            "input_schema": {"type": "object", "properties": {"location": {"type": "string"}}},
        },
    ]
    adapter = LiteLLMAnthropicMessagesAdapter()
    result, tool_name_mapping = adapter.translate_anthropic_tools_to_openai(tools=tools, model=None)
    assert result[0] == {"googleMaps": {}}
    assert result[1] == {"googleSearch": {}}
    assert result[2]["function"]["name"] == "get_weather"
    assert tool_name_mapping == {}


def test_translate_anthropic_tools_to_openai_passes_openai_function_tools_through():
    """A tool already in OpenAI function format must pass through unchanged instead of becoming litellm_unnamed_tool_N."""
    openai_tool = {
        "type": "function",
        "function": {
            "name": "get_weather",
            "parameters": {"type": "object", "properties": {"location": {"type": "string"}}},
        },
    }
    adapter = LiteLLMAnthropicMessagesAdapter()
    result, _ = adapter.translate_anthropic_tools_to_openai(tools=[openai_tool], model=None)
    assert result == [openai_tool]


def test_translate_completion_input_params_keeps_provider_native_tools():
    """/v1/messages request translation must keep router-merged provider-native tools in kwargs['tools'] (LIT-6286)."""
    adapter = AnthropicAdapter()
    translated = adapter.translate_completion_input_params(
        {
            "model": "gemini/gemini-2.5-flash",
            "max_tokens": 1024,
            "messages": [{"role": "user", "content": "coffee shops near Union Square"}],
            "tools": [{"googleMaps": {}}],
        }
    )
    assert translated is not None
    assert translated["tools"] == [{"googleMaps": {}}]


def _gemini_request_with_budget(budget: object, **extra: object) -> dict[str, object]:
    return {
        "model": "gemini/gemini-2.5-flash",
        "max_tokens": 1024,
        "messages": [{"role": "user", "content": "Say ok"}],
        "thinking": {"type": "enabled", "budget_tokens": budget},
        **extra,
    }


@pytest.mark.parametrize("budget", ["2048", True])
def test_translate_completion_input_params_rejects_a_non_numeric_budget_without_drop_params(
    budget: object, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(litellm, "drop_params", False)
    with pytest.raises(litellm.UnsupportedParamsError, match="budget_tokens must be a number"):
        AnthropicAdapter().translate_completion_input_params(_gemini_request_with_budget(budget))


@pytest.mark.parametrize("budget", ["2048", True])
def test_translate_completion_input_params_drops_a_non_numeric_budget_under_drop_params(
    budget: object, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
):
    monkeypatch.setattr(litellm, "drop_params", False)
    with caplog.at_level(logging.WARNING, logger="LiteLLM"):
        translated: Final = AnthropicAdapter().translate_completion_input_params(
            _gemini_request_with_budget(budget, drop_params=True)
        )
    drop_warnings: Final = [record.getMessage() for record in caplog.records if "Dropping" in record.getMessage()]
    assert translated is not None
    assert not {"reasoning_effort", "thinking"} & translated.keys()
    assert len(drop_warnings) == 1
    assert all(
        fragment in drop_warnings[0]
        for fragment in (f"thinking.budget_tokens={budget!r}", "gemini-2.5-flash", "(drop_params=True)")
    )


def _effort_sent_to_a_model_accepting(
    levels: Sequence[str], thinking: Mapping[str, object], effort: str, monkeypatch: pytest.MonkeyPatch
) -> str | None:
    model: Final = "reasoning-chat-model-with-its-own-levels"
    monkeypatch.setattr(litellm, "drop_params", False)
    monkeypatch.setitem(
        litellm.model_cost,
        model,
        {
            "litellm_provider": "openai",
            "mode": "chat",
            "supports_reasoning": True,
            "reasoning_effort_levels": [*levels],
        },
    )
    translated: Final = AnthropicAdapter().translate_completion_input_params(
        {
            "model": model,
            "max_tokens": 32000,
            "messages": [{"role": "user", "content": "Say ok"}],
            "thinking": thinking,
            "output_config": {"effort": effort},
        }
    )
    assert translated is not None
    return reasoning_effort_level(translated["reasoning_effort"])


def test_translate_completion_input_params_lowers_max_effort_beside_a_small_budget_to_the_models_strongest_level(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sent: Final = _effort_sent_to_a_model_accepting(
        ("low", "medium", "high"),
        {"type": "enabled", "budget_tokens": DEFAULT_REASONING_EFFORT_LOW_THINKING_BUDGET},
        "max",
        monkeypatch,
    )
    assert sent == "high"


@pytest.mark.parametrize(
    "levels, sent_level",
    [(("none", "max"), "max"), (("low", "medium", "high", "xhigh"), "xhigh")],
    ids=["only-max", "up-to-xhigh"],
)
def test_translate_completion_input_params_sends_xhigh_beside_a_small_budget_as_the_nearest_level_the_model_takes(
    levels: Sequence[str], sent_level: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    sent: Final = _effort_sent_to_a_model_accepting(
        levels, {"type": "enabled", "budget_tokens": DEFAULT_REASONING_EFFORT_LOW_THINKING_BUDGET}, "xhigh", monkeypatch
    )
    assert sent == sent_level


def test_translate_openai_content_to_anthropic_reasoning_content_without_thinking_blocks():
    """
    Test that reasoning_content is converted to thinking block when thinking_blocks is not present.
    This handles providers like OpenRouter that return reasoning_content instead of thinking_blocks.

    Regression test for: OpenRouter models returning reasoning_content in /v1/messages endpoint
    should be converted to Anthropic's thinking block format.
    """
    openai_choices = [
        Choices(
            message=Message(
                role="assistant",
                content='There are **3** "r"s in the word strawberry.',
                reasoning_content="**Considering Letter Frequency**\n\nI've homed in on the specifics: The task focuses on counting the letter 'r'. I've identified the target word, \"strawberry,\" and confirmed my understanding of the letter's location. The first 'r' follows 't', the second after 'e', and the third… well, I'm almost there.\n\n\n**Calculating the Count**\n\nMy analysis is complete! I've confirmed that the letter \"r\" appears three times in \"strawberry.\" The first follows \"t,\" the second \"e,\" and the third immediately follows the second. The count is definitively three.",
            )
        )
    ]

    adapter = LiteLLMAnthropicMessagesAdapter()
    result = adapter._translate_openai_content_to_anthropic(choices=openai_choices)

    assert len(result) == 2
    # First block should be thinking block with reasoning_content
    assert result[0]["type"] == "thinking"
    assert "Considering Letter Frequency" in result[0]["thinking"]
    assert "Calculating the Count" in result[0]["thinking"]
    assert result[0]["signature"] == ""
    # Second block should be text block with content
    assert result[1]["type"] == "text"
    assert result[1]["text"] == 'There are **3** "r"s in the word strawberry.'


def test_translate_streaming_openai_chunk_to_anthropic_reasoning_content_without_thinking_blocks():
    """
    Test that reasoning_content in streaming chunks is converted to thinking_delta
    when thinking_blocks is not present.

    This handles providers like OpenRouter that return reasoning_content in streaming
    responses without thinking_blocks.
    """
    choices = [
        StreamingChoices(
            finish_reason=None,
            index=0,
            delta=Delta(
                reasoning_content="I need to analyze this carefully...",
                content="",
                role="assistant",
                function_call=None,
                tool_calls=None,
                audio=None,
            ),
            logprobs=None,
        )
    ]

    (
        type_of_content,
        content_block_delta,
    ) = LiteLLMAnthropicMessagesAdapter()._translate_streaming_openai_chunk_to_anthropic(choices=choices)

    assert type_of_content == "thinking_delta"
    assert content_block_delta["type"] == "thinking_delta"
    assert content_block_delta["thinking"] == "I need to analyze this carefully..."


def test_translate_openai_response_to_anthropic_with_reasoning_content_only():
    """
    Test the full response translation when only reasoning_content is present
    (no thinking_blocks).

    This simulates OpenRouter's response format being translated to Anthropic format
    through /v1/messages endpoint.
    """
    openai_response = ModelResponse(
        id="gen-1770027855-HyrqYvLcX8oTLNgfyDob",
        model="gemini-3-flash",
        choices=[
            Choices(
                finish_reason="stop",
                message=Message(
                    role="assistant",
                    content='There are **3** "r"s in the word strawberry.',
                    reasoning_content="**Considering Letter Frequency**\n\nI've homed in on the specifics: The task focuses on counting the letter 'r'.",
                ),
            )
        ],
        usage=Usage(prompt_tokens=13, completion_tokens=138),
    )

    adapter = LiteLLMAnthropicMessagesAdapter()
    anthropic_response = adapter.translate_openai_response_to_anthropic(response=openai_response)

    anthropic_content = anthropic_response.get("content")
    assert anthropic_content is not None
    assert len(anthropic_content) == 2

    # First block should be thinking
    assert anthropic_content[0]["type"] == "thinking"
    assert "Considering Letter Frequency" in anthropic_content[0]["thinking"]
    assert anthropic_content[0].get("signature") == ""

    # Second block should be text
    assert anthropic_content[1]["type"] == "text"
    assert anthropic_content[1]["text"] == 'There are **3** "r"s in the word strawberry.'

    assert anthropic_response.get("stop_reason") == "end_turn"


# =====================================================================
# Tool Name Truncation Tests (Issue #17904)
# OpenAI has a 64-character limit for function/tool names
# =====================================================================


def test_truncate_tool_name_short_name():
    """Short tool names should not be truncated."""
    short_name = "get_weather"
    result = truncate_tool_name(short_name)
    assert result == short_name
    assert len(result) <= OPENAI_MAX_TOOL_NAME_LENGTH


def test_truncate_tool_name_exactly_64_chars():
    """Tool names exactly 64 chars should not be truncated."""
    name_64_chars = "a" * 64
    result = truncate_tool_name(name_64_chars)
    assert result == name_64_chars
    assert len(result) == 64


def test_truncate_tool_name_long_name():
    """Long tool names should be truncated with hash suffix."""
    long_name = "computer_tool_with_very_long_name_that_exceeds_openai_64_character_limit_and_keeps_going"
    result = truncate_tool_name(long_name)

    assert len(result) == OPENAI_MAX_TOOL_NAME_LENGTH
    assert result != long_name
    # Should have format: {55-char-prefix}_{8-char-hash}
    assert "_" in result
    parts = result.rsplit("_", 1)
    assert len(parts[0]) == 55
    assert len(parts[1]) == 8


def test_truncate_tool_name_deterministic():
    """Truncation should be deterministic (same input = same output)."""
    long_name = "a_very_long_tool_name_that_needs_to_be_truncated_for_openai_compatibility_reasons"
    result1 = truncate_tool_name(long_name)
    result2 = truncate_tool_name(long_name)
    assert result1 == result2


def test_truncate_tool_name_avoids_collisions():
    """Similar long names should produce different truncated names."""
    name1 = "process_user_data_with_validation_and_error_handling_for_production_environment"
    name2 = "process_user_data_with_validation_and_error_handling_for_staging_environment"

    result1 = truncate_tool_name(name1)
    result2 = truncate_tool_name(name2)

    assert result1 != result2  # Different hashes prevent collision






def test_translate_anthropic_tools_with_long_names():
    """Tools with long names should be truncated and mapped."""
    long_name = "computer_tool_with_very_long_descriptive_name_that_exceeds_openai_limit_completely"
    tools = [
        {
            "name": long_name,
            "description": "A tool with a very long name",
            "input_schema": {"type": "object", "properties": {}},
        }
    ]

    adapter = LiteLLMAnthropicMessagesAdapter()
    result, tool_name_mapping = adapter.translate_anthropic_tools_to_openai(tools=tools, model="gpt-4")

    assert len(result) == 1
    # The tool name should be truncated
    truncated_name = result[0]["function"]["name"]
    assert len(truncated_name) <= 64
    assert truncated_name != long_name
    # Mapping should have the reverse lookup
    assert truncated_name in tool_name_mapping
    assert tool_name_mapping[truncated_name] == long_name


def test_translate_anthropic_tools_mixed_names():
    """Mix of short and long names should work correctly."""
    short_name = "get_weather"
    long_name = "process_complex_data_transformation_with_validation_and_error_handling_pipeline"
    tools = [
        {"name": short_name, "input_schema": {"type": "object"}},
        {"name": long_name, "input_schema": {"type": "object"}},
    ]

    adapter = LiteLLMAnthropicMessagesAdapter()
    result, tool_name_mapping = adapter.translate_anthropic_tools_to_openai(tools=tools, model="gpt-4")

    assert len(result) == 2
    # Short name unchanged
    assert result[0]["function"]["name"] == short_name
    # Long name truncated
    assert result[1]["function"]["name"] != long_name
    assert len(result[1]["function"]["name"]) <= 64
    # Only long name in mapping
    assert len(tool_name_mapping) == 1


def test_translate_openai_response_restores_tool_names():
    """Tool names in responses should be restored to original."""
    original_name = "a_very_long_tool_name_that_needs_truncation_for_openai_api_compatibility"
    truncated_name = truncate_tool_name(original_name)
    tool_name_mapping = {truncated_name: original_name}

    # Create a mock OpenAI response with the truncated name
    response = ModelResponse(
        id="test-id",
        choices=[
            Choices(
                index=0,
                finish_reason="tool_calls",
                message=Message(
                    role="assistant",
                    content=None,
                    tool_calls=[
                        ChatCompletionAssistantToolCall(
                            id="call_123",
                            type="function",
                            function=Function(
                                name=truncated_name,
                                arguments='{"arg": "value"}',
                            ),
                        )
                    ],
                ),
            )
        ],
        model="gpt-4",
        usage=Usage(prompt_tokens=10, completion_tokens=5, total_tokens=15),
    )

    adapter = LiteLLMAnthropicMessagesAdapter()
    result = adapter.translate_openai_response_to_anthropic(response=response, tool_name_mapping=tool_name_mapping)

    # Find the tool_use block in the response
    tool_use_blocks = [c for c in result["content"] if c.get("type") == "tool_use"]
    assert len(tool_use_blocks) == 1
    # Name should be restored to original
    assert tool_use_blocks[0]["name"] == original_name


def test_translate_openai_response_to_anthropic_input_tokens_excludes_cached_tokens():
    """
    Regression test: input_tokens in Anthropic format should NOT include cached tokens.

    Issue: v1/messages API was returning incorrect input_token count when using prompt caching.
    The OpenAI format includes cached tokens in prompt_tokens, but Anthropic format should not.

    According to Anthropic's spec:
    - input_tokens = uncached input tokens only
    - cache_read_input_tokens = tokens read from cache

    In OpenAI format:
    - prompt_tokens = all input tokens (including cached)
    - prompt_tokens_details.cached_tokens = cached tokens

    Expected: anthropic.input_tokens = openai.prompt_tokens - openai.prompt_tokens_details.cached_tokens
    """
    from litellm.types.utils import PromptTokensDetailsWrapper

    # Create OpenAI format response with cached tokens
    # Scenario: 100 total prompt tokens, 30 of which are cached
    usage = Usage(
        prompt_tokens=100,
        completion_tokens=50,
        total_tokens=150,
        prompt_tokens_details=PromptTokensDetailsWrapper(cached_tokens=30),
        cache_read_input_tokens=30,  # Anthropic format cache info
    )

    response = ModelResponse(
        id="test-id",
        choices=[
            Choices(
                index=0,
                finish_reason="stop",
                message=Message(
                    role="assistant",
                    content="Test response",
                ),
            )
        ],
        model="claude-3-sonnet-20240229",
        usage=usage,
    )

    # Convert to Anthropic format
    adapter = LiteLLMAnthropicMessagesAdapter()
    anthropic_response = adapter.translate_openai_response_to_anthropic(
        response=response,
        tool_name_mapping=None,
    )

    # Validate: input_tokens should be 70 (100 - 30 cached), not 100
    assert anthropic_response["usage"]["input_tokens"] == 70, (
        f"Expected input_tokens=70 (100 total - 30 cached), "
        f"but got {anthropic_response['usage']['input_tokens']}. "
        f"input_tokens should NOT include cached tokens per Anthropic spec."
    )
    assert anthropic_response["usage"]["output_tokens"] == 50
    assert anthropic_response["usage"]["cache_read_input_tokens"] == 30


def test_translate_openai_response_to_anthropic_input_tokens_no_cache():
    """
    Regression test: input_tokens should equal prompt_tokens when there are no cached tokens.
    """

    # Create OpenAI format response without cached tokens
    usage = Usage(
        prompt_tokens=100,
        completion_tokens=50,
        total_tokens=150,
    )

    response = ModelResponse(
        id="test-id",
        choices=[
            Choices(
                index=0,
                finish_reason="stop",
                message=Message(
                    role="assistant",
                    content="Test response",
                ),
            )
        ],
        model="claude-3-sonnet-20240229",
        usage=usage,
    )

    # Convert to Anthropic format
    adapter = LiteLLMAnthropicMessagesAdapter()
    anthropic_response = adapter.translate_openai_response_to_anthropic(
        response=response,
        tool_name_mapping=None,
    )

    # Validate: input_tokens should equal prompt_tokens when no caching
    assert anthropic_response["usage"]["input_tokens"] == 100
    assert anthropic_response["usage"]["output_tokens"] == 50


def test_translate_openai_response_to_anthropic_cache_tokens_from_prompt_tokens_details():
    """
    OpenAI/Azure providers set prompt_tokens_details.cached_tokens but not
    _cache_read_input_tokens.  The adapter should populate cache_read_input_tokens
    from prompt_tokens_details.cached_tokens directly.
    """
    from litellm.types.utils import PromptTokensDetailsWrapper

    # OpenAI-style usage: only prompt_tokens_details, no cache_read_input_tokens kwarg
    usage = Usage(
        prompt_tokens=100,
        completion_tokens=50,
        total_tokens=150,
        prompt_tokens_details=PromptTokensDetailsWrapper(cached_tokens=30),
    )

    response = ModelResponse(
        id="test-id",
        choices=[
            Choices(
                index=0,
                finish_reason="stop",
                message=Message(
                    role="assistant",
                    content="Test response",
                ),
            )
        ],
        model="gpt-4o-2024-08-06",
        usage=usage,
    )

    adapter = LiteLLMAnthropicMessagesAdapter()
    anthropic_response = adapter.translate_openai_response_to_anthropic(
        response=response,
        tool_name_mapping=None,
    )

    assert anthropic_response["usage"]["input_tokens"] == 70
    assert anthropic_response["usage"]["output_tokens"] == 50
    assert anthropic_response["usage"]["cache_read_input_tokens"] == 30


def test_translate_openai_usage_to_anthropic_cache_tokens_from_dict_details_with_integral_floats():
    usage = Usage(
        prompt_tokens=120,
        completion_tokens=50,
        total_tokens=170,
    )
    usage.prompt_tokens_details = {
        "cached_tokens": 30.0,
        "cache_write_tokens": 20.0,
    }

    anthropic_usage = LiteLLMAnthropicMessagesAdapter.translate_openai_usage_to_anthropic_usage_delta(usage)

    assert anthropic_usage["input_tokens"] == 70
    assert anthropic_usage["output_tokens"] == 50
    assert anthropic_usage["cache_read_input_tokens"] == 30
    assert anthropic_usage["cache_creation_input_tokens"] == 20


def test_translate_openai_usage_to_anthropic_ignores_fractional_cache_tokens():
    usage = Usage(
        prompt_tokens=120,
        completion_tokens=50,
        total_tokens=170,
    )
    usage.prompt_tokens_details = {
        "cached_tokens": 30.5,
        "cache_creation_tokens": 20.25,
    }

    anthropic_usage = LiteLLMAnthropicMessagesAdapter.translate_openai_usage_to_anthropic_usage_delta(usage)

    assert anthropic_usage["input_tokens"] == 120
    assert anthropic_usage["output_tokens"] == 50
    assert "cache_read_input_tokens" not in anthropic_usage
    assert "cache_creation_input_tokens" not in anthropic_usage


def test_translate_openai_usage_to_anthropic_ignores_bool_cache_tokens():
    usage = Usage(
        prompt_tokens=120,
        completion_tokens=50,
        total_tokens=170,
    )
    usage.cache_read_input_tokens = True
    usage.cache_creation_input_tokens = True

    anthropic_usage = LiteLLMAnthropicMessagesAdapter.translate_openai_usage_to_anthropic_usage_delta(usage)

    assert anthropic_usage["input_tokens"] == 120
    assert anthropic_usage["output_tokens"] == 50
    assert "cache_read_input_tokens" not in anthropic_usage
    assert "cache_creation_input_tokens" not in anthropic_usage


def test_translate_openai_response_to_anthropic_cache_creation_from_prompt_tokens_details():
    from litellm.types.utils import PromptTokensDetailsWrapper

    usage = Usage(
        prompt_tokens=120,
        completion_tokens=50,
        total_tokens=170,
        prompt_tokens_details=PromptTokensDetailsWrapper(
            cached_tokens=30,
            cache_creation_tokens=20,
        ),
    )

    response = ModelResponse(
        id="test-id",
        choices=[
            Choices(
                index=0,
                finish_reason="stop",
                message=Message(
                    role="assistant",
                    content="Test response",
                ),
            )
        ],
        model="gpt-4o-2024-08-06",
        usage=usage,
    )

    adapter = LiteLLMAnthropicMessagesAdapter()
    anthropic_response = adapter.translate_openai_response_to_anthropic(
        response=response,
        tool_name_mapping=None,
    )

    assert anthropic_response["usage"]["input_tokens"] == 70
    assert anthropic_response["usage"]["output_tokens"] == 50
    assert anthropic_response["usage"]["cache_read_input_tokens"] == 30
    assert anthropic_response["usage"]["cache_creation_input_tokens"] == 20


def test_translate_openai_response_to_anthropic_cache_tokens_from_usage_fields():
    usage = Usage(prompt_tokens=120, completion_tokens=50, total_tokens=170)
    usage.cache_read_input_tokens = 30
    usage.cache_creation_input_tokens = 20

    response = ModelResponse(
        id="test-id",
        choices=[
            Choices(
                index=0,
                finish_reason="stop",
                message=Message(
                    role="assistant",
                    content="Test response",
                ),
            )
        ],
        model="claude-3-sonnet-20240229",
        usage=usage,
    )

    adapter = LiteLLMAnthropicMessagesAdapter()
    anthropic_response = adapter.translate_openai_response_to_anthropic(
        response=response,
        tool_name_mapping=None,
    )

    assert anthropic_response["usage"]["input_tokens"] == 70
    assert anthropic_response["usage"]["output_tokens"] == 50
    assert anthropic_response["usage"]["cache_read_input_tokens"] == 30
    assert anthropic_response["usage"]["cache_creation_input_tokens"] == 20


def test_translate_openai_response_to_anthropic_cache_tokens_from_private_usage_fields():
    usage = Usage(prompt_tokens=120, completion_tokens=50, total_tokens=170)

    response = ModelResponse(
        id="test-id",
        choices=[
            Choices(
                index=0,
                finish_reason="stop",
                message=Message(
                    role="assistant",
                    content="Test response",
                ),
            )
        ],
        model="claude-3-sonnet-20240229",
        usage=usage,
    )
    response.usage._cache_read_input_tokens = 30
    response.usage._cache_creation_input_tokens = 20

    adapter = LiteLLMAnthropicMessagesAdapter()
    anthropic_response = adapter.translate_openai_response_to_anthropic(
        response=response,
        tool_name_mapping=None,
    )

    assert anthropic_response["usage"]["input_tokens"] == 70
    assert anthropic_response["usage"]["output_tokens"] == 50
    assert anthropic_response["usage"]["cache_read_input_tokens"] == 30
    assert anthropic_response["usage"]["cache_creation_input_tokens"] == 20


def test_translate_streaming_openai_response_to_anthropic_cache_tokens_from_prompt_tokens_details():
    from litellm.types.utils import PromptTokensDetailsWrapper

    usage = Usage(
        prompt_tokens=120,
        completion_tokens=50,
        total_tokens=170,
        prompt_tokens_details=PromptTokensDetailsWrapper(
            cached_tokens=30,
            cache_creation_tokens=20,
        ),
    )
    response = ModelResponseStream(
        choices=[
            StreamingChoices(
                index=0,
                delta=Delta(),
                finish_reason="stop",
            )
        ],
        usage=usage,
    )

    adapter = LiteLLMAnthropicMessagesAdapter()
    message_delta = adapter.translate_streaming_openai_response_to_anthropic(
        response=response,
        current_content_block_index=0,
    )

    assert message_delta["usage"]["input_tokens"] == 70
    assert message_delta["usage"]["output_tokens"] == 50
    assert message_delta["usage"]["cache_read_input_tokens"] == 30
    assert message_delta["usage"]["cache_creation_input_tokens"] == 20


def test_translate_streaming_openai_response_to_anthropic_cache_tokens_from_hidden_params_usage():
    from litellm.types.utils import PromptTokensDetailsWrapper

    usage = Usage(
        prompt_tokens=120,
        completion_tokens=50,
        total_tokens=170,
        prompt_tokens_details=PromptTokensDetailsWrapper(
            cached_tokens=30,
            cache_creation_tokens=20,
        ),
    )
    response = ModelResponseStream(
        choices=[
            StreamingChoices(
                index=0,
                delta=Delta(),
                finish_reason="stop",
            )
        ],
    )
    response._hidden_params = {"usage": usage}

    adapter = LiteLLMAnthropicMessagesAdapter()
    message_delta = adapter.translate_streaming_openai_response_to_anthropic(
        response=response,
        current_content_block_index=0,
    )

    assert message_delta["usage"]["input_tokens"] == 70
    assert message_delta["usage"]["output_tokens"] == 50
    assert message_delta["usage"]["cache_read_input_tokens"] == 30
    assert message_delta["usage"]["cache_creation_input_tokens"] == 20


def test_translate_streaming_openai_response_to_anthropic_cache_tokens_with_applied_edits():
    from litellm.types.utils import PromptTokensDetailsWrapper

    usage = Usage(
        prompt_tokens=120,
        completion_tokens=50,
        total_tokens=170,
        prompt_tokens_details=PromptTokensDetailsWrapper(
            cached_tokens=30,
            cache_creation_tokens=20,
        ),
    )
    response = ModelResponseStream(
        choices=[
            StreamingChoices(
                index=0,
                delta=Delta(),
                finish_reason="stop",
            )
        ],
        usage=usage,
    )

    adapter = LiteLLMAnthropicMessagesAdapter()
    message_delta = adapter.translate_streaming_openai_response_to_anthropic(
        response=response,
        current_content_block_index=0,
        applied_edits=[{"type": "compact_20260112"}],
    )

    assert message_delta["usage"]["input_tokens"] == 70
    assert message_delta["usage"]["output_tokens"] == 50
    assert message_delta["usage"]["cache_read_input_tokens"] == 30
    assert message_delta["usage"]["cache_creation_input_tokens"] == 20
    assert message_delta["context_management"]["applied_edits"][0]["type"] == ("compact_20260112")


# =====================================================================
# Web Search Tool Transformation Tests
# =====================================================================


def test_is_web_search_tool():
    """Test detection of Anthropic web search tools."""
    adapter = LiteLLMAnthropicMessagesAdapter()

    # Tool with type starting with "web_search" should be detected
    web_search_tool_with_type = {
        "type": "web_search_20260209",
        "name": "web_search",
    }
    assert adapter._is_web_search_tool(web_search_tool_with_type) is True

    # Tool with name "web_search" should be detected
    web_search_tool_with_name = {
        "name": "web_search",
    }
    assert adapter._is_web_search_tool(web_search_tool_with_name) is True

    # Regular function tool should not be detected
    regular_tool = {
        "name": "get_weather",
        "description": "Get weather info",
        "input_schema": {"type": "object"},
    }
    assert adapter._is_web_search_tool(regular_tool) is False


@pytest.mark.parametrize("schema", [{}, {"type": "object", "properties": {"query": {"type": "string"}}}])
def test_translate_anthropic_client_web_search_preserves_schema_and_choice(schema: dict[str, object]) -> None:
    from litellm.types.llms.anthropic import AnthropicMessagesRequest

    request: Final = AnthropicMessagesRequest(
        model="gpt-5.4-mini",
        max_tokens=128,
        messages=[{"role": "user", "content": "Search for current news"}],
        tools=[{"name": "web_search", "input_schema": schema}],
        tool_choice={"type": "tool", "name": "web_search"},
    )

    translated, _ = LiteLLMAnthropicMessagesAdapter().translate_anthropic_to_openai(request)

    assert "web_search_options" not in translated
    assert translated["tools"] == [{"type": "function", "function": {"name": "web_search", "parameters": schema}}]
    assert translated["tool_choice"] == {"type": "function", "function": {"name": "web_search"}}


def test_translate_anthropic_to_openai_with_web_search_tool():
    """
    Test that Anthropic web search tools are converted to web_search_options parameter.

    When a user sends an Anthropic /v1/messages request with {"type": "web_search_20260209"}
    tool, it should be transformed to OpenAI format with web_search_options: {} parameter.
    """
    from litellm.types.llms.anthropic import AnthropicMessagesRequest

    anthropic_request = AnthropicMessagesRequest(
        model="gemini-2.5-flash-lite",
        max_tokens=4096,
        messages=[
            {
                "role": "user",
                "content": "Search for the current prices of AAPL and GOOGL",
            }
        ],
        tools=[
            {
                "type": "web_search_20260209",
                "name": "web_search",
            }
        ],
    )

    adapter = LiteLLMAnthropicMessagesAdapter()
    openai_request, tool_name_mapping = adapter.translate_anthropic_to_openai(
        anthropic_message_request=anthropic_request
    )

    # web_search_options should be added
    assert "web_search_options" in openai_request
    assert openai_request["web_search_options"] == {}

    # web search tool should NOT be in the tools array
    assert "tools" not in openai_request or openai_request.get("tools") == []

    # tool_name_mapping should be empty since no regular tools were present
    assert tool_name_mapping == {}


def test_translate_anthropic_to_openai_with_mixed_tools():
    """
    Test that web search tools are separated from regular tools.

    When a request has both web search tools and regular function tools,
    only the regular tools should be in the tools array, and web_search_options
    should be added.
    """
    from litellm.types.llms.anthropic import AnthropicMessagesRequest

    anthropic_request = AnthropicMessagesRequest(
        model="gemini-2.5-flash-lite",
        max_tokens=4096,
        messages=[
            {
                "role": "user",
                "content": "Get weather and search the web",
            }
        ],
        tools=[
            {
                "type": "web_search_20260209",
                "name": "web_search",
            },
            {
                "name": "get_weather",
                "description": "Get weather information",
                "input_schema": {
                    "type": "object",
                    "properties": {"location": {"type": "string"}},
                },
            },
        ],
    )

    adapter = LiteLLMAnthropicMessagesAdapter()
    openai_request, tool_name_mapping = adapter.translate_anthropic_to_openai(
        anthropic_message_request=anthropic_request
    )

    # web_search_options should be added
    assert "web_search_options" in openai_request
    assert openai_request["web_search_options"] == {}

    # Only get_weather tool should be in the tools array
    assert "tools" in openai_request
    assert len(openai_request["tools"]) == 1
    assert openai_request["tools"][0]["function"]["name"] == "get_weather"

    # tool_name_mapping should be empty for short tool names
    assert tool_name_mapping == {}


class TestTranslateAnthropicOutputFormatToOpenAI:
    """Tests for translate_anthropic_output_format_to_openai adding additionalProperties: false."""

    def setup_method(self):
        self.adapter = LiteLLMAnthropicMessagesAdapter()

    def test_simple_object_adds_additional_properties_false(self):
        output_format = {
            "type": "json_schema",
            "schema": {
                "type": "object",
                "properties": {"name": {"type": "string"}},
            },
        }
        result = self.adapter.translate_anthropic_output_format_to_openai(output_format)
        assert result is not None
        schema = result["json_schema"]["schema"]
        assert schema["additionalProperties"] is False
        assert schema["required"] == ["name"]

    def test_nested_objects_adds_additional_properties_false(self):
        output_format = {
            "type": "json_schema",
            "schema": {
                "type": "object",
                "properties": {
                    "user": {
                        "type": "object",
                        "properties": {
                            "name": {"type": "string"},
                            "address": {
                                "type": "object",
                                "properties": {"city": {"type": "string"}},
                            },
                        },
                    }
                },
            },
        }
        result = self.adapter.translate_anthropic_output_format_to_openai(output_format)
        assert result is not None
        schema = result["json_schema"]["schema"]
        assert schema["additionalProperties"] is False
        assert schema["required"] == ["user"]
        assert schema["properties"]["user"]["additionalProperties"] is False
        assert schema["properties"]["user"]["required"] == ["name", "address"]
        assert schema["properties"]["user"]["properties"]["address"]["additionalProperties"] is False
        assert schema["properties"]["user"]["properties"]["address"]["required"] == ["city"]

    def test_array_items_object_adds_additional_properties_false(self):
        output_format = {
            "type": "json_schema",
            "schema": {
                "type": "object",
                "properties": {
                    "items": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {"id": {"type": "integer"}},
                        },
                    }
                },
            },
        }
        result = self.adapter.translate_anthropic_output_format_to_openai(output_format)
        assert result is not None
        schema = result["json_schema"]["schema"]
        assert schema["additionalProperties"] is False
        assert schema["properties"]["items"]["items"]["additionalProperties"] is False

    def test_does_not_mutate_original_schema(self):
        original_schema = {
            "type": "object",
            "properties": {"name": {"type": "string"}},
        }
        output_format = {"type": "json_schema", "schema": original_schema}
        self.adapter.translate_anthropic_output_format_to_openai(output_format)
        assert "additionalProperties" not in original_schema
        assert "required" not in original_schema

    def test_defs_adds_additional_properties_false(self):
        output_format = {
            "type": "json_schema",
            "schema": {
                "type": "object",
                "properties": {"ref": {"$ref": "#/$defs/Item"}},
                "$defs": {
                    "Item": {
                        "type": "object",
                        "properties": {"value": {"type": "string"}},
                    }
                },
            },
        }
        result = self.adapter.translate_anthropic_output_format_to_openai(output_format)
        assert result is not None
        schema = result["json_schema"]["schema"]
        assert schema["$defs"]["Item"]["additionalProperties"] is False
        assert schema["$defs"]["Item"]["required"] == ["value"]

    def test_incomplete_required_gets_completed(self):
        """OpenAI strict mode requires ALL properties in required."""
        output_format = {
            "type": "json_schema",
            "schema": {
                "type": "object",
                "properties": {
                    "name": {"type": "string"},
                    "age": {"type": "integer"},
                    "email": {"type": "string"},
                },
                "required": ["name"],  # only 1 of 3
            },
        }
        result = self.adapter.translate_anthropic_output_format_to_openai(output_format)
        assert result is not None
        schema = result["json_schema"]["schema"]
        assert schema["additionalProperties"] is False
        assert sorted(schema["required"]) == ["age", "email", "name"]

    def test_invalid_output_format_returns_none(self):
        assert self.adapter.translate_anthropic_output_format_to_openai("invalid") is None
        assert self.adapter.translate_anthropic_output_format_to_openai({"type": "text"}) is None
        assert self.adapter.translate_anthropic_output_format_to_openai({"type": "json_schema"}) is None


class TestAnthropicStreamWrapperToolArgs:
    """
    Regression test for https://github.com/BerriAI/litellm/issues/24134

    When Gemini sends tool call args in the same streaming chunk as a content
    block transition, the Anthropic adapter was discarding the processed_chunk
    containing input_json_delta. This verifies the args are preserved.
    """

    def _build_chunks(self):
        """Build mock OpenAI-format chunks simulating Gemini tool call response."""
        # Chunk 1: text content
        text_chunk = ModelResponseStream(
            id="chatcmpl-123",
            created=1700000000,
            model="gemini-2.0-flash",
            object="chat.completion.chunk",
            choices=[
                StreamingChoices(
                    index=0,
                    delta=Delta(content="Let me check", role="assistant"),
                    finish_reason=None,
                )
            ],
        )

        # Chunk 2: tool call (triggers new content block + carries args)
        tool_chunk = ModelResponseStream(
            id="chatcmpl-123",
            created=1700000000,
            model="gemini-2.0-flash",
            object="chat.completion.chunk",
            choices=[
                StreamingChoices(
                    index=0,
                    delta=Delta(
                        tool_calls=[
                            ChatCompletionDeltaToolCall(
                                id="call_123",
                                type="function",
                                function=Function(
                                    name="get_weather",
                                    arguments='{"city": "Tokyo"}',
                                ),
                                index=0,
                            )
                        ]
                    ),
                    finish_reason=None,
                )
            ],
        )

        # Chunk 3: finish
        finish_chunk = ModelResponseStream(
            id="chatcmpl-123",
            created=1700000000,
            model="gemini-2.0-flash",
            object="chat.completion.chunk",
            choices=[
                StreamingChoices(
                    index=0,
                    delta=Delta(),
                    finish_reason="stop",
                )
            ],
            usage=Usage(prompt_tokens=10, completion_tokens=5, total_tokens=15),
        )

        return [text_chunk, tool_chunk, finish_chunk]

    def _make_stream_wrapper(self, chunks):
        from litellm.llms.anthropic.messages.adapters.streaming_iterator import (
            AnthropicStreamWrapper,
        )

        class SimpleIterator:
            def __init__(self, items):
                self._items = iter(items)

            def __iter__(self):
                return self

            def __next__(self):
                return next(self._items)

            def __aiter__(self):
                return self

            async def __anext__(self):
                try:
                    return next(self._items)
                except StopIteration:
                    raise StopAsyncIteration

        return AnthropicStreamWrapper(
            completion_stream=SimpleIterator(chunks),
            model="gemini/gemini-2.0-flash",
        )

    def _find_tool_deltas(self, events):
        return [
            e
            for e in events
            if isinstance(e, dict)
            and e.get("type") == "content_block_delta"
            and isinstance(e.get("delta"), dict)
            and e["delta"].get("type") == "input_json_delta"
        ]

    def test_sync_tool_args_not_dropped(self):
        import json

        chunks = self._build_chunks()
        wrapper = self._make_stream_wrapper(chunks)

        events = list(wrapper)
        tool_deltas = self._find_tool_deltas(events)

        assert len(tool_deltas) > 0, (
            f"No input_json_delta events found (issue #24134). "
            f"Event types: {[e.get('type') for e in events if isinstance(e, dict)]}"
        )

        combined = "".join(d["delta"]["partial_json"] for d in tool_deltas)
        parsed = json.loads(combined)
        assert parsed == {"city": "Tokyo"}

    @pytest.mark.asyncio
    async def test_async_tool_args_not_dropped(self):
        import json

        chunks = self._build_chunks()
        wrapper = self._make_stream_wrapper(chunks)

        events = []
        async for event in wrapper:
            events.append(event)

        tool_deltas = self._find_tool_deltas(events)

        assert len(tool_deltas) > 0, (
            f"No input_json_delta events found (issue #24134). "
            f"Event types: {[e.get('type') for e in events if isinstance(e, dict)]}"
        )

        combined = "".join(d["delta"]["partial_json"] for d in tool_deltas)
        parsed = json.loads(combined)
        assert parsed == {"city": "Tokyo"}


def test_translate_anthropic_tool_choice_none():
    """
    Regression test for issue #24443.

    tool_choice={"type": "none"} should be translated to "none" for OpenAI format,
    not raise a ValueError.
    """
    adapter = LiteLLMAnthropicMessagesAdapter()

    result = adapter.translate_anthropic_tool_choice_to_openai({"type": "none"})
    assert result == "none"


_OVERSIZED_TOOL_CHOICE_TYPE = "x" * 5000


@pytest.mark.parametrize(
    ("tool_choice", "expected_message"),
    [
        ({"name": "get_weather"}, "tool_choice.type: Field required"),
        ({"type": "web_search"}, "Input tag 'web_search' found using 'type'"),
        ({"type": _OVERSIZED_TOOL_CHOICE_TYPE}, "Input tag <str> found using 'type'"),
        ({"type": ["tool"]}, "Input tag <list> found using 'type'"),
        ("auto", "tool_choice: Input should be a valid dictionary"),
        ({"type": "tool", "name": 5}, "tool_choice.tool.name: Input should be a valid string"),
        ({"type": "tool", "name": None}, "tool_choice.tool.name: Input should be a valid string"),
    ],
)
def test_translate_anthropic_tool_choice_rejects_malformed_choice_with_400(tool_choice, expected_message):
    with pytest.raises(litellm.MalformedRequestFieldError) as raised:
        LiteLLMAnthropicMessagesAdapter().translate_anthropic_tool_choice_to_openai(tool_choice)

    assert raised.value.status_code == 400
    assert expected_message in raised.value.message
    assert _OVERSIZED_TOOL_CHOICE_TYPE not in raised.value.message


# ---------------------------------------------------------------------------
# PolyfillResult integration tests
# ---------------------------------------------------------------------------


def _make_simple_openai_response(
    text: str = "Hello", prompt_tokens: int = 10, completion_tokens: int = 5
) -> ModelResponse:
    return ModelResponse(
        id="resp_polyfill_test",
        model="gpt-4o",
        choices=[
            Choices(
                finish_reason="stop",
                message=Message(role="assistant", content=text),
            )
        ],
        usage=Usage(prompt_tokens=prompt_tokens, completion_tokens=completion_tokens),
    )


def test_translate_openai_response_to_anthropic_with_polyfill_compaction_block():
    """compaction_block from PolyfillResult must be prepended to content at index 0."""
    from litellm.llms.anthropic.messages.context_management.result import (
        PolyfillResult,
    )

    compaction_block = {"type": "compaction", "content": "Summary of prior turns."}
    polyfill = PolyfillResult(
        messages=[],
        system=None,
        applied_edits=[{"type": "compact_20260112"}],
        compaction_block=compaction_block,
        iterations_usage=None,
    )
    response = _make_simple_openai_response(text="Hello after compaction.")
    adapter = LiteLLMAnthropicMessagesAdapter()
    result = adapter.translate_openai_response_to_anthropic(response=response, polyfill_result=polyfill)

    content = result.get("content")
    assert content is not None
    assert content[0]["type"] == "compaction"
    assert content[0]["content"] == "Summary of prior turns."
    assert content[1]["type"] == "text"
    assert content[1]["text"] == "Hello after compaction."

    # applied_edits must surface on context_management
    cm = result.get("context_management")
    assert cm is not None
    assert cm["applied_edits"][0]["type"] == "compact_20260112"


def test_translate_openai_response_to_anthropic_with_polyfill_iterations_usage():
    """iterations_usage from PolyfillResult must produce usage['iterations'] with a message entry."""
    from litellm.llms.anthropic.messages.context_management.result import (
        PolyfillResult,
    )

    polyfill = PolyfillResult(
        messages=[],
        system=None,
        applied_edits=[{"type": "compact_20260112"}],
        compaction_block=None,
        iterations_usage=[
            {"type": "compaction", "input_tokens": 200, "output_tokens": 50},
        ],
    )
    response = _make_simple_openai_response(prompt_tokens=100, completion_tokens=30)
    adapter = LiteLLMAnthropicMessagesAdapter()
    result = adapter.translate_openai_response_to_anthropic(response=response, polyfill_result=polyfill)

    usage = result.get("usage")
    assert usage is not None
    iterations = usage.get("iterations")
    assert iterations is not None
    assert len(iterations) == 2
    assert iterations[0] == {
        "type": "compaction",
        "input_tokens": 200,
        "output_tokens": 50,
    }
    assert iterations[1]["type"] == "message"
    assert iterations[1]["input_tokens"] == 100
    assert iterations[1]["output_tokens"] == 30

    # Top-level tokens must still reflect the message iteration
    assert usage["input_tokens"] == 100
    assert usage["output_tokens"] == 30


def test_translate_openai_response_to_anthropic_no_polyfill_no_change():
    """Without a PolyfillResult the response must be unchanged (no compaction, no iterations)."""
    response = _make_simple_openai_response()
    adapter = LiteLLMAnthropicMessagesAdapter()
    result = adapter.translate_openai_response_to_anthropic(response=response)

    content = result.get("content")
    assert content is not None
    assert content[0]["type"] == "text"

    usage = result.get("usage")
    assert usage is not None
    assert "iterations" not in usage


def test_translate_openai_response_to_anthropic_with_polyfill_both_compaction_and_iterations():
    """Full summary path: compaction_block and iterations_usage both present simultaneously."""
    from litellm.llms.anthropic.messages.context_management.result import (
        PolyfillResult,
    )

    compaction_block = {
        "type": "compaction",
        "content": "Summary of a long conversation.",
    }
    polyfill = PolyfillResult(
        messages=[],
        system=None,
        applied_edits=[{"type": "compact_20260112"}],
        compaction_block=compaction_block,
        iterations_usage=[
            {"type": "compaction", "input_tokens": 300, "output_tokens": 75},
        ],
    )
    response = _make_simple_openai_response(text="After compaction.", prompt_tokens=120, completion_tokens=40)
    adapter = LiteLLMAnthropicMessagesAdapter()
    result = adapter.translate_openai_response_to_anthropic(response=response, polyfill_result=polyfill)

    # compaction block must come first
    content = result.get("content")
    assert content is not None
    assert content[0]["type"] == "compaction"
    assert content[0]["content"] == "Summary of a long conversation."
    assert content[1]["type"] == "text"
    assert content[1]["text"] == "After compaction."

    # iterations: compaction entry + message entry
    usage = result.get("usage")
    assert usage is not None
    iterations = usage.get("iterations")
    assert iterations is not None
    assert len(iterations) == 2
    assert iterations[0] == {
        "type": "compaction",
        "input_tokens": 300,
        "output_tokens": 75,
    }
    assert iterations[1]["type"] == "message"
    assert iterations[1]["input_tokens"] == 120
    assert iterations[1]["output_tokens"] == 40

    # top-level tokens match the message iteration
    assert usage["input_tokens"] == 120
    assert usage["output_tokens"] == 40

    # context_management applied_edits must surface
    cm = result.get("context_management")
    assert cm is not None
    assert cm["applied_edits"][0]["type"] == "compact_20260112"


def test_translate_anthropic_tools_to_openai_preserves_parameters_type():
    """Regression for #30557: the Anthropic tool `type` ("custom") must not be
    merged into the OpenAI function `parameters`, overwriting parameters.type."""
    adapter = LiteLLMAnthropicMessagesAdapter()
    tools = [
        {
            "type": "custom",
            "name": "get_weather",
            "description": "Get weather",
            "input_schema": {"type": "object", "properties": {}},
        }
    ]

    new_tools, _ = adapter.translate_anthropic_tools_to_openai(tools=tools)

    params = new_tools[0]["function"]["parameters"]
    assert params["type"] == "object"
    assert new_tools[0]["type"] == "function"


def test_translate_anthropic_custom_field_does_not_change_openai_parameters():
    input_schema: Final = {"type": "object", "properties": {"city": {"type": "string"}}}
    tools: Final = [
        {
            "name": "get_weather",
            "input_schema": input_schema,
            "custom": {"eager_input_streaming": True},
        }
    ]

    new_tools, _ = LiteLLMAnthropicMessagesAdapter().translate_anthropic_tools_to_openai(tools=tools)

    assert new_tools[0]["function"]["parameters"] == input_schema


def test_translate_anthropic_tools_to_openai_maps_strict_onto_function_not_parameters():
    """A tool-level `strict` lands on the OpenAI function, leaving the caller's `input_schema` untouched."""
    adapter = LiteLLMAnthropicMessagesAdapter()
    input_schema = {
        "type": "object",
        "properties": {"city": {"type": "string"}},
        "required": ["city"],
        "additionalProperties": False,
    }
    tools = [{"type": "custom", "name": "get_weather", "strict": True, "input_schema": input_schema}]

    new_tools, _ = adapter.translate_anthropic_tools_to_openai(tools=tools)

    function = new_tools[0]["function"]
    assert function["strict"] is True
    assert "strict" not in function["parameters"]
    assert input_schema == {
        "type": "object",
        "properties": {"city": {"type": "string"}},
        "required": ["city"],
        "additionalProperties": False,
    }


def test_translate_anthropic_tools_to_openai_omits_unset_strict():
    """Chat Completions already defaults to non-strict, so an unset `strict` stays unset."""
    adapter = LiteLLMAnthropicMessagesAdapter()
    tools = [
        {
            "type": "custom",
            "name": "search",
            "input_schema": {
                "type": "object",
                "properties": {"query": {"type": "string"}, "cursor": {"type": "string"}},
                "required": ["query"],
            },
        }
    ]

    new_tools, _ = adapter.translate_anthropic_tools_to_openai(tools=tools)

    function = new_tools[0]["function"]
    assert "strict" not in function
    assert "strict" not in function["parameters"]
    assert function["parameters"]["required"] == ["query"]


TOOL_RESULT_IMAGE_B64 = (
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg=="
)
TOOL_RESULT_IMAGE_URL = "https://example.com/screenshot.png"


def _anthropic_tool_use_turn(*tool_use_ids):
    return AnthopicMessagesAssistantMessageParam(
        role="assistant",
        content=[
            {"type": "tool_use", "id": tid, "name": "read_file", "input": {"path": "img.png"}} for tid in tool_use_ids
        ],
    )


def _anthropic_tool_result_turn(blocks_by_tool_use_id):
    return AnthropicMessagesUserMessageParam(
        role="user",
        content=[
            {"type": "tool_result", "tool_use_id": tid, "content": blocks}
            for tid, blocks in blocks_by_tool_use_id.items()
        ],
    )


def _base64_image_block():
    return {
        "type": "image",
        "source": {"type": "base64", "media_type": "image/png", "data": TOOL_RESULT_IMAGE_B64},
    }


def _url_image_block():
    return {"type": "image", "source": {"type": "url", "url": TOOL_RESULT_IMAGE_URL}}


def _run_chat_completions_pipeline(anthropic_messages):
    """Anthropic /v1/messages input -> chat adapter -> the OpenAI-compatible
    request transformation every OpenAIGPTConfig-based provider runs."""
    adapter = LiteLLMAnthropicMessagesAdapter()
    translated = adapter.translate_anthropic_messages_to_openai(messages=anthropic_messages)
    request = OpenAIGPTConfig().transform_request(
        model="gpt-5.4-mini", messages=translated, optional_params={}, litellm_params={}, headers={}
    )
    return request["messages"]


def _images_in_tool_messages(messages):
    found = []
    for message in messages:
        if message.get("role") != "tool":
            continue
        content = message.get("content")
        if isinstance(content, str) and content.startswith("data:image"):
            found.append(content)
        elif isinstance(content, list):
            found.extend(p for p in content if isinstance(p, dict) and p.get("type") == "image_url")
    return found


def _image_urls_in_user_messages(messages):
    return [
        part["image_url"]["url"]
        for message in messages
        if message.get("role") == "user" and isinstance(message.get("content"), list)
        for part in message["content"]
        if isinstance(part, dict) and part.get("type") == "image_url"
    ]


@pytest.mark.parametrize(
    "image_block,expected_url_prefix",
    [
        (_base64_image_block(), "data:image/png;base64,"),
        (_url_image_block(), TOOL_RESULT_IMAGE_URL),
    ],
    ids=["base64_source", "url_source"],
)
def test_tool_result_single_image_visible_after_openai_transform(image_block, expected_url_prefix):
    result = _run_chat_completions_pipeline(
        [
            _anthropic_tool_use_turn("toolu_01"),
            _anthropic_tool_result_turn({"toolu_01": [image_block]}),
        ]
    )

    assert _images_in_tool_messages(result) == []
    user_image_urls = _image_urls_in_user_messages(result)
    assert len(user_image_urls) == 1
    assert user_image_urls[0].startswith(expected_url_prefix)

    tool_messages = [m for m in result if m.get("role") == "tool"]
    assert len(tool_messages) == 1
    assert tool_messages[0]["tool_call_id"] == "toolu_01"
    assert tool_messages[0]["content"] == TOOL_RESULT_IMAGE_PLACEHOLDER


def test_tool_result_text_and_image_visible_after_openai_transform():
    result = _run_chat_completions_pipeline(
        [
            _anthropic_tool_use_turn("toolu_01"),
            _anthropic_tool_result_turn(
                {"toolu_01": [{"type": "text", "text": "screenshot saved"}, _base64_image_block()]}
            ),
        ]
    )

    assert _images_in_tool_messages(result) == []
    assert len(_image_urls_in_user_messages(result)) == 1

    tool_messages = [m for m in result if m.get("role") == "tool"]
    assert tool_messages[0]["content"] == [{"type": "text", "text": "screenshot saved"}]


def test_tool_result_two_images_visible_after_openai_transform():
    result = _run_chat_completions_pipeline(
        [
            _anthropic_tool_use_turn("toolu_01"),
            _anthropic_tool_result_turn({"toolu_01": [_base64_image_block(), _base64_image_block()]}),
        ]
    )

    assert _images_in_tool_messages(result) == []
    assert len(_image_urls_in_user_messages(result)) == 2


def test_tool_result_parallel_tool_calls_keep_tool_message_adjacency():
    result = _run_chat_completions_pipeline(
        [
            _anthropic_tool_use_turn("toolu_01", "toolu_02"),
            _anthropic_tool_result_turn({"toolu_01": [_base64_image_block()], "toolu_02": [_url_image_block()]}),
        ]
    )

    roles = [m.get("role") for m in result]
    assert roles == ["assistant", "tool", "tool", "user"]
    assert _images_in_tool_messages(result) == []
    assert len(_image_urls_in_user_messages(result)) == 2


@pytest.mark.parametrize(
    "image_block",
    [
        {"type": "image", "source": {"type": "unsupported"}},
        {"type": "image"},
        {"type": "image", "source": "https://example.com/screenshot.png"},
    ],
    ids=["untranslatable_source", "missing_source", "non_dict_source"],
)
def test_tool_result_malformed_image_source_keeps_empty_tool_content(image_block):
    adapter = LiteLLMAnthropicMessagesAdapter()
    translated = adapter.translate_anthropic_messages_to_openai(
        messages=[
            _anthropic_tool_use_turn("toolu_01"),
            _anthropic_tool_result_turn({"toolu_01": [image_block]}),
        ]
    )

    tool_messages = [m for m in translated if m.get("role") == "tool"]
    assert len(tool_messages) == 1
    assert tool_messages[0]["content"] == ""


def test_tool_result_plain_text_unchanged_by_openai_transform():
    result = _run_chat_completions_pipeline(
        [
            _anthropic_tool_use_turn("toolu_01"),
            _anthropic_tool_result_turn({"toolu_01": [{"type": "text", "text": "42 files found"}]}),
        ]
    )

    tool_messages = [m for m in result if m.get("role") == "tool"]
    assert len(tool_messages) == 1
    assert tool_messages[0]["content"] == "42 files found"
    assert _image_urls_in_user_messages(result) == []


def _caller_tools_with_strict_schemas() -> list[dict[str, object]]:
    return [
        {
            "type": "custom",
            "name": "lint",
            "strict": True,
            "input_schema": {
                "type": "object",
                "properties": {
                    "target": {
                        "type": "object",
                        "properties": {"path": {"type": "string"}},
                        "additionalProperties": False,
                    },
                    "strict": {"type": "boolean"},
                },
                "additionalProperties": False,
            },
            "input_examples": [{"target": {"path": "a.py"}, "strict": True}],
        },
        {
            "type": "function",
            "function": {
                "name": "get_weather",
                "strict": True,
                "parameters": {
                    "type": "object",
                    "properties": {"city": {"type": "string"}},
                    "additionalProperties": False,
                },
            },
        },
    ]


def test_translate_anthropic_tools_to_openai_leaves_caller_tools_untouched_by_schema_cleanup():
    adapter: Final = LiteLLMAnthropicMessagesAdapter()
    tools: Final = _caller_tools_with_strict_schemas()

    translated_tools, _ = adapter.translate_anthropic_tools_to_openai(tools=tools)
    remove_strict_from_schema(remove_additional_properties(translated_tools))

    assert tools == _caller_tools_with_strict_schemas()


def _schema_nested_past_the_recursion_limit() -> dict[str, object]:
    return functools.reduce(
        lambda inner, level: {"type": "object", "properties": {f"p{level}": inner}},
        range(600),
        cast(dict[str, object], {"type": "string"}),
    )


@pytest.mark.parametrize(
    "tool",
    [
        MappingProxyType(
            {
                "name": "lint",
                "input_schema": {"type": "object", "properties": {"path": {"type": "string"}}},
                "input_examples": [{"path": "a.py"}],
            }
        ),
        {"name": "lint", "input_schema": _schema_nested_past_the_recursion_limit(), "input_examples": [{}]},
    ],
    ids=["frozen_mapping", "schema_nested_past_the_recursion_limit"],
)
def test_translate_anthropic_tools_to_openai_leaves_tools_deepcopy_cannot_copy_untouched(tool):
    adapter: Final = LiteLLMAnthropicMessagesAdapter()

    translated_tools, _ = adapter.translate_anthropic_tools_to_openai(tools=[tool])

    assert [translated["function"]["name"] for translated in translated_tools] == ["lint"]
    assert translated_tools[0]["function"]["parameters"]["input_examples"] == tool["input_examples"]
    assert set(tool["input_schema"]) == {"type", "properties"}


def test_translate_anthropic_tools_to_openai_translates_a_tool_json_cannot_copy():
    adapter: Final = LiteLLMAnthropicMessagesAdapter()
    properties: Final = {"level": {"enum": {1, 2}}}

    translated_tools, _ = adapter.translate_anthropic_tools_to_openai(
        tools=[{"name": "lint", "input_schema": {"type": "object", "properties": properties}}]
    )

    assert [translated["function"]["name"] for translated in translated_tools] == ["lint"]
    assert translated_tools[0]["function"]["parameters"]["properties"] == properties


TOOL_RESULT_PDF_B64 = base64.b64encode(b"%PDF-1.4 minimal regression fixture").decode()


def _base64_pdf_block():
    return {
        "type": "document",
        "source": {"type": "base64", "media_type": "application/pdf", "data": TOOL_RESULT_PDF_B64},
    }


def test_tool_result_pdf_document_reaches_openai_compatible_providers_as_file_part():
    request_messages: Final = _run_chat_completions_pipeline(
        [
            _anthropic_tool_use_turn("toolu_01"),
            _anthropic_tool_result_turn({"toolu_01": [_base64_pdf_block()]}),
        ]
    )

    assert request_messages[1:] == [
        {"role": "tool", "tool_call_id": "toolu_01", "content": TOOL_RESULT_MEDIA_PLACEHOLDER},
        {
            "role": "user",
            "content": [
                {"type": "text", "text": TOOL_RESULT_MEDIA_BOUNDARY},
                {
                    "type": "file",
                    "file": {
                        "filename": "document.pdf",
                        "file_data": f"data:application/pdf;base64,{TOOL_RESULT_PDF_B64}",
                    },
                },
            ],
        },
    ]


def test_tool_result_text_document_reaches_foundry_inside_the_tool_turn():
    text_b64: Final = base64.b64encode(b"PELICAN-42 lives in notes.txt").decode()
    translated: Final = LiteLLMAnthropicMessagesAdapter().translate_anthropic_messages_to_openai(
        messages=[
            _anthropic_tool_use_turn("toolu_01"),
            _anthropic_tool_result_turn(
                {
                    "toolu_01": [
                        {"type": "text", "text": "Read notes.txt"},
                        {"type": "document", "source": {"type": "base64", "media_type": "text/plain", "data": text_b64}},
                    ]
                }
            ),
        ]
    )

    request: Final = AzureAIStudioConfig().transform_request(
        model="gpt-5.4-mini", messages=translated, optional_params={}, litellm_params={}, headers={}
    )

    assert [message["role"] for message in request["messages"]] == ["assistant", "tool"]
    assert text_b64 in json.dumps(request["messages"][1]["content"])


def test_tool_result_text_and_document_reach_bedrock_converse_tool_result():
    """Claude Code >= 2.1.245 sends Read-tool PDF output as a document block inside
    tool_result; dropping it left bedrock converse models blind to the PDF content."""
    adapter = LiteLLMAnthropicMessagesAdapter()
    translated = adapter.translate_anthropic_messages_to_openai(
        messages=[
            AnthropicMessagesUserMessageParam(role="user", content="Read pong.pdf"),
            _anthropic_tool_use_turn("toolu_01"),
            _anthropic_tool_result_turn(
                {
                    "toolu_01": [
                        {"type": "text", "text": "PDF file read: pong.pdf (579 bytes)"},
                        _base64_pdf_block(),
                    ]
                }
            ),
        ]
    )

    converse_messages = _bedrock_converse_messages_pt(
        messages=translated,
        model="anthropic.claude-haiku-4-5-20251001-v1:0",
        llm_provider="bedrock_converse",
    )

    tool_results = [
        block["toolResult"] for message in converse_messages for block in message["content"] if "toolResult" in block
    ]
    assert len(tool_results) == 1
    documents = [part["document"] for part in tool_results[0]["content"] if "document" in part]
    assert len(documents) == 1
    assert documents[0]["format"] == "pdf"
    assert documents[0]["source"]["bytes"] == TOOL_RESULT_PDF_B64
    texts = [part["text"] for part in tool_results[0]["content"] if "text" in part]
    assert texts == ["PDF file read: pong.pdf (579 bytes)"]


def test_translate_anthropic_to_openai_carries_prompt_cache_breakpoint_on_system_and_user_blocks():
    explicit = {"mode": "explicit"}
    openai_request, _ = LiteLLMAnthropicMessagesAdapter().translate_anthropic_to_openai(
        anthropic_message_request={
            "model": "gpt-5.6",
            "max_tokens": 64,
            "system": [{"type": "text", "text": "sys", "prompt_cache_breakpoint": explicit}],
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "hi", "prompt_cache_breakpoint": explicit},
                        {
                            "type": "image",
                            "source": {"type": "url", "url": "https://example.com/a.png"},
                            "prompt_cache_breakpoint": explicit,
                        },
                    ],
                }
            ],
        }
    )
    assert openai_request["messages"][0] == {
        "role": "system",
        "content": [{"type": "text", "text": "sys", "prompt_cache_breakpoint": explicit}],
    }
    user_content = openai_request["messages"][1]["content"]
    assert user_content[0] == {"type": "text", "text": "hi", "prompt_cache_breakpoint": explicit}
    assert user_content[1]["type"] == "image_url"
    assert user_content[1]["prompt_cache_breakpoint"] == explicit


def test_translate_anthropic_to_openai_without_prompt_cache_breakpoint_adds_nothing():
    openai_request, _ = LiteLLMAnthropicMessagesAdapter().translate_anthropic_to_openai(
        anthropic_message_request={
            "model": "gpt-5.6",
            "max_tokens": 64,
            "system": [{"type": "text", "text": "sys"}],
            "messages": [{"role": "user", "content": [{"type": "text", "text": "hi"}]}],
        }
    )
    assert openai_request["messages"][0] == {"role": "system", "content": [{"type": "text", "text": "sys"}]}
    assert openai_request["messages"][1]["content"] == [{"type": "text", "text": "hi"}]


def test_translate_anthropic_messages_to_openai_carries_midturn_system_prompt_cache_breakpoint():
    explicit = {"mode": "explicit"}
    result = LiteLLMAnthropicMessagesAdapter().translate_anthropic_messages_to_openai(
        messages=[
            {"role": "system", "content": [{"type": "text", "text": "fix", "prompt_cache_breakpoint": explicit}]}
        ],
        model="gpt-5.6",
    )
    assert result == [
        {"role": "system", "content": [{"type": "text", "text": "fix", "prompt_cache_breakpoint": explicit}]}
    ]


def _tool_reference_block(tool_name="WebFetch"):
    return {"type": "tool_reference", "tool_name": tool_name}


def test_tool_result_tool_reference_is_carried_through_untouched():
    adapter = LiteLLMAnthropicMessagesAdapter()

    result = adapter.translate_anthropic_messages_to_openai(
        messages=[
            _anthropic_tool_use_turn("toolu_01"),
            _anthropic_tool_result_turn({"toolu_01": [_tool_reference_block()]}),
        ]
    )

    assert [m["role"] for m in result] == ["assistant", "tool"]
    assert result[1]["tool_call_id"] == "toolu_01"
    assert result[1]["content"] == [{"type": "tool_reference", "tool_name": "WebFetch"}]


def test_tool_result_text_beside_tool_reference_keeps_both_parts_in_order():
    adapter = LiteLLMAnthropicMessagesAdapter()

    result = adapter.translate_anthropic_messages_to_openai(
        messages=[
            _anthropic_tool_use_turn("toolu_01"),
            _anthropic_tool_result_turn(
                {"toolu_01": [{"type": "text", "text": "loaded"}, _tool_reference_block("Grep")]}
            ),
        ]
    )

    assert result[1]["content"] == [
        {"type": "text", "text": "loaded"},
        {"type": "tool_reference", "tool_name": "Grep"},
    ]


@pytest.mark.parametrize(
    "tool_result_content",
    [
        [],
        None,
        "",
        {"not": "a list"},
        [{"type": "future_block", "payload": 1}],
        [{"type": "search_result", "source": "https://example.com", "title": "t", "content": []}],
    ],
    ids=["empty_list", "null", "empty_string", "non_list", "unknown_block", "search_result_only"],
)
def test_tool_result_without_translatable_content_still_answers_its_tool_use(tool_result_content):
    adapter = LiteLLMAnthropicMessagesAdapter()

    result = adapter.translate_anthropic_messages_to_openai(
        messages=[
            _anthropic_tool_use_turn("toolu_01"),
            {
                "role": "user",
                "content": [{"type": "tool_result", "tool_use_id": "toolu_01", "content": tool_result_content}],
            },
        ]
    )

    assert result == [
        result[0],
        {"role": "tool", "tool_call_id": "toolu_01", "content": ""},
    ]
    assert result[0]["role"] == "assistant"


def _openai_response_with_usage(usage: Usage) -> ModelResponse:
    return ModelResponse(
        id="resp_web_search",
        model="gemini-3-flash-preview",
        choices=[
            Choices(
                finish_reason="stop",
                index=0,
                message=Message(role="assistant", content="searched"),
            )
        ],
        usage=usage,
    )


def test_translate_openai_response_to_anthropic_maps_gemini_web_search_usage():
    from litellm.types.utils import PromptTokensDetailsWrapper

    usage = Usage(
        prompt_tokens=385,
        completion_tokens=566,
        total_tokens=951,
        prompt_tokens_details=PromptTokensDetailsWrapper(text_tokens=385, web_search_requests=2),
    )

    anthropic_response = LiteLLMAnthropicMessagesAdapter().translate_openai_response_to_anthropic(
        response=_openai_response_with_usage(usage)
    )

    assert anthropic_response["usage"]["server_tool_use"] == {"web_search_requests": 2}


def test_translate_openai_response_to_anthropic_maps_server_tool_use_web_search_usage():
    from litellm.types.utils import ServerToolUse

    usage = Usage(
        prompt_tokens=100,
        completion_tokens=40,
        total_tokens=140,
        server_tool_use=ServerToolUse(web_search_requests=3),
    )

    anthropic_response = LiteLLMAnthropicMessagesAdapter().translate_openai_response_to_anthropic(
        response=_openai_response_with_usage(usage)
    )

    assert anthropic_response["usage"]["server_tool_use"] == {"web_search_requests": 3}


def test_translate_openai_response_to_anthropic_omits_server_tool_use_without_web_search():
    usage = Usage(prompt_tokens=100, completion_tokens=40, total_tokens=140)

    anthropic_response = LiteLLMAnthropicMessagesAdapter().translate_openai_response_to_anthropic(
        response=_openai_response_with_usage(usage)
    )

    assert "server_tool_use" not in anthropic_response["usage"]


def test_completion_cost_on_translated_anthropic_response_includes_web_search():
    from litellm.types.utils import PromptTokensDetailsWrapper

    adapter = LiteLLMAnthropicMessagesAdapter()
    with_search = adapter.translate_openai_response_to_anthropic(
        response=_openai_response_with_usage(
            Usage(
                prompt_tokens=385,
                completion_tokens=566,
                total_tokens=951,
                prompt_tokens_details=PromptTokensDetailsWrapper(text_tokens=385, web_search_requests=2),
            )
        )
    )
    without_search = adapter.translate_openai_response_to_anthropic(
        response=_openai_response_with_usage(Usage(prompt_tokens=385, completion_tokens=566, total_tokens=951))
    )

    cost_with_search = litellm.completion_cost(
        completion_response=with_search,
        model="gemini/gemini-3-flash-preview",
        call_type="anthropic_messages",
    )
    cost_without_search = litellm.completion_cost(
        completion_response=without_search,
        model="gemini/gemini-3-flash-preview",
        call_type="anthropic_messages",
    )

    per_query_cost = litellm.model_cost["gemini/gemini-3-flash-preview"]["search_context_cost_per_query"][
        "search_context_size_medium"
    ]
    assert per_query_cost > 0
    assert cost_with_search - cost_without_search == pytest.approx(2 * per_query_cost)


@pytest.mark.parametrize(
    "model, provider, carried",
    [
        ("databricks/databricks-claude-opus-4-7", "databricks", "max"),
        ("openrouter/anthropic/claude-opus-4.7", "openrouter", "xhigh"),
    ],
)
def test_a_summary_bearing_adaptive_request_still_delivers_its_tier(model, provider, carried):
    """The summary rides inside the forwarded `thinking` block for a Claude target, so the tier must
    stay a plain string. Wrapping it into `{"effort": ..., "summary": ...}` made databricks raise
    `Invalid reasoning_effort` and made bedrock drop `output_config` altogether, losing the tier on
    exactly the path this translator exists to serve.

    Each case names the exact tier that provider ends up sending, not merely that something arrived:
    bedrock and databricks rebuild `output_config`, and openrouter applies its own max to xhigh
    remap, so asserting presence alone would pass on a mapping that silently changed the tier."""
    from litellm.types.llms.anthropic import AnthropicMessagesRequest
    from litellm.utils import get_optional_params

    adapter = LiteLLMAnthropicMessagesAdapter()
    openai_request, _ = adapter.translate_anthropic_to_openai(
        anthropic_message_request=AnthropicMessagesRequest(
            model=model,
            max_tokens=1024,
            messages=[{"role": "user", "content": "hi"}],
            thinking={"type": "adaptive", "summary": "detailed"},
            output_config={"effort": "max"},
        ),
        custom_llm_provider=provider,
    )

    assert openai_request["reasoning_effort"] == "max"

    on_the_wire = get_optional_params(
        model=model,
        custom_llm_provider=provider,
        thinking=openai_request["thinking"],
        reasoning_effort=openai_request["reasoning_effort"],
    )
    on_the_wire_tier = on_the_wire.get("output_config", {}).get("effort") or on_the_wire.get("reasoning_effort")

    assert on_the_wire_tier == carried


ARN_MODEL = "arn:aws:bedrock:us-east-1:123456789012:application-inference-profile/abc123"


def test_an_inference_profile_arn_keeps_taking_its_tier_as_output_config():
    """Regression: an ARN contains neither `anthropic` nor `claude`, so it reaches this branch only
    through `is_bedrock_arn_model`. Bedrock resolves no chat config for one, so `reasoning_effort`
    is dropped there and the tier vanishes; `output_config` is what survives."""
    from litellm.types.llms.anthropic import AnthropicMessagesRequest
    from litellm.utils import get_optional_params

    adapter = LiteLLMAnthropicMessagesAdapter()
    openai_request, _ = adapter.translate_anthropic_to_openai(
        anthropic_message_request=AnthropicMessagesRequest(
            model=ARN_MODEL,
            max_tokens=1024,
            messages=[{"role": "user", "content": "hi"}],
            thinking={"type": "adaptive"},
            output_config={"effort": "max"},
        )
    )

    assert openai_request["output_config"] == {"effort": "max"}
    assert "reasoning_effort" not in openai_request

    on_the_wire = get_optional_params(
        model=ARN_MODEL,
        custom_llm_provider="bedrock",
        thinking=openai_request["thinking"],
        output_config=openai_request["output_config"],
    )

    assert on_the_wire["output_config"] == {"effort": "max"}


def test_a_bedrock_target_keeps_a_caller_set_thinking_display():
    """`output_config` attaches the tier without touching `thinking`, so a caller who asked for
    `display: omitted` still gets it. Carrying the tier as `reasoning_effort` instead lets the
    provider mapping rewrite that block."""
    from litellm.types.llms.anthropic import AnthropicMessagesRequest
    from litellm.utils import get_optional_params

    thinking = {"type": "adaptive", "display": "omitted"}
    adapter = LiteLLMAnthropicMessagesAdapter()
    openai_request, _ = adapter.translate_anthropic_to_openai(
        anthropic_message_request=AnthropicMessagesRequest(
            model="bedrock/converse/us.anthropic.claude-opus-4-7",
            max_tokens=1024,
            messages=[{"role": "user", "content": "hi"}],
            thinking=thinking,
            output_config={"effort": "max"},
        )
    )

    on_the_wire = get_optional_params(
        model="converse/us.anthropic.claude-opus-4-7",
        custom_llm_provider="bedrock",
        thinking=openai_request["thinking"],
        output_config=openai_request["output_config"],
    )

    assert on_the_wire["thinking"] == thinking
    assert on_the_wire["output_config"] == {"effort": "max"}


def test_a_non_claude_target_keeps_its_summary_wrapping():
    """The negative class: a target that gets no `thinking` block has nowhere else to put the
    summary, so the wrapped dict is still the right shape there."""
    from litellm.types.llms.anthropic import AnthropicMessagesRequest

    adapter = LiteLLMAnthropicMessagesAdapter()
    openai_request, _ = adapter.translate_anthropic_to_openai(
        anthropic_message_request=AnthropicMessagesRequest(
            model="gpt-5-mini",
            max_tokens=1024,
            messages=[{"role": "user", "content": "hi"}],
            thinking={"type": "adaptive", "summary": "detailed"},
            output_config={"effort": "max"},
        )
    )

    assert openai_request["reasoning_effort"] == {"effort": "max", "summary": "detailed"}
    assert "thinking" not in openai_request


def test_a_databricks_target_trades_its_thinking_display_for_the_tier():
    """The one accepted cost of carrying the tier as `reasoning_effort`: databricks rebuilds the
    thinking block while mapping it, so a caller-set `display` is replaced. Pinned rather than left
    silent. It only takes `output_config` when litellm sends one, which this bridge cannot do for a
    provider whose own supported-params list omits it, so the tier is the thing worth keeping here.
    Bedrock avoids this entirely by taking `output_config` directly."""
    from litellm.types.llms.anthropic import AnthropicMessagesRequest
    from litellm.utils import get_optional_params

    adapter = LiteLLMAnthropicMessagesAdapter()
    openai_request, _ = adapter.translate_anthropic_to_openai(
        anthropic_message_request=AnthropicMessagesRequest(
            model="databricks/databricks-claude-opus-4-7",
            max_tokens=1024,
            messages=[{"role": "user", "content": "hi"}],
            thinking={"type": "adaptive", "display": "omitted"},
            output_config={"effort": "max"},
        ),
        custom_llm_provider="databricks",
    )

    on_the_wire = get_optional_params(
        model="databricks-claude-opus-4-7",
        custom_llm_provider="databricks",
        thinking=openai_request["thinking"],
        reasoning_effort=openai_request["reasoning_effort"],
    )

    assert on_the_wire["output_config"] == {"effort": "max"}
    assert on_the_wire["thinking"]["display"] == "summarized"


@pytest.mark.parametrize(
    "thinking, output_config",
    [
        ({"type": "adaptive"}, {"effort": "max"}),
        ({"type": "adaptive"}, {"effort": "minimal"}),
        ({"type": "adaptive", "summary": "detailed"}, {"effort": "high"}),
        ({"type": "adaptive", "display": "omitted"}, {"effort": "high"}),
    ],
)
def test_a_target_declaring_no_reasoning_effort_is_sent_none(thinking, output_config):
    """Regression: snowflake serves Claude over the Anthropic dialect and declares `thinking`
    alone, so storing the tier raised `UnsupportedParamsError` in `get_optional_params` before the
    request reached the wire. Every adaptive shape carrying a tier turned a 200 into a 400.

    Being Claude-family is a fact about the model, not about the params the provider in front of
    it accepts. The tier stays behind and the caller's `thinking` block travels untouched."""
    from litellm.types.llms.anthropic import AnthropicMessagesRequest
    from litellm.utils import get_optional_params

    adapter = LiteLLMAnthropicMessagesAdapter()
    openai_request, _ = adapter.translate_anthropic_to_openai(
        anthropic_message_request=AnthropicMessagesRequest(
            model="snowflake/claude-sonnet-4-6",
            max_tokens=1024,
            messages=[{"role": "user", "content": "hi"}],
            thinking=thinking,
            output_config=output_config,
        ),
        custom_llm_provider="snowflake",
    )

    assert "reasoning_effort" not in openai_request
    assert "output_config" not in openai_request
    assert openai_request["thinking"] == thinking

    on_the_wire = get_optional_params(
        model="snowflake/claude-sonnet-4-6",
        custom_llm_provider="snowflake",
        thinking=openai_request["thinking"],
    )

    assert on_the_wire["thinking"] == thinking


def test_a_target_declaring_reasoning_effort_still_gets_its_tier():
    """The negative class for the gate. Same request shape, a provider that does declare the
    param, so the tier must still travel: the gate must drop it for snowflake alone, not for
    every Claude target, or it would undo the fix it is protecting."""
    from litellm.types.llms.anthropic import AnthropicMessagesRequest

    adapter = LiteLLMAnthropicMessagesAdapter()
    openai_request, _ = adapter.translate_anthropic_to_openai(
        anthropic_message_request=AnthropicMessagesRequest(
            model="databricks/databricks-claude-opus-4-7",
            max_tokens=1024,
            messages=[{"role": "user", "content": "hi"}],
            thinking={"type": "adaptive"},
            output_config={"effort": "max"},
        ),
        custom_llm_provider="databricks",
    )

    assert openai_request["reasoning_effort"] == "max"


@pytest.mark.parametrize(
    "model",
    ["snowflake/claude-sonnet-4-6", "databricks/databricks-claude-opus-4-7", "github_copilot/claude-sonnet-4"],
)
def test_a_caller_that_names_no_provider_carries_no_tier(model):
    """`translate_anthropic_to_openai` is also called without a provider, by `adapter_completion`
    and by the shadow-eval logger. There is no declaration to read there, so the tier stays behind
    rather than being offered to a target that may reject it, which is what this bridge sent
    before it carried a tier at all.

    The databricks arm is the cost of that, stated rather than hidden: a provider that does take
    the tier does not get one from these two callers. The copilot arm is why the cost is worth
    paying, and why this must not be "fixed" by resolving the provider from the model prefix.
    That resolution runs an OAuth device flow for copilot and chatgpt, which would block this
    call for minutes, and one of the two callers is a logging callback. A test asserting the
    absence here is also a test that this stays fast."""
    from litellm.types.llms.anthropic import AnthropicMessagesRequest

    adapter = LiteLLMAnthropicMessagesAdapter()
    openai_request, _ = adapter.translate_anthropic_to_openai(
        anthropic_message_request=AnthropicMessagesRequest(
            model=model,
            max_tokens=1024,
            messages=[{"role": "user", "content": "hi"}],
            thinking={"type": "adaptive"},
            output_config={"effort": "max"},
        )
    )

    assert openai_request["thinking"] == {"type": "adaptive"}
    assert "reasoning_effort" not in openai_request


def test_a_chained_litellm_proxy_target_still_takes_the_tier():
    """The one place this deliberately parts company with `_supports_prompt_cache_key`, which
    excludes a provider that proxies an unknown backend. That exclusion is right for a derived
    cache key and wrong here: the downstream proxy declares this param and resolves the real
    target itself, so excluding it would drop a tier that arrives perfectly well."""
    from litellm.types.llms.anthropic import AnthropicMessagesRequest

    adapter = LiteLLMAnthropicMessagesAdapter()
    openai_request, _ = adapter.translate_anthropic_to_openai(
        anthropic_message_request=AnthropicMessagesRequest(
            model="litellm_proxy/claude-sonnet-4-6",
            max_tokens=1024,
            messages=[{"role": "user", "content": "hi"}],
            thinking={"type": "adaptive"},
            output_config={"effort": "max"},
        ),
        custom_llm_provider="litellm_proxy",
    )

    assert openai_request["reasoning_effort"] == "max"
    assert openai_request["thinking"] == {"type": "adaptive"}


def test_a_bedrock_target_still_takes_output_config_not_the_declared_gate():
    """Bedrock declares both carriers, so the gate must not change which one it gets: the tier
    rides in `output_config`, which leaves `thinking` alone, and `reasoning_effort` is never
    stored alongside it."""
    from litellm.types.llms.anthropic import AnthropicMessagesRequest

    adapter = LiteLLMAnthropicMessagesAdapter()
    openai_request, _ = adapter.translate_anthropic_to_openai(
        anthropic_message_request=AnthropicMessagesRequest(
            model="bedrock/converse/us.anthropic.claude-opus-4-7",
            max_tokens=1024,
            messages=[{"role": "user", "content": "hi"}],
            thinking={"type": "adaptive", "display": "omitted"},
            output_config={"effort": "max"},
        ),
        custom_llm_provider="bedrock",
    )

    assert openai_request["output_config"] == {"effort": "max"}
    assert "reasoning_effort" not in openai_request
    assert openai_request["thinking"] == {"type": "adaptive", "display": "omitted"}


@pytest.mark.parametrize(
    "client_cache_control",
    [
        pytest.param(None, id="client_sent_none"),
        pytest.param({"type": "ephemeral"}, id="client_sent_one"),
    ],
)
def test_thinking_blocks_never_carry_cache_control_back_to_anthropic(client_cache_control):
    """A cache_control surviving the round trip is a `messages.N.content.0.thinking.
    cache_control: Extra inputs are not permitted` 400 from Anthropic, whether the client
    sent one or the adapter invented an empty one."""
    from litellm.llms.anthropic.chat.transformation import AnthropicConfig

    thinking_block: Final = {
        "type": "thinking",
        "thinking": "let me think",
        "signature": "sig_abc",
        **({"cache_control": client_cache_control} if client_cache_control is not None else {}),
    }

    openai_request, _ = LiteLLMAnthropicMessagesAdapter().translate_anthropic_to_openai(
        {
            "model": "claude-sonnet-5",
            "max_tokens": 4096,
            "messages": [
                {"role": "user", "content": [{"type": "text", "text": "hi"}]},
                {"role": "assistant", "content": [thinking_block, {"type": "text", "text": "hello"}]},
                {"role": "user", "content": [{"type": "text", "text": "and now?"}]},
            ],
        }
    )

    translated_blocks = openai_request["messages"][1]["thinking_blocks"]
    assert [b["type"] for b in translated_blocks] == ["thinking"]
    assert "cache_control" not in translated_blocks[0]

    outbound = AnthropicConfig().transform_request(
        model="claude-sonnet-5",
        messages=openai_request["messages"],
        optional_params={"max_tokens": 4096},
        litellm_params={},
        headers={},
    )

    replayed = outbound["messages"][1]["content"][0]
    assert replayed["type"] == "thinking"
    assert "cache_control" not in replayed


def test_redacted_thinking_blocks_never_carry_cache_control():
    """`redacted_thinking` carries no signature and is always replayed, so it hits the
    same Anthropic 400 as `thinking` if it picks up a cache_control on the way through."""
    from litellm.llms.anthropic.chat.transformation import AnthropicConfig

    openai_request, _ = LiteLLMAnthropicMessagesAdapter().translate_anthropic_to_openai(
        {
            "model": "claude-sonnet-5",
            "max_tokens": 4096,
            "messages": [
                {"role": "user", "content": [{"type": "text", "text": "hi"}]},
                {
                    "role": "assistant",
                    "content": [
                        {"type": "redacted_thinking", "data": "abc", "cache_control": {"type": "ephemeral"}},
                        {"type": "text", "text": "hello"},
                    ],
                },
            ],
        }
    )

    outbound: Final = AnthropicConfig().transform_request(
        model="claude-sonnet-5",
        messages=openai_request["messages"],
        optional_params={"max_tokens": 4096},
        litellm_params={},
        headers={},
    )

    replayed: Final = outbound["messages"][1]["content"][0]
    assert replayed["type"] == "redacted_thinking"
    assert "cache_control" not in replayed


EAGER_INPUT_SCHEMA: Final = {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}


@pytest.mark.parametrize("flag", [True, False])
def test_translate_anthropic_tools_to_openai_carries_eager_input_streaming_onto_tool(flag):
    """The per-tool flag lands on the OpenAI tool object, never inside the JSON schema Bedrock sends as inputSchema."""
    tools: Final = [{"name": "write_file", "input_schema": EAGER_INPUT_SCHEMA, "eager_input_streaming": flag}]

    new_tools, _ = LiteLLMAnthropicMessagesAdapter().translate_anthropic_tools_to_openai(tools=tools)

    assert new_tools[0]["eager_input_streaming"] is flag
    assert new_tools[0]["function"]["parameters"] == EAGER_INPUT_SCHEMA
    assert "eager_input_streaming" not in new_tools[0]["function"]


def test_translate_anthropic_tools_to_openai_omits_unset_eager_input_streaming():
    tools: Final = [{"name": "write_file", "input_schema": EAGER_INPUT_SCHEMA}]

    new_tools, _ = LiteLLMAnthropicMessagesAdapter().translate_anthropic_tools_to_openai(tools=tools)

    assert "eager_input_streaming" not in new_tools[0]
    assert "eager_input_streaming" not in new_tools[0]["function"]["parameters"]


def test_eager_input_streaming_tool_reaches_bedrock_converse_as_beta():
    """An Anthropic Messages request routed to bedrock/converse/ turns the flag into the fine-grained streaming beta."""
    from litellm.llms.bedrock.chat.converse_transformation import AmazonConverseConfig

    tools: Final = [{"name": "write_file", "input_schema": EAGER_INPUT_SCHEMA, "eager_input_streaming": True}]
    new_tools, _ = LiteLLMAnthropicMessagesAdapter().translate_anthropic_tools_to_openai(tools=tools)

    data: Final = AmazonConverseConfig()._transform_request_helper(
        model="us.anthropic.claude-sonnet-4-5-20250929-v1:0",
        system_content_blocks=[],
        optional_params={"tools": new_tools},
        messages=[{"role": "user", "content": "write a big file"}],
    )

    assert data["additionalModelRequestFields"]["anthropic_beta"] == ["fine-grained-tool-streaming-2025-05-14"]
    assert data["toolConfig"]["tools"][0]["toolSpec"]["inputSchema"]["json"] == EAGER_INPUT_SCHEMA


@pytest.mark.parametrize(
    ("title", "expected_filename"),
    [(None, "document.pdf"), ("Quarterly report", "Quarterly report")],
)
def test_user_pdf_document_reaches_openai_compatible_providers_as_file_part(
    title: str | None, expected_filename: str
) -> None:
    document: Final = _base64_pdf_block() | ({"title": title} if title else {})
    request_messages: Final = _run_chat_completions_pipeline(
        [
            AnthropicMessagesUserMessageParam(
                role="user",
                content=[document, {"type": "text", "text": "What is the codeword?"}],
            )
        ]
    )

    assert request_messages == [
        {
            "role": "user",
            "content": [
                {
                    "type": "file",
                    "file": {
                        "filename": expected_filename,
                        "file_data": f"data:application/pdf;base64,{TOOL_RESULT_PDF_B64}",
                    },
                },
                {"type": "text", "text": "What is the codeword?"},
            ],
        }
    ]


_CHAT_BRIDGE_MODEL: Final = "azure/gpt-5.6"
_CHAT_BRIDGE_API_BASE: Final = "https://tool-result-text.openai.azure.com"
_CHAT_BRIDGE_URL: Final = r".*tool-result-text\.openai\.azure\.com/openai/deployments/gpt-5\.6/chat/completions.*"
_CHAT_BRIDGE_REPLY: Final = {
    "id": "chatcmpl-tool-result-text",
    "object": "chat.completion",
    "created": 1700000000,
    "model": "gpt-5.6",
    "choices": [{"index": 0, "message": {"role": "assistant", "content": "build passed"}, "finish_reason": "stop"}],
    "usage": {"prompt_tokens": 12, "completion_tokens": 3, "total_tokens": 15},
}
_MALFORMED_TOOL_RESULT_TEXTS: Final = (pytest.param(None, id="null"), pytest.param(5, id="number"))
_MALFORMED_TOOL_RESULT_TEXT_ERROR: Final = (
    "litellm.BadRequestError: tool_result toolu_log content.1.text: Input should be a valid string"
)


def _tool_result_with_text_blocks(text_block: Mapping[str, object]) -> list[dict[str, object]]:
    blocks: Final = [{"type": "text", "text": "build ok"}, text_block, {"type": "text", "text": "done"}, text_block]
    return [
        {"role": "user", "content": "run the build"},
        dict(_anthropic_tool_use_turn("toolu_log")),
        dict(_anthropic_tool_result_turn({"toolu_log": blocks})),
    ]


def _chat_bridge_route(respx_mock: respx.MockRouter) -> respx.Route:
    return respx_mock.post(url__regex=_CHAT_BRIDGE_URL).mock(return_value=httpx.Response(200, json=_CHAT_BRIDGE_REPLY))


def _sent_tool_messages(route: respx.Route) -> list[object]:
    sent: Final = json.loads(route.calls.last.request.read())
    return [message for message in sent["messages"] if message["role"] == "tool"]


@pytest.fixture
def _chat_bridge_httpx(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    litellm.in_memory_llm_clients_cache.flush_cache()


@pytest.mark.asyncio
@pytest.mark.usefixtures("_chat_bridge_httpx")
@pytest.mark.parametrize("stream", [False, True], ids=["non_streaming", "streaming"])
@pytest.mark.parametrize("text", _MALFORMED_TOOL_RESULT_TEXTS)
async def test_chat_bridge_async_malformed_tool_result_text_answers_400_before_any_provider_call(
    respx_mock: respx.MockRouter, text: object, stream: bool
) -> None:
    route: Final = _chat_bridge_route(respx_mock)

    with pytest.raises(litellm.BadRequestError) as rejected:
        await litellm.anthropic.messages.acreate(
            model=_CHAT_BRIDGE_MODEL,
            api_base=_CHAT_BRIDGE_API_BASE,
            api_key="fake-key",
            max_tokens=64,
            stream=stream,
            messages=_tool_result_with_text_blocks({"type": "text", "text": text}),
        )

    assert rejected.value.status_code == 400
    assert rejected.value.llm_provider == "azure"
    assert rejected.value.message == _MALFORMED_TOOL_RESULT_TEXT_ERROR
    assert route.call_count == 0


@pytest.mark.usefixtures("_chat_bridge_httpx")
@pytest.mark.parametrize("stream", [False, True], ids=["non_streaming", "streaming"])
@pytest.mark.parametrize("text", _MALFORMED_TOOL_RESULT_TEXTS)
def test_chat_bridge_sync_malformed_tool_result_text_answers_400_before_any_provider_call(
    respx_mock: respx.MockRouter, text: object, stream: bool
) -> None:
    route: Final = _chat_bridge_route(respx_mock)

    with pytest.raises(litellm.BadRequestError) as rejected:
        litellm.anthropic.messages.create(
            model=_CHAT_BRIDGE_MODEL,
            api_base=_CHAT_BRIDGE_API_BASE,
            api_key="fake-key",
            max_tokens=64,
            stream=stream,
            messages=_tool_result_with_text_blocks({"type": "text", "text": text}),
        )

    assert rejected.value.status_code == 400
    assert rejected.value.llm_provider == "azure"
    assert rejected.value.message == _MALFORMED_TOOL_RESULT_TEXT_ERROR
    assert route.call_count == 0


@pytest.mark.asyncio
@pytest.mark.usefixtures("_chat_bridge_httpx")
@pytest.mark.parametrize("drop_params_source", ["request", "global"])
@pytest.mark.parametrize("text", _MALFORMED_TOOL_RESULT_TEXTS)
async def test_chat_bridge_drop_params_drops_a_malformed_tool_result_text(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch, text: object, drop_params_source: str
) -> None:
    route: Final = _chat_bridge_route(respx_mock)
    if drop_params_source == "global":
        monkeypatch.setattr(litellm, "drop_params", True)

    response: Final = await litellm.anthropic.messages.acreate(
        model=_CHAT_BRIDGE_MODEL,
        api_base=_CHAT_BRIDGE_API_BASE,
        api_key="fake-key",
        max_tokens=64,
        messages=_tool_result_with_text_blocks({"type": "text", "text": text}),
        **({"drop_params": True} if drop_params_source == "request" else {}),
    )

    assert _sent_tool_messages(route) == [
        {
            "role": "tool",
            "tool_call_id": "toolu_log",
            "content": [{"type": "text", "text": "build ok"}, {"type": "text", "text": "done"}],
        }
    ]
    assert isinstance(response, dict)
    assert response["content"] == [{"type": "text", "text": "build passed"}]


@pytest.mark.asyncio
@pytest.mark.usefixtures("_chat_bridge_httpx")
async def test_chat_bridge_tool_result_text_block_without_text_reaches_the_model_as_empty_text(
    respx_mock: respx.MockRouter,
) -> None:
    route: Final = _chat_bridge_route(respx_mock)

    await litellm.anthropic.messages.acreate(
        model=_CHAT_BRIDGE_MODEL,
        api_base=_CHAT_BRIDGE_API_BASE,
        api_key="fake-key",
        max_tokens=64,
        messages=_tool_result_with_text_blocks({"type": "text"}),
    )

    assert _sent_tool_messages(route) == [
        {
            "role": "tool",
            "tool_call_id": "toolu_log",
            "content": [
                {"type": "text", "text": "build ok"},
                {"type": "text", "text": ""},
                {"type": "text", "text": "done"},
                {"type": "text", "text": ""},
            ],
        }
    ]


def _user_text_beside(text_block: Mapping[str, object]) -> list[dict[str, object]]:
    return [{"role": "user", "content": [{"type": "text", "text": "run the build"}, dict(text_block)]}]


_CLEAN_USER_TURN: Final[list[dict[str, object]]] = [
    {"role": "user", "content": [{"type": "text", "text": "run the build"}]}
]


def _sent_chat_messages(route: respx.Route) -> list[object]:
    return json.loads(route.calls.last.request.read())["messages"]


@pytest.mark.usefixtures("_chat_bridge_httpx")
@pytest.mark.parametrize("stream", [False, True], ids=["non_streaming", "streaming"])
@pytest.mark.parametrize("text", _MALFORMED_TOOL_RESULT_TEXTS)
def test_chat_bridge_sync_non_string_user_text_answers_400_before_any_provider_call(
    respx_mock: respx.MockRouter, text: object, stream: bool
) -> None:
    route: Final = _chat_bridge_route(respx_mock)

    with pytest.raises(litellm.BadRequestError) as rejected:
        litellm.anthropic.messages.create(
            model=_CHAT_BRIDGE_MODEL,
            api_base=_CHAT_BRIDGE_API_BASE,
            api_key="fake-key",
            max_tokens=64,
            stream=stream,
            messages=_user_text_beside({"type": "text", "text": text}),
        )

    assert rejected.value.status_code == 400
    assert (
        rejected.value.message == "litellm.BadRequestError: messages.0.content.1.text: Input should be a valid string"
    )
    assert route.call_count == 0


@pytest.mark.usefixtures("_chat_bridge_httpx")
@pytest.mark.parametrize("drop_params_source", ["request", "global"])
@pytest.mark.parametrize("text", _MALFORMED_TOOL_RESULT_TEXTS)
def test_chat_bridge_sync_drop_params_drops_a_non_string_user_text(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch, text: object, drop_params_source: str
) -> None:
    route: Final = _chat_bridge_route(respx_mock)
    if drop_params_source == "global":
        monkeypatch.setattr(litellm, "drop_params", True)

    def sent_for(messages: list[dict[str, object]]) -> list[object]:
        litellm.anthropic.messages.create(
            model=_CHAT_BRIDGE_MODEL,
            api_base=_CHAT_BRIDGE_API_BASE,
            api_key="fake-key",
            max_tokens=64,
            messages=messages,
            **({"drop_params": True} if drop_params_source == "request" else {}),
        )
        return _sent_chat_messages(route)

    assert sent_for(_user_text_beside({"type": "text", "text": text})) == sent_for(_CLEAN_USER_TURN)


@pytest.mark.usefixtures("_chat_bridge_httpx")
@pytest.mark.parametrize("text_block", [{"type": "text"}, {"type": "text", "text": " "}], ids=["missing", "blank"])
def test_chat_bridge_sync_strips_a_missing_or_blank_user_text_without_drop_params(
    respx_mock: respx.MockRouter, text_block: Mapping[str, object]
) -> None:
    route: Final = _chat_bridge_route(respx_mock)

    def sent_for(messages: list[dict[str, object]]) -> list[object]:
        litellm.anthropic.messages.create(
            model=_CHAT_BRIDGE_MODEL,
            api_base=_CHAT_BRIDGE_API_BASE,
            api_key="fake-key",
            max_tokens=64,
            messages=messages,
        )
        return _sent_chat_messages(route)

    assert sent_for(_user_text_beside(text_block)) == sent_for(_CLEAN_USER_TURN)


_GEMINI_MODEL: Final = "gemini/gemini-3.8-flash"
_GEMINI_URL: Final = r"https://generativelanguage\.googleapis\.com/[^/]+/models/gemini-3\.8-flash:generateContent.*"
_EMPTY_USER_MESSAGES: Final = (
    pytest.param({"role": "user", "content": ""}, id="empty_string"),
    pytest.param({"role": "user", "content": []}, id="empty_list"),
    pytest.param({"role": "user", "content": None}, id="null"),
    pytest.param({"role": "user"}, id="missing"),
    pytest.param({"role": "user", "content": [{"type": "text", "text": ""}]}, id="empty_text_block"),
)
_WHITESPACE_USER_MESSAGES: Final = (
    pytest.param({"role": "user", "content": [{"type": "text", "text": " "}]}, id="whitespace_text_block"),
    pytest.param({"role": "user", "content": [{"type": "text", "text": "\n"}]}, id="newline_text_block"),
)
_DROPPED_USER_MESSAGES: Final = (
    pytest.param({"role": "user", "content": None}, id="null"),
    pytest.param({"role": "user"}, id="missing"),
)
_ACCEPTING_CHAT_REPLY: Final = {
    "id": "chatcmpl-model-turn-end",
    "object": "chat.completion",
    "created": 1700000000,
    "model": "gpt-5.6",
    "choices": [{"index": 0, "message": {"role": "assistant", "content": "How can I help?"}, "finish_reason": "stop"}],
    "usage": {"prompt_tokens": 4, "completion_tokens": 4, "total_tokens": 8},
}
_GEMINI_REPLY: Final = {
    "candidates": [
        {"content": {"role": "model", "parts": [{"text": "How can I help?"}]}, "finishReason": "STOP", "index": 0}
    ],
    "usageMetadata": {"promptTokenCount": 4, "candidatesTokenCount": 4, "totalTokenCount": 8},
}


@pytest.mark.asyncio
@pytest.mark.usefixtures("_chat_bridge_httpx")
@pytest.mark.parametrize("empty_user_message", (*_EMPTY_USER_MESSAGES, *_WHITESPACE_USER_MESSAGES))
async def test_an_empty_trailing_user_message_reaches_gemini_as_a_user_turn(
    respx_mock: respx.MockRouter, empty_user_message: dict[str, object]
) -> None:
    route: Final = respx_mock.post(url__regex=_GEMINI_URL).mock(return_value=httpx.Response(200, json=_GEMINI_REPLY))

    await litellm.anthropic.messages.acreate(
        model=_GEMINI_MODEL,
        api_key="test-key",
        max_tokens=64,
        messages=[{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello!"}, empty_user_message],
    )

    assert json.loads(route.calls.last.request.read())["contents"] == [
        {"role": "user", "parts": [{"text": "Hi"}]},
        {"role": "model", "parts": [{"text": "Hello!"}]},
        {"role": "user", "parts": [{"text": " "}]},
    ]


@pytest.mark.asyncio
@pytest.mark.usefixtures("_chat_bridge_httpx")
@pytest.mark.parametrize("blank_text", ("", " "), ids=("empty", "blank"))
async def test_a_request_with_only_blank_user_text_reaches_gemini_as_a_user_turn(
    respx_mock: respx.MockRouter, blank_text: str
) -> None:
    route: Final = respx_mock.post(url__regex=_GEMINI_URL).mock(return_value=httpx.Response(200, json=_GEMINI_REPLY))

    await litellm.anthropic.messages.acreate(
        model=_GEMINI_MODEL,
        api_key="test-key",
        max_tokens=64,
        messages=[{"role": "user", "content": [{"type": "text", "text": blank_text}]}],
    )

    assert json.loads(route.calls.last.request.read())["contents"] == [{"role": "user", "parts": [{"text": " "}]}]


@pytest.mark.asyncio
@pytest.mark.usefixtures("_chat_bridge_httpx")
@pytest.mark.parametrize("dropped_user_message", _DROPPED_USER_MESSAGES)
async def test_a_dropped_trailing_user_message_adds_no_user_turn_for_a_target_that_accepts_a_model_turn_end(
    respx_mock: respx.MockRouter, dropped_user_message: dict[str, object]
) -> None:
    route: Final = respx_mock.post(url__regex=_CHAT_BRIDGE_URL).mock(
        return_value=httpx.Response(200, json=_ACCEPTING_CHAT_REPLY)
    )

    await litellm.anthropic.messages.acreate(
        model=_CHAT_BRIDGE_MODEL,
        api_base=_CHAT_BRIDGE_API_BASE,
        api_key="fake-key",
        max_tokens=64,
        messages=[{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello!"}, dropped_user_message],
    )

    sent: Final = json.loads(route.calls.last.request.read())["messages"]
    assert [message["role"] for message in sent] == ["user", "assistant"]


@pytest.mark.asyncio
@pytest.mark.usefixtures("_chat_bridge_httpx")
@pytest.mark.parametrize("empty_user_message", (*_EMPTY_USER_MESSAGES, *_WHITESPACE_USER_MESSAGES))
async def test_an_empty_trailing_user_message_reaches_an_alternating_gemini_deployment_as_the_configured_continue_message(
    respx_mock: respx.MockRouter, empty_user_message: dict[str, object]
) -> None:
    route: Final = respx_mock.post(url__regex=_GEMINI_URL).mock(return_value=httpx.Response(200, json=_GEMINI_REPLY))

    await litellm.anthropic.messages.acreate(
        model=_GEMINI_MODEL,
        api_key="test-key",
        max_tokens=64,
        messages=[{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello!"}, empty_user_message],
        ensure_alternating_roles=True,
        user_continue_message={"role": "user", "content": "Keep going"},
    )

    assert json.loads(route.calls.last.request.read())["contents"] == [
        {"role": "user", "parts": [{"text": "Hi"}]},
        {"role": "model", "parts": [{"text": "Hello!"}]},
        {"role": "user", "parts": [{"text": "Keep going"}]},
    ]


@pytest.mark.asyncio
@pytest.mark.usefixtures("_chat_bridge_httpx")
@pytest.mark.parametrize("empty_user_message", _EMPTY_USER_MESSAGES)
async def test_an_adapter_completion_request_ending_in_an_empty_user_message_reaches_gemini_as_a_user_turn(
    respx_mock: respx.MockRouter, empty_user_message: dict[str, object]
) -> None:
    route: Final = respx_mock.post(url__regex=_GEMINI_URL).mock(return_value=httpx.Response(200, json=_GEMINI_REPLY))
    translated: Final = AnthropicAdapter().translate_completion_input_params(
        {
            "model": _GEMINI_MODEL,
            "max_tokens": 64,
            "messages": [
                {"role": "user", "content": "Hi"},
                {"role": "assistant", "content": "Hello!"},
                empty_user_message,
            ],
        }
    )
    assert translated is not None

    await litellm.acompletion(**translated, api_key="test-key")

    assert json.loads(route.calls.last.request.read())["contents"] == [
        {"role": "user", "parts": [{"text": "Hi"}]},
        {"role": "model", "parts": [{"text": "Hello!"}]},
        {"role": "user", "parts": [{"text": " "}]},
    ]


@pytest.mark.asyncio
@pytest.mark.usefixtures("_chat_bridge_httpx")
async def test_a_trailing_user_message_with_content_the_adapter_drops_gets_no_blank_user_turn_for_gemini(
    respx_mock: respx.MockRouter,
) -> None:
    route: Final = respx_mock.post(url__regex=_GEMINI_URL).mock(return_value=httpx.Response(200, json=_GEMINI_REPLY))
    search_result: Final = {
        "type": "search_result",
        "source": "https://example.com/france",
        "title": "France",
        "content": [{"type": "text", "text": "The capital of France is Paris."}],
    }

    await litellm.anthropic.messages.acreate(
        model=_GEMINI_MODEL,
        api_key="test-key",
        max_tokens=64,
        messages=[
            {"role": "user", "content": "Hi"},
            {"role": "assistant", "content": "Hello!"},
            {"role": "user", "content": [search_result]},
        ],
    )

    assert json.loads(route.calls.last.request.read())["contents"] == [
        {"role": "user", "parts": [{"text": "Hi"}]},
        {"role": "model", "parts": [{"text": "Hello!"}]},
    ]


_RETRY_API_BASE: Final = "https://encrypted-retry.openai.azure.com"
_RETRY_URL: Final = r".*encrypted-retry\.openai\.azure\.com/openai/.*responses.*"
_RETRY_TOOLS: Final = [{"name": "get_weather", "input_schema": {"type": "object", "properties": {}}}]
_RETRY_REJECTION: Final = httpx.Response(
    400,
    json={
        "error": {
            "message": "The encrypted content gAAA_foreign could not be verified.",
            "type": "invalid_request_error",
            "param": None,
            "code": "invalid_encrypted_content",
        }
    },
)
_UNRELATED_REJECTION: Final = httpx.Response(
    400, json={"error": {"message": "max_output_tokens is too small", "type": "invalid_request_error"}}
)
_UNRELATED_UNVERIFIED_REJECTION: Final = httpx.Response(
    400, json={"error": {"message": "The organization could not be verified.", "type": "invalid_request_error"}}
)
_RETRY_REPLY: Final = {
    "id": "resp_retry",
    "object": "response",
    "created_at": 1700000000,
    "status": "completed",
    "model": "gpt-5.6",
    "output": [
        {
            "type": "message",
            "id": "msg_retry",
            "status": "completed",
            "role": "assistant",
            "content": [{"type": "output_text", "text": "Oslo", "annotations": []}],
        }
    ],
    "usage": {"input_tokens": 10, "output_tokens": 2, "total_tokens": 12},
    "parallel_tool_calls": True,
    "tool_choice": "auto",
    "tools": [],
}


def _history_with_foreign_reasoning() -> list[dict[str, object]]:
    return [
        {"role": "user", "content": "Which city is colder?"},
        {
            "role": "assistant",
            "content": [
                {"type": "redacted_thinking", "data": encrypted_reasoning_signature("gAAA_foreign")},
                {"type": "tool_use", "id": "call_1", "name": "get_weather", "input": {"city": "Oslo"}},
            ],
        },
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "call_1", "content": "-7 C"}]},
    ]


def _sent_reasoning_items(request: httpx.Request) -> list[object]:
    sent: Final = json.loads(request.read())
    return [item for item in sent["input"] if item.get("type") == "reasoning"]


@pytest.mark.asyncio
@pytest.mark.usefixtures("_chat_bridge_httpx")
async def test_async_messages_retry_once_without_reasoning_the_backend_cannot_decrypt(
    respx_mock: respx.MockRouter,
    caplog: pytest.LogCaptureFixture,
) -> None:
    route: Final = respx_mock.post(url__regex=_RETRY_URL).mock(
        side_effect=[_RETRY_REJECTION, httpx.Response(200, json=_RETRY_REPLY)]
    )

    with caplog.at_level(logging.WARNING, logger="LiteLLM"):
        response: Final = await litellm.anthropic.messages.acreate(
            model="azure/gpt-5.6",
            api_base=_RETRY_API_BASE,
            api_key="fake-key",
            api_version="2025-04-01-preview",
            max_tokens=64,
            tools=_RETRY_TOOLS,
            messages=_history_with_foreign_reasoning(),
        )

    warnings: Final = tuple(
        record.getMessage()
        for record in caplog.records
        if record.levelno >= logging.WARNING and record.name == "LiteLLM"
    )
    retry_warnings: Final = tuple(message for message in warnings if "retrying once without it" in message)
    assert route.call_count == 2
    assert len(_sent_reasoning_items(route.calls[0].request)) == 1
    assert _sent_reasoning_items(route.calls[1].request) == []
    assert [block["text"] for block in response["content"] if block["type"] == "text"] == ["Oslo"]
    assert retry_warnings == (
        "Backend rejected replayed encrypted reasoning, retrying once without it. "
        "Enable the encrypted_content_affinity pre-call check to drop such blocks before the call. "
        "provider=azure model=gpt-5.6 status=400 code=invalid_encrypted_content",
    )
    assert all("gAAA_foreign" not in message and "litellm_encrypted_reasoning:" not in message for message in warnings)


@pytest.mark.usefixtures("_chat_bridge_httpx")
def test_sync_messages_retry_once_without_reasoning_the_backend_cannot_decrypt(
    respx_mock: respx.MockRouter,
) -> None:
    route: Final = respx_mock.post(url__regex=_RETRY_URL).mock(
        side_effect=[_RETRY_REJECTION, httpx.Response(200, json=_RETRY_REPLY)]
    )

    response: Final = litellm.anthropic.messages.create(
        model="azure/gpt-5.6",
        api_base=_RETRY_API_BASE,
        api_key="fake-key",
        api_version="2025-04-01-preview",
        max_tokens=64,
        tools=_RETRY_TOOLS,
        messages=_history_with_foreign_reasoning(),
    )

    assert route.call_count == 2
    assert _sent_reasoning_items(route.calls[1].request) == []
    assert [block["text"] for block in response["content"] if block["type"] == "text"] == ["Oslo"]


@pytest.mark.asyncio
@pytest.mark.usefixtures("_chat_bridge_httpx")
async def test_async_messages_with_num_retries_send_the_rejected_reasoning_only_once(
    respx_mock: respx.MockRouter,
) -> None:
    route: Final = respx_mock.post(url__regex=_RETRY_URL).mock(
        side_effect=[_RETRY_REJECTION, httpx.Response(200, json=_RETRY_REPLY)]
    )

    await litellm.anthropic.messages.acreate(
        model="azure/gpt-5.6",
        api_base=_RETRY_API_BASE,
        api_key="fake-key",
        api_version="2025-04-01-preview",
        max_tokens=64,
        tools=_RETRY_TOOLS,
        messages=_history_with_foreign_reasoning(),
        num_retries=2,
    )

    assert [len(_sent_reasoning_items(call.request)) for call in route.calls] == [1, 0]


@pytest.mark.usefixtures("_chat_bridge_httpx")
def test_sync_messages_with_global_num_retries_send_the_rejected_reasoning_once_and_keep_the_setting(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "num_retries", 2)
    route: Final = respx_mock.post(url__regex=_RETRY_URL).mock(
        side_effect=[_RETRY_REJECTION, httpx.Response(200, json=_RETRY_REPLY)]
    )

    litellm.anthropic.messages.create(
        model="azure/gpt-5.6",
        api_base=_RETRY_API_BASE,
        api_key="fake-key",
        api_version="2025-04-01-preview",
        max_tokens=64,
        tools=_RETRY_TOOLS,
        messages=_history_with_foreign_reasoning(),
    )

    assert [len(_sent_reasoning_items(call.request)) for call in route.calls] == [1, 0]
    assert litellm.num_retries == 2


_SERVER_ERROR: Final = httpx.Response(
    500, json={"error": {"message": "The server had an error while processing your request.", "type": "server_error"}}
)


@pytest.mark.asyncio
@pytest.mark.usefixtures("_chat_bridge_httpx")
async def test_async_messages_retry_a_server_error_with_the_reasoning_and_drop_it_only_once_rejected(
    respx_mock: respx.MockRouter,
) -> None:
    route: Final = respx_mock.post(url__regex=_RETRY_URL).mock(
        side_effect=[_SERVER_ERROR, _RETRY_REJECTION, httpx.Response(200, json=_RETRY_REPLY)]
    )

    response: Final = await litellm.anthropic.messages.acreate(
        model="azure/gpt-5.6",
        api_base=_RETRY_API_BASE,
        api_key="fake-key",
        api_version="2025-04-01-preview",
        max_tokens=64,
        tools=_RETRY_TOOLS,
        messages=_history_with_foreign_reasoning(),
        num_retries=2,
    )

    assert [len(_sent_reasoning_items(call.request)) for call in route.calls] == [1, 1, 0]
    assert [block["text"] for block in response["content"] if block["type"] == "text"] == ["Oslo"]


@pytest.mark.usefixtures("_chat_bridge_httpx")
def test_sync_messages_retry_a_server_error_with_the_reasoning_and_drop_it_only_once_rejected(
    respx_mock: respx.MockRouter,
) -> None:
    route: Final = respx_mock.post(url__regex=_RETRY_URL).mock(
        side_effect=[_SERVER_ERROR, _RETRY_REJECTION, httpx.Response(200, json=_RETRY_REPLY)]
    )

    response: Final = litellm.anthropic.messages.create(
        model="azure/gpt-5.6",
        api_base=_RETRY_API_BASE,
        api_key="fake-key",
        api_version="2025-04-01-preview",
        max_tokens=64,
        tools=_RETRY_TOOLS,
        messages=_history_with_foreign_reasoning(),
        num_retries=2,
    )

    assert [len(_sent_reasoning_items(call.request)) for call in route.calls] == [1, 1, 0]
    assert [block["text"] for block in response["content"] if block["type"] == "text"] == ["Oslo"]


class _FailureLog(CustomLogger):
    def __init__(self) -> None:
        super().__init__()
        self.rejections: tuple[str, ...] = ()

    def _record(self, kwargs: Mapping[str, object]) -> None:
        error: Final = str(kwargs.get("exception"))
        self.rejections = (
            *self.rejections,
            next((phrase for phrase in _UPSTREAM_REJECTION_PHRASES if phrase in error), error),
        )

    def log_failure_event(
        self, kwargs: Mapping[str, object], response_obj: object, start_time: object, end_time: object
    ) -> None:
        self._record(kwargs)

    async def async_log_failure_event(
        self, kwargs: Mapping[str, object], response_obj: object, start_time: object, end_time: object
    ) -> None:
        self._record(kwargs)


_UPSTREAM_REJECTION_PHRASES: Final = ("could not be verified", "max_output_tokens is too small")
_OUTCOMES_OF_THE_TURN_SENT_AGAIN: Final = (
    pytest.param(httpx.Response(200, json=_RETRY_REPLY), (), id="served"),
    pytest.param(_UNRELATED_REJECTION, ("max_output_tokens is too small",), id="rejected"),
)


@pytest.mark.asyncio
@pytest.mark.usefixtures("_chat_bridge_httpx")
@pytest.mark.parametrize(("sent_again", "logged_rejections"), _OUTCOMES_OF_THE_TURN_SENT_AGAIN)
async def test_async_messages_log_only_the_outcome_of_the_turn_sent_again(
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
    sent_again: httpx.Response,
    logged_rejections: tuple[str, ...],
) -> None:
    failure_log: Final = _FailureLog()
    monkeypatch.setattr(litellm, "callbacks", [failure_log])
    respx_mock.post(url__regex=_RETRY_URL).mock(side_effect=[_RETRY_REJECTION, sent_again])

    with pytest.raises(litellm.BadRequestError) if logged_rejections else nullcontext():
        await litellm.anthropic.messages.acreate(
            model="azure/gpt-5.6",
            api_base=_RETRY_API_BASE,
            api_key="fake-key",
            api_version="2025-04-01-preview",
            max_tokens=64,
            tools=_RETRY_TOOLS,
            messages=_history_with_foreign_reasoning(),
        )

    assert failure_log.rejections == logged_rejections


@pytest.mark.usefixtures("_chat_bridge_httpx")
@pytest.mark.parametrize(("sent_again", "logged_rejections"), _OUTCOMES_OF_THE_TURN_SENT_AGAIN)
def test_sync_messages_log_only_the_outcome_of_the_turn_sent_again(
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
    sent_again: httpx.Response,
    logged_rejections: tuple[str, ...],
) -> None:
    failure_log: Final = _FailureLog()
    monkeypatch.setattr(litellm, "callbacks", [failure_log])
    respx_mock.post(url__regex=_RETRY_URL).mock(side_effect=[_RETRY_REJECTION, sent_again])

    with pytest.raises(litellm.BadRequestError) if logged_rejections else nullcontext():
        litellm.anthropic.messages.create(
            model="azure/gpt-5.6",
            api_base=_RETRY_API_BASE,
            api_key="fake-key",
            api_version="2025-04-01-preview",
            max_tokens=64,
            tools=_RETRY_TOOLS,
            messages=_history_with_foreign_reasoning(),
        )

    assert failure_log.rejections == logged_rejections


@pytest.mark.asyncio
@pytest.mark.usefixtures("_chat_bridge_httpx")
@pytest.mark.parametrize(
    ("messages", "rejection"),
    [
        pytest.param(
            [{"role": "user", "content": "Which city is colder?"}],
            _RETRY_REJECTION,
            id="no_encrypted_reasoning_to_drop",
        ),
        pytest.param(_history_with_foreign_reasoning(), _UNRELATED_REJECTION, id="unrelated_rejection"),
        pytest.param(
            _history_with_foreign_reasoning(), _UNRELATED_UNVERIFIED_REJECTION, id="unrelated_unverified_rejection"
        ),
    ],
)
async def test_messages_do_not_retry_other_rejections(
    respx_mock: respx.MockRouter, messages: list[dict[str, object]], rejection: httpx.Response
) -> None:
    route: Final = respx_mock.post(url__regex=_RETRY_URL).mock(return_value=rejection)

    with pytest.raises(litellm.BadRequestError):
        await litellm.anthropic.messages.acreate(
            model="azure/gpt-5.6",
            api_base=_RETRY_API_BASE,
            api_key="fake-key",
            api_version="2025-04-01-preview",
            max_tokens=64,
            tools=_RETRY_TOOLS,
            messages=messages,
        )

    assert route.call_count == 1


@pytest.mark.asyncio
@pytest.mark.usefixtures("_chat_bridge_httpx")
async def test_messages_do_not_retry_when_the_translated_request_already_dropped_the_reasoning(
    respx_mock: respx.MockRouter,
) -> None:
    route: Final = respx_mock.post(url__regex=_CHAT_BRIDGE_URL).mock(return_value=_RETRY_REJECTION)

    with pytest.raises(litellm.BadRequestError):
        await litellm.anthropic.messages.acreate(
            model=_CHAT_BRIDGE_MODEL,
            api_base=_CHAT_BRIDGE_API_BASE,
            api_key="fake-key",
            max_tokens=64,
            messages=_history_with_foreign_reasoning(),
        )

    assert route.call_count == 1


@pytest.mark.asyncio
@pytest.mark.usefixtures("_chat_bridge_httpx")
async def test_openai_thinking_on_the_chat_adapter_replays_the_reasoning_its_responses_route_minted(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "use_chat_completions_url_for_anthropic_messages", True)
    route: Final = respx_mock.post(url__regex=r".*openai-thinking\.example/v1/responses").mock(
        return_value=httpx.Response(200, json=_RETRY_REPLY)
    )

    await litellm.anthropic.messages.acreate(
        model="openai/gpt-5.4-nano",
        api_base="https://openai-thinking.example/v1",
        api_key="fake-key",
        max_tokens=2048,
        thinking={"type": "enabled", "budget_tokens": 1024},
        messages=[
            {"role": "user", "content": "Which city is colder?"},
            {
                "role": "assistant",
                "content": [
                    {"type": "redacted_thinking", "data": encrypted_reasoning_signature("gAAA_same_org")},
                    {"type": "text", "text": "Oslo."},
                ],
            },
            {"role": "user", "content": "And by how much?"},
        ],
    )

    assert route.call_count == 1
    assert [item["encrypted_content"] for item in _sent_reasoning_items(route.calls[0].request)] == ["gAAA_same_org"]


_CHAT_ONLY_HOST: Final = "https://chat-only-thinking.example"
_CHAT_ONLY_MODEL: Final = "openai/deepseek-flash"
_UNLISTED_MODEL: Final = "openai/house-thinker"


@pytest.mark.asyncio
@pytest.mark.usefixtures("_chat_bridge_httpx")
@pytest.mark.parametrize(
    ("model", "api_base", "deployment_model_info", "served_by"),
    [
        pytest.param(_CHAT_ONLY_MODEL, _CHAT_ONLY_HOST, {"mode": "chat"}, "chat/completions", id="pinned_to_chat"),
        pytest.param(_CHAT_ONLY_MODEL, _CHAT_ONLY_HOST, {"mode": "responses"}, "responses", id="pinned_to_responses"),
        pytest.param(_CHAT_ONLY_MODEL, _CHAT_ONLY_HOST, {"supports_reasoning": True}, "responses", id="unpinned"),
        pytest.param(
            _CHAT_ONLY_MODEL,
            "https://api.openai.com/v1",
            {"mode": "chat"},
            "responses",
            id="openai_hosted_pinned_to_chat",
        ),
        pytest.param(
            _UNLISTED_MODEL, _CHAT_ONLY_HOST, {"mode": "chat"}, "responses", id="unlisted_name_pinned_to_chat"
        ),
        pytest.param(
            _UNLISTED_MODEL,
            _CHAT_ONLY_HOST,
            {"mode": "chat", "base_model": "deepseek-flash"},
            "chat/completions",
            id="unlisted_name_with_another_providers_base_model_pinned_to_chat",
        ),
        pytest.param(
            "openai/gpt-5.5",
            _CHAT_ONLY_HOST,
            {"mode": "chat"},
            "responses",
            id="openai_model_behind_gateway_pinned_to_chat",
        ),
        pytest.param(
            _CHAT_ONLY_MODEL,
            _CHAT_ONLY_HOST,
            {"mode": "chat", "base_model": "gpt-5.5"},
            "responses",
            id="openai_base_model_behind_gateway_pinned_to_chat",
        ),
        pytest.param(
            "openai/GPT-5.5",
            _CHAT_ONLY_HOST,
            {"mode": "chat"},
            "responses",
            id="openai_model_in_other_case_behind_gateway",
        ),
        pytest.param(
            "openai/ft:o4-mini-2025-04-16:acme::abc123",
            _CHAT_ONLY_HOST,
            {"mode": "chat"},
            "responses",
            id="openai_fine_tune_behind_gateway",
        ),
        pytest.param(
            _UNLISTED_MODEL,
            _CHAT_ONLY_HOST,
            {"mode": "chat", "base_model": "azure/gpt-5.5"},
            "responses",
            id="openai_model_under_azures_name_as_base_model",
        ),
        pytest.param(
            "openai/azure/gpt-5.5", _CHAT_ONLY_HOST, {"mode": "chat"}, "responses", id="openai_model_under_azures_name"
        ),
        pytest.param(
            "openai/openai.gpt-6-sol",
            _CHAT_ONLY_HOST,
            {"mode": "chat"},
            "responses",
            id="openai_model_under_bedrocks_name",
        ),
        pytest.param(
            "openai/openrouter/openai/gpt-6.2-astra",
            _CHAT_ONLY_HOST,
            {"mode": "chat"},
            "responses",
            id="openai_model_under_a_routers_name",
        ),
    ],
)
async def test_openai_thinking_follows_the_mode_its_deployment_pins(
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
    model: str,
    api_base: str,
    deployment_model_info: dict[str, object],
    served_by: str,
) -> None:
    monkeypatch.setattr(litellm, "use_chat_completions_url_for_anthropic_messages", True)
    routes: Final = {
        "chat/completions": respx_mock.post(f"{api_base}/chat/completions").mock(
            return_value=httpx.Response(200, json=_CHAT_BRIDGE_REPLY)
        ),
        "responses": respx_mock.post(f"{api_base}/responses").mock(return_value=httpx.Response(200, json=_RETRY_REPLY)),
    }

    await litellm.anthropic.messages.acreate(
        model=model,
        api_base=api_base,
        api_key="fake-key",
        max_tokens=2048,
        thinking={"type": "enabled", "budget_tokens": 1024},
        messages=[{"role": "user", "content": "Which city is colder?"}],
        model_info=deployment_model_info,
    )

    assert {endpoint: route.call_count for endpoint, route in routes.items()} == {
        endpoint: int(endpoint == served_by) for endpoint in routes
    }


def _responses_sse(events: Sequence[Mapping[str, object]]) -> bytes:
    return b"".join(
        f"event: {event['type']}\ndata: {json.dumps({**event, 'sequence_number': number})}\n\n".encode()
        for number, event in enumerate(events)
    )


def _reasoning_item(item_id: str, encrypted: str, summary: str = "") -> dict[str, object]:
    return {
        "type": "reasoning",
        "id": item_id,
        "summary": [{"type": "summary_text", "text": summary}] if summary else [],
        "encrypted_content": encrypted,
    }


def _streamed_blocks(frames: str) -> list[tuple[str, str, str | None]]:
    events: Final = tuple(
        json.loads(line.removeprefix("data: ")) for line in frames.splitlines() if line.startswith("data: ")
    )
    deltas: Final = tuple(event for event in events if event["type"] == "content_block_delta")

    def block_deltas(index: int) -> tuple[Mapping[str, str], ...]:
        return tuple(delta["delta"] for delta in deltas if delta["index"] == index)

    return [
        (
            event["content_block"]["type"],
            "".join(delta.get("thinking", "") for delta in block_deltas(event["index"])),
            next(
                (delta["signature"] for delta in block_deltas(event["index"]) if delta["type"] == "signature_delta"),
                None,
            ),
        )
        for event in events
        if event["type"] == "content_block_start"
    ]


@pytest.mark.asyncio
@pytest.mark.usefixtures("_chat_bridge_httpx")
async def test_streamed_reasoning_summaries_stay_with_their_own_encrypted_item(
    respx_mock: respx.MockRouter,
) -> None:
    response: Final = {**_RETRY_REPLY, "id": "resp_two_summaries", "status": "in_progress", "output": []}
    message: Final = {
        "type": "message",
        "id": "msg_two_summaries",
        "status": "completed",
        "role": "assistant",
        "content": [{"type": "output_text", "text": "Oslo", "annotations": []}],
    }
    first: Final = _reasoning_item("rs_1", "gAAA_first", "Oslo is further north.")
    second: Final = _reasoning_item("rs_2", "gAAA_second", "Check the forecast.")
    completed: Final = {**response, "status": "completed", "output": [first, second, message]}

    def summary_delta(output_index: int, item_id: str, text: str) -> dict[str, object]:
        return {
            "type": "response.reasoning_summary_text.delta",
            "output_index": output_index,
            "item_id": item_id,
            "summary_index": 0,
            "delta": text,
        }

    events: Final = (
        {"type": "response.created", "response": response},
        {"type": "response.output_item.added", "output_index": 0, "item": _reasoning_item("rs_1", "")},
        summary_delta(0, "rs_1", "Oslo is further north."),
        {"type": "response.output_item.done", "output_index": 0, "item": first},
        {"type": "response.output_item.added", "output_index": 1, "item": _reasoning_item("rs_2", "")},
        summary_delta(1, "rs_2", "Check the forecast."),
        {"type": "response.output_item.done", "output_index": 1, "item": second},
        {"type": "response.output_item.added", "output_index": 2, "item": {**message, "content": []}},
        {
            "type": "response.output_text.delta",
            "output_index": 2,
            "item_id": "msg_two_summaries",
            "content_index": 0,
            "delta": "Oslo",
        },
        {"type": "response.output_item.done", "output_index": 2, "item": message},
        {"type": "response.completed", "response": completed},
    )
    respx_mock.post(url__regex=_RETRY_URL).mock(
        return_value=httpx.Response(200, headers={"content-type": "text/event-stream"}, content=_responses_sse(events))
    )

    stream: Final = await litellm.anthropic.messages.acreate(
        model="azure/gpt-5.6",
        api_base=_RETRY_API_BASE,
        api_key="fake-key",
        api_version="2025-04-01-preview",
        max_tokens=64,
        tools=_RETRY_TOOLS,
        stream=True,
        messages=[{"role": "user", "content": "Which city is colder?"}],
    )
    frames: Final = b"".join([chunk async for chunk in stream]).decode()

    assert _streamed_blocks(frames) == [
        ("thinking", "Oslo is further north.", encrypted_reasoning_signature("gAAA_first")),
        ("thinking", "Check the forecast.", encrypted_reasoning_signature("gAAA_second")),
        ("text", "", None),
    ]


_TOOL_LOOP_FROM_AN_OPEN_MODEL: Final = [
    {"role": "user", "content": "Solve it."},
    {
        "role": "assistant",
        "content": [
            {"type": "thinking", "thinking": "open model plan", "signature": ""},
            {"type": "text", "text": "Draft."},
        ],
    },
    {"role": "user", "content": "List the files."},
    {
        "role": "assistant",
        "content": [
            {"type": "thinking", "thinking": "call ls", "signature": ""},
            {"type": "tool_use", "id": "toolu_1", "name": "ls", "input": {}},
        ],
    },
    {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "toolu_1", "content": "a.txt"}]},
]


def _sent_assistant_turns(model: str, deployment: Mapping[str, object]) -> list[dict[str, object]]:
    completion_kwargs, _ = LiteLLMMessagesToCompletionTransformationHandler._prepare_completion_kwargs(
        max_tokens=1024,
        messages=_TOOL_LOOP_FROM_AN_OPEN_MODEL,
        model=model,
        thinking={"type": "enabled", "budget_tokens": 1024},
        extra_kwargs=deployment,
    )
    return [m for m in completion_kwargs["messages"] if m["role"] == "assistant"]


@pytest.mark.parametrize(
    "model, deployment",
    [
        pytest.param(
            "bedrock/converse/us.anthropic.claude-sonnet-4-5-20250929-v1:0",
            {"custom_llm_provider": "bedrock"},
            id="bedrock-converse",
        ),
        pytest.param(
            "github_copilot/claude-sonnet-4.5",
            {"custom_llm_provider": "github_copilot"},
            id="github-copilot",
        ),
        pytest.param(
            "bedrock/converse/arn:aws:bedrock:us-west-2:123456789012:application-inference-profile/abc123",
            {"custom_llm_provider": "bedrock", "base_model": "bedrock/us.anthropic.claude-sonnet-4-5-20250929-v1:0"},
            id="application-inference-profile-with-base-model",
        ),
    ],
)
def test_unsigned_thinking_never_reaches_claude_through_the_chat_adapter(
    model: str, deployment: Mapping[str, object]
) -> None:
    turns: Final = _sent_assistant_turns(model, deployment)

    assert [turn.get("thinking_blocks") for turn in turns] == [None, None]
    assert [turn.get("reasoning_content") for turn in turns] == [None, None]
    assert turns[1]["tool_calls"][0]["id"] == "toolu_1"


def test_unsigned_thinking_is_still_replayed_to_an_open_model_through_the_chat_adapter() -> None:
    turns: Final = _sent_assistant_turns("deepseek/deepseek-v4-pro", {"custom_llm_provider": "deepseek"})

    assert [turn.get("reasoning_content") for turn in turns] == ["open model plan", "call ls"]


def _deferred_tool_request(model: str = "claude-sonnet-5-5") -> AnthropicMessagesRequest:
    return AnthropicMessagesRequest(
        model=model,
        max_tokens=100,
        messages=[{"role": "user", "content": "What is the forecast for Paris?"}],
        tools=[
            {"name": "Read", "description": "Read a file", "input_schema": {"type": "object", "properties": {}}},
            {
                "name": "mcp__weather__get_forecast",
                "description": "Get a forecast",
                "input_schema": {"type": "object", "properties": {"city": {"type": "string"}}},
                "defer_loading": True,
            },
        ],
    )


@pytest.mark.parametrize("deployment_model_info", [None, {"deferred_tools": "drop"}, {"deferred_tools": "native"}])
def test_chat_route_sends_deferred_tools_as_plain_functions_unless_passthrough(
    deployment_model_info: Mapping[str, object] | None,
):
    openai_request, _ = LiteLLMAnthropicMessagesAdapter().translate_anthropic_to_openai(
        _deferred_tool_request(), deployment_model_info=deployment_model_info
    )

    tools: Final = openai_request["tools"]
    assert [tool["function"]["name"] for tool in tools] == ["Read", "mcp__weather__get_forecast"]
    assert not any("defer_loading" in tool for tool in tools)
    assert not any("defer_loading" in tool["function"]["parameters"] for tool in tools)


@pytest.mark.parametrize("model", ["vertex_ai/1234567890", "1234567890"], ids=["prefixed", "bare"])
def test_chat_route_passthrough_sends_plain_functions_to_a_vertex_psc_endpoint(model: str):
    openai_request, _ = LiteLLMAnthropicMessagesAdapter().translate_anthropic_to_openai(
        _deferred_tool_request(model),
        custom_llm_provider="vertex_ai",
        api_base="https://psc-endpoint.example.internal",
        deployment_model_info={"deferred_tools": "passthrough"},
    )

    assert not any("defer_loading" in tool for tool in openai_request["tools"])


def test_chat_route_passthrough_keeps_defer_loading_on_the_deferred_tool():
    openai_request, _ = LiteLLMAnthropicMessagesAdapter().translate_anthropic_to_openai(
        _deferred_tool_request(), deployment_model_info={"deferred_tools": "passthrough"}
    )

    tools: Final = openai_request["tools"]
    assert {tool["function"]["name"]: tool.get("defer_loading") for tool in tools} == {
        "Read": None,
        "mcp__weather__get_forecast": True,
    }
    assert not any("defer_loading" in tool["function"]["parameters"] for tool in tools)


def _chat_adapter_logging_obj(model: str, messages: list[dict[str, object]]) -> object:
    import datetime

    from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj

    return LiteLLMLoggingObj(
        model=model,
        messages=messages,
        stream=False,
        call_type="anthropic_messages",
        start_time=datetime.datetime(2026, 1, 1),
        litellm_call_id="call-chat-recovered-test",
        function_id="fn-chat-recovered-test",
        log_raw_request_response=True,
    )


def _chat_adapter_standard_payload(logging_obj: object) -> Mapping[str, object]:
    import datetime

    from litellm.litellm_core_utils.litellm_logging import get_standard_logging_object_payload

    payload: Final = get_standard_logging_object_payload(
        kwargs=getattr(logging_obj, "model_call_details"),
        init_response_obj={"id": "msg_1", "type": "message", "content": []},
        start_time=datetime.datetime(2026, 1, 1),
        end_time=datetime.datetime(2026, 1, 1),
        logging_obj=logging_obj,  # pyright: ignore[reportArgumentType]
        status="success",
    )
    assert payload is not None
    return payload


def _chat_adapter_recovered_header(logging_obj: object) -> str | None:
    from litellm.proxy._types import UserAPIKeyAuth
    from litellm.proxy.common_request_processing import ProxyBaseLLMRequestProcessing

    headers: Final = ProxyBaseLLMRequestProcessing.get_custom_headers(
        user_api_key_dict=UserAPIKeyAuth(),
        call_id="call-chat-recovered-test",
        model_id="model-chat-recovered-test",
        version="1.0.0",
        litellm_logging_obj=logging_obj,  # pyright: ignore[reportArgumentType]
    )
    return headers.get("x-litellm-recovered-provider-errors")


@pytest.mark.asyncio
@pytest.mark.parametrize("sync", [False, True], ids=["async", "sync"])
async def test_chat_adapter_reports_recovered_rejected_reasoning_and_preserves_original_request(
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    sync: bool,
) -> None:
    monkeypatch.setenv("DISABLE_AIOHTTP_TRANSPORT", "True")
    litellm.in_memory_llm_clients_cache.flush_cache()
    route: Final = respx_mock.post(url__regex=_RETRY_URL).mock(
        side_effect=[_RETRY_REJECTION, httpx.Response(200, json=_RETRY_REPLY)]
    )
    history: Final = _history_with_foreign_reasoning()
    logging_obj: Final = _chat_adapter_logging_obj("azure/gpt-5.6", history)

    with caplog.at_level("WARNING", logger="LiteLLM"):
        if sync:
            litellm.anthropic.messages.create(
                model="azure/gpt-5.6",
                api_base=_RETRY_API_BASE,
                api_key="<API_KEY>",
                api_version="2025-04-01-preview",
                max_tokens=64,
                tools=_RETRY_TOOLS,
                messages=history,
                litellm_logging_obj=logging_obj,
            )
        else:
            await litellm.anthropic.messages.acreate(
                model="azure/gpt-5.6",
                api_base=_RETRY_API_BASE,
                api_key="<API_KEY>",
                api_version="2025-04-01-preview",
                max_tokens=64,
                tools=_RETRY_TOOLS,
                messages=history,
                litellm_logging_obj=logging_obj,
            )

    first_wire, final_wire = (json.loads(call.request.content) for call in route.calls)
    recorded: Final = getattr(logging_obj, "recovered_provider_errors", None)
    assert recorded is not None
    assert [(entry["attempt"], entry["status_code"], entry["trigger"]) for entry in recorded] == [
        (1, 400, "rejected_encrypted_reasoning_strip"),
    ]
    assert _chat_adapter_standard_payload(logging_obj)["recovered_provider_errors"] == recorded
    model_call_details: Final = getattr(logging_obj, "model_call_details")
    assert model_call_details["raw_request_typed_dict"]["raw_request_body"] == first_wire
    assert model_call_details["retried_request_body"] == final_wire
    assert model_call_details["retried_request_body"] != first_wire
    assert _chat_adapter_recovered_header(logging_obj) == "1"
    warning_messages: Final = [record.getMessage() for record in caplog.records if record.levelname == "WARNING"]
    assert any(
        "status=400" in msg and "trigger=rejected_encrypted_reasoning_strip" in msg and "attempt=1" in msg
        for msg in warning_messages
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("sync", [False, True], ids=["async", "sync"])
async def test_chat_adapter_reports_recovered_tool_use_id_rename_with_warning_and_preserves_original_request(
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    sync: bool,
) -> None:
    monkeypatch.setenv("DISABLE_AIOHTTP_TRANSPORT", "True")
    litellm.in_memory_llm_clients_cache.flush_cache()
    bad_tool_id_messages: Final[list[dict[str, object]]] = [
        {"role": "user", "content": "Run the check."},
        {
            "role": "assistant",
            "content": [{"type": "tool_use", "id": "call.bad:1", "name": "check", "input": {}}],
        },
        {
            "role": "user",
            "content": [{"type": "tool_result", "tool_use_id": "call.bad:1", "content": "ok"}],
        },
    ]
    bad_tool_id_rejection: Final = {
        "error": {
            "type": "invalid_request_error",
            "message": "messages.1.content.0.tool_use.id: String should match pattern '^[a-zA-Z0-9_-]+$'",
        }
    }
    chat_success: Final = {
        "id": "chatcmpl-tool-rename-1",
        "object": "chat.completion",
        "created": 1700000000,
        "model": "gpt-4o-mini",
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": "All good."},
                "finish_reason": "stop",
            }
        ],
        "usage": {"prompt_tokens": 10, "completion_tokens": 3, "total_tokens": 13},
    }
    route: Final = respx_mock.post("https://api.groq.com/openai/v1/chat/completions").mock(
        side_effect=[
            httpx.Response(400, json=bad_tool_id_rejection),
            httpx.Response(200, json=chat_success),
        ]
    )
    logging_obj: Final = _chat_adapter_logging_obj("groq/llama-3.3-70b-versatile", bad_tool_id_messages)

    with caplog.at_level("WARNING", logger="LiteLLM"):
        if sync:
            litellm.anthropic.messages.create(
                model="groq/llama-3.3-70b-versatile",
                api_key="<API_KEY>",
                max_tokens=64,
                tools=[{"name": "check", "input_schema": {"type": "object", "properties": {}}}],
                messages=bad_tool_id_messages,
                litellm_logging_obj=logging_obj,
            )
        else:
            await litellm.anthropic.messages.acreate(
                model="groq/llama-3.3-70b-versatile",
                api_key="<API_KEY>",
                max_tokens=64,
                tools=[{"name": "check", "input_schema": {"type": "object", "properties": {}}}],
                messages=bad_tool_id_messages,
                litellm_logging_obj=logging_obj,
            )

    first_wire, final_wire = (json.loads(call.request.content) for call in route.calls)
    recorded: Final = getattr(logging_obj, "recovered_provider_errors", None)
    assert recorded is not None
    assert [(entry["attempt"], entry["status_code"], entry["trigger"]) for entry in recorded] == [
        (1, 400, "tool_use_id_rename"),
    ]
    assert _chat_adapter_standard_payload(logging_obj)["recovered_provider_errors"] == recorded
    model_call_details: Final = getattr(logging_obj, "model_call_details")
    assert model_call_details["additional_args"]["complete_input_dict"] == first_wire
    assert model_call_details["raw_request_typed_dict"]["raw_request_body"] == first_wire
    assert model_call_details["retried_request_body"] == final_wire
    assert model_call_details["retried_request_body"] != first_wire
    assert _chat_adapter_recovered_header(logging_obj) == "1"
    warning_messages: Final = [record.getMessage() for record in caplog.records if record.levelname == "WARNING"]
    assert any(
        "status=400" in msg and "trigger=tool_use_id_rename" in msg and "attempt=1" in msg for msg in warning_messages
    )


_CONVERSE_EFFORT_MODEL: Final = "us.anthropic.claude-opus-4-7"
_CONVERSE_NO_EFFORT_MODEL: Final = "us.anthropic.claude-haiku-4-5-20251001-v1:0"
_CONVERSE_URL: Final = r".*bedrock-runtime.*/converse$"
_CONVERSE_REPLY: Final = {
    "output": {"message": {"role": "assistant", "content": [{"text": "Paris"}]}},
    "stopReason": "end_turn",
    "usage": {"inputTokens": 10, "outputTokens": 2, "totalTokens": 12},
}
_CITY_FORMAT: Final = {
    "type": "json_schema",
    "schema": {
        "type": "object",
        "properties": {"city": {"type": "string"}},
        "required": ["city"],
        "additionalProperties": False,
    },
}


@pytest.fixture
def _converse_route(respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch) -> respx.Route:
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "fake")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "fake")
    monkeypatch.setenv("AWS_REGION_NAME", "us-east-1")
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    litellm.in_memory_llm_clients_cache.flush_cache()
    return respx_mock.post(url__regex=_CONVERSE_URL).mock(return_value=httpx.Response(200, json=_CONVERSE_REPLY))


def _sent_converse_fields(route: respx.Route) -> Mapping[str, object]:
    return json.loads(route.calls.last.request.read()).get("additionalModelRequestFields", {})


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "output_config",
    [
        pytest.param({"effort": "high"}, id="effort_only"),
        pytest.param({"effort": "high", "format": _CITY_FORMAT}, id="effort_and_format"),
    ],
)
async def test_bedrock_converse_claude_gets_the_effort_without_a_thinking_block(
    _converse_route: respx.Route, output_config: Mapping[str, object]
) -> None:
    await litellm.anthropic.messages.acreate(
        model=f"bedrock/converse/{_CONVERSE_EFFORT_MODEL}",
        max_tokens=64,
        messages=[{"role": "user", "content": "Name the capital of France."}],
        output_config=output_config,
    )

    sent: Final = _sent_converse_fields(_converse_route)
    assert sent["output_config"] == {"effort": "high"}
    assert "thinking" not in sent


_TASK_BUDGET: Final = {"type": "tokens", "total": 20000}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("output_config", "sent_output_config"),
    [
        pytest.param({"effort": "low", "task_budget": _TASK_BUDGET}, {"effort": "low"}, id="effort_and_task_budget"),
        pytest.param({"task_budget": _TASK_BUDGET}, None, id="task_budget_only"),
    ],
)
async def test_bedrock_converse_claude_without_a_thinking_block_gets_only_the_effort_from_output_config(
    _converse_route: respx.Route,
    output_config: Mapping[str, object],
    sent_output_config: Mapping[str, object] | None,
) -> None:
    await litellm.anthropic.messages.acreate(
        model=f"bedrock/converse/{_CONVERSE_EFFORT_MODEL}",
        max_tokens=64,
        messages=[{"role": "user", "content": "Name the capital of France."}],
        output_config=output_config,
        drop_params=True,
    )

    assert _sent_converse_fields(_converse_route).get("output_config") == sent_output_config


@pytest.mark.asyncio
async def test_bedrock_converse_claude_gets_the_task_budget_with_the_beta_that_unlocks_it(_converse_route: respx.Route) -> None:
    await litellm.anthropic.messages.acreate(
        model=f"bedrock/converse/{_CONVERSE_EFFORT_MODEL}",
        max_tokens=2000,
        messages=[{"role": "user", "content": "Name the capital of France."}],
        thinking={"type": "adaptive"},
        output_config={"effort": "low", "task_budget": _TASK_BUDGET},
        extra_headers={"anthropic-beta": "task-budgets-2026-03-13"},
    )

    sent: Final = _sent_converse_fields(_converse_route)
    assert sent["output_config"] == {"effort": "low", "task_budget": _TASK_BUDGET}
    assert sent["anthropic_beta"] == ["task-budgets-2026-03-13"]


@pytest.mark.asyncio
async def test_bedrock_converse_claude_drops_the_task_budgets_beta_from_a_request_without_a_task_budget(_converse_route: respx.Route) -> None:
    await litellm.anthropic.messages.acreate(
        model=f"bedrock/converse/{_CONVERSE_EFFORT_MODEL}",
        max_tokens=2000,
        messages=[{"role": "user", "content": "Name the capital of France."}],
        thinking={"type": "adaptive"},
        output_config={"effort": "low"},
        extra_headers={"anthropic-beta": "task-budgets-2026-03-13"},
    )

    assert "task-budgets-2026-03-13" not in _sent_converse_fields(_converse_route).get("anthropic_beta", [])


@pytest.mark.asyncio
async def test_bedrock_converse_claude_keeps_the_body_betas_next_to_a_task_budgets_beta_header(
    _converse_route: respx.Route,
) -> None:
    await litellm.anthropic.messages.acreate(
        model=f"bedrock/converse/{_CONVERSE_EFFORT_MODEL}",
        max_tokens=2000,
        messages=[{"role": "user", "content": "Name the capital of France."}],
        thinking={"type": "adaptive"},
        output_config={"effort": "low", "task_budget": _TASK_BUDGET},
        extra_headers={"anthropic-beta": "task-budgets-2026-03-13"},
        anthropic_beta=["context-1m-2025-08-07"],
    )

    assert sorted(_sent_converse_fields(_converse_route)["anthropic_beta"]) == [
        "context-1m-2025-08-07",
        "task-budgets-2026-03-13",
    ]


@pytest.mark.asyncio
async def test_bedrock_converse_claude_drops_the_task_budgets_beta_with_the_task_budget_drop_params_removes(
    _converse_route: respx.Route,
) -> None:
    await litellm.anthropic.messages.acreate(
        model=f"bedrock/converse/{_CONVERSE_NO_EFFORT_MODEL}",
        max_tokens=2000,
        messages=[{"role": "user", "content": "Name the capital of France."}],
        thinking={"type": "enabled", "budget_tokens": 1024},
        output_config={"effort": "low", "task_budget": _TASK_BUDGET},
        extra_headers={"anthropic-beta": "task-budgets-2026-03-13"},
        drop_params=True,
    )

    sent: Final = _sent_converse_fields(_converse_route)
    assert "task_budget" not in sent.get("output_config", {})
    assert "task-budgets-2026-03-13" not in sent.get("anthropic_beta", [])


@pytest.mark.asyncio
@pytest.mark.parametrize("model", [_CONVERSE_NO_EFFORT_MODEL, "us.anthropic.claude-sonnet-4-5-20250929-v1:0"])
@pytest.mark.parametrize("drop_params_source", ["none", "request", "global"])
async def test_bedrock_converse_claude_without_effort_support_gets_no_effort_without_a_thinking_block(
    _converse_route: respx.Route, monkeypatch: pytest.MonkeyPatch, model: str, drop_params_source: str
) -> None:
    from litellm.llms.anthropic.chat.transformation import AnthropicConfig

    assert not AnthropicConfig.model_supports_effort_param(model, "bedrock"), (
        "precondition from model_prices_and_context_window.json: Claude Haiku 4.5 and Sonnet 4.5 take no effort "
        "(2026-12-10)"
    )
    if drop_params_source == "global":
        monkeypatch.setattr(litellm, "drop_params", True)

    await litellm.anthropic.messages.acreate(
        model=f"bedrock/converse/{model}",
        max_tokens=64,
        messages=[{"role": "user", "content": "Name the capital of France."}],
        thinking=None,
        output_config={"effort": "high"},
        **({"drop_params": True} if drop_params_source == "request" else {}),
    )

    assert "output_config" not in _sent_converse_fields(_converse_route)


@pytest.mark.asyncio
@pytest.mark.parametrize(("requested", "sent"), [("medium", "high"), ("low", "low"), ("high", "high")])
async def test_bedrock_converse_claude_gets_the_effort_rounded_onto_the_deployment_declared_levels(
    _converse_route: respx.Route, requested: str, sent: str
) -> None:
    await litellm.anthropic.messages.acreate(
        model=f"bedrock/converse/{_CONVERSE_EFFORT_MODEL}",
        max_tokens=64,
        messages=[{"role": "user", "content": "Name the capital of France."}],
        output_config={"effort": requested, "format": _CITY_FORMAT},
        model_info={"reasoning_effort_levels": ["low", "high"]},
    )

    assert _sent_converse_fields(_converse_route)["output_config"] == {"effort": sent}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("model", "client_effort", "drop_params"),
    [
        pytest.param(_CONVERSE_EFFORT_MODEL, "high", False, id="opus_high"),
        pytest.param("us.anthropic.claude-sonnet-4-6", "xhigh", False, id="sonnet46_xhigh"),
        pytest.param("us.anthropic.claude-sonnet-4-6", "xhigh", True, id="sonnet46_xhigh_drop_params"),
    ],
)
async def test_bedrock_converse_claude_keeps_the_deployment_pinned_effort_over_a_client_effort_without_thinking(
    _converse_route: respx.Route, model: str, client_effort: str, drop_params: bool
) -> None:
    await litellm.anthropic.messages.acreate(
        model=f"bedrock/converse/{model}",
        max_tokens=64,
        messages=[{"role": "user", "content": "Name the capital of France."}],
        output_config={"effort": client_effort, "format": _CITY_FORMAT},
        reasoning_effort="low",
        drop_params=drop_params,
    )

    assert _sent_converse_fields(_converse_route)["output_config"] == {"effort": "low"}


_APPLICATION_INFERENCE_PROFILE: Final = (
    "arn:aws:bedrock:us-east-1:123456789012:application-inference-profile/abcdef123456"
)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("thinking", "drop_params", "deployment_kwargs", "forwards_effort"),
    [
        pytest.param(None, False, {}, False, id="no_thinking"),
        pytest.param(None, True, {}, False, id="no_thinking_drop_params"),
        pytest.param({"type": "enabled", "budget_tokens": 1024}, False, {}, True, id="thinking"),
        pytest.param({"type": "enabled", "budget_tokens": 1024}, True, {}, True, id="thinking_drop_params"),
        pytest.param(None, True, {"base_model": _CONVERSE_EFFORT_MODEL}, True, id="no_thinking_drop_params_base_model"),
        pytest.param(
            None,
            True,
            {"model_info": {"base_model": _CONVERSE_EFFORT_MODEL}},
            True,
            id="no_thinking_drop_params_model_info_base_model",
        ),
        pytest.param(None, False, {"base_model": _CONVERSE_EFFORT_MODEL}, True, id="no_thinking_base_model"),
        pytest.param(
            None, False, {"base_model": _CONVERSE_NO_EFFORT_MODEL}, False, id="no_thinking_base_model_without_effort"
        ),
    ],
)
async def test_bedrock_application_inference_profile_gets_the_effort_without_thinking_only_when_its_base_model_takes_it(
    _converse_route: respx.Route,
    thinking: Mapping[str, object] | None,
    drop_params: bool,
    deployment_kwargs: Mapping[str, object],
    forwards_effort: bool,
) -> None:
    await litellm.anthropic.messages.acreate(
        model=f"bedrock/converse/{_APPLICATION_INFERENCE_PROFILE}",
        max_tokens=2048,
        messages=[{"role": "user", "content": "Name the capital of France."}],
        output_config={"effort": "high", "format": _CITY_FORMAT},
        drop_params=drop_params,
        **({"thinking": thinking} if thinking else {}),
        **deployment_kwargs,
    )

    sent: Final = _sent_converse_fields(_converse_route)
    assert sent.get("output_config") == ({"effort": "high"} if forwards_effort else None)


@pytest.mark.asyncio
async def test_a_bedrock_arn_behind_another_provider_gets_no_effort_without_a_thinking_block(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    litellm.in_memory_llm_clients_cache.flush_cache()
    next_hop: Final = respx_mock.post("http://next-hop.test/chat/completions").mock(
        return_value=httpx.Response(
            200,
            json={
                "id": "chatcmpl-next-hop",
                "object": "chat.completion",
                "created": 0,
                "model": _APPLICATION_INFERENCE_PROFILE,
                "choices": [
                    {"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "Paris"}}
                ],
                "usage": {"prompt_tokens": 10, "completion_tokens": 2, "total_tokens": 12},
            },
        )
    )

    await litellm.anthropic.messages.acreate(
        model=f"litellm_proxy/{_APPLICATION_INFERENCE_PROFILE}",
        api_base="http://next-hop.test",
        api_key="sk-next-hop",
        max_tokens=64,
        messages=[{"role": "user", "content": "Name the capital of France."}],
        output_config={"effort": "low"},
    )

    assert "output_config" not in json.loads(next_hop.calls.last.request.read())


@pytest.mark.parametrize(
    "output_config",
    [pytest.param(None, id="null"), pytest.param({"format": _CITY_FORMAT}, id="format_only")],
)
def test_bedrock_converse_claude_without_an_effort_gets_no_output_config(
    output_config: Mapping[str, object] | None,
) -> None:
    from litellm.types.llms.anthropic import AnthropicMessagesRequest

    openai_request, _ = LiteLLMAnthropicMessagesAdapter().translate_anthropic_to_openai(
        anthropic_message_request=AnthropicMessagesRequest(
            model=f"bedrock/converse/{_CONVERSE_EFFORT_MODEL}",
            max_tokens=64,
            messages=[{"role": "user", "content": "Name the capital of France."}],
            output_config=output_config,
        ),
        custom_llm_provider="bedrock",
    )

    assert "output_config" not in openai_request


_FAILED_DEPLOY: Final = "exit code 1: migration failed"


def _deploy_turns(tool_result_fields: Mapping[str, object]) -> list[dict[str, object]]:
    return [
        {"role": "user", "content": "deploy to prod"},
        {"role": "assistant", "content": [{"type": "tool_use", "id": "toolu_deploy", "name": "deploy", "input": {}}]},
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "toolu_deploy", **tool_result_fields}]},
    ]


@pytest.mark.asyncio
@pytest.mark.usefixtures("_chat_bridge_httpx")
@pytest.mark.parametrize(
    ("content", "sent_content"),
    [
        pytest.param(_FAILED_DEPLOY, f"[tool error] {_FAILED_DEPLOY}", id="string"),
        pytest.param([{"type": "text", "text": _FAILED_DEPLOY}], f"[tool error] {_FAILED_DEPLOY}", id="one_text_block"),
        pytest.param(
            [{"type": "text", "text": "step 1 ok"}, {"type": "text", "text": _FAILED_DEPLOY}],
            [
                {"type": "text", "text": "[tool error]"},
                {"type": "text", "text": "step 1 ok"},
                {"type": "text", "text": _FAILED_DEPLOY},
            ],
            id="text_blocks",
        ),
        pytest.param("", "[tool error]", id="empty"),
        pytest.param(
            '{"code": 42, "message": "quota exceeded"}',
            '{"error": {"code": 42, "message": "quota exceeded"}}',
            id="json_object",
        ),
        pytest.param(
            '{\n  "msg": "café 日本",\n  "ratio": 1.10,\n  "dup": 1,\n  "dup": 2\n}\n',
            '{"error": {\n  "msg": "café 日本",\n  "ratio": 1.10,\n  "dup": 1,\n  "dup": 2\n}}',
            id="json_object_text_kept_as_sent",
        ),
    ],
)
async def test_a_failed_tool_result_reaches_a_chat_target_marked_in_its_text(
    respx_mock: respx.MockRouter, content: object, sent_content: object
) -> None:
    route: Final = _chat_bridge_route(respx_mock)

    await litellm.anthropic.messages.acreate(
        model=_CHAT_BRIDGE_MODEL,
        api_base=_CHAT_BRIDGE_API_BASE,
        api_key="fake-key",
        max_tokens=64,
        messages=_deploy_turns({"content": content, "is_error": True}),
    )

    assert _sent_tool_messages(route) == [{"role": "tool", "tool_call_id": "toolu_deploy", "content": sent_content}]


@pytest.mark.asyncio
@pytest.mark.usefixtures("_chat_bridge_httpx")
@pytest.mark.parametrize(
    "tool_result_fields", [{"is_error": False}, {}, {"is_error": "true"}], ids=["succeeded", "unflagged", "not_a_bool"]
)
async def test_a_tool_result_that_did_not_fail_reaches_a_chat_target_unchanged(
    respx_mock: respx.MockRouter, tool_result_fields: Mapping[str, object]
) -> None:
    route: Final = _chat_bridge_route(respx_mock)

    await litellm.anthropic.messages.acreate(
        model=_CHAT_BRIDGE_MODEL,
        api_base=_CHAT_BRIDGE_API_BASE,
        api_key="fake-key",
        max_tokens=64,
        messages=_deploy_turns({"content": _FAILED_DEPLOY, **tool_result_fields}),
    )

    assert _sent_tool_messages(route) == [{"role": "tool", "tool_call_id": "toolu_deploy", "content": _FAILED_DEPLOY}]


@pytest.mark.asyncio
@pytest.mark.usefixtures("_chat_bridge_httpx")
@pytest.mark.parametrize(
    ("is_error", "response"),
    [(True, {"error": _FAILED_DEPLOY}), (False, {"content": _FAILED_DEPLOY})],
    ids=["failed", "succeeded"],
)
async def test_a_failed_tool_result_reaches_gemini_under_function_response_error(
    respx_mock: respx.MockRouter, is_error: bool, response: Mapping[str, object]
) -> None:
    route: Final = respx_mock.post(url__regex=_GEMINI_URL).mock(return_value=httpx.Response(200, json=_GEMINI_REPLY))

    await litellm.anthropic.messages.acreate(
        model=_GEMINI_MODEL,
        api_key="test-key",
        max_tokens=64,
        messages=_deploy_turns({"content": _FAILED_DEPLOY, "is_error": is_error}),
    )

    contents: Final = json.loads(route.calls.last.request.read())["contents"]
    assert [part["function_response"]["response"] for part in contents[-1]["parts"]] == [response]


_COHERE_V1_CHAT_URL: Final = "https://api.cohere.ai/v1/chat"
_COHERE_V1_REPLY: Final = {
    "response_id": "cohere-reply",
    "text": "The deploy failed.",
    "generation_id": "cohere-generation",
    "finish_reason": "COMPLETE",
    "meta": {"api_version": {"version": "1"}, "billed_units": {"input_tokens": 30, "output_tokens": 5}},
}


@pytest.mark.asyncio
@pytest.mark.usefixtures("_chat_bridge_httpx")
@pytest.mark.parametrize(
    ("is_error", "outputs"),
    [
        pytest.param(True, [{"error": {"code": 42, "message": "quota exceeded"}}], id="failed"),
        pytest.param(False, [{"code": 42, "message": "quota exceeded"}], id="succeeded"),
    ],
)
async def test_a_failed_json_tool_result_keeps_its_structure_on_cohere(
    respx_mock: respx.MockRouter, is_error: bool, outputs: list[object]
) -> None:
    route: Final = respx_mock.post(_COHERE_V1_CHAT_URL).mock(return_value=httpx.Response(200, json=_COHERE_V1_REPLY))

    await litellm.anthropic.messages.acreate(
        model="cohere_chat/v1/command-r-plus",
        api_key="cohere-test-key",
        max_tokens=64,
        messages=_deploy_turns({"content": '{"code": 42, "message": "quota exceeded"}', "is_error": is_error}),
    )

    assert [result["outputs"] for result in json.loads(route.calls.last.request.read())["tool_results"]] == [outputs]


def _translated_tool_messages(
    model: str,
    custom_llm_provider: str,
    api_base: str | None,
    deployment_model_info: Mapping[str, object] | None = None,
) -> list[object]:
    request, _ = AnthropicAdapter().translate_completion_input_params_with_tool_mapping(
        {"model": model, "max_tokens": 64, "messages": _deploy_turns({"content": _FAILED_DEPLOY, "is_error": True})},
        custom_llm_provider=custom_llm_provider,
        api_base=api_base,
        deployment_model_info=deployment_model_info,
    )
    return [message for message in (request or {}).get("messages", []) if message["role"] == "tool"]


@pytest.mark.parametrize(
    ("model", "custom_llm_provider", "api_base", "deployment_model_info"),
    [
        pytest.param("gemini-3.8-flash", "vertex_ai", None, None, id="vertex_gemini"),
        pytest.param("vertex_ai/gemini-3.8-flash", "vertex_ai_beta", None, None, id="vertex_beta_gemini"),
        pytest.param("1234567890", "vertex_ai", "https://psc.example.internal", None, id="vertex_psc_endpoint"),
        pytest.param(
            "vertex_ai/1234567890", "vertex_ai", "https://psc.example.internal", None, id="vertex_prefixed_psc_endpoint"
        ),
        pytest.param(
            "release-notes-tuned", "vertex_ai", None, {"base_model": "gemini-3.8-flash"}, id="vertex_gemini_base_model"
        ),
        pytest.param("gemini/gemini-3.8-flash", "gemini", None, None, id="ai_studio"),
        pytest.param("opencode_go/gemini-4-argon", "opencode_go", None, None, id="opencode_go_gemini"),
        pytest.param("us.amazon.nova-2-lite-v1:0", "bedrock", None, None, id="bedrock_converse_nova"),
        pytest.param(
            "bedrock/converse/us.anthropic.claude-haiku-5-5", "bedrock", None, None, id="bedrock_converse_claude"
        ),
        pytest.param("bedrock/claude-opus-latest", "bedrock", None, None, id="bedrock_latest_alias_claude"),
        pytest.param(
            "converse/arn:aws:bedrock:us-east-1:123456789012:application-inference-profile/deploy",
            "bedrock",
            None,
            {"base_model": "anthropic.claude-haiku-5-5"},
            id="bedrock_application_inference_profile_claude",
        ),
    ],
)
def test_a_target_with_a_failure_field_gets_the_failure_flag(
    model: str, custom_llm_provider: str, api_base: str | None, deployment_model_info: Mapping[str, object] | None
) -> None:
    assert _translated_tool_messages(model, custom_llm_provider, api_base, deployment_model_info) == [
        {"role": "tool", "tool_call_id": "toolu_deploy", "content": _FAILED_DEPLOY, "is_error": True}
    ]


@pytest.mark.parametrize(
    ("model", "custom_llm_provider"),
    [
        pytest.param("meta/llama-4-maverick-17b-128e-instruct-maas", "vertex_ai", id="vertex_partner"),
        pytest.param("chat-bison", "vertex_ai", id="vertex_legacy_palm"),
        pytest.param("openai/gpt-oss-120b", "groq", id="groq"),
        pytest.param("us.meta.llama4-maverick-17b-instruct-v1:0", "bedrock", id="bedrock_converse_llama"),
        pytest.param(
            "arn:aws:bedrock:us-east-1:123456789012:application-inference-profile/deploy",
            "bedrock",
            id="bedrock_application_inference_profile",
        ),
        pytest.param("bedrock/invoke/us.amazon.nova-2-lite-v1:0", "bedrock", id="bedrock_invoke_nova"),
        pytest.param("opencode_go/glm-5.3", "opencode_go", id="opencode_go_chat"),
    ],
)
def test_a_target_without_a_failure_field_gets_the_failure_in_the_text(model: str, custom_llm_provider: str) -> None:
    assert _translated_tool_messages(model, custom_llm_provider, None) == [
        {"role": "tool", "tool_call_id": "toolu_deploy", "content": f"[tool error] {_FAILED_DEPLOY}"}
    ]


@pytest.mark.parametrize(
    ("model", "custom_llm_provider", "tool_message"),
    [
        pytest.param(
            "gpt-5.6",
            "openai",
            {"role": "tool", "tool_call_id": "toolu_deploy", "content": f"[tool error] {_FAILED_DEPLOY}"},
            id="openai",
        ),
        pytest.param(
            "gemini-3.8-flash",
            "gemini",
            {"role": "tool", "tool_call_id": "toolu_deploy", "content": _FAILED_DEPLOY, "is_error": True},
            id="gemini",
        ),
        pytest.param(
            "gemini/gemini-3.8-flash",
            None,
            {"role": "tool", "tool_call_id": "toolu_deploy", "content": _FAILED_DEPLOY, "is_error": True},
            id="gemini_named_in_the_model",
        ),
        pytest.param(
            "groq/openai/gpt-oss-120b",
            None,
            {"role": "tool", "tool_call_id": "toolu_deploy", "content": f"[tool error] {_FAILED_DEPLOY}"},
            id="groq_named_in_the_model",
        ),
    ],
)
def test_the_adapter_called_directly_keeps_the_failure_for_its_target(
    model: str, custom_llm_provider: str | None, tool_message: Mapping[str, object]
) -> None:
    request, _ = LiteLLMAnthropicMessagesAdapter().translate_anthropic_to_openai(
        AnthropicMessagesRequest(
            model=model,
            max_tokens=64,
            messages=_deploy_turns({"content": _FAILED_DEPLOY, "is_error": True}),  # pyright: ignore[reportArgumentType]  # plain dict turns are the wire shape
        ),
        custom_llm_provider=custom_llm_provider,
    )

    assert [message for message in request["messages"] if message["role"] == "tool"] == [tool_message]


@pytest.mark.parametrize(
    ("keep_tool_errors", "tool_message"),
    [
        pytest.param(
            True,
            {"role": "tool", "tool_call_id": "toolu_deploy", "content": _FAILED_DEPLOY, "is_error": True},
            id="kept",
        ),
        pytest.param(
            False,
            {"role": "tool", "tool_call_id": "toolu_deploy", "content": _FAILED_DEPLOY},
            id="dropped",
        ),
    ],
)
def test_the_adapter_still_takes_keep_tool_errors(keep_tool_errors: bool, tool_message: Mapping[str, object]) -> None:
    request, _ = LiteLLMAnthropicMessagesAdapter(keep_tool_errors=keep_tool_errors).translate_anthropic_to_openai(
        AnthropicMessagesRequest(
            model="openai/gpt-oss-120b",
            max_tokens=64,
            messages=_deploy_turns({"content": _FAILED_DEPLOY, "is_error": True}),  # pyright: ignore[reportArgumentType]  # plain dict turns are the wire shape
        ),
        custom_llm_provider="groq",
    )

    assert [message for message in request["messages"] if message["role"] == "tool"] == [tool_message]


_GROQ_URL: Final = r"https://api\.groq\.com/openai/v1/chat/completions"
_GEMINI_OVERLOADED: Final = {"error": {"code": 503, "message": "overloaded", "status": "UNAVAILABLE"}}


@pytest.mark.asyncio
@pytest.mark.usefixtures("_chat_bridge_httpx")
async def test_a_failed_tool_result_reaches_a_fallback_without_a_failure_field_marked_in_its_text(
    respx_mock: respx.MockRouter,
) -> None:
    gemini: Final = respx_mock.post(url__regex=_GEMINI_URL).mock(
        return_value=httpx.Response(503, json=_GEMINI_OVERLOADED)
    )
    groq: Final = respx_mock.post(url__regex=_GROQ_URL).mock(return_value=httpx.Response(200, json=_CHAT_BRIDGE_REPLY))

    await litellm.anthropic.messages.acreate(
        model=_GEMINI_MODEL,
        api_key="test-key",
        max_tokens=64,
        messages=_deploy_turns({"content": _FAILED_DEPLOY, "is_error": True}),
        fallbacks=[{"model": "groq/openai/gpt-oss-120b", "api_key": "fake-key"}],
    )

    assert gemini.called
    assert _sent_tool_messages(groq) == [
        {"role": "tool", "tool_call_id": "toolu_deploy", "content": f"[tool error] {_FAILED_DEPLOY}"}
    ]


_CONVERSE_CLAUDE: Final = "us.anthropic.claude-haiku-5-5"
_CONVERSE_KIMI: Final = "us.moonshotai.kimi-k3.1"


def _sent_tool_results(route: respx.Route) -> list[object]:
    turns: Final = json.loads(route.calls.last.request.read())["messages"]
    return [block["toolResult"] for turn in turns for block in turn["content"] if "toolResult" in block]


@pytest.mark.asyncio
async def test_a_failed_tool_result_reaches_a_context_window_fallback_marked_in_its_text(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "fake")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "fake")
    monkeypatch.setenv("AWS_REGION_NAME", "us-east-1")
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    litellm.in_memory_llm_clients_cache.flush_cache()
    claude: Final = respx_mock.post(url__regex=rf".*bedrock-runtime.*/model/{re.escape(_CONVERSE_CLAUDE)}/converse$").mock(
        return_value=httpx.Response(400, json={"message": "Input is too long for requested model."})
    )
    kimi: Final = respx_mock.post(url__regex=rf".*bedrock-runtime.*/model/{re.escape(_CONVERSE_KIMI)}/converse$").mock(
        return_value=httpx.Response(200, json=_CONVERSE_REPLY)
    )

    await litellm.anthropic.messages.acreate(
        model=f"bedrock/converse/{_CONVERSE_CLAUDE}",
        max_tokens=64,
        messages=_deploy_turns({"content": _FAILED_DEPLOY, "is_error": True}),
        tools=[{"name": "deploy", "input_schema": {"type": "object", "properties": {}}}],
        context_window_fallback_dict={f"bedrock/converse/{_CONVERSE_CLAUDE}": f"bedrock/converse/{_CONVERSE_KIMI}"},
    )

    assert claude.called
    assert _sent_tool_results(kimi) == [
        {"toolUseId": "toolu_deploy", "content": [{"text": f"[tool error] {_FAILED_DEPLOY}"}]}
    ]


@pytest.mark.parametrize(
    ("request_fields", "tool_message"),
    [
        pytest.param(
            {"model": "gemini/gemini-3.8-flash"},
            {"role": "tool", "tool_call_id": "toolu_deploy", "content": _FAILED_DEPLOY, "is_error": True},
            id="provider_in_model",
        ),
        pytest.param(
            {"model": "gemini-3.8-flash", "custom_llm_provider": "gemini"},
            {"role": "tool", "tool_call_id": "toolu_deploy", "content": _FAILED_DEPLOY, "is_error": True},
            id="provider_named",
        ),
        pytest.param(
            {"model": "gemini/gemini-3.8-flash", "fallbacks": ["groq/openai/gpt-oss-120b"]},
            {"role": "tool", "tool_call_id": "toolu_deploy", "content": f"[tool error] {_FAILED_DEPLOY}"},
            id="with_fallbacks",
        ),
        pytest.param(
            {
                "model": "gemini/gemini-3.8-flash",
                "context_window_fallback_dict": {"gemini/gemini-3.8-flash": "groq/openai/gpt-oss-120b"},
            },
            {"role": "tool", "tool_call_id": "toolu_deploy", "content": f"[tool error] {_FAILED_DEPLOY}"},
            id="with_context_window_fallbacks",
        ),
        pytest.param(
            {
                "model": "gemini/gemini-3.8-flash",
                "model_list": [
                    {
                        "model_name": "gemini/gemini-3.8-flash",
                        "litellm_params": {"model": "groq/openai/gpt-oss-120b"},
                    }
                ],
            },
            {"role": "tool", "tool_call_id": "toolu_deploy", "content": f"[tool error] {_FAILED_DEPLOY}"},
            id="with_a_model_list",
        ),
        pytest.param(
            {"model": "groq/openai/gpt-oss-120b"},
            {"role": "tool", "tool_call_id": "toolu_deploy", "content": f"[tool error] {_FAILED_DEPLOY}"},
            id="chat_target",
        ),
        pytest.param(
            {"model": "bedrock/converse/us.anthropic.claude-haiku-5-5"},
            {"role": "tool", "tool_call_id": "toolu_deploy", "content": _FAILED_DEPLOY, "is_error": True},
            id="bedrock_status_target",
        ),
        pytest.param(
            {
                "model": "bedrock/converse/us.anthropic.claude-haiku-5-5",
                "model_info": {"bedrock_supports_converse_tool_result_status": False},
            },
            {"role": "tool", "tool_call_id": "toolu_deploy", "content": f"[tool error] {_FAILED_DEPLOY}"},
            id="bedrock_status_turned_off_on_the_deployment",
        ),
    ],
)
def test_adapter_completion_keeps_the_failure_for_its_target(
    request_fields: Mapping[str, object], tool_message: Mapping[str, object]
) -> None:
    request: Final = AnthropicAdapter().translate_completion_input_params(
        {
            **request_fields,
            "max_tokens": 64,
            "messages": _deploy_turns({"content": _FAILED_DEPLOY, "is_error": True}),
        }
    )

    assert [message for message in (request or {}).get("messages", []) if message["role"] == "tool"] == [tool_message]


_INTERLEAVED_ANTHROPIC_TURN: Final = (
    {"type": "thinking", "thinking": "t0", "signature": "s0"},
    {"type": "text", "text": "Plan"},
    {"type": "thinking", "thinking": "t1", "signature": "s1"},
    {"type": "text", "text": "Answer"},
    {"type": "redacted_thinking", "data": "cmVkYWN0ZWQ="},
    {"type": "tool_use", "id": "toolu_1", "name": "get_weather", "input": {}},
)


def test_request_marks_thinking_written_after_text_so_converse_gets_the_written_order():
    messages: Final = LiteLLMAnthropicMessagesAdapter().translate_anthropic_messages_to_openai(
        [
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": list(_INTERLEAVED_ANTHROPIC_TURN)},
            {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "toolu_1", "content": "18C"}]},
        ]
    )
    assistant: Final = next(message for message in messages if message["role"] == "assistant")
    assert [block.get("text_offset") for block in assistant["thinking_blocks"]] == [None, 4, 10]

    converse: Final = _bedrock_converse_messages_pt(messages, "us.anthropic.claude-opus-5-6", "bedrock_converse")
    assert [next(iter(block)) for block in converse[1]["content"]] == [
        "reasoningContent",
        "text",
        "reasoningContent",
        "text",
        "reasoningContent",
        "toolUse",
    ]


def test_response_puts_thinking_back_where_text_offset_says():
    response: Final = ModelResponse(
        choices=[
            {
                "finish_reason": "tool_calls",
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": "PlanAnswer",
                    "thinking_blocks": [
                        {"type": "thinking", "thinking": "t0", "signature": "s0"},
                        {"type": "thinking", "thinking": "t1", "signature": "s1", "text_offset": 4},
                        {"type": "redacted_thinking", "data": "cmVkYWN0ZWQ=", "text_offset": 10},
                    ],
                    "tool_calls": [
                        {"id": "toolu_1", "type": "function", "function": {"name": "get_weather", "arguments": "{}"}}
                    ],
                },
            }
        ],
        usage=Usage(prompt_tokens=1, completion_tokens=1, total_tokens=2),
    )
    result: Final = LiteLLMAnthropicMessagesAdapter().translate_openai_response_to_anthropic(response)
    assert [
        {key: value for key, value in block.items() if key in ("type", "text", "thinking", "signature", "data")}
        for block in result["content"]
    ] == [
        {"type": "thinking", "thinking": "t0", "signature": "s0"},
        {"type": "text", "text": "Plan"},
        {"type": "thinking", "thinking": "t1", "signature": "s1"},
        {"type": "text", "text": "Answer"},
        {"type": "redacted_thinking", "data": "cmVkYWN0ZWQ="},
        {"type": "tool_use"},
    ]
